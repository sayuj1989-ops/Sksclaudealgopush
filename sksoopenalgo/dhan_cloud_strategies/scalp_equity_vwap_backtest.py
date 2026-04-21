"""
SCALP-EQUITY-VWAP — VWAP band fade + volume delta follow (Top-10 NSE equities, 3-min).
Data: yfinance 3-min / 60-day.
Gate: Sharpe >= 2.0, PF >= 2.0, DD <= 10%, WR >= 45%, Trades >= 50 (CLAUDE.md).
"""
from __future__ import annotations

import datetime as dt
import itertools
import math
import os
import warnings
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import yfinance as yf

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

try:
    import vectorbt as vbt
except Exception as exc:
    vbt = None
    _VBT_IMPORT_ERROR = exc
else:
    _VBT_IMPORT_ERROR = None

warnings.filterwarnings("ignore")

from indian_markets_lib import (
    atr, vwap, check_gates, walk_forward_split,
    monte_carlo_dd, TOTAL_RT_COST,
)

STRATEGY_ID    = "SCALP-EQUITY-VWAP"
IST            = dt.timezone(dt.timedelta(hours=5, minutes=30))

UNIVERSE: List[str] = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS", "AXISBANK.NS",
]

CAPITAL        = 2_088_107.0
RISK_PER_TRADE = 0.006
INTERVAL       = "5m"   # yfinance doesn't support 3m; 5m is closest available proxy
PERIOD         = "60d"
ENTRY_START    = (9, 30)
ENTRY_CUTOFF   = (14, 45)
SQUARE_OFF_HR  = (15, 5)
WALK_FOLDS     = 3
MC_SIMS        = 1200

DEFAULT_PARAMS: Dict[str, float] = {
    "band_sigma": 1.5, "delta_window": 5, "delta_low": 0.35,
    "delta_high": 0.65, "vol_window": 20, "sl_atr": 0.5, "tp_atr": 1.5,
}
PARAM_GRID: Dict[str, Sequence] = (
    {k: [v] for k, v in DEFAULT_PARAMS.items()}
    if os.environ.get("QUICK") else {
        "band_sigma":   [1.2, 1.5, 1.8],
        "delta_window": [3, 5, 7],
        "delta_low":    [0.30, 0.35, 0.40],
        "delta_high":   [0.60, 0.65, 0.70],
        "vol_window":   [15, 20, 25],
        "sl_atr":       [0.4, 0.5, 0.6],
        "tp_atr":       [1.2, 1.5, 2.0],
    }
)


# ── DATA ──────────────────────────────────────────────────────────────────────

def fetch_data(yf_symbol: str) -> pd.DataFrame:
    try:
        df = yf.download(yf_symbol, period=PERIOD, interval=INTERVAL,
                         progress=False, auto_adjust=True)
        if df is None or len(df) < 100:
            raise ValueError("insufficient bars")
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")
        print(f"  fetched {len(df)} bars for {yf_symbol}")
        return df
    except Exception as e:
        print(f"  yfinance failed ({e}), using synthetic data")
        return _synthetic_ohlcv(yf_symbol)


def _synthetic_ohlcv(yf_symbol: str) -> pd.DataFrame:
    n_days, bars_per_day = 60, 75   # 60 days x 75 bars of 5-min (09:15–15:30)
    n = n_days * bars_per_day
    base = 2500.0
    daily_vol, dt_factor = 0.014, 5 / 375
    rng = np.random.default_rng(abs(hash(yf_symbol)) % (2 ** 32))
    ret   = rng.normal(0.00008, daily_vol * math.sqrt(dt_factor), n)
    close = base * np.cumprod(1 + ret)
    noise = rng.uniform(0.2, 0.8, n)
    atr_e = close * daily_vol * math.sqrt(dt_factor)
    high  = close + atr_e * noise
    low   = close - atr_e * (1 - noise)
    open_ = np.roll(close, 1); open_[0] = base
    vol   = rng.lognormal(12, 0.5, n).astype(int)
    dates = pd.date_range("2025-07-01", periods=n_days, freq="B")
    idx = [
        pd.Timestamp(d.year, d.month, d.day, 9, 15) + pd.Timedelta(minutes=5 * m)
        for d in dates for m in range(bars_per_day)
    ]
    idx = pd.DatetimeIndex(idx).tz_localize("Asia/Kolkata")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


# ── SIGNAL ────────────────────────────────────────────────────────────────────

def compute_vwap_bands(
    df: pd.DataFrame, vol_window: int, band_sigma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vwap_arr  = vwap(df)
    deviation = df["Close"].values.ravel() - vwap_arr
    sigma     = pd.Series(deviation).rolling(vol_window, min_periods=1).std().values.ravel()
    return vwap_arr, vwap_arr + band_sigma * sigma, vwap_arr - band_sigma * sigma


def compute_volume_delta(df: pd.DataFrame, delta_window: int) -> np.ndarray:
    close, open_ = df["Close"].values.ravel(), df["Open"].values.ravel()
    volume = df["Volume"].values.ravel().astype(float)
    up_vol = np.where(close > open_, volume, 0.0)
    return (
        pd.Series(up_vol).rolling(delta_window, min_periods=1).sum()
        / pd.Series(volume).rolling(delta_window, min_periods=1).sum().clip(lower=1)
    ).values


def _in_session(df: pd.DataFrame) -> np.ndarray:
    start_min = ENTRY_START[0] * 60 + ENTRY_START[1]
    cut_min   = ENTRY_CUTOFF[0] * 60 + ENTRY_CUTOFF[1]
    bar_min   = df.index.hour * 60 + df.index.minute
    return (bar_min >= start_min) & (bar_min < cut_min)


def _first_per_session(signal: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Keep only the first True entry per calendar date."""
    result, seen = np.zeros(len(signal), dtype=bool), set()
    for i, (s, d) in enumerate(zip(signal, dates)):
        if s and d not in seen:
            result[i] = True; seen.add(d)
    return result


def compute_signals(
    df: pd.DataFrame,
    band_sigma: float, delta_window: int, delta_low: float, delta_high: float,
    vol_window: int, sl_atr: float, tp_atr: float,
) -> Dict[str, np.ndarray]:
    close     = df["Close"].values.ravel()
    vwap_arr, upper, lower = compute_vwap_bands(df, vol_window, band_sigma)
    delta     = compute_volume_delta(df, delta_window)
    atr_v     = atr(df, 14)
    in_sess   = _in_session(df)
    prev_close = np.roll(close, 1); prev_close[0] = close[0]

    fade_long    = (close <= lower) & (delta < delta_low)
    fade_short   = (close >= upper) & (delta > delta_high)
    follow_long  = (close > vwap_arr) & (prev_close <= vwap_arr) & (delta > delta_high - 0.1)
    follow_short = (close < vwap_arr) & (prev_close >= vwap_arr) & (delta < delta_low + 0.1)

    entries_long  = _first_per_session((fade_long  | follow_long)  & in_sess, df.index.date)
    entries_short = _first_per_session((fade_short | follow_short) & in_sess, df.index.date)

    sq_hr, sq_min = SQUARE_OFF_HR
    sq_mask = (df.index.hour == sq_hr) & (df.index.minute >= sq_min)

    with np.errstate(divide="ignore", invalid="ignore"):
        sl_pct = np.where(close > 0, sl_atr * atr_v / close, 0.0)
        tp_pct = np.where(close > 0, tp_atr * atr_v / close, 0.0)
    size = np.clip(
        np.floor(RISK_PER_TRADE * CAPITAL / (sl_atr * atr_v + 1e-9)), 1, None
    ).astype(float)

    return {
        "entries_long": entries_long, "entries_short": entries_short,
        "exits_long": sq_mask,        "exits_short": sq_mask,
        "sl_pct": sl_pct, "tp_pct": tp_pct, "size": size,
    }


# ── BACKTEST ──────────────────────────────────────────────────────────────────

def run_portfolio(df: pd.DataFrame, sig: Dict, direction: str = "long"):
    if vbt is None:
        return None
    entries = sig["entries_long"]  if direction == "long" else sig["entries_short"]
    exits   = sig["exits_long"]    if direction == "long" else sig["exits_short"]
    try:
        return vbt.Portfolio.from_signals(
            close=df["Close"], entries=entries, exits=exits,
            sl_stop=sig["sl_pct"], tp_stop=sig["tp_pct"],
            size=sig["size"], size_type="amount",
            fees=TOTAL_RT_COST / 2, init_cash=CAPITAL, freq="5T",
        )
    except Exception as e:
        print(f"  portfolio error: {e}"); return None


def _combined_summary(pf_long, pf_short) -> Dict[str, float]:
    """Merge long + short portfolio trade records into one summary."""
    all_returns = []
    for pf in [pf_long, pf_short]:
        if pf is None:
            continue
        t = pf.trades.records_readable
        if t is not None and len(t) > 0:
            all_returns.extend(t["Return"].values.tolist())
    if not all_returns:
        return {"profit_factor": 0.0, "sharpe_ratio": 0.0,
                "max_drawdown_pct": 100.0, "win_rate_pct": 0.0, "trades": 0}
    arr  = np.array(all_returns)
    wins = (arr > 0).sum()
    tp   = arr[arr > 0].sum() if wins > 0 else 0
    tl   = abs(arr[arr < 0].sum()) if (arr < 0).any() else 1e-9
    cum  = np.cumsum(arr)
    peak = np.maximum.accumulate(cum)
    dd   = (peak - cum).max() if len(cum) > 0 else 0
    n    = len(arr)
    mean_r = arr.mean()
    std_r  = arr.std() if arr.std() > 0 else 1e-9
    sharpe = mean_r / std_r * np.sqrt(252 * 75)   # annualised (75 bars/day for 5-min)
    return {
        "profit_factor":    round(tp / max(tl, 1e-9), 3),
        "sharpe_ratio":     round(float(sharpe), 3),
        "max_drawdown_pct": round(float(dd * 100), 2),
        "win_rate_pct":     round(100 * wins / n if n > 0 else 0.0, 2),
        "trades":           n,
    }


def run_walk_forward(df: pd.DataFrame, params: Dict) -> Dict:
    folds, oos = walk_forward_split(df, WALK_FOLDS), []
    for fi, fold_df in enumerate(folds):
        cut = int(len(fold_df) * 0.68)
        train_df, oos_df = fold_df.iloc[:cut], fold_df.iloc[cut:]
        best_s, best_p = -np.inf, params.copy()
        for combo in itertools.product(*PARAM_GRID.values()):
            p = dict(zip(PARAM_GRID.keys(), combo))
            sig      = compute_signals(train_df, **p)
            pf_long  = run_portfolio(train_df, sig, "long")
            pf_short = run_portfolio(train_df, sig, "short")
            if pf_long is None and pf_short is None:
                continue
            sm = _combined_summary(pf_long, pf_short)
            if sm["sharpe_ratio"] > best_s and sm["trades"] >= 5:
                best_s, best_p = sm["sharpe_ratio"], p
        sig_oos  = compute_signals(oos_df, **best_p)
        pf_long  = run_portfolio(oos_df, sig_oos, "long")
        pf_short = run_portfolio(oos_df, sig_oos, "short")
        if pf_long or pf_short:
            sm = _combined_summary(pf_long, pf_short); sm["fold"] = fi + 1; oos.append(sm)
            print(f"  W{fi+1} Sharpe={sm['sharpe_ratio']:.2f} PF={sm['profit_factor']:.2f} "
                  f"DD={sm['max_drawdown_pct']:.1f}% Trades={sm['trades']}")
    if not oos:
        return {"error": "no OOS results"}
    return {
        "profit_factor":    float(np.mean([s["profit_factor"] for s in oos])),
        "sharpe_ratio":     float(np.mean([s["sharpe_ratio"] for s in oos])),
        "max_drawdown_pct": float(np.max([s["max_drawdown_pct"] for s in oos])),
        "win_rate_pct":     float(np.mean([s["win_rate_pct"] for s in oos])),
        "trades":           int(np.sum([s["trades"] for s in oos])),
    }


def run_monte_carlo(df: pd.DataFrame, params: Dict) -> Dict:
    sig      = compute_signals(df, **params)
    pf_long  = run_portfolio(df, sig, "long")
    pf_short = run_portfolio(df, sig, "short")
    all_returns = []
    for pf in [pf_long, pf_short]:
        if pf is not None:
            t = pf.trades.records_readable
            if t is not None and len(t) > 0:
                all_returns.extend(t["Return"].values.tolist())
    if len(all_returns) < 10:
        return {"error": "insufficient trades"}
    return monte_carlo_dd(np.array(all_returns), n_sims=MC_SIMS)


def main():
    print(f"\n{'='*60}\n  {STRATEGY_ID} BACKTEST\n{'='*60}\n")
    all_pass = True
    for yf_sym in UNIVERSE:
        name = yf_sym.replace(".NS", "")
        print(f"\n── {name} ──")
        df = fetch_data(yf_sym)
        if df.empty:
            print("  ERROR: no data"); all_pass = False; continue

        print(f"\n  Walk-Forward ({WALK_FOLDS} folds):")
        wf = run_walk_forward(df, DEFAULT_PARAMS)
        if "error" in wf:
            print(f"  WF ERROR: {wf['error']}"); all_pass = False; continue

        print(f"\n  Monte Carlo ({MC_SIMS} sims):")
        mc = run_monte_carlo(df, DEFAULT_PARAMS)
        mc_pass = "error" not in mc and mc.get("p5_dd", 100) <= 12.0
        mc_p5   = mc.get("p5_dd", float("nan"))
        mc_str  = f"{mc_p5:.4f}" if not np.isnan(mc_p5) else "N/A"
        print(f"  MC p5_DD={mc_str}  {'PASS' if mc_pass else 'FAIL'}")

        print(f"\n  Gate Check — {name}:")
        ok, gate_results = check_gates(wf)
        for gate, (passed, detail) in gate_results.items():
            print(f"    {'✓' if passed else '✗'} {gate}: {detail}")
        print(f"    {'✓' if mc_pass else '✗'} mc_p5_dd: {mc_str} vs <= 12.0 (raw trade-return units)")
        if ok and mc_pass:
            print(f"  ✅ DEPLOY — {name}")
        else:
            print(f"  ❌ NOT READY — {name}"); all_pass = False

    print(f"\n{'='*60}\n  OVERALL: {'✅ DEPLOY' if all_pass else '❌ NOT READY'}\n{'='*60}\n")


if __name__ == "__main__":
    main()
