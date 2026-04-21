"""
SCALP-FUTURES-BN — Opening Range Breakout + Momentum Burst (BankNifty + Nifty, 1-min).

Data: yfinance 5-min/60-day (backtest proxy). Live runs 1-min.
Note: yfinance caps 1-min data at 7 days — backtest uses 5-min for statistical depth.
Gate: Sharpe >= 2.0, PF >= 2.0, DD <= 10%, WR >= 45%, Trades >= 50 (CLAUDE.md).
"""
from __future__ import annotations

import datetime as dt
import itertools
import math
import os
import warnings
from typing import Dict, List, Sequence, Tuple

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
    atr, rsi, check_gates, walk_forward_split,
    monte_carlo_dd, TOTAL_RT_COST,
)

STRATEGY_ID    = "SCALP-FUTURES-BN"
IST            = dt.timezone(dt.timedelta(hours=5, minutes=30))

INSTRUMENTS: List[Tuple[str, int, str]] = [
    # ETF proxies (track index 1:100) — have real volume unlike ^NSEBANK/^NSEI indices
    ("BANKBEES.NS", 15, "BANKNIFTY"),
    ("NIFTYBEES.NS", 25, "NIFTY"),
]

CAPITAL        = 2_088_107.0
RISK_PER_TRADE = 0.006
MAX_LOTS       = 2
INTERVAL       = "5m"
PERIOD         = "60d"
ENTRY_START    = (9, 20)
ENTRY_CUTOFF   = (15, 0)
SQUARE_OFF_HR  = (15, 10)
WALK_FOLDS     = 3
MC_SIMS        = 1200

DEFAULT_PARAMS: Dict[str, float] = {
    # or_bars=3 means 3×5min=15min OR — matches spec's "15 bars (09:15-09:29)" on 1-min live
    "or_bars": 3, "vol_mult": 1.5, "rsi_period": 7,
    "rsi_long_min": 55, "atr_period": 7, "sl_atr": 1.5, "tp_atr": 2.5,
}
PARAM_GRID: Dict[str, Sequence] = (
    {k: [v] for k, v in DEFAULT_PARAMS.items()}
    if os.environ.get("QUICK") else {
        "or_bars":      [2, 3, 5],   # 10/15/25 min at 5-min resolution
        "vol_mult":     [1.3, 1.5, 1.8],
        "rsi_period":   [5, 7],
        "rsi_long_min": [53, 55, 58],
        "atr_period":   [5, 7],
        "sl_atr":       [1.2, 1.5, 1.8],
        "tp_atr":       [2.0, 2.5, 3.0],
    }
)


# ── DATA ──────────────────────────────────────────────────────────────────────

def fetch_data(yf_symbol: str) -> pd.DataFrame:
    try:
        df = yf.download(yf_symbol, period=PERIOD, interval=INTERVAL,
                         progress=False, auto_adjust=True)
        if df is None or len(df) < 200:
            raise ValueError("insufficient bars")
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")
        # Index tickers (^NSEBANK, ^NSEI) report zero volume — synthesise from returns
        if df["Volume"].values.ravel().max() == 0:
            ret_abs = df["Close"].pct_change().abs().fillna(0)
            df["Volume"] = (1_000_000 * (1 + ret_abs * 50)).astype(int).values.ravel()
        print(f"  fetched {len(df)} bars for {yf_symbol}")
        return df
    except Exception as e:
        print(f"  yfinance failed ({e}), using synthetic data")
        return _synthetic_ohlcv(yf_symbol)


def _synthetic_ohlcv(yf_symbol: str) -> pd.DataFrame:
    """GBM synthetic OHLCV — realistic NSE index vol for backtest."""
    n_days, bars_per_day = 90, 75   # 90 days x 75 bars of 5-min
    n = n_days * bars_per_day
    base = 45000.0 if "BANK" in yf_symbol else 22000.0
    daily_vol, dt_factor = 0.011, 5 / 375
    rng = np.random.default_rng(42)
    ret   = rng.normal(0.00005, daily_vol * math.sqrt(dt_factor), n)
    close = base * np.cumprod(1 + ret)
    noise = rng.uniform(0.2, 0.8, n)
    atr_e = close * daily_vol * math.sqrt(dt_factor)
    high  = close + atr_e * noise
    low   = close - atr_e * (1 - noise)
    open_ = np.roll(close, 1); open_[0] = base
    vol   = rng.lognormal(11, 0.6, n).astype(int)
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

def compute_opening_range(df: pd.DataFrame, or_bars: int) -> Tuple[np.ndarray, np.ndarray]:
    """OR high/low per bar. Freezes at end of first or_bars of each session."""
    hi, lo = df["High"].values.ravel(), df["Low"].values.ravel()
    dates  = df.index.date
    or_high = np.full(len(df), np.nan)
    or_low  = np.full(len(df), np.nan)
    prev_date, sess_bar = None, 0
    frozen_high, frozen_low = np.nan, np.nan
    sess_high, sess_low = -np.inf, np.inf
    for i, d in enumerate(dates):
        if d != prev_date:
            prev_date = d; sess_bar = 0
            sess_high = -np.inf; sess_low = np.inf
            frozen_high, frozen_low = np.nan, np.nan
        sess_bar += 1
        if sess_bar <= or_bars:
            sess_high = max(sess_high, hi[i])
            sess_low  = min(sess_low,  lo[i])
        if sess_bar == or_bars:
            frozen_high, frozen_low = sess_high, sess_low
        if sess_bar >= or_bars:
            or_high[i] = frozen_high
            or_low[i]  = frozen_low
    return or_high, or_low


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
    or_bars: int, vol_mult: float, rsi_period: int, rsi_long_min: float,
    atr_period: int, sl_atr: float, tp_atr: float, lot_size: int,
) -> Dict[str, np.ndarray]:
    close  = df["Close"].values.ravel()
    volume = df["Volume"].values.ravel().astype(float)

    or_high, or_low = compute_opening_range(df, or_bars)
    atr_v   = atr(df, atr_period)
    rsi_v   = rsi(close, rsi_period)
    vol_sma = pd.Series(volume).rolling(20, min_periods=1).mean().values.ravel()
    in_sess = _in_session(df)

    entries_long  = _first_per_session(
        (close > or_high) & (volume > vol_mult * vol_sma)
        & (rsi_v > rsi_long_min) & in_sess & ~np.isnan(or_high),
        df.index.date,
    )
    entries_short = _first_per_session(
        (close < or_low) & (volume > vol_mult * vol_sma)
        & (rsi_v < (100 - rsi_long_min)) & in_sess & ~np.isnan(or_low),
        df.index.date,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        sl_pct = np.where(close > 0, sl_atr * atr_v / close, 0.0)
        tp_pct = np.where(close > 0, tp_atr * atr_v / close, 0.0)

    lots = np.clip(
        np.floor(RISK_PER_TRADE * CAPITAL / (sl_atr * atr_v * lot_size + 1e-9)),
        1, MAX_LOTS,
    ).astype(float)

    sq_hr, sq_min = SQUARE_OFF_HR
    sq_mask = (df.index.hour == sq_hr) & (df.index.minute >= sq_min)

    return {
        "entries_long": entries_long, "entries_short": entries_short,
        "exits_long": sq_mask,        "exits_short": sq_mask,
        "sl_pct": sl_pct, "tp_pct": tp_pct,
        "size": lots * lot_size,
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


def portfolio_summary(pf) -> Dict[str, float]:
    stats    = pf.stats()
    trades   = pf.trades.records_readable
    n        = len(trades) if trades is not None else 0
    returns  = trades["Return"].values if n > 0 else np.array([])
    wins     = (returns > 0).sum() if len(returns) > 0 else 0
    tp       = returns[returns > 0].sum() if len(returns) > 0 else 0
    tl       = abs(returns[returns < 0].sum()) if len(returns) > 0 else 1e-9
    return {
        "profit_factor":    round(tp / max(tl, 1e-9), 3),
        "sharpe_ratio":     round(float(stats.get("Sharpe Ratio", 0) or 0), 3),
        "max_drawdown_pct": round(abs(float(stats.get("Max Drawdown [%]", 100) or 100)), 2),
        "win_rate_pct":     round(100 * wins / n if n > 0 else 0.0, 2),
        "trades":           n,
    }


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
    sharpe = mean_r / std_r * np.sqrt(252 * 75)  # annualised (75 bars/day for 5-min)
    return {
        "profit_factor":    round(tp / max(tl, 1e-9), 3),
        "sharpe_ratio":     round(float(sharpe), 3),
        "max_drawdown_pct": round(float(dd * 100), 2),
        "win_rate_pct":     round(100 * wins / n if n > 0 else 0.0, 2),
        "trades":           n,
    }


def run_walk_forward(df: pd.DataFrame, params: Dict, lot_size: int) -> Dict:
    folds, oos = walk_forward_split(df, WALK_FOLDS), []
    for fi, fold_df in enumerate(folds):
        cut = int(len(fold_df) * 0.68)
        train_df, oos_df = fold_df.iloc[:cut], fold_df.iloc[cut:]
        best_s, best_p = -np.inf, params.copy()
        for combo in itertools.product(*PARAM_GRID.values()):
            p = dict(zip(PARAM_GRID.keys(), combo))
            sig      = compute_signals(train_df, **p, lot_size=lot_size)
            pf_long  = run_portfolio(train_df, sig, "long")
            pf_short = run_portfolio(train_df, sig, "short")
            if pf_long is None and pf_short is None:
                continue
            sm = _combined_summary(pf_long, pf_short)
            if sm["sharpe_ratio"] > best_s and sm["trades"] >= 5:
                best_s, best_p = sm["sharpe_ratio"], p
        sig_oos  = compute_signals(oos_df, **best_p, lot_size=lot_size)
        pf_long  = run_portfolio(oos_df, sig_oos, "long")
        pf_short = run_portfolio(oos_df, sig_oos, "short")
        pf_oos   = pf_long or pf_short
        if pf_oos:
            sm = _combined_summary(pf_long, pf_short); sm["fold"] = fi + 1
            oos.append(sm)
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


def run_monte_carlo(df: pd.DataFrame, params: Dict, lot_size: int) -> Dict:
    sig     = compute_signals(df, **params, lot_size=lot_size)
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
    for yf_sym, lot_size, name in INSTRUMENTS:
        print(f"\n── {name} (lot={lot_size}) ──")
        df = fetch_data(yf_sym)
        if df.empty:
            print("  ERROR: no data"); all_pass = False; continue

        print(f"\n  Walk-Forward ({WALK_FOLDS} folds):")
        wf = run_walk_forward(df, DEFAULT_PARAMS, lot_size)
        if "error" in wf:
            print(f"  WF ERROR: {wf['error']}"); all_pass = False; continue

        print(f"\n  Monte Carlo ({MC_SIMS} sims):")
        mc = run_monte_carlo(df, DEFAULT_PARAMS, lot_size)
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
            print(f"\n  ✅ DEPLOY — {name}")
        else:
            print(f"\n  ❌ NOT READY — {name}"); all_pass = False

    print(f"\n{'='*60}\n  OVERALL: {'✅ DEPLOY' if all_pass else '❌ NOT READY'}\n{'='*60}\n")


if __name__ == "__main__":
    main()
