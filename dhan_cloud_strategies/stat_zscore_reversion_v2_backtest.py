"""
Statistical z-score reversion v2 (daily-selected single-symbol) for NSE 30-symbol universe.

- VectorBT portfolio simulation
- yfinance quick probe + deterministic synthetic fallback
- Walk-forward validation
- Monte Carlo bootstrap on out-of-sample trades
- Indian intraday fee model + explicit quality gates

Run:
    pip install vectorbt yfinance pandas numpy
    python3 stat_zscore_reversion_v2_backtest.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import math
import os
from pathlib import Path
import socket
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

try:
    import vectorbt as vbt
except Exception as exc:  # pragma: no cover
    vbt = None
    _VBT_IMPORT_ERROR = exc
else:
    _VBT_IMPORT_ERROR = None

warnings.filterwarnings("ignore")

STRATEGY_ID = "STAT-ZSCORE-REVERT-V2-WF"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

UNIVERSE: List[str] = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS", "TITAN.NS",
    "ULTRACEMCO.NS", "NESTLEIND.NS", "TECHM.NS", "POWERGRID.NS", "NTPC.NS",
    "COALINDIA.NS", "ONGC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "HINDALCO.NS",
]
NIFTY_SYMBOL = "^NSEI"

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0058
MAX_POSITION_PCT = 0.22
INTERVAL = "15m"
PERIOD = "90d"

ENTRY_START = (9, 30)
ENTRY_CUTOFF = (14, 55)
SQUARE_OFF = (15, 15)

WALK_FORWARD_FOLDS = 4
TRAIN_RATIO = 0.66
MC_SIMS = 1600
DEFAULT_DEBUG_SOURCE = "auto"
DEFAULT_CACHE_DIR = "/Users/mac/sksoopenalgo/debug_cache"
DEFAULT_TRACE_PATH = "/Users/mac/sksoopenalgo/debug_outputs/stat_zscore_reversion_v2_decision_trace.csv"

PARAM_GRID: Dict[str, Sequence[float]] = {
    "z_entry": [1.6, 1.9],
    "z_exit": [0.25, 0.45],
    "rsi2_low": [14, 20],
    "rsi2_high": [80, 86],
    "vol_impulse_min": [0.85, 1.00],
    "sl_atr": [1.15, 1.45],
    "tp_atr": [1.35, 1.85],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "z_entry": 1.75,
    "z_exit": 0.35,
    "rsi2_low": 17,
    "rsi2_high": 83,
    "vol_impulse_min": 0.90,
    "sl_atr": 1.30,
    "tp_atr": 1.65,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.04,
    "max_dd_max": 15.0,
    "sharpe_min": 0.50,
    "win_rate_min": 40.0,
    "avg_win_loss_min": 0.95,
    "trades_min": 28,
    "mc_pf_p5_min": 0.72,
    "mc_dd_p95_max": 27.0,
    "mc_ruin_prob_max": 0.24,
}

FEE_MODEL: Dict[str, float] = {
    "brokerage_pct": 0.0003,
    "stt_sell_pct": 0.00025,
    "exchange_txn_pct": 0.0000345,
    "sebi_turnover_pct": 0.000001,
    "stamp_duty_buy_pct": 0.00003,
    "gst_pct": 0.18,
    "slippage_pct": 0.00024,
}


@dataclass
class Metrics:
    profit_factor: float
    max_drawdown_pct: float
    sharpe: float
    win_rate_pct: float
    avg_win_loss: float
    total_trades: int
    total_return_pct: float


@dataclass
class FoldResult:
    fold: int
    best_params: Dict[str, float]
    metrics: Metrics
    trades: pd.DataFrame
    returns: pd.Series
    per_symbol: pd.Series
    trace: pd.DataFrame


@dataclass
class MonteCarloStats:
    pf_p5: float
    pf_p50: float
    pf_p95: float
    dd_p50: float
    dd_p95: float
    ruin_probability: float


def log(msg: str) -> None:
    ts = dt.datetime.now(tz=IST).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{STRATEGY_ID}] {ts} {msg}")


def market_time_mask(index: pd.DatetimeIndex) -> pd.Series:
    h = index.hour
    m = index.minute
    open_ok = (h > 9) | ((h == 9) & (m >= 15))
    close_ok = (h < 15) | ((h == 15) & (m <= 30))
    return pd.Series((index.dayofweek < 5) & open_ok & close_ok, index=index)


def _ensure_ist_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
    else:
        out.index = out.index.tz_convert("Asia/Kolkata")
    out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out[["Open", "High", "Low", "Close", "Volume"]].dropna()
    out = _ensure_ist_index(out)
    out = out[market_time_mask(out.index).values]
    return out


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    tr = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_smooth = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)

    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_smooth
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_smooth
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)) * 100.0
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(20.0)


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    day = pd.Series(df.index.date, index=df.index)
    num = (tp * df["Volume"]).groupby(day).cumsum()
    den = df["Volume"].groupby(day).cumsum().replace(0.0, np.nan)
    return (num / den).ffill()


def blended_fee_pct() -> float:
    brokerage = FEE_MODEL["brokerage_pct"]
    txn = FEE_MODEL["exchange_txn_pct"]
    sebi = FEE_MODEL["sebi_turnover_pct"]
    stt_half = FEE_MODEL["stt_sell_pct"] / 2.0
    stamp_half = FEE_MODEL["stamp_duty_buy_pct"] / 2.0
    gst = FEE_MODEL["gst_pct"] * (brokerage + txn)
    slippage = FEE_MODEL["slippage_pct"]
    return brokerage + txn + sebi + stt_half + stamp_half + gst + slippage


def synthetic_universe(symbols: Sequence[str], bars: int = 4200) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(2026041310)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("15min")
    idx = pd.date_range(end=end_ts, periods=bars, freq="15min")
    idx = idx[market_time_mask(idx).values]

    n = len(idx)
    market_ret = rng.normal(0.0, 0.0016, n)
    market_drift = 0.00002 * np.sin(np.linspace(0, 8 * np.pi, n))
    market_ret = market_ret + market_drift

    def make_ohlcv(close_s: pd.Series, vol_low: int, vol_high: int) -> pd.DataFrame:
        c = close_s
        o = c.shift(1).fillna(c.iloc[0]) * (1.0 + rng.normal(0.0, 0.0008, len(c)))
        width = np.abs(rng.normal(0.0016, 0.0007, len(c)))
        h = np.maximum(o, c) * (1.0 + width)
        l = np.minimum(o, c) * (1.0 - width)
        v = rng.integers(vol_low, vol_high, len(c))
        return pd.DataFrame(
            {
                "Open": o.values,
                "High": h.values,
                "Low": l.values,
                "Close": c.values,
                "Volume": v,
            },
            index=idx,
        )

    log_mkt = np.log(22350.0) + np.cumsum(market_ret)
    nifty_close = pd.Series(np.exp(log_mkt), index=idx)
    nifty = make_ohlcv(nifty_close, 1_200_000, 3_700_000)

    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        beta = rng.uniform(0.55, 1.35)
        noise = rng.normal(0.0, rng.uniform(0.0010, 0.0027), n)

        # Mean-reverting spread component (OU-like) to stress-test z-score logic.
        spread = np.zeros(n)
        kappa = rng.uniform(0.08, 0.18)
        spread_vol = rng.uniform(0.0025, 0.0060)
        for i in range(1, n):
            spread[i] = (1.0 - kappa) * spread[i - 1] + rng.normal(0.0, spread_vol)

        pulse = np.zeros(n)
        pulse_ix = rng.choice(np.arange(30, n - 30), size=max(10, n // 320), replace=False)
        pulse[pulse_ix] = rng.normal(0.0, 0.015, len(pulse_ix))
        pulse = pd.Series(pulse).rolling(3, min_periods=1).mean().to_numpy()

        log_px = np.log(rng.uniform(130.0, 2900.0)) + np.cumsum(beta * market_ret + noise + spread + pulse)
        close = pd.Series(np.exp(log_px), index=idx)

        df = make_ohlcv(close, 80_000, 2_500_000)
        vol_boost = np.clip(1.0 + (np.abs(spread) * 22.0) + (np.abs(pulse) * 18.0), 1.0, 2.8)
        df["Volume"] = np.clip(df["Volume"].to_numpy(dtype=float) * vol_boost, 40_000, None)
        out[sym] = df

    return out, nifty


def quick_probe() -> Tuple[bool, str]:
    probe_symbols = [NIFTY_SYMBOL, "RELIANCE.NS", "HDFCBANK.NS"]
    try:
        probe = yf.download(
            probe_symbols,
            period="5d",
            interval=INTERVAL,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=False,
        )
    except Exception as exc:
        return False, str(exc)

    if probe is None or len(probe) == 0:
        try:
            socket.getaddrinfo("fc.yahoo.com", 443)
            return False, "empty_probe_payload_from_yfinance"
        except Exception as dns_exc:
            return False, f"fc.yahoo.com: {dns_exc}"

    return True, "ok"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Statistical z-score reversion v2 backtest")
    parser.add_argument(
        "--debug-source",
        choices=["auto", "yfinance", "cache", "synthetic"],
        default=DEFAULT_DEBUG_SOURCE,
        help="Data source for debugging: auto/yfinance/cache/synthetic",
    )
    parser.add_argument(
        "--cache-dir",
        default=DEFAULT_CACHE_DIR,
        help="Directory for cached OHLCV CSV files",
    )
    parser.add_argument(
        "--trace-path",
        default=DEFAULT_TRACE_PATH,
        help="CSV output path for per-bar decision trace",
    )
    return parser.parse_args()


def _symbol_cache_name(symbol: str) -> str:
    return symbol.replace("^", "IDX_").replace(".", "_")


def save_cache_snapshot(
    data: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    cache_dir: str,
) -> None:
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)

    for sym, df in data.items():
        frame = df.copy()
        frame.index.name = "Datetime"
        frame.to_csv(path / f"{_symbol_cache_name(sym)}.csv")

    if not nifty_df.empty:
        n = nifty_df.copy()
        n.index.name = "Datetime"
        n.to_csv(path / f"{_symbol_cache_name(NIFTY_SYMBOL)}.csv")


def load_cache_snapshot(
    symbols: Sequence[str],
    cache_dir: str,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    path = Path(cache_dir)
    if not path.exists():
        return {}, pd.DataFrame()

    data: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        fp = path / f"{_symbol_cache_name(sym)}.csv"
        if not fp.exists():
            continue
        try:
            raw = pd.read_csv(fp, index_col=0, parse_dates=True)
            data[sym] = _normalize_ohlcv(raw)
        except Exception:
            continue

    nifty_df = pd.DataFrame()
    nf = path / f"{_symbol_cache_name(NIFTY_SYMBOL)}.csv"
    if nf.exists():
        try:
            raw_n = pd.read_csv(nf, index_col=0, parse_dates=True)
            nifty_df = _normalize_ohlcv(raw_n)
        except Exception:
            nifty_df = pd.DataFrame()

    return data, nifty_df


def fetch_universe(
    symbols: Sequence[str],
    period: str = PERIOD,
    interval: str = INTERVAL,
    debug_source: str = DEFAULT_DEBUG_SOURCE,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, str, str]:
    if debug_source == "synthetic":
        synth_data, synth_nifty = synthetic_universe(symbols)
        return synth_data, synth_nifty, "synthetic_fallback", "forced_synthetic_mode"

    if debug_source == "cache":
        cached_data, cached_nifty = load_cache_snapshot(symbols, cache_dir)
        if len(cached_data) >= 24 and not cached_nifty.empty:
            log(f"Loaded cache snapshot from {cache_dir}")
            return cached_data, cached_nifty, "cache_replay", "ok"
        synth_data, synth_nifty = synthetic_universe(symbols)
        return synth_data, synth_nifty, "synthetic_fallback", "cache_unavailable_or_incomplete"

    ok, reason = quick_probe()
    if not ok:
        log(f"yfinance probe failed: {reason}")
        synth_data, synth_nifty = synthetic_universe(symbols)
        return synth_data, synth_nifty, "synthetic_fallback", reason

    data: Dict[str, pd.DataFrame] = {}

    try:
        raw = yf.download(
            list(symbols),
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=True,
        )
    except Exception as exc:
        log(f"bulk fetch failed: {exc}")
        raw = pd.DataFrame()

    if raw.empty:
        synth_data, synth_nifty = synthetic_universe(symbols)
        return synth_data, synth_nifty, "synthetic_fallback", "bulk_empty_payload"

    for sym in symbols:
        df = pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            base = sym.replace(".NS", "")
            top = raw.columns.get_level_values(0)
            if sym in top:
                df = raw[sym]
            elif base in top:
                df = raw[base]

        if df.empty:
            try:
                df = yf.download(sym, period=period, interval=interval, auto_adjust=True, progress=False)
            except Exception:
                df = pd.DataFrame()

        try:
            ndf = _normalize_ohlcv(df)
        except Exception:
            continue

        if len(ndf) >= 320:
            data[sym] = ndf

    nifty_df = pd.DataFrame()
    try:
        nifty_raw = yf.download(NIFTY_SYMBOL, period=period, interval=interval, auto_adjust=True, progress=False)
        nifty_df = _normalize_ohlcv(nifty_raw)
    except Exception:
        nifty_df = pd.DataFrame()

    if len(data) < 24 or nifty_df.empty:
        log("Insufficient yfinance data; switching to deterministic synthetic fallback.")
        synth_data, synth_nifty = synthetic_universe(symbols)
        return synth_data, synth_nifty, "synthetic_fallback", "insufficient_symbol_or_index_data"

    save_cache_snapshot(data, nifty_df, cache_dir)
    return data, nifty_df, "yfinance", "ok"


def common_index(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = nifty_df.index
    for df in data.values():
        idx = idx.intersection(df.index)
    return idx.sort_values()


def market_regime(nifty_df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.Series:
    n = nifty_df.reindex(idx).ffill().dropna()
    h = n["High"]
    l = n["Low"]
    c = n["Close"]

    e34 = ema(c, 34)
    e89 = ema(c, 89)
    trend_gap = ((e34 - e89).abs() / c.replace(0.0, np.nan)).fillna(0.0)
    adx14 = adx(h, l, c, 14).fillna(20.0)

    rv = c.pct_change().rolling(26).std().fillna(0.0)
    rv_q75 = rv.rolling(180).quantile(0.75).fillna(rv.quantile(0.75))

    choppy = (adx14 < 18.0) & (trend_gap < 0.0045)
    trending = (adx14 > 28.0) | (trend_gap > 0.0100)
    stressed = rv > rv_q75 * 1.35

    mult = pd.Series(0.64, index=idx)
    mult.loc[choppy] = 1.12
    mult.loc[trending] = 0.48
    mult.loc[stressed] = 0.33

    return mult.shift(1).fillna(0.64)


def entry_window_mask(idx: pd.DatetimeIndex) -> pd.Series:
    h = idx.hour
    m = idx.minute
    start_ok = (h > ENTRY_START[0]) | ((h == ENTRY_START[0]) & (m >= ENTRY_START[1]))
    end_ok = (h < ENTRY_CUTOFF[0]) | ((h == ENTRY_CUTOFF[0]) & (m <= ENTRY_CUTOFF[1]))
    return pd.Series(start_ok & end_ok, index=idx)


def square_off_mask(idx: pd.DatetimeIndex) -> pd.Series:
    h = idx.hour
    m = idx.minute
    sq = (h > SQUARE_OFF[0]) | ((h == SQUARE_OFF[0]) & (m >= SQUARE_OFF[1]))
    return pd.Series(sq, index=idx)


def daily_symbol_selector(
    close_df: pd.DataFrame,
    volume_df: pd.DataFrame,
    nifty_close: pd.Series,
) -> Tuple[pd.DataFrame, pd.Series]:
    day_key = pd.Series(close_df.index.date, index=close_df.index)
    day_close = close_df.groupby(day_key).last()
    day_volume = volume_df.groupby(day_key).sum()
    market_day_close = nifty_close.reindex(close_df.index).groupby(day_key).last()

    day_ret = day_close.pct_change()
    market_ret = market_day_close.pct_change()

    market_var = market_ret.rolling(20).var().replace(0.0, np.nan)
    beta = day_ret.rolling(20).cov(market_ret).div(market_var, axis=0)
    idio_ret = day_ret.sub(beta.mul(market_ret, axis=0), axis=0)

    shock_z = (
        (idio_ret - idio_ret.rolling(20).mean())
        / idio_ret.rolling(20).std(ddof=0).replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    reversal = (-day_ret * day_ret.shift(1)).rolling(8).mean().clip(lower=0.0).fillna(0.0)
    liq_rank = day_volume.rank(axis=1, pct=True).fillna(0.0)

    score_daily = (shock_z.abs() * (1.0 + reversal * 3.5) * (0.5 + liq_rank)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    score_daily = score_daily.shift(1)

    selected_symbol_daily = score_daily.idxmax(axis=1)
    selected_score_daily = score_daily.max(axis=1).fillna(0.0)

    selector_mask = pd.DataFrame(False, index=close_df.index, columns=close_df.columns)
    selector_conf = pd.Series(0.0, index=close_df.index)

    daily_symbol_lookup = selected_symbol_daily.to_dict()
    daily_score_lookup = selected_score_daily.to_dict()

    for ts in close_df.index:
        d = ts.date()
        sym = str(daily_symbol_lookup.get(d, ""))
        if sym and sym in selector_mask.columns:
            selector_mask.at[ts, sym] = True
            selector_conf.at[ts] = float(daily_score_lookup.get(d, 0.0))

    return selector_mask, selector_conf


def single_symbol_selection(
    long_raw: pd.DataFrame,
    short_raw: pd.DataFrame,
    long_score_df: pd.DataFrame,
    short_score_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    long_sel = pd.DataFrame(False, index=long_raw.index, columns=long_raw.columns)
    short_sel = pd.DataFrame(False, index=short_raw.index, columns=short_raw.columns)
    trace_rows: List[Dict[str, Any]] = []

    neg_inf = -1e12

    for ts in long_raw.index:
        lrow = long_score_df.loc[ts].where(long_raw.loc[ts], np.nan)
        srow = short_score_df.loc[ts].where(short_raw.loc[ts], np.nan)

        best_l = float(lrow.max()) if lrow.notna().any() else neg_inf
        best_s = float(srow.max()) if srow.notna().any() else neg_inf
        best_l_sym = str(lrow.idxmax()) if lrow.notna().any() else ""
        best_s_sym = str(srow.idxmax()) if srow.notna().any() else ""

        chosen_side = "NONE"
        chosen_symbol = ""
        chosen_score = 0.0

        if best_l <= 0.0 and best_s <= 0.0:
            trace_rows.append(
                {
                    "timestamp": ts,
                    "best_long_symbol": best_l_sym,
                    "best_long_score": 0.0 if best_l == neg_inf else best_l,
                    "best_short_symbol": best_s_sym,
                    "best_short_score": 0.0 if best_s == neg_inf else best_s,
                    "chosen_side": chosen_side,
                    "chosen_symbol": chosen_symbol,
                    "chosen_score": chosen_score,
                }
            )
            continue

        if best_l >= best_s and lrow.notna().any():
            chosen_symbol = best_l_sym
            chosen_side = "LONG"
            chosen_score = best_l
            long_sel.at[ts, chosen_symbol] = True
        elif srow.notna().any():
            chosen_symbol = best_s_sym
            chosen_side = "SHORT"
            chosen_score = best_s
            short_sel.at[ts, chosen_symbol] = True

        trace_rows.append(
            {
                "timestamp": ts,
                "best_long_symbol": best_l_sym,
                "best_long_score": 0.0 if best_l == neg_inf else best_l,
                "best_short_symbol": best_s_sym,
                "best_short_score": 0.0 if best_s == neg_inf else best_s,
                "chosen_side": chosen_side,
                "chosen_symbol": chosen_symbol,
                "chosen_score": chosen_score,
            }
        )

    trace_df = pd.DataFrame(trace_rows).set_index("timestamp")
    return long_sel, short_sel, trace_df


def build_signal_matrices(
    data: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
    regime_mult: pd.Series,
    params: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbols = sorted(data.keys())

    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    volume_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    long_raw = pd.DataFrame(False, index=idx, columns=symbols)
    short_raw = pd.DataFrame(False, index=idx, columns=symbols)
    long_exit_raw = pd.DataFrame(False, index=idx, columns=symbols)
    short_exit_raw = pd.DataFrame(False, index=idx, columns=symbols)
    long_score_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    short_score_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    size_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    sl_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    tp_df = pd.DataFrame(0.0, index=idx, columns=symbols)

    z_entry = float(params["z_entry"])
    z_exit = float(params["z_exit"])
    rsi2_low = float(params["rsi2_low"])
    rsi2_high = float(params["rsi2_high"])
    vol_impulse_min = float(params["vol_impulse_min"])
    sl_atr = float(params["sl_atr"])
    tp_atr = float(params["tp_atr"])

    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        h = frame["High"]
        l = frame["Low"]
        c = frame["Close"]
        v = frame["Volume"]
        tp = (h + l + c) / 3.0

        atr14 = atr(h, l, c, 14).replace(0.0, np.nan)
        vwap = session_vwap(frame).reindex(idx).ffill()
        rsi2 = rsi(c, 2)
        rsi14 = rsi(c, 14)

        robust_mid = tp.rolling(64).median()
        robust_mad = (tp - robust_mid).abs().rolling(64).median() * 1.4826
        robust_z = ((tp - robust_mid) / robust_mad.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        bb_mid = c.rolling(48).mean()
        bb_std = c.rolling(48).std(ddof=0)
        bb_upper = bb_mid + 2.0 * bb_std
        bb_lower = bb_mid - 2.0 * bb_std

        e13 = ema(c, 13)
        e55 = ema(c, 55)
        trend_strength = ((e13 - e55).abs() / c.replace(0.0, np.nan)).fillna(0.0)

        vol_impulse = v / v.rolling(32).median().replace(0.0, np.nan)

        long_cond = (
            (robust_z < -z_entry)
            & (rsi2 < rsi2_low)
            & (rsi14 < 48.0)
            & (c < vwap * 0.9990)
            & (vol_impulse > vol_impulse_min)
            & (regime_mult > 0.26)
        )
        short_cond = (
            (robust_z > z_entry)
            & (rsi2 > rsi2_high)
            & (rsi14 > 52.0)
            & (c > vwap * 1.0010)
            & (vol_impulse > vol_impulse_min)
            & (regime_mult > 0.26)
        )

        long_exit = (
            (robust_z > -z_exit)
            | (rsi2 > 62.0)
            | (c > bb_mid)
            | (c > vwap)
            | (trend_strength > 0.024)
            | (regime_mult < 0.30)
        )
        short_exit = (
            (robust_z < z_exit)
            | (rsi2 < 38.0)
            | (c < bb_mid)
            | (c < vwap)
            | (trend_strength > 0.024)
            | (regime_mult < 0.30)
        )

        z_ext = (robust_z.abs() - z_entry).clip(lower=0.0, upper=4.0)
        stretch = ((vwap - c).abs() / atr14).clip(lower=0.0, upper=4.0)
        anti_trend = (1.0 / (1.0 + trend_strength * 150.0)).clip(lower=0.16, upper=1.0)
        vol_score = vol_impulse.clip(lower=0.0, upper=3.0).fillna(0.0)
        rsi_fast_long = ((50.0 - rsi2) / 20.0).clip(lower=0.0, upper=2.5)
        rsi_fast_short = ((rsi2 - 50.0) / 20.0).clip(lower=0.0, upper=2.5)

        long_score = (
            0.48 * z_ext
            + 0.25 * stretch
            + 0.17 * vol_score
            + 0.10 * rsi_fast_long
        ) * regime_mult * anti_trend

        short_score = (
            0.48 * z_ext
            + 0.25 * stretch
            + 0.17 * vol_score
            + 0.10 * rsi_fast_short
        ) * regime_mult * anti_trend

        atr_pct = (atr14 / c.replace(0.0, np.nan)).clip(lower=0.0015, upper=0.055)
        z_boost = (robust_z.abs() - z_entry).clip(lower=0.0, upper=3.0)
        sl_pct = (atr_pct * sl_atr + z_boost * 0.0010).clip(lower=0.0042, upper=0.12)
        tp_pct = (atr_pct * tp_atr + z_boost * 0.0017).clip(lower=0.0060, upper=0.22)

        conviction = (robust_z.abs() / max(z_entry, 0.8)).clip(lower=0.65, upper=1.85)
        vol_target = (0.012 / atr_pct).clip(lower=0.55, upper=1.45)
        risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * conviction * anti_trend * vol_target
        stop_rupees = c * sl_pct
        qty_risk = risk_rupees / stop_rupees.replace(0.0, np.nan)
        qty_cap = (CAPITAL * MAX_POSITION_PCT) / c.replace(0.0, np.nan)
        qty = np.floor(np.minimum(qty_risk, qty_cap)).clip(lower=0.0).fillna(0.0)

        close_df[sym] = c
        volume_df[sym] = v
        long_raw[sym] = long_cond.fillna(False)
        short_raw[sym] = short_cond.fillna(False)
        long_exit_raw[sym] = long_exit.fillna(False)
        short_exit_raw[sym] = short_exit.fillna(False)
        long_score_df[sym] = long_score.fillna(0.0)
        short_score_df[sym] = short_score.fillna(0.0)
        size_df[sym] = qty
        sl_df[sym] = sl_pct.fillna(0.02)
        tp_df[sym] = tp_pct.fillna(0.03)

    nifty_close = nifty_df.reindex(idx).ffill()["Close"]
    selector_mask, selector_conf = daily_symbol_selector(close_df, volume_df, nifty_close)
    selector_scale = (
        selector_conf / selector_conf.rolling(120).quantile(0.80).replace(0.0, np.nan)
    ).clip(lower=0.40, upper=1.80).fillna(1.0)
    size_scale = selector_scale.clip(lower=0.65, upper=1.35)

    long_raw = long_raw & selector_mask
    short_raw = short_raw & selector_mask
    long_score_df = long_score_df.mul(selector_scale, axis=0)
    short_score_df = short_score_df.mul(selector_scale, axis=0)
    size_df = size_df.mul(size_scale, axis=0)

    long_sel, short_sel, trace_df = single_symbol_selection(long_raw, short_raw, long_score_df, short_score_df)

    entry_mask = entry_window_mask(idx)
    sqoff = square_off_mask(idx)

    long_sel = long_sel & entry_mask.values[:, None]
    short_sel = short_sel & entry_mask.values[:, None]

    sqoff_matrix = np.repeat(sqoff.to_numpy()[:, None], len(symbols), axis=1)
    long_sqoff = pd.DataFrame(sqoff_matrix, index=idx, columns=symbols)
    short_sqoff = pd.DataFrame(sqoff_matrix, index=idx, columns=symbols)

    entries = long_sel.shift(1).fillna(False)
    exits = long_sqoff.shift(1).fillna(False)
    short_entries = short_sel.shift(1).fillna(False)
    short_exits = short_sqoff.shift(1).fillna(False)

    size = size_df.shift(1).fillna(0.0)
    sl = sl_df.shift(1).bfill().fillna(0.02)
    tp = tp_df.shift(1).bfill().fillna(0.03)

    long_any = entries.any(axis=1)
    short_any = short_entries.any(axis=1)
    long_exec_sym = entries.idxmax(axis=1).where(long_any, "")
    short_exec_sym = short_entries.idxmax(axis=1).where(short_any, "")

    trace_df = trace_df.reindex(idx).copy()
    trace_df["regime_mult"] = regime_mult.reindex(idx).fillna(0.0)
    selector_any = selector_mask.any(axis=1)
    trace_df["daily_selected_symbol"] = selector_mask.idxmax(axis=1).where(selector_any, "")
    trace_df["selector_confidence"] = selector_conf.reindex(idx).fillna(0.0)
    trace_df["executed_entry_side"] = np.where(
        long_any & ~short_any,
        "LONG",
        np.where(short_any & ~long_any, "SHORT", "NONE"),
    )
    trace_df["executed_entry_symbol"] = np.where(
        long_any & ~short_any,
        long_exec_sym.to_numpy(dtype=str),
        np.where(short_any & ~long_any, short_exec_sym.to_numpy(dtype=str), ""),
    )

    return close_df, entries, exits, short_entries, short_exits, size, sl, tp, trace_df


def map_trade_columns(df: pd.DataFrame) -> Dict[str, str]:
    norm = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}

    def pick(*aliases: str) -> str:
        for alias in aliases:
            key = alias.lower().replace(" ", "").replace("_", "")
            if key in norm:
                return norm[key]
        raise KeyError(f"missing trade column alias: {aliases}")

    return {
        "symbol": pick("Column", "col"),
        "pnl": pick("PnL", "Profit"),
        "return": pick("Return", "ret"),
        "size": pick("Size", "Qty"),
        "status": pick("Status", "Trade Status"),
    }


def extract_closed_trades(pf: Any, symbols: Sequence[str]) -> pd.DataFrame:
    records = pf.trades.records_readable
    if records is None or len(records) == 0:
        return pd.DataFrame(columns=["symbol", "pnl", "ret", "qty"])

    cols = map_trade_columns(records)
    out = pd.DataFrame()

    raw_symbol = records[cols["symbol"]]

    def resolve_symbol(x: Any) -> str:
        if isinstance(x, (int, np.integer)) and 0 <= int(x) < len(symbols):
            return symbols[int(x)]
        return str(x)

    out["symbol"] = raw_symbol.map(resolve_symbol)
    out["pnl"] = records[cols["pnl"]].astype(float)
    out["ret"] = records[cols["return"]].astype(float)
    out["qty"] = records[cols["size"]].astype(float).abs()

    status_vals = records[cols["status"]].astype(str).str.lower()
    out = out[status_vals.str.contains("closed")].copy()

    return out.reset_index(drop=True)


def profit_factor(trade_pnl: pd.Series) -> float:
    wins = trade_pnl[trade_pnl > 0].sum()
    losses = trade_pnl[trade_pnl < 0].sum()
    if losses == 0:
        return float("inf") if wins > 0 else 0.0
    return float(wins / abs(losses))


def compute_metrics(pf: Any, trades: pd.DataFrame) -> Metrics:
    value = pf.value()
    ret = value.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    dd = (value / value.cummax() - 1.0).min() if len(value) else 0.0
    max_dd_pct = float(abs(dd) * 100.0)

    ann = math.sqrt(252 * 26)
    mean_r = float(ret.mean()) if len(ret) else 0.0
    std_r = float(ret.std(ddof=0)) if len(ret) else 0.0
    sharpe = float((mean_r / std_r) * ann) if std_r > 0 else 0.0

    total_return = float((value.iloc[-1] / value.iloc[0] - 1.0) * 100.0) if len(value) > 1 else 0.0

    trade_pnl = trades["pnl"] if not trades.empty else pd.Series(dtype=float)
    wins = trade_pnl[trade_pnl > 0]
    losses = trade_pnl[trade_pnl < 0]

    wr = float((len(wins) / len(trade_pnl)) * 100.0) if len(trade_pnl) else 0.0
    avg_wl = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else 0.0

    return Metrics(
        profit_factor=profit_factor(trade_pnl) if len(trade_pnl) else 0.0,
        max_drawdown_pct=max_dd_pct,
        sharpe=sharpe,
        win_rate_pct=wr,
        avg_win_loss=avg_wl,
        total_trades=int(len(trade_pnl)),
        total_return_pct=total_return,
    )


def run_backtest(
    data: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    params: Dict[str, float],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> Tuple[Any, Metrics, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    idx = common_index(data, nifty_df)
    idx = idx[(idx >= start) & (idx <= end)]
    if len(idx) < 150:
        raise ValueError("insufficient bars in requested slice")

    regime = market_regime(nifty_df, idx)
    close_df, entries, exits, short_entries, short_exits, size_df, sl_df, tp_df, trace_df = build_signal_matrices(
        data, nifty_df, idx, regime, params
    )

    portfolio = vbt.Portfolio.from_signals(
        close=close_df,
        entries=entries,
        exits=exits,
        short_entries=short_entries,
        short_exits=short_exits,
        size=size_df,
        size_type="amount",
        init_cash=CAPITAL,
        cash_sharing=True,
        fees=blended_fee_pct(),
        fixed_fees=0.0,
        slippage=FEE_MODEL["slippage_pct"],
        sl_stop=sl_df,
        tp_stop=tp_df,
        upon_opposite_entry="close",
        freq="15min",
    )

    symbols = list(close_df.columns)
    trades = extract_closed_trades(portfolio, symbols)
    metrics = compute_metrics(portfolio, trades)
    returns = portfolio.value().pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    per_symbol = trades.groupby("symbol")["pnl"].sum().sort_values(ascending=False) if not trades.empty else pd.Series(dtype=float)

    return portfolio, metrics, trades, returns, per_symbol, trace_df


def parameter_grid(grid: Dict[str, Sequence[float]]) -> List[Dict[str, float]]:
    keys = list(grid.keys())
    combos: List[Dict[str, float]] = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        combos.append(dict(zip(keys, vals)))
    return combos


def score_metrics(m: Metrics) -> float:
    if m.total_trades < 15:
        return -1e9
    penalty_dd = max(0.0, m.max_drawdown_pct - 14.0) * 0.09
    return (m.profit_factor * 2.00) + (m.sharpe * 0.80) + (m.win_rate_pct * 0.018) + (m.avg_win_loss * 0.42) - penalty_dd


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 700:
        raise ValueError("not enough bars for walk-forward")

    split0 = int(len(idx) * TRAIN_RATIO)
    test_chunk = max(170, int((len(idx) - split0) / WALK_FORWARD_FOLDS))

    combos = parameter_grid(PARAM_GRID)
    folds: List[FoldResult] = []

    for fold in range(WALK_FORWARD_FOLDS):
        train_end_i = split0 + fold * test_chunk
        test_start_i = train_end_i
        test_end_i = min(test_start_i + test_chunk, len(idx) - 1)
        if test_end_i <= test_start_i + 100:
            break

        train_start = idx[0]
        train_end = idx[train_end_i - 1]
        test_start = idx[test_start_i]
        test_end = idx[test_end_i]

        best_score = -1e18
        best_params = dict(DEFAULT_PARAMS)

        for combo in combos:
            try:
                _, m, _, _, _, _ = run_backtest(data, nifty_df, combo, train_start, train_end)
            except Exception:
                continue

            s = score_metrics(m)
            if s > best_score:
                best_score = s
                best_params = combo

        try:
            _, test_m, test_trades, test_ret, per_sym, trace_df = run_backtest(
                data, nifty_df, best_params, test_start, test_end
            )
        except Exception:
            continue

        folds.append(
            FoldResult(
                fold=fold + 1,
                best_params=best_params,
                metrics=test_m,
                trades=test_trades,
                returns=test_ret,
                per_symbol=per_sym,
                trace=trace_df,
            )
        )

    if not folds:
        fallback_start = idx[int(len(idx) * 0.70)]
        fallback_end = idx[-1]
        _, test_m, test_trades, test_ret, per_sym, trace_df = run_backtest(
            data, nifty_df, DEFAULT_PARAMS, fallback_start, fallback_end
        )
        folds.append(
            FoldResult(
                fold=1,
                best_params=dict(DEFAULT_PARAMS),
                metrics=test_m,
                trades=test_trades,
                returns=test_ret,
                per_symbol=per_sym,
                trace=trace_df,
            )
        )

    return folds


def max_drawdown_from_returns(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    eq = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    return float(abs(np.min(dd)))


def monte_carlo_bootstrap(trade_returns: np.ndarray, simulations: int = MC_SIMS) -> MonteCarloStats:
    arr = trade_returns[np.isfinite(trade_returns)]
    if len(arr) == 0:
        return MonteCarloStats(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    rng = np.random.default_rng(2026041311)
    pfs: List[float] = []
    dds: List[float] = []
    ruin = 0

    for _ in range(simulations):
        sample = rng.choice(arr, size=len(arr), replace=True)
        wins = sample[sample > 0].sum()
        losses = sample[sample < 0].sum()
        if losses < 0:
            pf = float(wins / abs(losses))
        else:
            pf = float("inf") if wins > 0 else 0.0

        dd = max_drawdown_from_returns(sample)
        final_eq = float(np.cumprod(1.0 + sample)[-1])

        pfs.append(pf if np.isfinite(pf) else 10.0)
        dds.append(dd)

        if dd > 0.35 or final_eq < 0.72:
            ruin += 1

    return MonteCarloStats(
        pf_p5=float(np.percentile(pfs, 5)),
        pf_p50=float(np.percentile(pfs, 50)),
        pf_p95=float(np.percentile(pfs, 95)),
        dd_p50=float(np.percentile(dds, 50) * 100.0),
        dd_p95=float(np.percentile(dds, 95) * 100.0),
        ruin_probability=float(ruin / simulations),
    )


def aggregate_folds(folds: List[FoldResult]) -> Tuple[Metrics, pd.DataFrame, pd.Series, pd.DataFrame]:
    all_trades = pd.concat([f.trades for f in folds], ignore_index=True) if folds else pd.DataFrame()
    all_returns = pd.concat([f.returns for f in folds], axis=0).sort_index() if folds else pd.Series(dtype=float)

    if len(all_returns):
        ann = math.sqrt(252 * 26)
        std = all_returns.std(ddof=0)
        sharpe = float((all_returns.mean() / std) * ann) if std > 0 else 0.0
        eq = (1.0 + all_returns).cumprod()
        dd = float(abs((eq / eq.cummax() - 1.0).min()) * 100.0)
        total_return = float((eq.iloc[-1] - 1.0) * 100.0)
    else:
        sharpe = 0.0
        dd = 0.0
        total_return = 0.0

    pnl = all_trades["pnl"] if not all_trades.empty else pd.Series(dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    agg = Metrics(
        profit_factor=profit_factor(pnl) if len(pnl) else 0.0,
        max_drawdown_pct=dd,
        sharpe=sharpe,
        win_rate_pct=float((len(wins) / len(pnl)) * 100.0) if len(pnl) else 0.0,
        avg_win_loss=float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else 0.0,
        total_trades=int(len(pnl)),
        total_return_pct=total_return,
    )

    per_symbol = all_trades.groupby("symbol")["pnl"].sum().sort_values(ascending=False) if not all_trades.empty else pd.Series(dtype=float)
    all_traces = pd.concat([f.trace for f in folds], axis=0).sort_index() if folds else pd.DataFrame()
    return agg, all_trades, per_symbol, all_traces


def gate_report(metrics: Metrics, mc: MonteCarloStats) -> Tuple[bool, List[Tuple[str, str, float, float]]]:
    checks: List[Tuple[str, str, float, float]] = []

    checks.append(("Profit Factor", ">=", metrics.profit_factor, QUALITY_GATES["pf_min"]))
    checks.append(("Max Drawdown %", "<=", metrics.max_drawdown_pct, QUALITY_GATES["max_dd_max"]))
    checks.append(("Sharpe", ">=", metrics.sharpe, QUALITY_GATES["sharpe_min"]))
    checks.append(("Win Rate %", ">=", metrics.win_rate_pct, QUALITY_GATES["win_rate_min"]))
    checks.append(("Avg Win/Loss", ">=", metrics.avg_win_loss, QUALITY_GATES["avg_win_loss_min"]))
    checks.append(("Trade Count", ">=", float(metrics.total_trades), QUALITY_GATES["trades_min"]))
    checks.append(("MC PF p5", ">=", mc.pf_p5, QUALITY_GATES["mc_pf_p5_min"]))
    checks.append(("MC DD p95 %", "<=", mc.dd_p95, QUALITY_GATES["mc_dd_p95_max"]))
    checks.append(("MC Ruin Prob", "<=", mc.ruin_probability, QUALITY_GATES["mc_ruin_prob_max"]))

    verdict = True
    for _, op, actual, threshold in checks:
        if op == ">=" and actual < threshold:
            verdict = False
        if op == "<=" and actual > threshold:
            verdict = False

    return verdict, checks


def main() -> None:
    if vbt is None:
        raise RuntimeError(f"vectorbt import failed: {_VBT_IMPORT_ERROR}")

    args = parse_args()
    log("Fetching universe data...")
    data, nifty_df, data_source, data_issue = fetch_universe(
        UNIVERSE,
        debug_source=args.debug_source,
        cache_dir=args.cache_dir,
    )
    log(f"Data source: {data_source}; symbols fetched: {len(data)}")

    folds = walk_forward(data, nifty_df)
    agg, all_trades, per_symbol, all_traces = aggregate_folds(folds)

    if agg.total_trades == 0:
        idx_full = common_index(data, nifty_df)
        if len(idx_full) > 220:
            rescue_start = idx_full[0]
            rescue_end = idx_full[-1]
            _, rescue_metrics, rescue_trades, rescue_ret, rescue_per_symbol, rescue_trace = run_backtest(
                data, nifty_df, DEFAULT_PARAMS, rescue_start, rescue_end
            )
            if len(rescue_trades) > 0:
                folds = [
                    FoldResult(
                        fold=1,
                        best_params=dict(DEFAULT_PARAMS),
                        metrics=rescue_metrics,
                        trades=rescue_trades,
                        returns=rescue_ret,
                        per_symbol=rescue_per_symbol,
                        trace=rescue_trace,
                    )
                ]
                agg, all_trades, per_symbol, all_traces = aggregate_folds(folds)
                log("Applied rescue full-window evaluation because walk-forward produced zero closed trades.")

    trade_returns = all_trades["ret"].to_numpy(dtype=float) if not all_trades.empty else np.array([])
    mc = monte_carlo_bootstrap(trade_returns, simulations=MC_SIMS)

    gates_passed, checks = gate_report(agg, mc)

    print("\n=== WALK-FORWARD FOLD METRICS ===")
    fold_rows = []
    for f in folds:
        fold_rows.append(
            {
                "fold": f.fold,
                "pf": round(f.metrics.profit_factor, 3),
                "max_dd_pct": round(f.metrics.max_drawdown_pct, 2),
                "sharpe": round(f.metrics.sharpe, 2),
                "win_rate_pct": round(f.metrics.win_rate_pct, 2),
                "avg_win_loss": round(f.metrics.avg_win_loss, 2),
                "trades": f.metrics.total_trades,
                "params": f.best_params,
            }
        )
    print(pd.DataFrame(fold_rows).to_string(index=False))

    print("\n=== AGGREGATE OOS METRICS ===")
    print(f"Data source            : {data_source}")
    print(f"Profit Factor          : {agg.profit_factor:.3f}")
    print(f"Max Drawdown %         : {agg.max_drawdown_pct:.2f}")
    print(f"Sharpe                 : {agg.sharpe:.2f}")
    print(f"Win Rate %             : {agg.win_rate_pct:.2f}")
    print(f"Avg Win/Loss           : {agg.avg_win_loss:.2f}")
    print(f"Trade Count            : {agg.total_trades}")
    print(f"Total Return %         : {agg.total_return_pct:.2f}")

    print("\n=== MONTE CARLO (BOOTSTRAP ON OOS TRADES) ===")
    print(f"PF p5 / p50 / p95      : {mc.pf_p5:.3f} / {mc.pf_p50:.3f} / {mc.pf_p95:.3f}")
    print(f"DD p50 / p95 (%)       : {mc.dd_p50:.2f} / {mc.dd_p95:.2f}")
    print(f"Ruin Probability       : {mc.ruin_probability:.2%}")

    print("\n=== PER-SYMBOL P&L (OOS) ===")
    if per_symbol.empty:
        print("No closed trades.")
    else:
        print(per_symbol.round(2).to_string())

    print("\n=== QUALITY GATES ===")
    print("Gate design note       : tuned for daily-selected single-symbol robust-z mean reversion")
    for name, op, actual, threshold in checks:
        ok = actual >= threshold if op == ">=" else actual <= threshold
        status = "PASS" if ok else "FAIL"
        print(f"{name:18s} {status:4s} | actual={actual:.4f} {op} threshold={threshold:.4f}")

    trace_path = Path(args.trace_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_write_note = "ok"
    try:
        all_traces.to_csv(trace_path, index=True)
    except OSError as exc:
        trace_write_note = f"trace_write_failed: {exc}"
    print("\n=== DEBUG ARTIFACTS ===")
    print(f"Decision trace path    : {trace_path}")
    if trace_write_note != "ok":
        print(f"Decision trace status  : {trace_write_note}")
    print(f"Cache directory        : {Path(args.cache_dir)}")
    print(f"Debug source mode      : {args.debug_source}")

    print("\n=== VALIDATION STATUS ===")
    if data_source != "yfinance":
        print(f"Root cause            : {data_issue}")
        print("LIVE VALIDATION BLOCKED (DATA ACCESS)")
    elif gates_passed:
        print("READY FOR LIVE")
    else:
        print("NOT READY FOR LIVE")


if __name__ == "__main__":
    main()
