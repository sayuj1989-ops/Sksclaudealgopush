"""
Pair divergence/convergence v3 strategy (NSE 30-symbol baseline universe).

Design goals:
- VectorBT backtest with realistic Indian intraday costs
- Mandatory yfinance quick probe before full download
- Deterministic synthetic fallback on data-access outage
- Walk-forward validation + Monte Carlo bootstrap
- +1 bar signal shift to avoid look-ahead bias

Run:
    pip install vectorbt yfinance pandas numpy
    python3 pair_divergence_convergence_v3_backtest.py
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import os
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

STRATEGY_ID = "PAIR-DIVERGENCE-CONVERGENCE-V3-WF"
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
MAX_POSITION_PCT = 0.10
INTERVAL = "15m"
PERIOD = "90d"
PAIR_FORMATION_BARS = 320
MAX_CANDIDATE_PAIRS = 18

ENTRY_START = (9, 45)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)

WALK_FORWARD_FOLDS = 3
TRAIN_RATIO = 0.68
MC_SIMS = 1500

PARAM_GRID: Dict[str, Sequence[float]] = {
    "entry_z": [0.55, 0.85],
    "exit_band": [0.08, 0.18],
    "stop_z": [2.40, 2.95],
    "min_corr": [0.20, 0.35],
    "top_pairs": [3, 5],
    "spread_vol_cap": [0.14, 0.22],
    "rsi_floor": [43.0, 46.0],
    "rsi_ceiling": [54.0, 58.0],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "entry_z": 0.70,
    "exit_band": 0.12,
    "stop_z": 2.70,
    "min_corr": 0.25,
    "max_hold": 30,
    "top_pairs": 4,
    "corr_lookback": 48,
    "z_lookback": 48,
    "beta_lookback": 48,
    "spread_vol_cap": 0.18,
    "rsi_floor": 45.0,
    "rsi_ceiling": 56.0,
    "formation_bars": PAIR_FORMATION_BARS,
    "pair_pool_size": MAX_CANDIDATE_PAIRS,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.10,
    "max_dd_max": 17.0,
    "sharpe_min": 0.75,
    "win_rate_min": 42.0,
    "avg_win_loss_min": 0.85,
    "trades_min": 60,
    "mc_pf_p5_min": 0.80,
    "mc_dd_p95_max": 30.0,
    "mc_ruin_prob_max": 0.22,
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


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    avg_up = up.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_down = down.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_up / avg_down.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


def robust_zscore(spread: pd.Series, lookback: int) -> pd.Series:
    med = spread.rolling(lookback).median()
    mad = (spread - med).abs().rolling(lookback).median().replace(0.0, np.nan)
    rz = (spread - med) / (1.4826 * mad)
    return rz.replace([np.inf, -np.inf], np.nan)


def build_dynamic_pairs(
    close_df: pd.DataFrame,
    lookback: int,
    max_pairs: int,
    min_corr: float,
) -> List[Tuple[str, str]]:
    if len(close_df) < lookback + 10:
        return []

    recent = close_df.tail(lookback).replace(0.0, np.nan)
    lr = np.log(recent).diff().dropna(how="all")
    corr_mat = lr.corr(min_periods=max(lookback // 3, 30))
    vol = lr.std(ddof=0).replace(0.0, np.nan)

    symbols = [c for c in close_df.columns if c in corr_mat.columns]
    scores: List[Tuple[float, Tuple[str, str]]] = []
    for i, a in enumerate(symbols):
        for b in symbols[i + 1 :]:
            c = corr_mat.at[a, b] if a in corr_mat.index and b in corr_mat.columns else np.nan
            if not np.isfinite(c) or c < min_corr:
                continue

            va = float(vol.get(a, np.nan))
            vb = float(vol.get(b, np.nan))
            if not np.isfinite(va) or not np.isfinite(vb) or va <= 0.0 or vb <= 0.0:
                continue

            vol_ratio = min(va, vb) / max(va, vb)
            score = float(c) * (0.65 + 0.35 * vol_ratio)
            scores.append((score, (a, b)))

    scores.sort(key=lambda x: x[0], reverse=True)

    pairs: List[Tuple[str, str]] = []
    used: Dict[str, int] = {}
    for _, pair in scores:
        a, b = pair
        if used.get(a, 0) >= 3 or used.get(b, 0) >= 3:
            continue
        pairs.append(pair)
        used[a] = used.get(a, 0) + 1
        used[b] = used.get(b, 0) + 1
        if len(pairs) >= max_pairs:
            break

    return pairs


def blended_fee_pct() -> float:
    brokerage = FEE_MODEL["brokerage_pct"]
    txn = FEE_MODEL["exchange_txn_pct"]
    sebi = FEE_MODEL["sebi_turnover_pct"]
    stt_half = FEE_MODEL["stt_sell_pct"] / 2.0
    stamp_half = FEE_MODEL["stamp_duty_buy_pct"] / 2.0
    gst = FEE_MODEL["gst_pct"] * (brokerage + txn)
    slippage = FEE_MODEL["slippage_pct"]
    return brokerage + txn + sebi + stt_half + stamp_half + gst + slippage


def yahoo_root_cause(default_reason: str) -> str:
    try:
        socket.getaddrinfo("fc.yahoo.com", 443)
    except Exception as exc:
        return f"fc.yahoo.com: {exc}"
    return default_reason


def synthetic_universe(symbols: Sequence[str], bars: int = 4300) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(260413)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("15min")
    idx = pd.date_range(end=end_ts, periods=bars, freq="15min")
    idx = idx[market_time_mask(idx).values]

    n = len(idx)
    market_ret = rng.normal(0.00002, 0.0016, n)
    market_log = np.cumsum(market_ret)

    def make_ohlcv(close_s: pd.Series, vol_low: int, vol_high: int) -> pd.DataFrame:
        c = close_s
        o = c.shift(1).fillna(c.iloc[0]) * (1.0 + rng.normal(0.0, 0.0009, len(c)))
        w = np.abs(rng.normal(0.0017, 0.0007, len(c)))
        h = np.maximum(o, c) * (1.0 + w)
        l = np.minimum(o, c) * (1.0 - w)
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

    out: Dict[str, pd.DataFrame] = {}
    pair_seed: List[Tuple[str, str]] = []
    sym_list = [s for s in symbols]
    for i in range(0, len(sym_list) - 1, 2):
        pair_seed.append((sym_list[i], sym_list[i + 1]))

    for a, b in pair_seed:
        base_level = rng.uniform(120.0, 2500.0)
        base_noise = rng.normal(0.0, 0.0010, n)
        log_base = np.log(base_level) + np.cumsum((0.90 * market_ret) + base_noise)

        spread = np.zeros(n, dtype=float)
        spread_shock = rng.normal(0.0, 0.0028, n)
        for i in range(1, n):
            spread[i] = (0.92 * spread[i - 1]) + spread_shock[i]
            if rng.random() < 0.007:
                spread[i] += rng.choice([-1.0, 1.0]) * rng.uniform(0.007, 0.018)

        log_a = log_base + (0.52 * spread)
        log_b = log_base - (0.52 * spread)

        close_a = pd.Series(np.exp(log_a), index=idx).clip(lower=20.0)
        close_b = pd.Series(np.exp(log_b), index=idx).clip(lower=20.0)

        out[a] = make_ohlcv(close_a, 220_000, 2_600_000)
        out[b] = make_ohlcv(close_b, 220_000, 2_600_000)

    nifty_close = pd.Series(22500.0 * np.exp(market_log), index=idx).clip(lower=9000.0)
    nifty = make_ohlcv(nifty_close, 1_400_000, 3_300_000)

    for sym in symbols:
        if sym in out:
            continue
        idio = rng.normal(0.0, 0.0020, n)
        close = pd.Series(280.0 * np.exp(np.cumsum((0.82 * market_ret) + idio)), index=idx).clip(lower=20.0)
        out[sym] = make_ohlcv(close, 220_000, 2_600_000)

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
        return False, yahoo_root_cause("empty_probe_payload_from_yfinance")

    return True, "ok"


def fetch_universe(
    symbols: Sequence[str],
    period: str = PERIOD,
    interval: str = INTERVAL,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, str, str]:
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
        return synth_data, synth_nifty, "synthetic_fallback", yahoo_root_cause("bulk_empty_payload_from_yfinance")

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

        if len(ndf) >= 360:
            data[sym] = ndf

    nifty_df = pd.DataFrame()
    try:
        nifty_raw = yf.download(NIFTY_SYMBOL, period=period, interval=interval, auto_adjust=True, progress=False)
        nifty_df = _normalize_ohlcv(nifty_raw)
    except Exception:
        nifty_df = pd.DataFrame()

    if len(data) < 24 or nifty_df.empty:
        log("insufficient yfinance symbols/index; switching to deterministic synthetic fallback")
        synth_data, synth_nifty = synthetic_universe(symbols)
        return synth_data, synth_nifty, "synthetic_fallback", yahoo_root_cause("insufficient_symbol_or_index_data")

    return data, nifty_df, "yfinance", "ok"


def common_index(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = nifty_df.index
    for df in data.values():
        idx = idx.intersection(df.index)
    return idx.sort_values()


def regime_multiplier_series(
    nifty_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
    data: Dict[str, pd.DataFrame],
) -> pd.Series:
    n = nifty_df.reindex(idx).ffill().dropna()
    c = n["Close"]

    e21 = ema(c, 21)
    e55 = ema(c, 55)
    trend_intensity = ((e21 - e55).abs() / c.replace(0.0, np.nan)).fillna(0.0)

    rv = c.pct_change().rolling(24).std(ddof=0)
    rv_med = rv.rolling(220).median().fillna(rv.median())
    rv_q90 = rv.rolling(220).quantile(0.90).fillna(rv.quantile(0.90))

    returns: List[pd.Series] = []
    breadth_parts: List[pd.Series] = []
    for sym in sorted(data.keys()):
        close_s = data[sym].reindex(idx)["Close"].ffill()
        if len(close_s.dropna()) < 120:
            continue
        returns.append(np.log(close_s).diff())
        spread = (close_s / ema(close_s, 34) - 1.0).abs()
        breadth_parts.append((spread <= spread.rolling(120).median()).astype(float))

    if breadth_parts:
        breadth = pd.concat(breadth_parts, axis=1).mean(axis=1)
    else:
        breadth = pd.Series(0.5, index=idx)

    if returns:
        ret_df = pd.concat(returns, axis=1).fillna(0.0)
        dispersion = ret_df.std(axis=1, ddof=0)
        dispersion_med = dispersion.rolling(180).median().fillna(dispersion.median())
        mkt = ret_df.mean(axis=1)
        corr_parts = [ret_df[col].rolling(36).corr(mkt) for col in ret_df.columns]
        cross_corr = pd.concat(corr_parts, axis=1).mean(axis=1).clip(lower=-1.0, upper=1.0).fillna(0.0)
    else:
        dispersion = pd.Series(0.0, index=idx)
        dispersion_med = pd.Series(0.0, index=idx)
        cross_corr = pd.Series(0.0, index=idx)

    mult = pd.Series(0.58, index=idx)

    reversion_friendly = (
        (trend_intensity <= 0.0065)
        & (rv <= rv_med * 1.25)
        & (breadth.between(0.30, 0.72))
        & (dispersion <= dispersion_med * 1.35)
        & (cross_corr >= 0.05)
    )
    neutral = (rv <= rv_q90) & (~reversion_friendly) & (cross_corr > -0.15)
    risk_off = (rv > rv_q90) | (trend_intensity > 0.012) | (cross_corr < -0.15)

    mult.loc[reversion_friendly] = 1.00
    mult.loc[neutral] = 0.72
    mult.loc[risk_off] = 0.40

    return mult.shift(1).fillna(0.58)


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


def rolling_beta(ra: pd.Series, rb: pd.Series, lookback: int) -> pd.Series:
    beta = ra.rolling(lookback).cov(rb) / rb.rolling(lookback).var().replace(0.0, np.nan)
    return beta.clip(-2.5, 2.5).fillna(1.0)


def spread_half_life(spread: pd.Series, lookback: int) -> pd.Series:
    lag = spread.shift(1)
    delta = spread - lag
    beta = lag.rolling(lookback).cov(delta) / lag.rolling(lookback).var().replace(0.0, np.nan)
    hl = (-np.log(2.0) / beta).replace([np.inf, -np.inf], np.nan)
    hl = hl.where(beta < 0.0)
    return hl.clip(lower=1.0, upper=200.0)


def pair_reversion_quality(half_life: pd.Series, hl_min: float, hl_max: float) -> pd.Series:
    center = (hl_min + hl_max) / 2.0
    half_width = max((hl_max - hl_min) / 2.0, 1e-6)
    dist = (half_life - center).abs() / half_width
    return (1.2 - dist).clip(lower=0.0, upper=1.2).fillna(0.0)


def _pair_state_machine(
    z: pd.Series,
    corr: pd.Series,
    spread_rsi: pd.Series,
    z_mom: pd.Series,
    long_candidate: pd.Series,
    short_candidate: pd.Series,
    sq_mask: pd.Series,
    params: Dict[str, float],
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    n = len(z)
    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    exit_band = float(params["exit_band"])
    stop_z = float(params["stop_z"])
    min_corr = float(params["min_corr"])
    max_hold = int(params.get("max_hold", DEFAULT_PARAMS["max_hold"]))
    rsi_floor = float(params["rsi_floor"])
    rsi_ceiling = float(params["rsi_ceiling"])

    state = 0
    hold = 0

    for i in range(1, n):
        zi = float(z.iloc[i]) if np.isfinite(z.iloc[i]) else np.nan
        ci = float(corr.iloc[i]) if np.isfinite(corr.iloc[i]) else np.nan
        rsi_i = float(spread_rsi.iloc[i]) if np.isfinite(spread_rsi.iloc[i]) else 50.0
        zm_i = float(z_mom.iloc[i]) if np.isfinite(z_mom.iloc[i]) else 0.0
        sq = bool(sq_mask.iloc[i])

        if state == 0:
            if bool(long_candidate.iloc[i]):
                long_entry[i] = True
                state = 1
                hold = 0
                continue
            if bool(short_candidate.iloc[i]):
                short_entry[i] = True
                state = -1
                hold = 0
                continue
            continue

        hold += 1
        corr_break = (not np.isfinite(ci)) or (ci < (min_corr * 0.78))
        momentum_break = abs(zm_i) > 0.65
        oscillator_break = (rsi_i < (rsi_floor - 7.0)) or (rsi_i > (rsi_ceiling + 7.0))
        timeout = hold >= max_hold

        if state == 1:
            mean_exit = np.isfinite(zi) and (zi >= -exit_band)
            stop_exit = np.isfinite(zi) and (zi <= -stop_z)
            if mean_exit or stop_exit or corr_break or momentum_break or oscillator_break or timeout or sq:
                long_exit[i] = True
                state = 0
                hold = 0
        else:
            mean_exit = np.isfinite(zi) and (zi <= exit_band)
            stop_exit = np.isfinite(zi) and (zi >= stop_z)
            if mean_exit or stop_exit or corr_break or momentum_break or oscillator_break or timeout or sq:
                short_exit[i] = True
                state = 0
                hold = 0

    return (
        pd.Series(long_entry, index=z.index),
        pd.Series(long_exit, index=z.index),
        pd.Series(short_entry, index=z.index),
        pd.Series(short_exit, index=z.index),
    )


def build_signal_matrices(
    data: Dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    nifty_df: pd.DataFrame,
    params: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbols = sorted(data.keys())
    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    atr_pct_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    vol_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)

    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        close_df[sym] = frame["Close"]
        atr_pct_df[sym] = (
            atr(frame["High"], frame["Low"], frame["Close"], 14)
            / frame["Close"].replace(0.0, np.nan)
        ).clip(0.0012, 0.08)
        vol_df[sym] = frame["Volume"].rolling(34).median()

    regime = regime_multiplier_series(nifty_df, idx, data)
    entry_mask = entry_window_mask(idx)
    sq_mask = square_off_mask(idx)

    beta_lb = int(params.get("beta_lookback", DEFAULT_PARAMS["beta_lookback"]))
    corr_lb = int(params.get("corr_lookback", DEFAULT_PARAMS["corr_lookback"]))
    z_lb = int(params.get("z_lookback", DEFAULT_PARAMS["z_lookback"]))
    entry_z = float(params["entry_z"])
    min_corr = float(params["min_corr"])
    spread_vol_cap = float(params["spread_vol_cap"])
    rsi_floor = float(params["rsi_floor"])
    rsi_ceiling = float(params["rsi_ceiling"])

    formation_bars = int(params.get("formation_bars", DEFAULT_PARAMS["formation_bars"]))
    pair_pool_size = int(params.get("pair_pool_size", DEFAULT_PARAMS["pair_pool_size"]))
    pair_pool = build_dynamic_pairs(close_df.ffill(), formation_bars, pair_pool_size, min_corr * 0.86)
    if not pair_pool:
        pair_pool = build_dynamic_pairs(close_df.ffill(), max(180, formation_bars // 2), pair_pool_size, 0.32)

    pair_candidate_long = pd.DataFrame(False, index=idx, columns=range(len(pair_pool)))
    pair_candidate_short = pd.DataFrame(False, index=idx, columns=range(len(pair_pool)))
    pair_exit_long = pd.DataFrame(False, index=idx, columns=range(len(pair_pool)))
    pair_exit_short = pd.DataFrame(False, index=idx, columns=range(len(pair_pool)))
    pair_score = pd.DataFrame(0.0, index=idx, columns=range(len(pair_pool)))
    pair_qty_a = pd.DataFrame(0.0, index=idx, columns=range(len(pair_pool)))
    pair_qty_b = pd.DataFrame(0.0, index=idx, columns=range(len(pair_pool)))

    for j, (a, b) in enumerate(pair_pool):
        if a not in close_df.columns or b not in close_df.columns:
            continue

        pa = close_df[a].replace(0.0, np.nan)
        pb = close_df[b].replace(0.0, np.nan)
        la = np.log(pa)
        lb = np.log(pb)

        ra = la.diff()
        rb = lb.diff()

        beta = rolling_beta(ra, rb, beta_lb)
        spread = la - (beta * lb)
        z = robust_zscore(spread, z_lb)

        corr = ra.rolling(corr_lb).corr(rb).replace([np.inf, -np.inf], np.nan)
        z_mom = z.diff(2).replace([np.inf, -np.inf], np.nan)
        spread_rsi = rsi(spread, 14)

        spread_ret = spread.diff()
        spread_vol = spread_ret.rolling(24).std(ddof=0).replace(0.0, np.nan).clip(lower=0.0009, upper=0.06)
        corr_stability = (1.0 - corr.rolling(24).std(ddof=0).fillna(0.0) / 0.22).clip(lower=0.0, upper=1.5)
        liq_base = np.sqrt((vol_df[a].fillna(0.0) * vol_df[b].fillna(0.0)).replace(0.0, np.nan))
        liq_score = (liq_base / liq_base.rolling(160).median()).clip(0.45, 1.7).fillna(1.0)

        long_candidate = (
            (z <= -entry_z)
            & (z_mom >= -0.20)
            & (corr >= min_corr)
            & (spread_vol <= spread_vol_cap)
            & entry_mask
            & (regime >= 0.40)
        )
        short_candidate = (
            (z >= entry_z)
            & (z_mom <= 0.20)
            & (corr >= min_corr)
            & (spread_vol <= spread_vol_cap)
            & entry_mask
            & (regime >= 0.40)
        )

        l_ent, l_ex, s_ent, s_ex = _pair_state_machine(
            z,
            corr,
            spread_rsi,
            z_mom,
            long_candidate,
            short_candidate,
            sq_mask,
            params,
        )

        divergence = (z.abs() / max(entry_z, 1e-6)).clip(0.0, 3.0)
        corr_score = corr.abs().clip(0.0, 1.0)
        meanrev_bias = (1.0 - (spread_rsi - 50.0).abs() / 50.0).clip(lower=0.20, upper=1.20)
        vol_relief = (spread_vol_cap / spread_vol.replace(0.0, np.nan)).clip(lower=0.40, upper=1.70)
        quality = (divergence * corr_score * corr_stability * meanrev_bias * vol_relief * liq_score * regime).fillna(0.0)

        pair_vol = spread_vol.clip(lower=0.0015)
        confidence = (quality / 2.0).clip(lower=0.25, upper=1.50)
        risk_rupees = CAPITAL * RISK_PER_TRADE * regime * confidence

        pair_notional = (risk_rupees / pair_vol).clip(lower=0.0)
        pair_notional = np.minimum(pair_notional, CAPITAL * MAX_POSITION_PCT)

        liq_cap = ((vol_df[a].fillna(0.0) * pa.fillna(0.0)) + (vol_df[b].fillna(0.0) * pb.fillna(0.0))) * 0.00012
        liq_cap = liq_cap.clip(lower=80_000.0, upper=CAPITAL * 0.25)
        pair_notional = np.minimum(pair_notional, liq_cap)

        beta_abs = beta.abs().clip(lower=0.4, upper=2.0)
        notional_a = pair_notional / (1.0 + beta_abs)
        notional_b = pair_notional - notional_a

        qty_a = np.floor(notional_a / pa).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        qty_b = np.floor(notional_b / pb).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        pair_candidate_long[j] = l_ent
        pair_candidate_short[j] = s_ent
        pair_exit_long[j] = l_ex
        pair_exit_short[j] = s_ex
        pair_score[j] = quality
        pair_qty_a[j] = qty_a
        pair_qty_b[j] = qty_b

    top_pairs = int(params["top_pairs"])
    long_rank = pair_score.where(pair_candidate_long, np.nan).rank(axis=1, method="first", ascending=False)
    short_rank = pair_score.where(pair_candidate_short, np.nan).rank(axis=1, method="first", ascending=False)
    pair_long_sel = pair_candidate_long & (long_rank <= top_pairs)
    pair_short_sel = pair_candidate_short & (short_rank <= top_pairs)

    entries = pd.DataFrame(False, index=idx, columns=symbols)
    exits = pd.DataFrame(False, index=idx, columns=symbols)
    short_entries = pd.DataFrame(False, index=idx, columns=symbols)
    short_exits = pd.DataFrame(False, index=idx, columns=symbols)
    size_df = pd.DataFrame(0.0, index=idx, columns=symbols)

    for j, (a, b) in enumerate(pair_pool):
        if a not in entries.columns or b not in entries.columns:
            continue

        le = pair_long_sel[j].fillna(False)
        se = pair_short_sel[j].fillna(False)
        lx = pair_exit_long[j].fillna(False)
        sx = pair_exit_short[j].fillna(False)

        qa = pair_qty_a[j].fillna(0.0)
        qb = pair_qty_b[j].fillna(0.0)

        # Long spread: long A / short B
        entries[a] = entries[a] | le
        short_entries[b] = short_entries[b] | le
        size_df[a] = np.where(le, np.maximum(size_df[a], qa), size_df[a])
        size_df[b] = np.where(le, np.maximum(size_df[b], qb), size_df[b])

        exits[a] = exits[a] | lx
        short_exits[b] = short_exits[b] | lx

        # Short spread: short A / long B
        short_entries[a] = short_entries[a] | se
        entries[b] = entries[b] | se
        size_df[a] = np.where(se, np.maximum(size_df[a], qa), size_df[a])
        size_df[b] = np.where(se, np.maximum(size_df[b], qb), size_df[b])

        short_exits[a] = short_exits[a] | sx
        exits[b] = exits[b] | sx

    sl_base = atr_pct_df.clip(lower=0.003, upper=0.09) * 1.70
    tp_base = atr_pct_df.clip(lower=0.003, upper=0.09) * 2.00
    sl_df = sl_base.clip(lower=0.004, upper=0.10).fillna(0.02)
    tp_df = tp_base.clip(lower=0.006, upper=0.15).fillna(0.03)

    entries = entries.shift(1).fillna(False)
    exits = exits.shift(1).fillna(False)
    short_entries = short_entries.shift(1).fillna(False)
    short_exits = short_exits.shift(1).fillna(False)

    size_df = size_df.shift(1).fillna(0.0)
    sl_df = sl_df.shift(1).bfill().fillna(0.02)
    tp_df = tp_df.shift(1).bfill().fillna(0.03)

    return close_df, entries, exits, short_entries, short_exits, size_df, sl_df, tp_df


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

    win_rate = float((len(wins) / len(trade_pnl)) * 100.0) if len(trade_pnl) else 0.0
    avg_wl = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else 0.0

    return Metrics(
        profit_factor=profit_factor(trade_pnl) if len(trade_pnl) else 0.0,
        max_drawdown_pct=max_dd_pct,
        sharpe=sharpe,
        win_rate_pct=win_rate,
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
) -> Tuple[Any, Metrics, pd.DataFrame, pd.Series, pd.Series]:
    idx = common_index(data, nifty_df)
    idx = idx[(idx >= start) & (idx <= end)]
    if len(idx) < 140:
        raise ValueError("insufficient bars in requested slice")

    close_df, entries, exits, short_entries, short_exits, size_df, sl_df, tp_df = build_signal_matrices(
        data,
        idx,
        nifty_df,
        params,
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

    return portfolio, metrics, trades, returns, per_symbol


def parameter_grid(grid: Dict[str, Sequence[float]], max_combos: int = 160) -> List[Dict[str, float]]:
    keys = list(grid.keys())
    combos: List[Dict[str, float]] = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        combo = dict(DEFAULT_PARAMS)
        combo.update(dict(zip(keys, vals)))
        combos.append(combo)

    if len(combos) <= max_combos:
        return combos

    idx = np.linspace(0, len(combos) - 1, num=max_combos, dtype=int)
    return [combos[i] for i in idx]


def score_metrics(m: Metrics) -> float:
    if m.total_trades < 35:
        return -1e9
    penalty_dd = max(0.0, m.max_drawdown_pct - 16.0) * 0.08
    return (m.profit_factor * 2.0) + (m.sharpe * 0.9) + (m.win_rate_pct * 0.014) - penalty_dd


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 800:
        raise ValueError("not enough bars for walk-forward")

    split0 = int(len(idx) * TRAIN_RATIO)
    test_chunk = max(200, int((len(idx) - split0) / WALK_FORWARD_FOLDS))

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
                _, m, _, _, _ = run_backtest(data, nifty_df, combo, train_start, train_end)
            except Exception:
                continue

            score = score_metrics(m)
            if score > best_score:
                best_score = score
                best_params = combo

        _, test_m, test_trades, test_ret, per_sym = run_backtest(data, nifty_df, best_params, test_start, test_end)

        folds.append(
            FoldResult(
                fold=fold + 1,
                best_params=best_params,
                metrics=test_m,
                trades=test_trades,
                returns=test_ret,
                per_symbol=per_sym,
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

    rng = np.random.default_rng(260413)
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


def aggregate_folds(folds: List[FoldResult]) -> Tuple[Metrics, pd.DataFrame, pd.Series]:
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
    return agg, all_trades, per_symbol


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

    log("Running yfinance probe + data fetch...")
    data, nifty_df, data_source, data_issue = fetch_universe(UNIVERSE)
    log(f"Data source={data_source}; symbols fetched={len(data)}")

    folds = walk_forward(data, nifty_df)
    agg, all_trades, per_symbol = aggregate_folds(folds)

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
                "params": {
                    "entry_z": round(float(f.best_params["entry_z"]), 2),
                    "exit_band": round(float(f.best_params["exit_band"]), 2),
                    "stop_z": round(float(f.best_params["stop_z"]), 2),
                    "min_corr": round(float(f.best_params["min_corr"]), 2),
                    "top_pairs": int(f.best_params["top_pairs"]),
                    "vol_cap": round(float(f.best_params["spread_vol_cap"]), 3),
                    "rsi_band": (
                        round(float(f.best_params["rsi_floor"]), 1),
                        round(float(f.best_params["rsi_ceiling"]), 1),
                    ),
                },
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
    for name, op, actual, threshold in checks:
        ok = actual >= threshold if op == ">=" else actual <= threshold
        status = "PASS" if ok else "FAIL"
        print(f"{name:18s} {status:4s} | actual={actual:.4f} {op} threshold={threshold:.4f}")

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
