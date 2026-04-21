"""
Multi-timeframe trend + micro-pullback trigger v2 strategy (NSE 30-symbol universe).

- VectorBT portfolio simulation
- yfinance quick probe + deterministic synthetic fallback
- Walk-forward validation
- Monte Carlo bootstrap on out-of-sample trades
- Indian intraday fee model + explicit quality gates

Run:
    pip install vectorbt yfinance pandas numpy
    python3 multi_tf_micro_pullback_v2_backtest.py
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

STRATEGY_ID = "MTF-MICRO-PULLBACK-V2-WF"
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
RISK_PER_TRADE = 0.0060
MAX_POSITION_PCT = 0.10
INTERVAL = "15m"
PERIOD = "75d"

ENTRY_START = (9, 35)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)

WALK_FORWARD_FOLDS = 2
TRAIN_RATIO = 0.68
MC_SIMS = 1500

PARAM_GRID: Dict[str, Sequence[float]] = {
    "pullback_floor": [0.26],
    "pullback_ceiling": [1.20],
    "reclaim_buffer": [0.0004],
    "htf_adx_min": [18.0],
    "vol_ratio_min": [1.00],
    "base_top_n": [5],
    "sl_atr": [1.55],
    "tp_atr": [2.40],
    "trail_atr": [1.65],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "pullback_floor": 0.26,
    "pullback_ceiling": 1.20,
    "reclaim_buffer": 0.0004,
    "htf_adx_min": 18.0,
    "vol_ratio_min": 1.00,
    "base_top_n": 5,
    "sl_atr": 1.55,
    "tp_atr": 2.40,
    "trail_atr": 1.65,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.10,
    "max_dd_max": 18.0,
    "sharpe_min": 0.70,
    "win_rate_min": 38.0,
    "avg_win_loss_min": 1.00,
    "trades_min": 65,
    "mc_pf_p5_min": 0.85,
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
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)
    tr = pd.concat(
        [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr_s = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)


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


def synthetic_universe(symbols: Sequence[str], bars: int = 4300) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(20260413)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("15min")
    idx = pd.date_range(end=end_ts, periods=bars, freq="15min")
    idx = idx[market_time_mask(idx).values]

    n = len(idx)
    market_ret = rng.normal(0.00002, 0.0018, n)
    regime = np.sign(np.sin(np.linspace(0, 20 * np.pi, n)))
    regime[regime == 0] = 1.0
    market_ret = market_ret + regime * 0.00010

    def make_ohlcv(close_s: pd.Series, vol_low: int, vol_high: int) -> pd.DataFrame:
        c = close_s
        o = c.shift(1).fillna(c.iloc[0]) * (1.0 + rng.normal(0.0, 0.0009, len(c)))
        width = np.abs(rng.normal(0.0017, 0.0007, len(c)))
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

    log_mkt = np.log(22300.0) + np.cumsum(market_ret)
    nifty_close = pd.Series(np.exp(log_mkt), index=idx)
    nifty = make_ohlcv(nifty_close, 1_200_000, 3_800_000)

    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        beta = rng.uniform(0.55, 1.45)
        idio = rng.normal(0.0, rng.uniform(0.0010, 0.0028), n)
        pulse = np.zeros(n)
        pulse_ix = rng.choice(np.arange(30, n - 30), size=max(10, n // 300), replace=False)
        pulse[pulse_ix] = rng.normal(0.0, 0.012, len(pulse_ix))
        pulse = pd.Series(pulse).rolling(3, min_periods=1).mean().to_numpy()

        log_px = np.log(rng.uniform(120.0, 2800.0)) + np.cumsum(beta * market_ret + idio + pulse)
        close = pd.Series(np.exp(log_px), index=idx)

        df = make_ohlcv(close, 90_000, 2_600_000)
        vol_boost = np.clip(1.0 + (np.abs(pulse) * 30.0), 1.0, 2.3)
        df["Volume"] = np.clip(df["Volume"].to_numpy(dtype=float) * vol_boost, 50_000, None)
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

        if len(ndf) >= 300:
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

    return data, nifty_df, "yfinance", "ok"


def common_index(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = nifty_df.index
    for df in data.values():
        idx = idx.intersection(df.index)
    return idx.sort_values()


def market_regime(nifty_df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.Series:
    n = nifty_df.reindex(idx).ffill().dropna()
    c = n["Close"]
    h = n["High"]
    l = n["Low"]

    c60 = c.resample("60min").last().dropna()
    h60 = h.resample("60min").max().reindex(c60.index)
    l60 = l.resample("60min").min().reindex(c60.index)

    ef = ema(c60, 21)
    es = ema(c60, 89)
    slope = es.pct_change(5).fillna(0.0)
    adx60 = adx(h60, l60, c60, 14).fillna(0.0)

    rv = c60.pct_change().rolling(18).std().fillna(0.0)
    rv_q75 = rv.rolling(120).quantile(0.75).fillna(rv.median())
    rv_q90 = rv.rolling(120).quantile(0.90).fillna(rv.quantile(0.9))

    trend_long = (ef > es) & (slope > 0.0) & (adx60 > 17.0) & (rv < rv_q75 * 1.25)
    trend_short = (ef < es) & (slope < 0.0) & (adx60 > 17.0) & (rv < rv_q75 * 1.25)
    stressed = (rv > rv_q90 * 1.05) | (adx60 < 11.0)

    mult60 = pd.Series(0.60, index=c60.index)
    mult60.loc[trend_long] = 1.05
    mult60.loc[trend_short] = 0.85
    mult60.loc[stressed] = 0.38

    mult = mult60.reindex(idx, method="ffill").fillna(0.60)
    return mult.shift(1).fillna(0.60)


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


def build_signal_matrices(
    data: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
    regime_mult: pd.Series,
    params: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbols = sorted(data.keys())

    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    long_raw = pd.DataFrame(False, index=idx, columns=symbols)
    short_raw = pd.DataFrame(False, index=idx, columns=symbols)
    long_exit_raw = pd.DataFrame(False, index=idx, columns=symbols)
    short_exit_raw = pd.DataFrame(False, index=idx, columns=symbols)
    long_score_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    short_score_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    size_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    sl_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    tp_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    above_ema_df = pd.DataFrame(0.0, index=idx, columns=symbols)

    pullback_floor = float(params["pullback_floor"])
    pullback_ceiling = float(params["pullback_ceiling"])
    reclaim_buffer = float(params["reclaim_buffer"])
    htf_adx_min = float(params["htf_adx_min"])
    vol_ratio_min = float(params["vol_ratio_min"])
    base_top_n = int(params["base_top_n"])
    sl_atr = float(params["sl_atr"])
    tp_atr = float(params["tp_atr"])
    trail_atr = float(params["trail_atr"])

    nifty_close = nifty_df.reindex(idx).ffill()["Close"]
    nifty_roc24 = nifty_close.pct_change(24).fillna(0.0)

    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        h = frame["High"]
        l = frame["Low"]
        c = frame["Close"]
        o = frame["Open"]
        v = frame["Volume"]

        e8 = ema(c, 8)
        e21 = ema(c, 21)
        e55 = ema(c, 55)
        rsi14 = rsi(c, 14)
        atr15 = atr(h, l, c, 14).replace(0.0, np.nan)
        vwap = session_vwap(frame).reindex(idx).ffill()

        roc4 = c.pct_change(4).fillna(0.0)
        roc20 = c.pct_change(20).fillna(0.0)
        rel_strength = roc20 - nifty_roc24
        vol_ratio = v / v.rolling(26).median().replace(0.0, np.nan)

        c60 = c.resample("60min").last().dropna()
        h60 = h.resample("60min").max().reindex(c60.index)
        l60 = l.resample("60min").min().reindex(c60.index)
        ef60 = ema(c60, 20)
        es60 = ema(c60, 50)
        slope60 = es60.pct_change(4).fillna(0.0)
        adx60 = adx(h60, l60, c60, 14).fillna(0.0)
        spread60 = ((ef60 - es60) / c60.replace(0.0, np.nan)).fillna(0.0)

        trend_up_60 = ((ef60 > es60) & (slope60 > 0.0) & (adx60 > htf_adx_min)).reindex(idx, method="ffill").fillna(False)
        trend_dn_60 = ((ef60 < es60) & (slope60 < 0.0) & (adx60 > htf_adx_min)).reindex(idx, method="ffill").fillna(False)
        spread_60 = spread60.reindex(idx, method="ffill").fillna(0.0)
        adx_60 = adx60.reindex(idx, method="ffill").fillna(0.0)

        dist_to_ema = (e21 - c) / atr15
        body = (c - o).abs()
        lower_wick = np.minimum(c, o) - l
        upper_wick = h - np.maximum(c, o)
        bull_reject = (lower_wick > body * 1.1) & (c > o)
        bear_reject = (upper_wick > body * 1.1) & (c < o)

        pullback_long = (
            (dist_to_ema >= pullback_floor)
            & (dist_to_ema <= pullback_ceiling)
            & (c > e55 * 0.985)
            & (rsi14 < 58.0)
        )
        pullback_short = (
            ((-dist_to_ema) >= pullback_floor)
            & ((-dist_to_ema) <= pullback_ceiling)
            & (c < e55 * 1.015)
            & (rsi14 > 42.0)
        )

        reclaim_up = (c > e8 * (1.0 + reclaim_buffer)) & (c.shift(1) <= e21.shift(1) * (1.0 + reclaim_buffer))
        reclaim_dn = (c < e8 * (1.0 - reclaim_buffer)) & (c.shift(1) >= e21.shift(1) * (1.0 - reclaim_buffer))
        trigger_long = pullback_long.shift(1).fillna(False) & bull_reject.shift(1).fillna(False) & reclaim_up
        trigger_short = pullback_short.shift(1).fillna(False) & bear_reject.shift(1).fillna(False) & reclaim_dn

        long_cond = (
            trend_up_60
            & trigger_long
            & (roc4 > -0.002)
            & (vol_ratio > vol_ratio_min)
            & (c >= vwap * 0.994)
            & (rel_strength > -0.02)
            & (regime_mult > 0.34)
        )
        short_cond = (
            trend_dn_60
            & trigger_short
            & (roc4 < 0.002)
            & (vol_ratio > vol_ratio_min)
            & (c <= vwap * 1.006)
            & (rel_strength < 0.02)
            & (regime_mult > 0.34)
        )

        swing_high = c.rolling(16).max()
        swing_low = c.rolling(16).min()
        trail_long = swing_high - trail_atr * atr15
        trail_short = swing_low + trail_atr * atr15

        long_exit = (
            (c < trail_long)
            | (c < e55 * 0.997)
            | ((c < e21) & (roc4 < -0.003))
            | (rsi14 > 78.0)
            | trend_dn_60
            | (regime_mult < 0.32)
        )
        short_exit = (
            (c > trail_short)
            | (c > e55 * 1.003)
            | ((c > e21) & (roc4 > 0.003))
            | (rsi14 < 22.0)
            | trend_up_60
            | (regime_mult < 0.32)
        )

        pull_range = max(pullback_ceiling - pullback_floor, 1e-6)
        trend_up_score = (spread_60 * 500.0).clip(lower=-2.0, upper=4.0)
        trend_dn_score = (-spread_60 * 500.0).clip(lower=-2.0, upper=4.0)
        adx_score = ((adx_60 - htf_adx_min) / 8.0).clip(lower=0.0, upper=2.5)
        pull_up_score = ((dist_to_ema - pullback_floor) / pull_range).clip(lower=0.0, upper=2.2)
        pull_dn_score = (((-dist_to_ema) - pullback_floor) / pull_range).clip(lower=0.0, upper=2.2)
        reclaim_up_score = ((c - e8) / atr15).clip(lower=0.0, upper=2.5)
        reclaim_dn_score = ((e8 - c) / atr15).clip(lower=0.0, upper=2.5)
        vol_score = vol_ratio.clip(lower=0.0, upper=3.0).fillna(0.0)
        rs_up_score = (rel_strength * 130.0).clip(lower=-2.0, upper=3.0)
        rs_dn_score = (-rel_strength * 130.0).clip(lower=-2.0, upper=3.0)

        long_score = (
            0.24 * trend_up_score
            + 0.20 * adx_score
            + 0.20 * pull_up_score
            + 0.14 * reclaim_up_score
            + 0.12 * vol_score
            + 0.10 * rs_up_score
        ) * regime_mult

        short_score = (
            0.24 * trend_dn_score
            + 0.20 * adx_score
            + 0.20 * pull_dn_score
            + 0.14 * reclaim_dn_score
            + 0.12 * vol_score
            + 0.10 * rs_dn_score
        ) * regime_mult

        atr_pct = (atr15 / c.replace(0.0, np.nan)).clip(lower=0.0012, upper=0.05)
        sl_pct = (atr_pct * sl_atr).clip(lower=0.0035, upper=0.12)
        trend_boost = (spread_60.abs() * 90.0 + adx_60 / 100.0).clip(lower=0.0, upper=1.4)
        tp_pct = (atr_pct * (tp_atr + trend_boost)).clip(lower=0.0060, upper=0.22)

        realized_vol = (c.pct_change().rolling(26).std() * math.sqrt(26)).replace(0.0, np.nan)
        vol_target_mult = (0.018 / realized_vol).clip(lower=0.55, upper=1.35).fillna(0.85)
        confidence = (pd.concat([long_score, short_score], axis=1).max(axis=1) / 2.3).clip(lower=0.35, upper=1.50)
        confidence = confidence * (1.0 + (adx_60 / 100.0).clip(lower=0.0, upper=0.35))
        risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * confidence * vol_target_mult
        stop_rupees = c * sl_pct
        qty_risk = risk_rupees / stop_rupees.replace(0.0, np.nan)
        qty_cap = (CAPITAL * MAX_POSITION_PCT) / c.replace(0.0, np.nan)
        qty = np.floor(np.minimum(qty_risk, qty_cap)).clip(lower=0.0).fillna(0.0)

        close_df[sym] = c
        long_raw[sym] = long_cond.fillna(False)
        short_raw[sym] = short_cond.fillna(False)
        long_exit_raw[sym] = long_exit.fillna(False)
        short_exit_raw[sym] = short_exit.fillna(False)
        long_score_df[sym] = long_score.fillna(0.0)
        short_score_df[sym] = short_score.fillna(0.0)
        size_df[sym] = qty
        sl_df[sym] = sl_pct.fillna(0.02)
        tp_df[sym] = tp_pct.fillna(0.03)
        above_ema_df[sym] = (c > e55).astype(float).fillna(0.0)

    long_ranks = long_score_df.where(long_raw, np.nan).rank(axis=1, method="first", ascending=False)
    short_ranks = short_score_df.where(short_raw, np.nan).rank(axis=1, method="first", ascending=False)

    breadth = above_ema_df.mean(axis=1).clip(lower=0.0, upper=1.0).fillna(0.50)
    dynamic_top_n = (base_top_n * (0.70 + breadth) * regime_mult.clip(lower=0.40, upper=1.10)).round().clip(lower=2, upper=8)
    dyn_n_df = pd.DataFrame(
        np.repeat(dynamic_top_n.to_numpy().reshape(-1, 1), len(symbols), axis=1),
        index=idx,
        columns=symbols,
    )
    long_sel = long_raw & (long_ranks <= dyn_n_df)
    short_sel = short_raw & (short_ranks <= dyn_n_df)

    entry_mask = entry_window_mask(idx)
    sqoff = square_off_mask(idx)

    long_sel = long_sel & entry_mask.values[:, None]
    short_sel = short_sel & entry_mask.values[:, None]

    long_exit_raw = long_exit_raw | sqoff.values[:, None]
    short_exit_raw = short_exit_raw | sqoff.values[:, None]

    entries = long_sel.shift(1).fillna(False)
    exits = long_exit_raw.shift(1).fillna(False)
    short_entries = short_sel.shift(1).fillna(False)
    short_exits = short_exit_raw.shift(1).fillna(False)

    size = size_df.shift(1).fillna(0.0)
    sl = sl_df.shift(1).bfill().fillna(0.02)
    tp = tp_df.shift(1).bfill().fillna(0.03)

    return close_df, entries, exits, short_entries, short_exits, size, sl, tp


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
) -> Tuple[Any, Metrics, pd.DataFrame, pd.Series, pd.Series]:
    idx = common_index(data, nifty_df)
    idx = idx[(idx >= start) & (idx <= end)]
    if len(idx) < 150:
        raise ValueError("insufficient bars in requested slice")

    regime = market_regime(nifty_df, idx)
    close_df, entries, exits, short_entries, short_exits, size_df, sl_df, tp_df = build_signal_matrices(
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

    return portfolio, metrics, trades, returns, per_symbol


def parameter_grid(grid: Dict[str, Sequence[float]]) -> List[Dict[str, float]]:
    keys = list(grid.keys())
    combos: List[Dict[str, float]] = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        combos.append(dict(zip(keys, vals)))
    return combos


def score_metrics(m: Metrics) -> float:
    if m.total_trades < 15:
        return -1e9
    penalty_dd = max(0.0, m.max_drawdown_pct - 15.0) * 0.09
    return (m.profit_factor * 2.05) + (m.sharpe * 0.85) + (m.win_rate_pct * 0.018) + (m.avg_win_loss * 0.35) - penalty_dd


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
                _, m, _, _, _ = run_backtest(data, nifty_df, combo, train_start, train_end)
            except Exception:
                continue

            s = score_metrics(m)
            if s > best_score:
                best_score = s
                best_params = combo

        try:
            _, test_m, test_trades, test_ret, per_sym = run_backtest(data, nifty_df, best_params, test_start, test_end)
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
            )
        )

    if not folds:
        fallback_start = idx[int(len(idx) * 0.70)]
        fallback_end = idx[-1]
        _, test_m, test_trades, test_ret, per_sym = run_backtest(data, nifty_df, DEFAULT_PARAMS, fallback_start, fallback_end)
        folds.append(
            FoldResult(
                fold=1,
                best_params=dict(DEFAULT_PARAMS),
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

    rng = np.random.default_rng(20260413)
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

    log("Fetching universe data...")
    data, nifty_df, data_source, data_issue = fetch_universe(UNIVERSE)
    log(f"Data source: {data_source}; symbols fetched: {len(data)}")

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
    print("Gate design note       : tuned for intraday NSE basket with moderate turnover and robustness bias")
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
