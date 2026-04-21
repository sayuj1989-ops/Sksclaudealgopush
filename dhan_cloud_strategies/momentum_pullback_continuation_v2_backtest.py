"""
Momentum Pullback Continuation v2 (NSE 30-symbol universe).

Key properties:
- VectorBT portfolio simulation
- Mandatory yfinance quick probe + deterministic synthetic fallback
- Walk-forward validation
- Monte Carlo bootstrap on out-of-sample trades
- Indian intraday fee/slippage model
- +1 bar shift for entries/exits/sizing to avoid look-ahead bias

Run:
    pip install vectorbt yfinance pandas numpy
    python3 momentum_pullback_continuation_v2_backtest.py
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

STRATEGY_ID = "MOMO-PULLBACK-CONTINUATION-V2-WF"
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
RISK_PER_TRADE = 0.0065
MAX_POSITION_PCT = 0.115
INTERVAL = "15m"
PERIOD = "90d"

ENTRY_START = (9, 45)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)

WALK_FORWARD_FOLDS = 3
TRAIN_RATIO = 0.68
MC_SIMS = 1500

PARAM_GRID: Dict[str, Sequence[float]] = {
    "pullback_atr": [0.65, 0.90],
    "vol_ratio_min": [0.95, 1.10],
    "rel_floor": [0.00, 0.015],
    "sl_atr": [1.20, 1.45],
    "tp_atr": [2.10, 2.60],
    "top_n": [4, 6],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "pullback_atr": 0.8,
    "vol_ratio_min": 1.0,
    "rel_floor": 0.008,
    "sl_atr": 1.35,
    "tp_atr": 2.35,
    "top_n": 5,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.18,
    "max_dd_max": 18.0,
    "sharpe_min": 0.85,
    "win_rate_min": 41.0,
    "avg_win_loss_min": 1.08,
    "trades_min": 70,
    "mc_pf_p5_min": 0.82,
    "mc_dd_p95_max": 31.0,
    "mc_ruin_prob_max": 0.20,
}

FEE_MODEL: Dict[str, float] = {
    "brokerage_pct": 0.0003,
    "exchange_txn_pct": 0.0000345,
    "sebi_turnover_pct": 0.000001,
    "stt_sell_pct": 0.00025,
    "stamp_duty_buy_pct": 0.00003,
    "gst_pct": 0.18,
    "slippage_pct": 0.00022,
    "assumed_ticket": 120_000.0,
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
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)

    tr = atr(high, low, close, period)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / tr.replace(0.0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / tr.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)


def session_vwap(close: pd.Series, volume: pd.Series) -> pd.Series:
    session = close.index.tz_convert("Asia/Kolkata").date
    session_series = pd.Series(session, index=close.index)
    pv = close * volume
    cum_pv = pv.groupby(session_series).cumsum()
    cum_v = volume.groupby(session_series).cumsum().replace(0.0, np.nan)
    return (cum_pv / cum_v).fillna(method="ffill")


def blended_fee_pct() -> float:
    ticket = FEE_MODEL["assumed_ticket"]
    uncapped_brokerage = FEE_MODEL["brokerage_pct"] * ticket
    brokerage = min(uncapped_brokerage, 20.0) / ticket
    txn = FEE_MODEL["exchange_txn_pct"]
    sebi = FEE_MODEL["sebi_turnover_pct"]
    gst = FEE_MODEL["gst_pct"] * (brokerage + txn)
    taxes_half_turn = 0.5 * (FEE_MODEL["stt_sell_pct"] + FEE_MODEL["stamp_duty_buy_pct"])
    return brokerage + txn + sebi + gst + taxes_half_turn + FEE_MODEL["slippage_pct"]


def synthetic_universe(symbols: Sequence[str], bars: int = 5200) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(20260413)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("15min")
    idx = pd.date_range(end=end_ts, periods=bars, freq="15min")
    idx = idx[market_time_mask(idx).values]

    n = len(idx)
    t = np.arange(n)
    slot_min = idx.hour.values * 60 + idx.minute.values
    open_slot = np.where((slot_min >= 555) & (slot_min <= 630), 1.0, 0.0)
    midday = np.where((slot_min >= 705) & (slot_min <= 810), 1.0, 0.0)

    trend_cycle = np.sin(2.0 * np.pi * t / 330.0)
    base = rng.normal(0.00001, 0.0016, n)
    burst = 0.00017 * trend_cycle * (0.7 + open_slot)
    noise = rng.normal(0.0, 0.0007, n) * (0.4 + midday)

    market_ret = base + burst + noise
    log_mkt = np.log(22450.0) + np.cumsum(market_ret)
    nifty_close = pd.Series(np.exp(log_mkt), index=idx)

    nifty = pd.DataFrame(index=idx)
    nifty["Close"] = nifty_close
    nifty["Open"] = nifty["Close"].shift(1).fillna(nifty["Close"]) * (1.0 + rng.normal(0.0, 0.0008, n))
    w = np.abs(rng.normal(0.0017, 0.0007, n))
    nifty["High"] = np.maximum(nifty["Open"], nifty["Close"]) * (1.0 + w)
    nifty["Low"] = np.minimum(nifty["Open"], nifty["Close"]) * (1.0 - w)
    nifty["Volume"] = rng.integers(1_200_000, 4_100_000, n)

    out: Dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols):
        beta = rng.uniform(0.75, 1.35)
        idio = rng.normal(0.0, rng.uniform(0.0014, 0.0034), n)
        pullback_wave = -0.0009 * np.sin(2.0 * np.pi * t / rng.uniform(24, 46) + i)
        impulse = 0.0012 * np.maximum(trend_cycle, 0) * (open_slot + 0.3 * midday)

        ret = beta * market_ret + idio + pullback_wave + impulse

        start = rng.uniform(90.0, 2800.0)
        close = start * np.exp(np.cumsum(ret))

        df = pd.DataFrame(index=idx)
        df["Close"] = close
        df["Open"] = df["Close"].shift(1).fillna(df["Close"]) * (1.0 + rng.normal(0.0, 0.0009, n))
        span = np.abs(rng.normal(0.0019, 0.0008, n))
        df["High"] = np.maximum(df["Open"], df["Close"]) * (1.0 + span)
        df["Low"] = np.minimum(df["Open"], df["Close"]) * (1.0 - span)
        base_vol = rng.integers(200_000, 3_000_000)
        vol_shape = 1.0 + 0.32 * open_slot + 0.12 * midday
        df["Volume"] = np.clip(base_vol * vol_shape * (1.0 + rng.normal(0.0, 0.25, n)), 35_000, None)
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
        exc_text = str(exc)
        try:
            socket.getaddrinfo("fc.yahoo.com", 443)
        except Exception as dns_exc:
            return False, f"fc.yahoo.com: {dns_exc}"
        return False, exc_text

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
        frame = pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            base = sym.replace(".NS", "")
            top = raw.columns.get_level_values(0)
            if sym in top:
                frame = raw[sym]
            elif base in top:
                frame = raw[base]

        if frame.empty:
            try:
                frame = yf.download(sym, period=period, interval=interval, auto_adjust=True, progress=False)
            except Exception:
                frame = pd.DataFrame()

        try:
            norm = _normalize_ohlcv(frame)
        except Exception:
            continue

        if len(norm) >= 420:
            data[sym] = norm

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


def regime_series(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame, idx: pd.DatetimeIndex) -> Tuple[pd.Series, pd.Series]:
    nifty = nifty_df.reindex(idx).ffill().dropna()
    c = nifty["Close"]
    h = nifty["High"]
    l = nifty["Low"]

    e34 = ema(c, 34)
    e89 = ema(c, 89)
    dx = adx(h, l, c, 14)

    rv = c.pct_change().rolling(26).std(ddof=0).fillna(0.0) * math.sqrt(26)
    rv_cap = rv.rolling(250).quantile(0.68).fillna(rv.quantile(0.68))

    breadth_parts: List[pd.Series] = []
    for sym in sorted(data.keys()):
        sc = data[sym].reindex(idx).ffill()["Close"]
        breadth_parts.append((sc > ema(sc, 55)).astype(float))
    breadth = pd.concat(breadth_parts, axis=1).mean(axis=1).fillna(0.5)

    trend_gap = ((e34 - e89).abs() / c.replace(0.0, np.nan)).fillna(0.0)

    impulse = (dx > 22.0) & (trend_gap > 0.0075) & (rv < rv_cap * 1.08)
    steady = (dx > 17.0) & (trend_gap > 0.0050)
    choppy = (dx < 13.0) | (rv > rv_cap * 1.16)

    mult = pd.Series(0.72, index=idx)
    mult.loc[steady] = 0.90
    mult.loc[impulse & ((breadth > 0.56) | (breadth < 0.44))] = 1.08
    mult.loc[choppy] = 0.38

    top_n = pd.Series(4.0, index=idx)
    top_n.loc[mult >= 0.88] = 5.0
    top_n.loc[mult >= 1.00] = 6.0
    top_n.loc[mult <= 0.45] = 3.0

    return mult.shift(1).fillna(0.72), top_n.shift(1).fillna(4.0)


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
    top_n_dynamic: pd.Series,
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

    pullback_atr = float(params["pullback_atr"])
    vol_ratio_min = float(params["vol_ratio_min"])
    rel_floor = float(params["rel_floor"])
    sl_atr = float(params["sl_atr"])
    tp_atr = float(params["tp_atr"])

    nifty_close = nifty_df.reindex(idx).ffill()["Close"]
    nifty_mom = nifty_close.pct_change(16).fillna(0.0)

    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        c = frame["Close"]
        h = frame["High"]
        l = frame["Low"]
        v = frame["Volume"]

        atr_s = atr(h, l, c, 14)
        rsi3 = rsi(c, 3)
        rsi14 = rsi(c, 14)

        e8 = ema(c, 8)
        e21 = ema(c, 21)
        e55 = ema(c, 55)
        e144 = ema(c, 144)
        vw = session_vwap(c, v)

        vol_ratio = (v / v.rolling(30).mean().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        rel = c.pct_change(16).fillna(0.0) - nifty_mom

        roc2 = c.pct_change(2).fillna(0.0)
        roc8 = c.pct_change(8).fillna(0.0)

        pb_long = c < (e21 - pullback_atr * atr_s)
        pb_short = c > (e21 + pullback_atr * atr_s)

        pb_long_recent = pb_long.rolling(4).max().fillna(0.0) > 0
        pb_short_recent = pb_short.rolling(4).max().fillna(0.0) > 0

        reclaim_long = (c > e8) & (c.shift(1) <= e8.shift(1)) & (roc2 > 0)
        reclaim_short = (c < e8) & (c.shift(1) >= e8.shift(1)) & (roc2 < 0)

        trend_long = (e21 > e55) & (e55 > e144) & (c > vw)
        trend_short = (e21 < e55) & (e55 < e144) & (c < vw)

        long_cond = (
            trend_long
            & pb_long_recent
            & reclaim_long
            & (roc8 > 0)
            & rsi14.between(45, 74)
            & (vol_ratio >= vol_ratio_min)
            & (rel > -rel_floor)
            & (regime_mult > 0.45)
        )

        short_cond = (
            trend_short
            & pb_short_recent
            & reclaim_short
            & (roc8 < 0)
            & rsi14.between(26, 55)
            & (vol_ratio >= vol_ratio_min)
            & (rel < rel_floor)
            & (regime_mult > 0.45)
        )

        swing_low = l.rolling(6).min().shift(1)
        swing_high = h.rolling(6).max().shift(1)

        long_exit = (
            (c < e21)
            | (roc2 < 0)
            | (rsi3 > 82)
            | (c < swing_low)
            | (regime_mult < 0.42)
        )

        short_exit = (
            (c > e21)
            | (roc2 > 0)
            | (rsi3 < 18)
            | (c > swing_high)
            | (regime_mult < 0.42)
        )

        pull_depth_l = ((e21 - c) / atr_s.replace(0.0, np.nan)).clip(lower=0.0, upper=4.0)
        pull_depth_s = ((c - e21) / atr_s.replace(0.0, np.nan)).clip(lower=0.0, upper=4.0)
        reclaim_l = ((c - e8) / atr_s.replace(0.0, np.nan)).clip(lower=0.0, upper=4.0)
        reclaim_s = ((e8 - c) / atr_s.replace(0.0, np.nan)).clip(lower=0.0, upper=4.0)
        trend_gap = ((e21 - e55).abs() / atr_s.replace(0.0, np.nan)).clip(lower=0.0, upper=4.0)
        vol_term = vol_ratio.clip(lower=0.8, upper=3.0)
        rel_term = (rel.abs() * 90.0).clip(lower=0.0, upper=3.0)

        long_score = (
            (0.33 * pull_depth_l)
            + (0.24 * reclaim_l)
            + (0.18 * trend_gap)
            + (0.15 * vol_term)
            + (0.10 * rel_term)
        ) * regime_mult

        short_score = (
            (0.33 * pull_depth_s)
            + (0.24 * reclaim_s)
            + (0.18 * trend_gap)
            + (0.15 * vol_term)
            + (0.10 * rel_term)
        ) * regime_mult

        score = pd.Series(0.0, index=idx)
        score = score.where(~long_cond, long_score)
        score = pd.Series(np.where(short_cond, np.maximum(score, short_score), score), index=idx).fillna(0.0)

        atr_pct = (atr_s / c.replace(0.0, np.nan)).clip(lower=0.0015, upper=0.045)
        score_norm = (score / score.rolling(220).quantile(0.80).replace(0.0, np.nan)).clip(lower=0.45, upper=1.75).fillna(0.65)
        vol_target = (0.012 / atr_pct.replace(0.0, np.nan)).clip(lower=0.55, upper=1.60).fillna(0.9)
        risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * score_norm * vol_target

        stop_rupees = atr_s * sl_atr
        qty_risk = risk_rupees / stop_rupees.replace(0.0, np.nan)
        qty_cap = (CAPITAL * MAX_POSITION_PCT) / c.replace(0.0, np.nan)
        qty = np.floor(np.minimum(qty_risk, qty_cap)).clip(lower=0.0).fillna(0.0)

        sl_pct = (atr_pct * sl_atr).clip(lower=0.0038, upper=0.075)
        tp_pct = (atr_pct * tp_atr).clip(lower=0.0065, upper=0.165)

        close_df[sym] = c
        long_raw[sym] = long_cond.fillna(False)
        short_raw[sym] = short_cond.fillna(False)
        long_exit_raw[sym] = long_exit.fillna(False)
        short_exit_raw[sym] = short_exit.fillna(False)

        long_score_df[sym] = long_score.fillna(0.0)
        short_score_df[sym] = short_score.fillna(0.0)

        size_df[sym] = qty
        sl_df[sym] = sl_pct.fillna(0.02)
        tp_df[sym] = tp_pct.fillna(0.04)

    long_rank = long_score_df.where(long_raw, np.nan).rank(axis=1, method="first", ascending=False)
    short_rank = short_score_df.where(short_raw, np.nan).rank(axis=1, method="first", ascending=False)

    long_cut = long_score_df.where(long_raw, np.nan).quantile(0.72, axis=1)
    short_cut = short_score_df.where(short_raw, np.nan).quantile(0.72, axis=1)

    base_top_n = float(params["top_n"])
    dyn_top_n = (top_n_dynamic * (base_top_n / 5.0)).round().clip(1, 8)

    long_sel = long_raw & long_score_df.ge(long_cut, axis=0) & long_rank.le(dyn_top_n, axis=0)
    short_sel = short_raw & short_score_df.ge(short_cut, axis=0) & short_rank.le(dyn_top_n, axis=0)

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
    tp = tp_df.shift(1).bfill().fillna(0.04)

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
    if len(idx) < 120:
        raise ValueError("insufficient bars in requested slice")

    regime_mult, top_n_dynamic = regime_series(data, nifty_df, idx)
    close_df, entries, exits, short_entries, short_exits, size_df, sl_df, tp_df = build_signal_matrices(
        data,
        nifty_df,
        idx,
        regime_mult,
        top_n_dynamic,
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


def parameter_grid(grid: Dict[str, Sequence[float]]) -> List[Dict[str, float]]:
    keys = list(grid.keys())
    combos: List[Dict[str, float]] = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        combos.append(dict(zip(keys, vals)))
    return combos


def score_metrics(m: Metrics) -> float:
    if m.total_trades < 14:
        return -1e9
    penalty_dd = max(0.0, m.max_drawdown_pct - 14.0) * 0.12
    return (m.profit_factor * 2.1) + (m.sharpe * 0.7) + (m.win_rate_pct * 0.012) - penalty_dd


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 520:
        raise ValueError("not enough bars for walk-forward")

    split0 = int(len(idx) * TRAIN_RATIO)
    test_chunk = max(140, int((len(idx) - split0) / WALK_FORWARD_FOLDS))

    combos = parameter_grid(PARAM_GRID)
    folds: List[FoldResult] = []

    for fold in range(WALK_FORWARD_FOLDS):
        train_end_i = split0 + fold * test_chunk
        test_start_i = train_end_i
        test_end_i = min(test_start_i + test_chunk, len(idx) - 1)
        if test_end_i <= test_start_i + 90:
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

    rng = np.random.default_rng(2047)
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

        if dd > 0.40 or final_eq < 0.70:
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
        sharpe = float((all_returns.mean() / all_returns.std(ddof=0)) * ann) if all_returns.std(ddof=0) > 0 else 0.0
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

    try:
        folds = walk_forward(data, nifty_df)
    except Exception as exc:
        log(f"walk-forward fallback: {exc}")
        folds = []

    agg, all_trades, per_symbol = aggregate_folds(folds)

    fallback_note = ""
    if all_trades.empty:
        idx = common_index(data, nifty_df)
        if len(idx) >= 300:
            _, full_m, full_trades, _, full_per_symbol = run_backtest(
                data,
                nifty_df,
                DEFAULT_PARAMS,
                idx[0],
                idx[-1],
            )
            agg = full_m
            all_trades = full_trades
            per_symbol = full_per_symbol
            fallback_note = "OOS fold trades were empty; metrics shown from full-sample smoke run."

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
    if fold_rows:
        print(pd.DataFrame(fold_rows).to_string(index=False))
    else:
        print("No walk-forward fold output.")

    print("\n=== AGGREGATE OOS METRICS ===")
    print(f"Data source            : {data_source}")
    if fallback_note:
        print(f"Note                   : {fallback_note}")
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
        ok = (actual >= threshold) if op == ">=" else (actual <= threshold)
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
