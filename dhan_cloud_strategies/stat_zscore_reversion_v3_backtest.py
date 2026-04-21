"""
Statistical z-score reversion v3 (adaptive single-symbol concentration) for NSE 30 symbols.

Key properties:
- VectorBT portfolio simulation
- Mandatory yfinance probe + deterministic synthetic fallback on outage
- Walk-forward validation
- Monte Carlo bootstrap on out-of-sample trades
- Indian intraday fee/slippage model
- +1 bar signal shift to avoid look-ahead bias

Run:
    pip install vectorbt yfinance pandas numpy
    python3 stat_zscore_reversion_v3_backtest.py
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

STRATEGY_ID = "STAT-ZSCORE-REVERT-V3-WF"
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
MAX_POSITION_PCT = 0.24
INTERVAL = "15m"
PERIOD = "75d"

ENTRY_START = (9, 35)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)
COOLDOWN_BARS = 6

WALK_FORWARD_FOLDS = 3
TRAIN_RATIO = 0.66
MC_SIMS = 1500

PARAM_GRID: Dict[str, Sequence[float]] = {
    "z_entry": [1.65, 2.00],
    "vwap_dev_entry": [0.85, 1.15],
    "rsi_fast_low": [16, 22],
    "adx_cap": [18, 24],
    "sl_atr": [1.15, 1.45],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "z_window": 40,
    "z_entry": 1.85,
    "z_exit": 0.30,
    "vwap_dev_entry": 1.00,
    "rsi_fast_low": 19,
    "rsi_fast_high": 81,
    "adx_cap": 21,
    "edge_min": 0.95,
    "sl_atr": 1.30,
    "tp_atr": 1.75,
    "trail_atr": 1.05,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.08,
    "max_dd_max": 16.0,
    "sharpe_min": 0.55,
    "win_rate_min": 41.0,
    "avg_win_loss_min": 0.98,
    "trades_min": 30,
    "mc_pf_p5_min": 0.70,
    "mc_dd_p95_max": 30.0,
    "mc_ruin_prob_max": 0.25,
}

FEE_MODEL: Dict[str, float] = {
    "brokerage_pct": 0.0003,
    "exchange_txn_pct": 0.0000345,
    "sebi_turnover_pct": 0.000001,
    "stt_sell_pct": 0.00025,
    "stamp_duty_buy_pct": 0.00003,
    "gst_pct": 0.18,
    "slippage_pct": 0.00025,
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
    print(f"[{STRATEGY_ID}] {dt.datetime.now(tz=IST):%Y-%m-%d %H:%M:%S} {msg}")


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
        [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr_s = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)

    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_s

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)) * 100.0
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(20.0)


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0)).abs()
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    date_key = df.index.tz_convert("Asia/Kolkata").date
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    num = (typical * df["Volume"]).groupby(date_key).cumsum()
    den = df["Volume"].groupby(date_key).cumsum().replace(0.0, np.nan)
    return (num / den).ffill()


def robust_zscore(series: pd.Series, window: int = 40) -> pd.Series:
    med = series.rolling(window, min_periods=max(10, window // 3)).median()
    mad = (series - med).abs().rolling(window, min_periods=max(10, window // 3)).median()
    sigma = (mad * 1.4826).replace(0.0, np.nan)
    z = (series - med) / sigma
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def blended_fee_pct() -> float:
    ticket = FEE_MODEL["assumed_ticket"]
    uncapped_brokerage = FEE_MODEL["brokerage_pct"] * ticket
    brokerage = min(uncapped_brokerage, 20.0) / ticket
    txn = FEE_MODEL["exchange_txn_pct"]
    sebi = FEE_MODEL["sebi_turnover_pct"]
    gst = FEE_MODEL["gst_pct"] * (brokerage + txn)
    taxes_half_turn = 0.5 * (FEE_MODEL["stt_sell_pct"] + FEE_MODEL["stamp_duty_buy_pct"])
    return brokerage + txn + sebi + gst + taxes_half_turn + FEE_MODEL["slippage_pct"]


def _intraday_index(days: int = 75, interval: str = "15min") -> pd.DatetimeIndex:
    freq = interval
    if interval.endswith("m"):
        freq = f"{interval[:-1]}min"
    bars_target = max(days * 26, 1300)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor(freq)
    raw = pd.date_range(end=end_ts, periods=bars_target * 4, freq=freq)
    filt = raw[market_time_mask(raw).values]
    if len(filt) >= bars_target:
        return filt[-bars_target:]
    return filt


def synthetic_universe(symbols: Sequence[str]) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    idx = _intraday_index(days=75, interval=INTERVAL)
    n = len(idx)
    t = np.arange(n, dtype=float)

    rng = np.random.default_rng(2026041413)

    def to_ohlcv(close_s: pd.Series, vol_low: int, vol_high: int) -> pd.DataFrame:
        c = close_s
        o = c.shift(1).fillna(c.iloc[0]) * (1.0 + rng.normal(0.0, 0.0008, len(c)))
        width = np.abs(rng.normal(0.0018, 0.0008, len(c)))
        h = np.maximum(o, c) * (1.0 + width)
        l = np.minimum(o, c) * (1.0 - width)
        v = rng.integers(vol_low, vol_high, len(c))
        return pd.DataFrame({"Open": o.values, "High": h.values, "Low": l.values, "Close": c.values, "Volume": v}, index=idx)

    mkt_cycle = 0.00018 * np.sin(2.0 * np.pi * t / 210.0)
    mkt_noise = rng.normal(0.0, 0.0015, n)
    mkt_ret = mkt_cycle + mkt_noise
    mkt_close = pd.Series(np.exp(np.log(22500.0) + np.cumsum(mkt_ret)), index=idx)
    nifty_df = to_ohlcv(mkt_close, 1_100_000, 3_100_000)

    out: Dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols):
        srng = np.random.default_rng(2026041413 + i * 71)

        ar = np.zeros(n)
        eps = srng.normal(0.0, srng.uniform(0.0012, 0.0026), n)
        for j in range(1, n):
            ar[j] = (-0.22 * ar[j - 1]) + eps[j]

        gap = np.zeros(n)
        gap_ix = srng.choice(np.arange(25, n - 25), size=max(20, n // 120), replace=False)
        gap[gap_ix] = srng.normal(0.0, 0.0075, len(gap_ix))
        gap = pd.Series(gap).rolling(2, min_periods=1).mean().to_numpy()

        beta = srng.uniform(0.70, 1.25)
        drift = 0.00002 * np.sin(2.0 * np.pi * t / srng.uniform(110, 240) + i * 0.14)
        ret = beta * mkt_ret + ar + drift + gap

        start_px = srng.uniform(120.0, 3100.0)
        close = pd.Series(start_px * np.exp(np.cumsum(ret)), index=idx)
        df = to_ohlcv(close, 90_000, 2_400_000)

        event_boost = 1.0 + 0.9 * (np.abs(gap) > 0.0).astype(float)
        df["Volume"] = np.clip(df["Volume"].to_numpy(dtype=float) * event_boost, 50_000, None)
        out[sym] = df

    return out, nifty_df


def quick_probe() -> Tuple[bool, str]:
    probe_symbols = [NIFTY_SYMBOL, "RELIANCE.NS", "HDFCBANK.NS"]
    try:
        socket.getaddrinfo("fc.yahoo.com", 443)
    except Exception as dns_exc:
        return False, f"fc.yahoo.com: {dns_exc}"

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
        return False, "fc.yahoo.com: empty_probe_payload_from_yfinance"

    return True, "ok"


def resolve_data_issue(reason: str) -> str:
    if "fc.yahoo.com" in reason:
        return reason
    try:
        socket.getaddrinfo("fc.yahoo.com", 443)
    except Exception as dns_exc:
        return f"fc.yahoo.com: {dns_exc}"
    return reason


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
        return synth_data, synth_nifty, "synthetic_fallback", resolve_data_issue("bulk_empty_payload")

    for sym in symbols:
        frame = pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            top = raw.columns.get_level_values(0)
            base = sym.replace(".NS", "")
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

        if len(norm) >= 220:
            data[sym] = norm

    nifty_df = pd.DataFrame()
    try:
        nifty_raw = yf.download(NIFTY_SYMBOL, period=period, interval=interval, auto_adjust=True, progress=False)
        nifty_df = _normalize_ohlcv(nifty_raw)
    except Exception:
        nifty_df = pd.DataFrame()

    if len(data) < 24 or nifty_df.empty:
        log("Insufficient yfinance payload; switching to deterministic synthetic fallback.")
        synth_data, synth_nifty = synthetic_universe(symbols)
        return synth_data, synth_nifty, "synthetic_fallback", resolve_data_issue("insufficient_symbol_or_index_data")

    return data, nifty_df, "yfinance", "ok"


def common_index(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = nifty_df.index
    for df in data.values():
        idx = idx.intersection(df.index)
    return idx.sort_values()


def entry_window_mask(idx: pd.DatetimeIndex) -> pd.Series:
    h = idx.hour
    m = idx.minute
    start_ok = (h > ENTRY_START[0]) | ((h == ENTRY_START[0]) & (m >= ENTRY_START[1]))
    end_ok = (h < ENTRY_CUTOFF[0]) | ((h == ENTRY_CUTOFF[0]) & (m <= ENTRY_CUTOFF[1]))
    return pd.Series(start_ok & end_ok, index=idx)


def square_off_mask(idx: pd.DatetimeIndex) -> pd.Series:
    h = idx.hour
    m = idx.minute
    return pd.Series((h > SQUARE_OFF[0]) | ((h == SQUARE_OFF[0]) & (m >= SQUARE_OFF[1])), index=idx)


def market_regime(nifty_df: pd.DataFrame, idx: pd.DatetimeIndex, adx_cap: float) -> Tuple[pd.Series, pd.Series]:
    n = nifty_df.reindex(idx).ffill().dropna()
    c = n["Close"]
    h = n["High"]
    l = n["Low"]

    adx_n = adx(h, l, c, 14)
    trend = (c / ema(c, 55) - 1.0).abs().fillna(0.0)
    rv = c.pct_change().rolling(26).std().fillna(0.0)
    rv_med = rv.rolling(180).median().fillna(rv.median())

    chop = (adx_n <= adx_cap + 2.0) & (trend <= 0.018)
    rv_cap = (rv_med * 1.55).where((rv_med * 1.55) > 0, rv_med + 1e-9)
    calm_vol = rv <= rv_cap
    mr_ok = (chop & calm_vol).reindex(idx).fillna(False)

    risk_mult = pd.Series(0.58, index=idx, dtype=float)
    risk_mult.loc[mr_ok] = 1.00
    risk_mult.loc[(adx_n < adx_cap - 3.0).reindex(idx).fillna(False)] = 1.12
    risk_mult.loc[(rv > rv_med * 1.75).reindex(idx).fillna(False)] = 0.42

    return mr_ok.shift(1).fillna(False), risk_mult.shift(1).fillna(0.58)


def build_signal_matrices(
    data: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
    params: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbols = sorted(data.keys())

    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    long_raw = pd.DataFrame(False, index=idx, columns=symbols)
    short_raw = pd.DataFrame(False, index=idx, columns=symbols)
    long_exit_raw = pd.DataFrame(False, index=idx, columns=symbols)
    short_exit_raw = pd.DataFrame(False, index=idx, columns=symbols)
    size_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    sl_df = pd.DataFrame(0.02, index=idx, columns=symbols)
    tp_df = pd.DataFrame(0.04, index=idx, columns=symbols)

    long_score_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    short_score_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    atr_df = pd.DataFrame(0.0, index=idx, columns=symbols)

    mr_ok, risk_mult = market_regime(nifty_df, idx, float(params["adx_cap"]))

    for sym in symbols:
        df = data[sym].reindex(idx).ffill().dropna()
        if len(df) < 120:
            continue

        c = df["Close"]
        h = df["High"]
        l = df["Low"]
        v = df["Volume"]

        ret1 = c.pct_change()
        z_ret = robust_zscore(ret1, int(params["z_window"]))
        atr_s = atr(h, l, c, 14)
        vw = session_vwap(df)
        vwap_dev = ((c - vw) / atr_s.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        rsi3 = rsi(c, 3)
        rsi14 = rsi(c, 14)
        adx14 = adx(h, l, c, 14)

        vol_ratio = (v / ema(v, 32).replace(0.0, np.nan)).clip(lower=0.2, upper=4.0).fillna(1.0)
        mean_pull = ((ema(c, 8) / ema(c, 34)) - 1.0).fillna(0.0)

        long_cond = (
            (z_ret <= -params["z_entry"])
            & (vwap_dev <= -params["vwap_dev_entry"])
            & (rsi3 <= params["rsi_fast_low"])
            & (adx14 <= params["adx_cap"])
            & (vol_ratio >= 0.85)
            & (mean_pull <= 0.015)
            & mr_ok
        )
        short_cond = (
            (z_ret >= params["z_entry"])
            & (vwap_dev >= params["vwap_dev_entry"])
            & (rsi3 >= params["rsi_fast_high"])
            & (adx14 <= params["adx_cap"])
            & (vol_ratio >= 0.85)
            & (mean_pull >= -0.015)
            & mr_ok
        )

        long_score = (
            ((-z_ret).clip(lower=0.0) * 0.48)
            + ((-vwap_dev).clip(lower=0.0) * 0.33)
            + (((50.0 - rsi3) / 50.0).clip(lower=0.0) * 0.12)
            + ((vol_ratio - 0.8).clip(lower=0.0) * 0.07)
        )
        short_score = (
            (z_ret.clip(lower=0.0) * 0.48)
            + (vwap_dev.clip(lower=0.0) * 0.33)
            + (((rsi3 - 50.0) / 50.0).clip(lower=0.0) * 0.12)
            + ((vol_ratio - 0.8).clip(lower=0.0) * 0.07)
        )

        long_exit = (
            (z_ret >= -params["z_exit"])
            | (c >= vw)
            | (rsi14 >= 57)
            | (adx14 > params["adx_cap"] + 7.0)
        )
        short_exit = (
            (z_ret <= params["z_exit"])
            | (c <= vw)
            | (rsi14 <= 43)
            | (adx14 > params["adx_cap"] + 7.0)
        )

        close_df[sym] = c
        long_raw[sym] = long_cond.fillna(False)
        short_raw[sym] = short_cond.fillna(False)
        long_exit_raw[sym] = long_exit.fillna(False)
        short_exit_raw[sym] = short_exit.fillna(False)

        long_score_df[sym] = long_score.where(long_cond, 0.0).fillna(0.0)
        short_score_df[sym] = short_score.where(short_cond, 0.0).fillna(0.0)

        atr_df[sym] = atr_s.fillna(0.0)
        atr_pct = (atr_s / c.replace(0.0, np.nan)).clip(lower=0.0018, upper=0.06).fillna(0.015)
        sl_df[sym] = (atr_pct * params["sl_atr"]).clip(lower=0.0032, upper=0.09).fillna(0.02)
        tp_df[sym] = (atr_pct * params["tp_atr"]).clip(lower=0.0060, upper=0.22).fillna(0.04)

    entry_mask = entry_window_mask(idx)
    sqoff_mask = square_off_mask(idx)

    entries = pd.DataFrame(False, index=idx, columns=symbols)
    short_entries = pd.DataFrame(False, index=idx, columns=symbols)
    forced_exit = pd.DataFrame(False, index=idx, columns=symbols)

    cooldown = {sym: 0 for sym in symbols}
    col_id = {sym: i for i, sym in enumerate(symbols)}

    for i, ts in enumerate(idx):
        for sym in symbols:
            if cooldown[sym] > 0:
                cooldown[sym] -= 1

        if sqoff_mask.iat[i]:
            forced_exit.iloc[i, :] = True
            continue

        if not entry_mask.iat[i]:
            continue

        long_row = long_score_df.iloc[i]
        short_row = short_score_df.iloc[i]

        long_sym = long_row.idxmax() if len(long_row) else None
        short_sym = short_row.idxmax() if len(short_row) else None

        long_val = float(long_row.loc[long_sym]) if long_sym is not None else 0.0
        short_val = float(short_row.loc[short_sym]) if short_sym is not None else 0.0

        chosen_sym = ""
        chosen_side = ""
        chosen_score = 0.0

        if long_val >= short_val and long_val >= params["edge_min"] and long_sym and cooldown[long_sym] == 0:
            chosen_sym = long_sym
            chosen_side = "long"
            chosen_score = long_val
        elif short_val > long_val and short_val >= params["edge_min"] and short_sym and cooldown[short_sym] == 0:
            chosen_sym = short_sym
            chosen_side = "short"
            chosen_score = short_val

        if not chosen_sym:
            continue

        chosen_col = col_id[chosen_sym]
        if chosen_side == "long" and bool(long_raw.iat[i, chosen_col]):
            entries.iat[i, chosen_col] = True
        elif chosen_side == "short" and bool(short_raw.iat[i, chosen_col]):
            short_entries.iat[i, chosen_col] = True
        else:
            continue

        for sym in symbols:
            if sym != chosen_sym:
                forced_exit.iat[i, col_id[sym]] = True

        px = float(close_df.iat[i, chosen_col]) if np.isfinite(close_df.iat[i, chosen_col]) else 0.0
        atr_val = float(atr_df.iat[i, chosen_col]) if np.isfinite(atr_df.iat[i, chosen_col]) else 0.0
        if px > 0.0 and atr_val > 0.0:
            conviction = float(np.clip(chosen_score, 0.65, 2.0))
            risk_rupees = CAPITAL * RISK_PER_TRADE * float(risk_mult.iat[i]) * conviction
            stop_rupees = max(atr_val * params["sl_atr"], px * 0.0035)
            qty_risk = risk_rupees / stop_rupees
            qty_cap = (CAPITAL * MAX_POSITION_PCT) / px
            qty = float(np.floor(max(0.0, min(qty_risk, qty_cap))))
            size_df.iat[i, chosen_col] = qty

        cooldown[chosen_sym] = COOLDOWN_BARS

    exits = (long_exit_raw | forced_exit | sqoff_mask.values[:, None]).shift(1).fillna(False)
    short_exits = (short_exit_raw | forced_exit | sqoff_mask.values[:, None]).shift(1).fillna(False)

    entries = entries.shift(1).fillna(False)
    short_entries = short_entries.shift(1).fillna(False)
    size = size_df.shift(1).fillna(0.0)

    both = entries & short_entries
    if bool(both.any().any()):
        short_entries[both] = False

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
    if len(idx) < 160:
        raise ValueError("insufficient bars in requested slice")

    close_df, entries, exits, short_entries, short_exits, size_df, sl_df, tp_df = build_signal_matrices(
        data,
        nifty_df,
        idx,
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
    if m.total_trades < 15:
        return -1e9
    penalty_dd = max(0.0, m.max_drawdown_pct - 14.0) * 0.10
    return (m.profit_factor * 2.05) + (m.sharpe * 0.90) + (m.win_rate_pct * 0.012) + (m.avg_win_loss * 0.45) - penalty_dd


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 640:
        raise ValueError("not enough bars for walk-forward")

    split0 = int(len(idx) * TRAIN_RATIO)
    test_chunk = max(160, int((len(idx) - split0) / WALK_FORWARD_FOLDS))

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
            eff = {**DEFAULT_PARAMS, **combo}
            if eff["tp_atr"] <= eff["sl_atr"]:
                continue
            try:
                _, m, _, _, _ = run_backtest(data, nifty_df, eff, train_start, train_end)
            except Exception:
                continue
            s = score_metrics(m)
            if s > best_score:
                best_score = s
                best_params = eff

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

    rng = np.random.default_rng(2026041414)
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

        if dd > 0.42 or final_eq < 0.70:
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

    log("Running mandatory yfinance probe and dataset load...")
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
        if len(idx) >= 260:
            _, full_m, full_trades, _, full_per_symbol = run_backtest(data, nifty_df, DEFAULT_PARAMS, idx[0], idx[-1])
            agg = full_m
            all_trades = full_trades
            per_symbol = full_per_symbol
            fallback_note = "OOS folds produced no closed trades; metrics shown from full-sample smoke run."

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
    print("Threshold rationale    : mean-reversion deployment needs high hit-rate stability, bounded drawdown, and robust bootstrap survival")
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
