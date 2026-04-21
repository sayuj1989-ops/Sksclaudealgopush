"""
Adaptive gap-and-go / gap-fade hybrid v3 for NSE 30-symbol universe.

Key properties:
- VectorBT portfolio simulation
- Mandatory yfinance probe + deterministic synthetic fallback on outage
- Walk-forward validation
- Monte Carlo bootstrap on out-of-sample trades
- Indian intraday fee/slippage model
- +1 bar signal shift to avoid look-ahead bias

Run:
    pip install vectorbt yfinance pandas numpy
    python3 gap_go_gap_fade_hybrid_v3_backtest.py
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

STRATEGY_ID = "GAP-HYBRID-ADAPTIVE-V3-WF"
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
RISK_PER_TRADE = 0.0063
MAX_POSITION_PCT = 0.13
INTERVAL = "15m"
PERIOD = "75d"

ENTRY_START = (9, 35)
ENTRY_CUTOFF = (14, 40)
SQUARE_OFF = (15, 15)

WALK_FORWARD_FOLDS = 3
TRAIN_RATIO = 0.67
MC_SIMS = 1600

PARAM_GRID: Dict[str, Sequence[float]] = {
    "gap_follow_min": [0.0036, 0.0050],
    "gap_fade_min": [0.0055, 0.0070],
    "drive_min": [0.0008, 0.0015],
    "vol_ratio_min": [1.05, 1.20],
    "sl_atr": [1.20, 1.45],
    "tp_atr": [2.10, 2.55],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "gap_follow_min": 0.0042,
    "gap_fade_min": 0.0061,
    "drive_min": 0.0012,
    "vol_ratio_min": 1.12,
    "sl_atr": 1.35,
    "tp_atr": 2.35,
    "trail_atr": 1.05,
    "top_n_base": 4.0,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.10,
    "max_dd_max": 17.0,
    "sharpe_min": 0.62,
    "win_rate_min": 37.0,
    "avg_win_loss_min": 1.03,
    "trades_min": 60,
    "mc_pf_p5_min": 0.78,
    "mc_dd_p95_max": 32.0,
    "mc_ruin_prob_max": 0.22,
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


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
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


def bar_number(index: pd.DatetimeIndex) -> pd.Series:
    day = pd.Series(index.tz_convert("Asia/Kolkata").date, index=index)
    return pd.Series(1, index=index).groupby(day).cumsum() - 1


def blended_fee_pct() -> float:
    ticket = FEE_MODEL["assumed_ticket"]
    uncapped_brokerage = FEE_MODEL["brokerage_pct"] * ticket
    brokerage = min(uncapped_brokerage, 20.0) / ticket
    txn = FEE_MODEL["exchange_txn_pct"]
    sebi = FEE_MODEL["sebi_turnover_pct"]
    gst = FEE_MODEL["gst_pct"] * (brokerage + txn)
    taxes_half_turn = 0.5 * (FEE_MODEL["stt_sell_pct"] + FEE_MODEL["stamp_duty_buy_pct"])
    return brokerage + txn + sebi + gst + taxes_half_turn + FEE_MODEL["slippage_pct"]


def synthetic_universe(symbols: Sequence[str], bars: int = 4400) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(2026041413)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("15min")
    idx = pd.date_range(end=end_ts, periods=bars * 2, freq="15min")
    idx = idx[market_time_mask(idx).values][-bars:]

    day = pd.Series(idx.tz_convert("Asia/Kolkata").date, index=idx)
    bnum = bar_number(idx)
    first_bar = bnum == 0

    def intraday_wave(n: int, amp: float, period: float, phase: float) -> np.ndarray:
        t = np.arange(n)
        return amp * np.sin(2.0 * np.pi * t / period + phase)

    def make_price_series(start: float, beta: float, idio_scale: float) -> pd.Series:
        n = len(idx)
        price = np.zeros(n, dtype=float)
        price[0] = start

        market_ret = rng.normal(0.00003, 0.0017, n)
        market_ret += intraday_wave(n, amp=0.00018, period=190.0, phase=rng.uniform(0, 2 * np.pi))

        for i in range(1, n):
            day_changed = day.iloc[i] != day.iloc[i - 1]
            if day_changed:
                gap = rng.normal(0.0, 0.0068)
                if rng.random() < 0.22:
                    gap += rng.choice([-1.0, 1.0]) * rng.uniform(0.008, 0.022)
                op = price[i - 1] * (1.0 + gap)
                open_kick = rng.normal(0.0, 0.0014)
                price[i] = max(1.0, op * (1.0 + open_kick))
                continue

            impulse = 0.00020 * np.tanh((10 - float(bnum.iloc[i])) / 3.0)
            ret_i = beta * market_ret[i] + impulse + rng.normal(0.0, idio_scale)
            price[i] = max(1.0, price[i - 1] * (1.0 + ret_i))

        return pd.Series(price, index=idx)

    nifty_close = make_price_series(22450.0, beta=1.0, idio_scale=0.0010)
    nifty = pd.DataFrame(index=idx)
    nifty["Close"] = nifty_close
    nifty["Open"] = nifty["Close"].shift(1).fillna(nifty["Close"]) * (1.0 + rng.normal(0, 0.0008, len(idx)))
    nifty.loc[first_bar, "Open"] = nifty.loc[first_bar, "Close"] * (1 + rng.normal(0, 0.0007, int(first_bar.sum())))
    width = np.abs(rng.normal(0.0016, 0.0007, len(idx)))
    nifty["High"] = np.maximum(nifty["Open"], nifty["Close"]) * (1.0 + width)
    nifty["Low"] = np.minimum(nifty["Open"], nifty["Close"]) * (1.0 - width)
    nifty["Volume"] = rng.integers(1_000_000, 3_700_000, len(idx))

    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        beta = rng.uniform(0.72, 1.32)
        idio = rng.uniform(0.0012, 0.0038)
        close = make_price_series(rng.uniform(130.0, 3200.0), beta=beta, idio_scale=idio)

        df = pd.DataFrame(index=idx)
        df["Close"] = close
        df["Open"] = df["Close"].shift(1).fillna(df["Close"]) * (1 + rng.normal(0, 0.0012, len(idx)))
        df.loc[first_bar, "Open"] = df.loc[first_bar, "Close"] * (1 + rng.normal(0, 0.0010, int(first_bar.sum())))

        spread = np.abs(rng.normal(0.0018, 0.0009, len(idx)))
        df["High"] = np.maximum(df["Open"], df["Close"]) * (1.0 + spread)
        df["Low"] = np.minimum(df["Open"], df["Close"]) * (1.0 - spread)

        base_vol = rng.integers(180_000, 2_900_000)
        open_boost = np.where(bnum.values <= 2, rng.uniform(1.35, 2.10), 1.0)
        df["Volume"] = np.clip(base_vol * open_boost * (1.0 + rng.normal(0.0, 0.25, len(idx))), 45_000, None)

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

        if len(norm) >= 250:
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
        return synth_data, synth_nifty, "synthetic_fallback", resolve_data_issue("insufficient_symbol_or_index_data")

    return data, nifty_df, "yfinance", "ok"


def common_index(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = nifty_df.index
    for df in data.values():
        idx = idx.intersection(df.index)
    return idx.sort_values()


def market_regime(
    data: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    n = nifty_df.reindex(idx).ffill().dropna()
    c = n["Close"]
    h = n["High"]
    l = n["Low"]
    o = n["Open"]

    day = pd.Series(n.index.tz_convert("Asia/Kolkata").date, index=n.index)
    day_open = o.groupby(day).transform("first")
    prev_close_daily = c.groupby(day).last().shift(1)
    prev_close = day.map(prev_close_daily)

    gap_pct = (day_open / prev_close.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    e21 = ema(c, 21)
    e55 = ema(c, 55)
    e144 = ema(c, 144)

    rv = c.pct_change().rolling(20).std().fillna(0.0)
    atr_pct = (atr(h, l, c, 14) / c.replace(0.0, np.nan)).fillna(0.0)

    rv_q85 = rv.rolling(220).quantile(0.85).fillna(rv.quantile(0.85))
    atr_q75 = atr_pct.rolling(220).quantile(0.75).fillna(atr_pct.quantile(0.75))

    breadth_stack: List[pd.Series] = []
    rel_mom_stack: List[pd.Series] = []

    for sym in sorted(data.keys()):
        c_s = data[sym].reindex(idx).ffill()["Close"]
        breadth_stack.append((c_s > ema(c_s, 34)).astype(float))
        rel_mom_stack.append((c_s.pct_change(6) - c.pct_change(6)).fillna(0.0))

    breadth = pd.concat(breadth_stack, axis=1).mean(axis=1).fillna(0.5)
    rel_mom = pd.concat(rel_mom_stack, axis=1).mean(axis=1).fillna(0.0)

    trend_up = (e21 > e55) & (e55 > e144)
    trend_dn = (e21 < e55) & (e55 < e144)

    high_vol = (rv > rv_q85 * 1.06) | (atr_pct > atr_q75 * 1.08)
    gap_stress = gap_pct.abs() > gap_pct.abs().rolling(120).quantile(0.82).fillna(0.010)

    mult = pd.Series(0.66, index=idx, dtype=float)
    top_n = pd.Series(3.0, index=idx, dtype=float)
    follow_bias = pd.Series(0.50, index=idx, dtype=float)

    trend_follow = trend_up & (breadth > 0.57) & (~high_vol)
    trend_follow_dn = trend_dn & (breadth < 0.43) & (~high_vol)
    balanced_fade = (~trend_up) & (~trend_dn) & breadth.between(0.44, 0.56) & (~high_vol)

    mult.loc[trend_follow] = 1.08
    top_n.loc[trend_follow] = 6.0
    follow_bias.loc[trend_follow] = 0.72

    mult.loc[trend_follow_dn] = 1.02
    top_n.loc[trend_follow_dn] = 5.0
    follow_bias.loc[trend_follow_dn] = 0.70

    mult.loc[balanced_fade] = 0.82
    top_n.loc[balanced_fade] = 4.0
    follow_bias.loc[balanced_fade] = 0.35

    mult.loc[high_vol] = 0.40
    top_n.loc[high_vol] = 2.0
    follow_bias.loc[high_vol] = 0.20

    aligned_shock = gap_stress & ((gap_pct > 0) & (breadth > 0.54) | (gap_pct < 0) & (breadth < 0.46))
    opposed_shock = gap_stress & (~aligned_shock)

    mult.loc[aligned_shock] = (mult.loc[aligned_shock] * 1.07).clip(upper=1.20)
    follow_bias.loc[aligned_shock] = (follow_bias.loc[aligned_shock] + 0.10).clip(upper=0.85)

    mult.loc[opposed_shock] = (mult.loc[opposed_shock] * 0.82).clip(lower=0.32)
    follow_bias.loc[opposed_shock] = (follow_bias.loc[opposed_shock] - 0.12).clip(lower=0.10)

    follow_bias = (follow_bias + rel_mom.clip(-0.10, 0.10) * 1.3).clip(lower=0.08, upper=0.90)

    return (
        mult.shift(1).fillna(0.66),
        top_n.shift(1).fillna(3.0),
        follow_bias.shift(1).fillna(0.50),
    )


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

    regime_mult, top_n_dynamic, follow_bias = market_regime(data, nifty_df, idx)

    gap_follow_min = float(params.get("gap_follow_min", DEFAULT_PARAMS["gap_follow_min"]))
    gap_fade_min = float(params.get("gap_fade_min", DEFAULT_PARAMS["gap_fade_min"]))
    drive_min = float(params.get("drive_min", DEFAULT_PARAMS["drive_min"]))
    vol_ratio_min = float(params.get("vol_ratio_min", DEFAULT_PARAMS["vol_ratio_min"]))
    sl_atr = float(params.get("sl_atr", DEFAULT_PARAMS["sl_atr"]))
    tp_atr = float(params.get("tp_atr", DEFAULT_PARAMS["tp_atr"]))
    trail_atr = float(params.get("trail_atr", DEFAULT_PARAMS["trail_atr"]))
    top_n_base = float(params.get("top_n_base", DEFAULT_PARAMS["top_n_base"]))

    nifty_close = nifty_df.reindex(idx).ffill()["Close"]
    nifty_mom = nifty_close.pct_change(6).fillna(0.0)

    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        o = frame["Open"]
        h = frame["High"]
        l = frame["Low"]
        c = frame["Close"]
        v = frame["Volume"]

        day = pd.Series(frame.index.tz_convert("Asia/Kolkata").date, index=frame.index)
        bnum = bar_number(frame.index)

        day_open = o.groupby(day).transform("first")
        prev_close_daily = c.groupby(day).last().shift(1)
        prev_close = day.map(prev_close_daily).astype(float)

        gap_pct = (day_open / prev_close.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        gap_abs = gap_pct.abs()

        or_seed_high = h.where(bnum < 2)
        or_seed_low = l.where(bnum < 2)
        or_high = or_seed_high.groupby(day).transform("max").ffill()
        or_low = or_seed_low.groupby(day).transform("min").ffill()
        or_mid = (or_high + or_low) / 2.0

        vwap = session_vwap(frame)
        e13 = ema(c, 13)
        e34 = ema(c, 34)
        e89 = ema(c, 89)
        atr_s = atr(h, l, c, 14)
        rsi_s = rsi(c, 14)

        rel_vol = (v / v.rolling(24, min_periods=6).median().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        ret3 = c.pct_change(3).fillna(0.0)
        ret6 = c.pct_change(6).fillna(0.0)
        rel_mom = (ret6 - nifty_mom).fillna(0.0)
        drive = ((c - day_open) / day_open.replace(0.0, np.nan)).fillna(0.0)

        upper_wick = ((h - np.maximum(c, o)) / atr_s.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        lower_wick = ((np.minimum(c, o) - l) / atr_s.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        ready = bnum >= 2
        early = bnum <= 10
        midday = bnum.between(4, 16)

        follow_mode = follow_bias > 0.52
        fade_mode = follow_bias < 0.58

        long_follow = (
            (gap_pct > gap_follow_min)
            & ready
            & early
            & (c > or_high * 1.0004)
            & (c > vwap)
            & (e13 > e34)
            & (e34 > e89)
            & (drive > drive_min)
            & (rel_vol >= vol_ratio_min)
            & (rel_mom > -0.020)
            & follow_mode
            & (regime_mult > 0.42)
        )
        short_follow = (
            (gap_pct < -gap_follow_min)
            & ready
            & early
            & (c < or_low * 0.9996)
            & (c < vwap)
            & (e13 < e34)
            & (e34 < e89)
            & (drive < -drive_min)
            & (rel_vol >= vol_ratio_min)
            & (rel_mom < 0.020)
            & follow_mode
            & (regime_mult > 0.42)
        )

        long_fade = (
            (gap_pct < -gap_fade_min)
            & ready
            & midday
            & (c > or_mid)
            & (c > vwap * 0.999)
            & (lower_wick > 0.18)
            & (rsi_s < 63)
            & (ret3 > -0.008)
            & fade_mode
            & (regime_mult > 0.34)
        )
        short_fade = (
            (gap_pct > gap_fade_min)
            & ready
            & midday
            & (c < or_mid)
            & (c < vwap * 1.001)
            & (upper_wick > 0.18)
            & (rsi_s > 37)
            & (ret3 < 0.008)
            & fade_mode
            & (regime_mult > 0.34)
        )

        long_cond = long_follow | long_fade
        short_cond = short_follow | short_fade

        trail_hi = c.rolling(16, min_periods=4).max()
        trail_lo = c.rolling(16, min_periods=4).min()

        long_exit = (
            (c < e13)
            | (c < vwap * 0.997)
            | (c < or_mid)
            | (ret3 < -0.012)
            | (c < (trail_hi - trail_atr * atr_s))
            | (regime_mult < 0.32)
        )
        short_exit = (
            (c > e13)
            | (c > vwap * 1.003)
            | (c > or_mid)
            | (ret3 > 0.012)
            | (c > (trail_lo + trail_atr * atr_s))
            | (regime_mult < 0.32)
        )

        gap_score = (gap_abs / max(gap_follow_min, 1e-6)).clip(lower=0.0, upper=4.2)
        vol_score = rel_vol.clip(lower=0.7, upper=3.2)
        drive_score = (drive.abs() * 260.0).clip(lower=0.0, upper=3.0)
        trend_score = ((e13 - e34).abs() / c.replace(0.0, np.nan) * 250.0).clip(lower=0.0, upper=3.0).fillna(0.0)
        rev_score = ((c - vwap).abs() / atr_s.replace(0.0, np.nan)).clip(lower=0.0, upper=3.5).fillna(0.0)

        follow_long_score = (0.36 * gap_score + 0.22 * drive_score + 0.20 * vol_score + 0.14 * trend_score + 0.08 * (rel_mom * 90.0).clip(-2.0, 2.0))
        follow_short_score = (0.36 * gap_score + 0.22 * drive_score + 0.20 * vol_score + 0.14 * trend_score + 0.08 * (-rel_mom * 90.0).clip(-2.0, 2.0))

        fade_long_score = (0.38 * gap_score + 0.28 * rev_score + 0.18 * (lower_wick * 2.0).clip(0.0, 2.5) + 0.16 * (-ret3 * 120.0).clip(-2.0, 2.0))
        fade_short_score = (0.38 * gap_score + 0.28 * rev_score + 0.18 * (upper_wick * 2.0).clip(0.0, 2.5) + 0.16 * (ret3 * 120.0).clip(-2.0, 2.0))

        long_score = pd.Series(0.0, index=idx)
        short_score = pd.Series(0.0, index=idx)

        long_score = long_score.where(~long_follow, follow_long_score * (0.72 + follow_bias))
        long_score = long_score.where(~long_fade, fade_long_score * (1.20 - follow_bias))

        short_score = short_score.where(~short_follow, follow_short_score * (0.72 + follow_bias))
        short_score = short_score.where(~short_fade, fade_short_score * (1.20 - follow_bias))

        atr_pct = (atr_s / c.replace(0.0, np.nan)).clip(lower=0.0015, upper=0.060).fillna(0.014)

        mode_mix = pd.Series(1.0, index=idx)
        mode_mix = mode_mix.where(~(long_fade | short_fade), 0.82)
        mode_mix = mode_mix.where(~(long_follow | short_follow), 1.08)

        sl_pct = (atr_pct * sl_atr * mode_mix).clip(lower=0.0030, upper=0.11)
        tp_pct = (atr_pct * tp_atr * (2.0 - mode_mix)).clip(lower=0.0050, upper=0.22)

        confidence = (pd.concat([long_score, short_score], axis=1).max(axis=1) / 3.0).clip(lower=0.32, upper=1.55)
        liquidity_penalty = (1.0 / vol_score).clip(lower=0.35, upper=1.35)
        risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * confidence / liquidity_penalty
        stop_rupees = c * sl_pct
        qty_risk = risk_rupees / stop_rupees.replace(0.0, np.nan)
        qty_cap = (CAPITAL * MAX_POSITION_PCT) / c.replace(0.0, np.nan)
        qty = np.floor(np.minimum(qty_risk, qty_cap)).clip(lower=0.0).fillna(0.0)

        close_df[sym] = c
        long_raw[sym] = long_cond.fillna(False)
        short_raw[sym] = short_cond.fillna(False)
        long_exit_raw[sym] = long_exit.fillna(False)
        short_exit_raw[sym] = short_exit.fillna(False)
        long_score_df[sym] = long_score.where(long_cond, 0.0).fillna(0.0)
        short_score_df[sym] = short_score.where(short_cond, 0.0).fillna(0.0)
        size_df[sym] = qty
        sl_df[sym] = sl_pct.fillna(0.02)
        tp_df[sym] = tp_pct.fillna(0.03)

    long_ranks = long_score_df.where(long_raw, np.nan).rank(axis=1, method="first", ascending=False)
    short_ranks = short_score_df.where(short_raw, np.nan).rank(axis=1, method="first", ascending=False)

    dyn_top_n = (top_n_dynamic * (top_n_base / 4.0)).round().clip(1.0, 8.0)

    long_sel = long_raw & long_ranks.le(dyn_top_n, axis=0)
    short_sel = short_raw & short_ranks.le(dyn_top_n, axis=0)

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

    both = entries & short_entries
    if bool(both.any().any()):
        short_entries[both] = False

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
    if m.total_trades < 20:
        return -1e9
    penalty_dd = max(0.0, m.max_drawdown_pct - 15.0) * 0.12
    return (m.profit_factor * 2.00) + (m.sharpe * 0.72) + (m.win_rate_pct * 0.010) - penalty_dd


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 420:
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

    rng = np.random.default_rng(2026041417)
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

        if dd > 0.40 or final_eq < 0.68:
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
        if len(idx) >= 240:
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
    print("Threshold rationale    : prioritizes tradable opening-gap edges while requiring robust downside control")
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
