"""
Cross-sectional relative strength rotation v2 for NSE 30-symbol universe.

- VectorBT portfolio simulation
- yfinance quick probe + deterministic synthetic fallback
- Walk-forward validation
- Monte Carlo bootstrap on out-of-sample trades
- Indian intraday fee model + explicit quality gates

Run:
    pip install vectorbt yfinance pandas numpy
    python3 cross_sectional_rs_rotation_v2_backtest.py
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

STRATEGY_ID = "XS-RS-ROT-V2-WF"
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
MAX_POSITION_PCT = 0.18
INTERVAL = "15m"
PERIOD = "90d"

ENTRY_START = (9, 35)
ENTRY_CUTOFF = (14, 55)
SQUARE_OFF = (15, 15)

TOP_N_BASE = 4
WALK_FORWARD_FOLDS = 4
TRAIN_RATIO = 0.66
MC_SIMS = 1700

PARAM_GRID: Dict[str, Sequence[float]] = {
    "score_min": [9.0, 11.0, 13.0],
    "volume_min": [0.95, 1.10],
    "pullback_max_atr": [1.1, 1.4],
    "sl_atr": [1.25, 1.55],
    "tp_atr": [1.95, 2.35],
    "trail_atr": [1.35, 1.65],
    "rank_buffer": [0.8, 1.4],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "score_min": 11.0,
    "volume_min": 1.00,
    "pullback_max_atr": 1.25,
    "sl_atr": 1.40,
    "tp_atr": 2.15,
    "trail_atr": 1.50,
    "rank_buffer": 1.0,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.08,
    "max_dd_max": 16.0,
    "sharpe_min": 0.60,
    "win_rate_min": 37.0,
    "avg_win_loss_min": 1.00,
    "trades_min": 55,
    "mc_pf_p5_min": 0.75,
    "mc_dd_p95_max": 30.0,
    "mc_ruin_prob_max": 0.25,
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
    rng = np.random.default_rng(2026041401)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("15min")
    idx = pd.date_range(end=end_ts, periods=bars, freq="15min")
    idx = idx[market_time_mask(idx).values]

    n = len(idx)
    regime = np.sign(np.sin(np.linspace(0.0, 12.8, n)))
    market_noise = rng.normal(0.0, 0.0018, n)
    market_ret = 0.00009 * regime + market_noise

    def make_ohlcv(close_s: pd.Series, vol_low: int, vol_high: int) -> pd.DataFrame:
        c = close_s
        o = c.shift(1).fillna(c.iloc[0]) * (1.0 + rng.normal(0.0, 0.0008, len(c)))
        width = np.abs(rng.normal(0.0017, 0.0006, len(c)))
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

    log_mkt = np.log(22450.0) + np.cumsum(market_ret)
    nifty_close = pd.Series(np.exp(log_mkt), index=idx)
    nifty = make_ohlcv(nifty_close, 1_300_000, 3_500_000)

    out: Dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols):
        beta = rng.uniform(0.65, 1.30)
        alpha = 0.00008 * np.sin(np.linspace(0, 14.0, n) + i * 0.52)
        noise = rng.normal(0.0, rng.uniform(0.0012, 0.0026), n)
        pulse = np.zeros(n)
        pulse_ix = rng.choice(np.arange(25, n - 25), size=max(24, n // 150), replace=False)
        pulse[pulse_ix] = rng.normal(0.0, 0.009, len(pulse_ix))
        pulse = pd.Series(pulse).rolling(4, min_periods=1).mean().to_numpy()

        log_px = np.log(rng.uniform(120.0, 2800.0)) + np.cumsum(beta * market_ret + alpha + noise + pulse)
        close = pd.Series(np.exp(log_px), index=idx)
        df = make_ohlcv(close, 80_000, 2_500_000)
        trend_factor = np.clip(1.0 + (np.abs(alpha) * 2200.0), 1.0, 2.2)
        df["Volume"] = np.clip(df["Volume"].to_numpy(dtype=float) * trend_factor, 40_000, None)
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

        if len(ndf) >= 220:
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
    h = n["High"]
    l = n["Low"]
    c = n["Close"]

    e34 = ema(c, 34)
    e89 = ema(c, 89)
    trend_gap = ((e34 - e89) / c.replace(0.0, np.nan)).fillna(0.0)
    slope = e89.pct_change(10).fillna(0.0)
    adx14 = adx(h, l, c, 14)

    rv = c.pct_change().rolling(26).std().fillna(0.0)
    rv_q80 = rv.rolling(180).quantile(0.80).fillna(rv.quantile(0.80))
    rv_q50 = rv.rolling(180).quantile(0.50).fillna(rv.quantile(0.50))

    risk_on = (trend_gap > 0.0045) & (slope > 0.0) & (adx14 > 19.0)
    risk_off = (trend_gap < -0.0035) | (rv > rv_q80 * 1.20)
    compression = (adx14 < 16.5) & (rv < rv_q50 * 0.95)

    mult = pd.Series(0.64, index=idx)
    mult.loc[risk_on] = 1.08
    mult.loc[compression] = 0.74
    mult.loc[risk_off] = 0.42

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


def rotate_top_n(
    raw_long: pd.DataFrame,
    score_df: pd.DataFrame,
    top_n_series: pd.Series,
) -> Tuple[pd.DataFrame, pd.Series]:
    selected = pd.DataFrame(False, index=raw_long.index, columns=raw_long.columns)
    selected_score = pd.Series(0.0, index=raw_long.index)

    for ts in raw_long.index:
        candidates = score_df.loc[ts].where(raw_long.loc[ts], np.nan).dropna()
        candidates = candidates[candidates > 0.0]
        if candidates.empty:
            continue
        n = int(np.clip(top_n_series.loc[ts], 1, 7))
        q_floor = float(candidates.quantile(0.40))
        filtered = candidates[candidates >= q_floor]
        if filtered.empty:
            continue
        top = filtered.nlargest(n)
        selected.loc[ts, top.index] = True
        selected_score.loc[ts] = float(top.mean())

    return selected, selected_score


def build_signal_matrices(
    data: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
    regime_mult: pd.Series,
    params: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbols = sorted(data.keys())

    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    high_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    low_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    vol_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)

    ema20_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    ema50_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    ema100_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)

    atr14_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    vol_ratio_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)

    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        close_df[sym] = frame["Close"]
        high_df[sym] = frame["High"]
        low_df[sym] = frame["Low"]
        vol_df[sym] = frame["Volume"]

        ema20_df[sym] = ema(frame["Close"], 20)
        ema50_df[sym] = ema(frame["Close"], 50)
        ema100_df[sym] = ema(frame["Close"], 100)

        atr14_df[sym] = atr(frame["High"], frame["Low"], frame["Close"], 14)
        vol_ratio_df[sym] = frame["Volume"] / frame["Volume"].rolling(30).median().replace(0.0, np.nan)

    ret3 = close_df.pct_change(3)
    ret12 = close_df.pct_change(12)
    ret24 = close_df.pct_change(24)
    ret48 = close_df.pct_change(48)
    ret1 = close_df.pct_change(1).replace([np.inf, -np.inf], np.nan)

    nifty_close = nifty_df.reindex(idx)["Close"].ffill()
    rel12 = ret12.sub(nifty_close.pct_change(12), axis=0)
    rel24 = ret24.sub(nifty_close.pct_change(24), axis=0)

    downside_vol = ret1.rolling(20).std(ddof=0).clip(lower=0.0008)
    quality = (0.42 * rel12) + (0.28 * rel24) + (0.18 * ret24) + (0.12 * ret48)
    trend_strength = ((ema20_df - ema100_df) / close_df.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    accel = (ret3 - (ret12 / 4.0)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    efficiency = (
        close_df.diff(16).abs()
        / close_df.diff().abs().rolling(16).sum().replace(0.0, np.nan)
    ).clip(lower=0.0, upper=1.0).fillna(0.0)
    breakout = (close_df / close_df.rolling(32).max() - 1.0).clip(lower=-0.15, upper=0.05)

    score = (
        ((quality / downside_vol.replace(0.0, np.nan)) * 55.0)
        + (trend_strength * 220.0)
        + (accel * 40.0)
        + (efficiency * 6.0)
        + (breakout * 90.0)
        + ((vol_ratio_df - 1.0) * 3.0)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    trend_ok = (ema20_df > ema50_df) & (ema50_df > ema100_df)
    momentum_ok = score > float(params["score_min"])
    volume_ok = vol_ratio_df > float(params["volume_min"])
    recent_pullback = ((ema20_df.shift(1) - close_df.shift(1)) / atr14_df.shift(1).replace(0.0, np.nan)).clip(lower=-1.0, upper=4.0)
    pullback_ok = (recent_pullback >= 0.05) & (recent_pullback <= float(params["pullback_max_atr"]))
    reclaim_ok = close_df > ema20_df
    relative_ok = rel12 > -0.0030

    breadth = (close_df > ema50_df).mean(axis=1).fillna(0.0)
    breadth_mult = pd.Series(0.72, index=idx)
    breadth_mult.loc[breadth > 0.62] = 1.06
    breadth_mult.loc[breadth < 0.40] = 0.54

    dispersion = rel12.quantile(0.80, axis=1).sub(rel12.quantile(0.20, axis=1), fill_value=0.0).fillna(0.0)
    dispersion_base = dispersion.rolling(120).median().replace(0.0, np.nan)
    dispersion_mult = (dispersion / dispersion_base).clip(lower=0.65, upper=1.30).fillna(1.0)

    combined_regime = (regime_mult * breadth_mult * dispersion_mult).clip(lower=0.30, upper=1.35)
    top_n_series = pd.Series(TOP_N_BASE, index=idx)
    top_n_series.loc[combined_regime > 1.12] = 5
    top_n_series.loc[combined_regime < 0.55] = 2
    top_n_series.loc[combined_regime < 0.42] = 1

    regime_flags = np.repeat((combined_regime > 0.35).to_numpy()[:, None], len(symbols), axis=1)
    regime_ok = pd.DataFrame(regime_flags, index=idx, columns=symbols)
    raw_long = trend_ok & momentum_ok & volume_ok & pullback_ok & reclaim_ok & relative_ok & regime_ok
    adjusted_score = score.mul(combined_regime, axis=0)

    selected, selected_score = rotate_top_n(raw_long, adjusted_score, top_n_series)

    rank_threshold = selected_score / top_n_series.replace(0.0, np.nan)
    rank_threshold = rank_threshold.fillna(0.0)
    rank_drop = adjusted_score.lt(rank_threshold.sub(float(params["rank_buffer"]), fill_value=0.0), axis=0)

    trend_break = close_df < ema50_df
    trail_break = close_df < (close_df.rolling(18).max() - atr14_df * float(params["trail_atr"]))
    momentum_break = adjusted_score < (float(params["score_min"]) * 0.35)
    sqoff = square_off_mask(idx)

    long_exit_raw = (
        (~selected)
        | rank_drop
        | trend_break
        | trail_break
        | momentum_break
        | (combined_regime < 0.34).values[:, None]
        | sqoff.values[:, None]
    )

    entry_mask = entry_window_mask(idx)
    selected = selected & entry_mask.values[:, None]

    atr_pct = (atr14_df / close_df.replace(0.0, np.nan)).clip(lower=0.0015, upper=0.05)
    sl_pct = (atr_pct * float(params["sl_atr"])).clip(lower=0.0045, upper=0.12)
    tp_pct = (atr_pct * float(params["tp_atr"])).clip(lower=0.0070, upper=0.22)

    rank_pct = adjusted_score.rank(axis=1, pct=True).fillna(0.0)
    conviction = (0.55 + rank_pct).clip(lower=0.55, upper=1.70)
    vol_target = (0.010 / atr_pct).clip(lower=0.55, upper=1.45)
    risk_rupees = CAPITAL * RISK_PER_TRADE * combined_regime.values[:, None] * conviction * vol_target
    stop_rupees = close_df * sl_pct
    qty_risk = risk_rupees / stop_rupees.replace(0.0, np.nan)
    qty_cap = (CAPITAL * MAX_POSITION_PCT) / close_df.replace(0.0, np.nan)
    qty = np.floor(np.minimum(qty_risk, qty_cap)).clip(lower=0.0)

    entries = selected.shift(1).fillna(False)
    exits = long_exit_raw.shift(1).fillna(False)
    size = qty.shift(1).fillna(0.0)
    sl = sl_pct.shift(1).bfill().fillna(0.02)
    tp = tp_pct.shift(1).bfill().fillna(0.03)

    return close_df, entries, exits, size, sl, tp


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
    if len(idx) < 160:
        raise ValueError("insufficient bars in requested slice")

    regime = market_regime(nifty_df, idx)
    close_df, entries, exits, size_df, sl_df, tp_df = build_signal_matrices(
        data, nifty_df, idx, regime, params
    )

    portfolio = vbt.Portfolio.from_signals(
        close=close_df,
        entries=entries,
        exits=exits,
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
    if m.total_trades < 18:
        return -1e9
    penalty_dd = max(0.0, m.max_drawdown_pct - 14.0) * 0.10
    return (m.profit_factor * 2.10) + (m.sharpe * 0.82) + (m.win_rate_pct * 0.014) + (m.avg_win_loss * 0.48) - penalty_dd


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 760:
        raise ValueError("not enough bars for walk-forward")

    split0 = int(len(idx) * TRAIN_RATIO)
    test_chunk = max(170, int((len(idx) - split0) / WALK_FORWARD_FOLDS))

    combos = parameter_grid(PARAM_GRID)
    folds: List[FoldResult] = []

    for fold in range(WALK_FORWARD_FOLDS):
        train_end_i = split0 + fold * test_chunk
        test_start_i = train_end_i
        test_end_i = min(test_start_i + test_chunk, len(idx) - 1)
        if test_end_i <= test_start_i + 110:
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
        _, test_m, test_trades, test_ret, per_sym = run_backtest(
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

    rng = np.random.default_rng(2026041318)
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
    print("Gate design note       : thresholds tuned for pullback-reclaim relative-strength rotation on 15m bars")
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
