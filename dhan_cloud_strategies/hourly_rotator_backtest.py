"""
hourly_rotator_backtest.py

VectorBT walk-forward + Monte Carlo backtest for a dynamic hourly symbol-rotation
strategy on NSE equities.

Run:
    pip install vectorbt yfinance pandas numpy
    python3 hourly_rotator_backtest.py
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

try:
    import vectorbt as vbt
except Exception as exc:  # pragma: no cover
    vbt = None
    _VBT_IMPORT_ERROR = exc
else:
    _VBT_IMPORT_ERROR = None

warnings.filterwarnings("ignore")

STRATEGY_ID = "HOURLY-ROTATOR"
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
MAX_CONCURRENT = 5
TRADE_TOP_N = 3
ROTATION_TRACK_N = 5
RISK_PER_TRADE_PCT = 0.01
MAX_POSITION_PCT = 0.20
MIN_SL_PCT = 0.003
PROBATION_MODE = True
PROBATION_DAYS = 30
PROBATION_FACTOR = 0.10

ENTRY_START = (9, 30)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF = (15, 15)

N_FOLDS = 5
TRAIN_RATIO = 0.70
MC_SIMS = 1000
CORR_THRESHOLD = 0.70

# <= 6 tunables (anti-overfitting guard)
PARAM_GRID: Dict[str, Sequence[float]] = {
    "ema_fast": [5, 9, 13],
    "ema_mid": [15, 21, 30],
    "ema_slow": [45, 55, 89],
    "atr_sl_mult": [1.0, 1.5, 2.0],
    "atr_tp_mult": [2.0, 2.5, 3.0],
    "adx_threshold": [15, 20, 25],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "ema_fast": 9,
    "ema_mid": 21,
    "ema_slow": 55,
    "atr_sl_mult": 1.5,
    "atr_tp_mult": 2.5,
    "adx_threshold": 20,
}

GATES = {
    "pf_per_fold_min": 2.0,
    "dd_per_fold_max": 6.0,
    "total_oos_trades_min": 80,
    "sharpe_oos_avg_min": 1.5,
    "win_rate_min": 45.0,
    "avg_win_loss_ratio_min": 1.5,
    "max_consec_losses_max": 7,
    "mc_pf_5th_min": 1.5,
    "mc_dd_95th_max": 10.0,
    "param_count_max": 6,
}

FEES: Dict[str, float] = {
    "brokerage_pct": 0.0003,
    "brokerage_flat": 20.0,
    "stt_sell_pct": 0.00025,
    "exchange_txn_pct": 0.0000345,
    "sebi_turnover_pct": 0.000001,
    "gst_pct": 0.18,
    "stamp_duty_buy_pct": 0.00003,
    "slippage_pct": 0.0002,
}


@dataclass
class StrategyMetrics:
    profit_factor: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe: float
    sortino: float
    calmar: float
    win_rate_pct: float
    avg_win_loss_ratio: float
    max_consecutive_losses: int
    recovery_factor: float
    expectancy: float
    total_trades: int
    avg_holding_hours: float
    profit_per_trade: float
    var_95: float
    var_99: float
    cvar_95: float
    ulcer_index: float
    tail_ratio: float


@dataclass
class BacktestRun:
    portfolio: Any
    metrics: StrategyMetrics
    trades: pd.DataFrame
    returns: pd.Series
    rotation_history: Dict[str, List[str]]
    per_symbol: pd.DataFrame


@dataclass
class FoldResult:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    best_params: Dict[str, float]
    boundary_hit: bool
    test_run: BacktestRun


def log(msg: str) -> None:
    ts = dt.datetime.now(tz=IST).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{STRATEGY_ID}] {ts} {msg}")


def now_ist() -> dt.datetime:
    return dt.datetime.now(tz=IST)


def _ensure_ist_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
    else:
        out.index = out.index.tz_convert("Asia/Kolkata")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


# -----------------------------------------------------------------------------
# Inline indicators (no pandas_ta / ta-lib)
# -----------------------------------------------------------------------------

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def macd_hist(series: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.Series:
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, sig)
    return macd_line - signal_line


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    )
    tr = atr(high, low, close, period)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / tr.replace(0.0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / tr.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)


def bollinger(series: pd.Series, period: int = 20, std_mult: float = 2.0) -> Tuple[pd.Series, pd.Series]:
    mid = sma(series, period)
    std = series.rolling(period).std(ddof=0)
    return mid + std_mult * std, mid - std_mult * std


def kaufman_ama(series: pd.Series, er_period: int = 10, fast_sc: int = 2, slow_sc: int = 30) -> pd.Series:
    """Adaptive MA for better trend-vs-chop response.

    Faster in directional moves, slower in noise.
    """
    s = series.astype(float)
    direction = s.diff(er_period).abs()
    volatility = s.diff().abs().rolling(er_period).sum().replace(0.0, np.nan)
    er = (direction / volatility).fillna(0.0)

    fast = 2.0 / (fast_sc + 1.0)
    slow = 2.0 / (slow_sc + 1.0)
    sc = (er * (fast - slow) + slow) ** 2

    ama = pd.Series(index=s.index, dtype=float)
    ama.iloc[0] = s.iloc[0]
    for i in range(1, len(s)):
        ama.iloc[i] = ama.iloc[i - 1] + sc.iloc[i] * (s.iloc[i] - ama.iloc[i - 1])
    return ama


def compute_vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    tp = (high + low + close) / 3.0
    vol = volume.replace(0.0, np.nan).fillna(1.0)
    return (tp * vol).cumsum() / vol.cumsum()


def chandelier_exit(
    high: pd.Series,
    low: pd.Series,
    atr_val: pd.Series,
    period: int = 22,
    mult: float = 3.0,
) -> Tuple[pd.Series, pd.Series]:
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    long_stop = highest - mult * atr_val
    short_stop = lowest + mult * atr_val
    return long_stop, short_stop


def volume_confirmation(volume: pd.Series, sma_volume_20: pd.Series) -> Tuple[pd.Series, pd.Series]:
    vol_ratio = volume / sma_volume_20.replace(0.0, np.nan)
    size_factor = pd.Series(1.0, index=volume.index)
    size_factor = size_factor.mask(vol_ratio < 0.8, 0.0)
    size_factor = size_factor.mask((vol_ratio >= 1.2) & (vol_ratio <= 2.0), 1.5)
    tighten_stop = (vol_ratio > 2.0).fillna(False)
    return size_factor.fillna(0.0), tighten_stop


def equity_curve_filter(recent_pnl: pd.Series, lookback: int = 20) -> pd.Series:
    curve = recent_pnl.cumsum()
    curve_sma = curve.rolling(lookback).mean()
    return pd.Series(np.where(curve < curve_sma, 0.5, 1.0), index=recent_pnl.index).fillna(1.0)


# -----------------------------------------------------------------------------
# Trading helpers
# -----------------------------------------------------------------------------

def position_size(
    capital: float,
    entry_price: float,
    atr_value: float,
    num_positions: int,
    risk_per_trade_pct: float = RISK_PER_TRADE_PCT,
    max_position_pct: float = MAX_POSITION_PCT,
) -> float:
    """Sizing balances risk and capital concentration.

    Why these defaults:
    - 1% risk/trade keeps single-trade damage bounded.
    - 20% cap avoids concentration when only a few names qualify.
    - 30 bps minimum stop avoids micro-stop noise on low ATR bars.
    """
    if entry_price <= 0 or atr_value <= 0 or num_positions <= 0:
        return 0.0
    risk_per_trade = capital * risk_per_trade_pct
    max_position = min(capital / num_positions, capital * max_position_pct)
    sl_distance = max(1.5 * atr_value, entry_price * MIN_SL_PCT)
    qty_by_risk = risk_per_trade / sl_distance
    qty_by_capital = max_position / entry_price
    return float(max(min(qty_by_risk, qty_by_capital), 0.0))


def total_cost(qty: float, price: float, side: str) -> float:
    if qty <= 0 or price <= 0:
        return 0.0
    turnover = qty * price
    brokerage = max(turnover * FEES["brokerage_pct"], FEES["brokerage_flat"])
    stt = turnover * FEES["stt_sell_pct"] if side.upper() == "SELL" else 0.0
    exchange = turnover * FEES["exchange_txn_pct"]
    sebi = turnover * FEES["sebi_turnover_pct"]
    gst = (brokerage + exchange) * FEES["gst_pct"]
    stamp = turnover * FEES["stamp_duty_buy_pct"] if side.upper() == "BUY" else 0.0
    slippage = turnover * FEES["slippage_pct"]
    return brokerage + stt + exchange + sebi + gst + stamp + slippage


def effective_fee_pct(qty: pd.Series, price: pd.Series) -> pd.Series:
    turnover = qty * price
    buy_cost = [total_cost(float(q), float(p), "BUY") for q, p in zip(qty.values, price.values)]
    sell_cost = [total_cost(float(q), float(p), "SELL") for q, p in zip(qty.values, price.values)]
    avg_cost = (np.array(buy_cost) + np.array(sell_cost)) / 2.0
    pct = np.where(turnover.values > 0, avg_cost / turnover.values, 0.0)
    return pd.Series(pct, index=qty.index).fillna(0.0)


def _time_hhmm(ts: pd.Timestamp) -> Tuple[int, int]:
    t = ts.tz_convert("Asia/Kolkata") if ts.tzinfo else ts
    return t.hour, t.minute


def in_entry_window(ts: pd.Timestamp) -> bool:
    hhmm = _time_hhmm(ts)
    return ENTRY_START <= hhmm <= ENTRY_CUTOFF


def is_square_off_bar(ts: pd.Timestamp) -> bool:
    return _time_hhmm(ts) >= SQUARE_OFF


# -----------------------------------------------------------------------------
# Data fetch
# -----------------------------------------------------------------------------

def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    expected = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in expected if c not in out.columns]
    if missing:
        return pd.DataFrame()
    out = out[expected].dropna()
    if out.empty:
        return out
    out = _ensure_ist_index(out)
    return out


def fetch_symbol(symbol: str, period: str, interval: str) -> pd.DataFrame:
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            raw = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
            df = _normalize_ohlcv(raw)
            if len(df) >= 120:
                return df
            log(f"[DATA] {symbol} insufficient bars ({len(df)}) on attempt {attempt + 1}")
        except Exception as exc:  # pragma: no cover
            last_err = exc
            log(f"[DATA] {symbol} fetch error attempt {attempt + 1}: {exc}")
    if last_err is not None:
        log(f"[DATA] {symbol} skipped after retry due to: {last_err}")
    return pd.DataFrame()


def fetch_universe(symbols: Sequence[str], period: str = "2y", interval: str = "1h") -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}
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
    except Exception as exc:  # pragma: no cover
        log(f"[DATA] bulk download failed: {exc}")
        raw = pd.DataFrame()

    for sym in symbols:
        df = pd.DataFrame()
        if not raw.empty:
            base = sym.replace(".NS", "")
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if sym in raw.columns.get_level_values(0):
                        df = raw[sym]
                    elif base in raw.columns.get_level_values(0):
                        df = raw[base]
                else:
                    # single symbol fallback shape
                    df = raw
            except Exception:
                df = pd.DataFrame()

        df = _normalize_ohlcv(df) if not df.empty else pd.DataFrame()
        if len(df) < 120:
            df = fetch_symbol(sym, period=period, interval=interval)

        if len(df) >= 120:
            result[sym] = df
        else:
            log(f"[DATA] {sym} skipped (insufficient data)")

    return result


# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------

def detect_regime(nifty_df: pd.DataFrame) -> pd.DataFrame:
    """NIFTY50 regime proxy for risk scaling and directional bias."""
    if nifty_df is None or nifty_df.empty or any(col not in nifty_df.columns for col in ["Close", "High", "Low"]):
        return pd.DataFrame(columns=["regime", "size_factor", "prefer_long", "prefer_short"])

    out = pd.DataFrame(index=nifty_df.index)
    c = nifty_df["Close"]
    h = nifty_df["High"]
    l = nifty_df["Low"]

    ema21 = ema(c, 21)
    ema55 = ema(c, 55)
    adx14 = adx(h, l, c, 14)
    atr14 = atr(h, l, c, 14)

    norm_atr = atr14 / c.replace(0.0, np.nan)
    avg_norm_atr20 = norm_atr.rolling(20).mean()

    volatile = norm_atr > (2.0 * avg_norm_atr20)
    trending_up = (ema21 > ema55) & (adx14 > 25)
    trending_down = (ema21 < ema55) & (adx14 > 25)
    ranging = adx14 < 20

    regime = pd.Series("RANGING", index=out.index)
    regime = regime.mask(volatile, "VOLATILE")
    regime = regime.mask(trending_up & ~volatile, "TRENDING_UP")
    regime = regime.mask(trending_down & ~volatile, "TRENDING_DOWN")
    regime = regime.mask(ranging & ~volatile, "RANGING")

    size_factor = pd.Series(0.5, index=out.index)
    size_factor = size_factor.mask(regime.isin(["TRENDING_UP", "TRENDING_DOWN"]), 1.0)
    size_factor = size_factor.mask(regime == "VOLATILE", 0.25)

    out["regime"] = regime
    out["size_factor"] = size_factor
    out["prefer_long"] = (regime == "TRENDING_UP").astype(int)
    out["prefer_short"] = (regime == "TRENDING_DOWN").astype(int)
    return out


def opening_range_context(df: pd.DataFrame, or_bars: int = 2) -> pd.Series:
    """Opening-range directional context for intraday sizing/filtering."""
    out = pd.Series(0, index=df.index, dtype=int)
    vol_sma20 = sma(df["Volume"], 20)

    local_dates = df.index.tz_convert("Asia/Kolkata").date
    date_series = pd.Series(local_dates, index=df.index)

    for day in pd.unique(local_dates):
        idx = date_series[date_series == day].index
        if len(idx) <= or_bars:
            continue
        or_idx = idx[:or_bars]
        day_idx = idx[or_bars:]
        or_high = float(df.loc[or_idx, "High"].max())
        or_low = float(df.loc[or_idx, "Low"].min())

        close_day = df.loc[day_idx, "Close"]
        vol_day = df.loc[day_idx, "Volume"]
        vol_ref = vol_sma20.loc[day_idx].replace(0.0, np.nan)
        vol_ok = (vol_day / vol_ref) > 1.0

        out.loc[day_idx] = np.where(
            (close_day > or_high) & vol_ok,
            1,
            np.where((close_day < or_low) & vol_ok, -1, 0),
        )

    return out


def multi_tf_signal(hourly_df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Daily trend gives bias; hourly pullback provides timing."""
    close_h = hourly_df["Close"]
    rsi_h = rsi(close_h, 14)

    close_d = close_h.resample("1D").last().dropna()
    daily_up = (ema(close_d, 21) > ema(close_d, 55)).reindex(close_h.index, method="ffill").fillna(False)

    long_pullback = (rsi_h.shift(1) < 40) & (rsi_h > 45)
    short_pullback = (rsi_h.shift(1) > 60) & (rsi_h < 55)

    long_filter = daily_up & long_pullback
    short_filter = (~daily_up) & short_pullback
    return long_filter.fillna(False), short_filter.fillna(False)


def build_symbol_features(df: pd.DataFrame, params: Dict[str, float], regime_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["Close"]
    h = out["High"]
    l = out["Low"]
    v = out["Volume"]

    ef = int(params["ema_fast"])
    em = int(params["ema_mid"])
    es = int(params["ema_slow"])
    adx_th = float(params["adx_threshold"])

    out["ema_fast"] = ema(c, ef)
    out["ema_mid"] = ema(c, em)
    out["ema_slow"] = ema(c, es)

    # AMA overlays adapt during chop and trend; used as secondary confirmation
    out["ama_fast"] = kaufman_ama(c, er_period=10, fast_sc=2, slow_sc=20)
    out["ama_slow"] = kaufman_ama(c, er_period=10, fast_sc=2, slow_sc=40)

    out["rsi"] = rsi(c, 14)
    out["macd_hist"] = macd_hist(c)
    out["atr"] = atr(h, l, c, 14)
    out["adx"] = adx(h, l, c, 14)
    out["vwap"] = compute_vwap(h, l, c, v)
    out["bb_upper"], out["bb_lower"] = bollinger(c, 20, 2.0)
    out["vol_sma20"] = sma(v, 20)
    out["vol_ratio"] = (v / out["vol_sma20"].replace(0.0, np.nan)).fillna(0.0)

    out["mom_3"] = (c - c.shift(3)) / c.shift(3)
    out["norm_atr"] = out["atr"] / c.replace(0.0, np.nan)
    out["rsi_dist_50"] = (out["rsi"] - 50.0).abs() / 50.0

    # Composite score (recomputed each hour)
    out["score"] = (
        0.30 * out["mom_3"].abs().fillna(0.0)
        + 0.25 * out["norm_atr"].fillna(0.0)
        + 0.20 * (out["vol_ratio"].clip(0.0, 5.0) / 5.0).fillna(0.0)
        + 0.15 * out["rsi_dist_50"].fillna(0.0)
        + 0.10 * (out["adx"].clip(0.0, 60.0) / 60.0).fillna(0.0)
    )

    long_tf, short_tf = multi_tf_signal(out)
    out["mtf_long"] = long_tf
    out["mtf_short"] = short_tf

    out["or_bias"] = opening_range_context(out, or_bars=2)

    # Regime aligned to symbol bars
    regime_aligned = regime_df.reindex(out.index, method="ffill")
    out["regime"] = regime_aligned["regime"].fillna("RANGING")
    out["regime_size"] = regime_aligned["size_factor"].fillna(0.5)

    out["adx_threshold"] = adx_th

    size_factor, tighten_stop = volume_confirmation(out["Volume"], out["vol_sma20"])
    out["vol_size_factor"] = size_factor
    out["tighten_stop"] = tighten_stop.astype(bool)

    # Meta-strategy sizing: reduce when local signal proxy is underperforming
    trend_proxy = np.where(
        out["ema_fast"] > out["ema_mid"],
        1.0,
        np.where(out["ema_fast"] < out["ema_mid"], -1.0, 0.0),
    )
    recent_pnl_proxy = pd.Series(trend_proxy, index=out.index).shift(1).fillna(0.0) * c.pct_change().fillna(0.0)
    out["equity_size"] = equity_curve_filter(recent_pnl_proxy, lookback=20)

    # Probation sizing for first month
    if PROBATION_MODE and len(out) > 0:
        cutoff = out.index.min() + pd.Timedelta(days=PROBATION_DAYS)
        out["probation_factor"] = np.where(out.index <= cutoff, PROBATION_FACTOR, 1.0)
    else:
        out["probation_factor"] = 1.0

    out = out.dropna(subset=["ema_fast", "ema_mid", "ema_slow", "rsi", "macd_hist", "atr", "adx", "vwap"])
    return out


# -----------------------------------------------------------------------------
# Rotation + signal construction
# -----------------------------------------------------------------------------

def _rolling_corr_ok(
    returns_wide: pd.DataFrame,
    idx_loc: int,
    candidate: str,
    selected: List[str],
    threshold: float,
) -> bool:
    if not selected:
        return True
    left = max(0, idx_loc - 60)
    window = returns_wide.iloc[left:idx_loc]
    if len(window) < 20:
        return True

    for sym in selected:
        if candidate not in window.columns or sym not in window.columns:
            continue
        pair = window[[candidate, sym]].dropna()
        if len(pair) < 20:
            continue
        corr = pair[candidate].corr(pair[sym])
        if pd.notna(corr) and abs(float(corr)) > threshold:
            return False
    return True


def build_rotation_masks(
    features: Dict[str, pd.DataFrame],
    top_n: int = TRADE_TOP_N,
    track_n: int = ROTATION_TRACK_N,
    corr_threshold: float = CORR_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, List[str]]]:
    idx = sorted(set().union(*[df.index for df in features.values()]))
    index = pd.DatetimeIndex(idx)
    symbols = sorted(features.keys())

    scores = pd.DataFrame(index=index, columns=symbols, dtype=float)
    closes = pd.DataFrame(index=index, columns=symbols, dtype=float)

    for sym, df in features.items():
        scores.loc[df.index, sym] = df["score"].astype(float)
        closes.loc[df.index, sym] = df["Close"].astype(float)

    returns_wide = closes.pct_change()

    top_n_mask = pd.DataFrame(False, index=index, columns=symbols)
    top_track_mask = pd.DataFrame(False, index=index, columns=symbols)
    history: Dict[str, List[str]] = {}

    for i, ts in enumerate(index):
        row = scores.loc[ts].dropna().sort_values(ascending=False)
        if row.empty:
            history[ts.isoformat()] = []
            continue

        ranked = list(row.index)
        tracked = ranked[:track_n]
        for sym in tracked:
            top_track_mask.at[ts, sym] = True

        selected: List[str] = []
        for sym in ranked[:track_n]:
            if len(selected) >= top_n:
                break
            if _rolling_corr_ok(returns_wide, i, sym, selected, corr_threshold):
                selected.append(sym)

        if len(selected) < top_n:
            for sym in ranked[:track_n]:
                if sym not in selected:
                    selected.append(sym)
                if len(selected) >= top_n:
                    break

        for sym in selected:
            top_n_mask.at[ts, sym] = True
        history[ts.isoformat()] = selected

    return top_n_mask, top_track_mask, history


def _condition_counts(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    adx_threshold = df["adx_threshold"].astype(float)

    ema_long = (df["ema_fast"] > df["ema_mid"]) & (df["ema_mid"] > df["ema_slow"])
    ema_short = (df["ema_fast"] < df["ema_mid"]) & (df["ema_mid"] < df["ema_slow"])

    # AMA agreement keeps signals adaptive in choppy tapes.
    ama_long = df["ama_fast"] > df["ama_slow"]
    ama_short = df["ama_fast"] < df["ama_slow"]

    hist = df["macd_hist"]
    hist_up = (hist > 0) & (hist > hist.shift(1))
    hist_dn = (hist < 0) & (hist < hist.shift(1))

    long_conds = [
        ema_long & ama_long,
        (df["rsi"] > 55) & (df["rsi"] < 80),
        hist_up,
        df["Close"] > df["vwap"],
        df["adx"] > adx_threshold,
    ]
    short_conds = [
        ema_short & ama_short,
        (df["rsi"] < 45) & (df["rsi"] > 20),
        hist_dn,
        df["Close"] < df["vwap"],
        df["adx"] > adx_threshold,
    ]

    long_count = sum(cond.astype(int) for cond in long_conds)
    short_count = sum(cond.astype(int) for cond in short_conds)
    return long_count, short_count


def build_symbol_orders(
    symbol: str,
    feat: pd.DataFrame,
    selected_top_n: pd.Series,
    params: Dict[str, float],
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    long_count, short_count = _condition_counts(feat)

    ranging = feat["regime"].eq("RANGING")
    mr_long = (feat["rsi"] < 30) & (feat["Close"] <= feat["bb_lower"])
    mr_short = (feat["rsi"] > 70) & (feat["Close"] >= feat["bb_upper"])

    trend_long = long_count >= 3
    trend_short = short_count >= 3

    # Daily-hourly alignment (ignored in ranging regime).
    long_setup = np.where(ranging, mr_long, trend_long & feat["mtf_long"])
    short_setup = np.where(ranging, mr_short, trend_short & feat["mtf_short"])
    long_setup = pd.Series(long_setup, index=feat.index).astype(bool)
    short_setup = pd.Series(short_setup, index=feat.index).astype(bool)

    # Regime directional preference: allow counter-trend only on stronger confluence.
    long_setup &= (~feat["regime"].eq("TRENDING_DOWN") | (long_count >= 4))
    short_setup &= (~feat["regime"].eq("TRENDING_UP") | (short_count >= 4))

    # Opening-range context bias and volume confirmation.
    long_setup &= feat["or_bias"] >= 0
    short_setup &= feat["or_bias"] <= 0
    long_setup &= feat["vol_size_factor"] > 0
    short_setup &= feat["vol_size_factor"] > 0

    # Mandatory anti-lookahead shift.
    long_setup = long_setup.shift(1).fillna(False)
    short_setup = short_setup.shift(1).fillna(False)

    entry_window = pd.Series([in_entry_window(ts) for ts in feat.index], index=feat.index)
    square_off = pd.Series([is_square_off_bar(ts) for ts in feat.index], index=feat.index)

    long_entries_raw = long_setup & selected_top_n.reindex(feat.index).fillna(False) & entry_window
    short_entries_raw = short_setup & selected_top_n.reindex(feat.index).fillna(False) & entry_window

    ch_long, ch_short = chandelier_exit(feat["High"], feat["Low"], feat["atr"], period=22, mult=3.0)

    long_entries = pd.Series(False, index=feat.index)
    long_exits = pd.Series(False, index=feat.index)
    short_entries = pd.Series(False, index=feat.index)
    short_exits = pd.Series(False, index=feat.index)

    size_amount = pd.Series(0.0, index=feat.index)
    fee_pct = pd.Series(0.0, index=feat.index)

    state = 0  # +1 long, -1 short, 0 flat
    entry_price = 0.0
    entry_atr = 0.0
    highest_close = -np.inf
    lowest_close = np.inf
    bars_held = 0

    atr_tp_mult = float(params["atr_tp_mult"])
    atr_sl_mult = float(params["atr_sl_mult"])

    for i, ts in enumerate(feat.index):
        close_i = float(feat["Close"].iloc[i])
        atr_i = float(feat["atr"].iloc[i]) if pd.notna(feat["atr"].iloc[i]) else 0.0

        base_qty = position_size(CAPITAL, close_i, atr_i, MAX_CONCURRENT)
        size_factor = (
            float(feat["regime_size"].iloc[i])
            * float(feat["vol_size_factor"].iloc[i])
            * float(feat["equity_size"].iloc[i])
            * float(feat["probation_factor"].iloc[i])
        )
        if int(feat["or_bias"].iloc[i]) == 0:
            size_factor *= 0.7

        qty = max(base_qty * size_factor, 0.0)
        size_amount.iloc[i] = qty * close_i
        fee_pct.iloc[i] = float(effective_fee_pct(pd.Series([qty]), pd.Series([close_i])).iloc[0])

        if state == 0:
            if bool(long_entries_raw.iloc[i]):
                long_entries.iloc[i] = True
                state = 1
                entry_price = close_i
                entry_atr = max(atr_i, 1e-9)
                highest_close = close_i
                bars_held = 0
                continue
            if bool(short_entries_raw.iloc[i]):
                short_entries.iloc[i] = True
                state = -1
                entry_price = close_i
                entry_atr = max(atr_i, 1e-9)
                lowest_close = close_i
                bars_held = 0
                continue

        if state == 1:
            bars_held += 1
            highest_close = max(highest_close, close_i)

            stop_mult = atr_sl_mult * (0.8 if bool(feat["tighten_stop"].iloc[i]) else 1.0)
            sl_dist = max(stop_mult * entry_atr, entry_price * MIN_SL_PCT)
            tp_dist = max(atr_tp_mult * entry_atr, entry_price * MIN_SL_PCT)
            trail = highest_close - stop_mult * max(atr_i, 1e-9)

            exit_now = (
                (close_i <= entry_price - sl_dist)
                or (close_i >= entry_price + tp_dist)
                or (close_i <= trail)
                or bool(short_setup.iloc[i])
                or bool(square_off.iloc[i])
                or (bars_held >= 4)
                or (close_i <= float(ch_long.iloc[i]) if pd.notna(ch_long.iloc[i]) else False)
            )
            if exit_now:
                long_exits.iloc[i] = True
                state = 0
                bars_held = 0
                highest_close = -np.inf

        elif state == -1:
            bars_held += 1
            lowest_close = min(lowest_close, close_i)

            stop_mult = atr_sl_mult * (0.8 if bool(feat["tighten_stop"].iloc[i]) else 1.0)
            sl_dist = max(stop_mult * entry_atr, entry_price * MIN_SL_PCT)
            tp_dist = max(atr_tp_mult * entry_atr, entry_price * MIN_SL_PCT)
            trail = lowest_close + stop_mult * max(atr_i, 1e-9)

            exit_now = (
                (close_i >= entry_price + sl_dist)
                or (close_i <= entry_price - tp_dist)
                or (close_i >= trail)
                or bool(long_setup.iloc[i])
                or bool(square_off.iloc[i])
                or (bars_held >= 4)
                or (close_i >= float(ch_short.iloc[i]) if pd.notna(ch_short.iloc[i]) else False)
            )
            if exit_now:
                short_exits.iloc[i] = True
                state = 0
                bars_held = 0
                lowest_close = np.inf

    return long_entries, long_exits, short_entries, short_exits, size_amount, fee_pct


# -----------------------------------------------------------------------------
# Portfolio + metrics
# -----------------------------------------------------------------------------

def _map_trade_columns(df: pd.DataFrame) -> Dict[str, str]:
    normalized = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}

    def pick(*aliases: str) -> str:
        for alias in aliases:
            key = alias.lower().replace(" ", "").replace("_", "")
            if key in normalized:
                return normalized[key]
        raise KeyError(f"missing trade column alias: {aliases}")

    return {
        "symbol": pick("Column", "col"),
        "size": pick("Size"),
        "pnl": pick("PnL", "Profit"),
        "direction": pick("Direction"),
        "entry_price": pick("Avg Entry Price", "Entry Price"),
        "exit_price": pick("Avg Exit Price", "Exit Price"),
        "entry_idx": pick("Entry Timestamp", "Entry Index", "Entry Idx"),
        "exit_idx": pick("Exit Timestamp", "Exit Index", "Exit Idx"),
    }


def extract_trades(portfolio: Any, symbols: Sequence[str]) -> pd.DataFrame:
    records = portfolio.trades.records_readable
    if records is None or len(records) == 0:
        return pd.DataFrame(
            columns=[
                "symbol",
                "direction",
                "qty",
                "entry_price",
                "exit_price",
                "entry_time",
                "exit_time",
                "holding_hours",
                "pnl",
            ]
        )

    cols = _map_trade_columns(records)
    out = pd.DataFrame()
    raw_symbol = records[cols["symbol"]]

    def resolve_symbol(x: Any) -> str:
        if isinstance(x, (int, np.integer)) and 0 <= int(x) < len(symbols):
            return str(symbols[int(x)])
        return str(x)

    out["symbol"] = raw_symbol.map(resolve_symbol)
    out["direction"] = records[cols["direction"]].astype(str)
    out["qty"] = records[cols["size"]].astype(float).abs()
    out["entry_price"] = records[cols["entry_price"]].astype(float)
    out["exit_price"] = records[cols["exit_price"]].astype(float)
    out["entry_time"] = pd.to_datetime(records[cols["entry_idx"]], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    out["exit_time"] = pd.to_datetime(records[cols["exit_idx"]], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    out["holding_hours"] = (out["exit_time"] - out["entry_time"]).dt.total_seconds() / 3600.0

    # VectorBT PnL already includes fees/slippage; still report explicit Indian costs.
    out["pnl"] = records[cols["pnl"]].astype(float)
    out["entry_cost"] = [
        total_cost(float(q), float(p), "SELL" if "short" in d.lower() else "BUY")
        for q, p, d in zip(out["qty"], out["entry_price"], out["direction"])
    ]
    out["exit_cost"] = [
        total_cost(float(q), float(p), "BUY" if "short" in d.lower() else "SELL")
        for q, p, d in zip(out["qty"], out["exit_price"], out["direction"])
    ]
    out["all_in_cost"] = out["entry_cost"] + out["exit_cost"]
    return out


def _profit_factor(trade_pnl: pd.Series) -> float:
    gross_win = trade_pnl[trade_pnl > 0].sum()
    gross_loss = trade_pnl[trade_pnl < 0].sum()
    if gross_loss == 0:
        return float("inf") if gross_win > 0 else 0.0
    return float(gross_win / abs(gross_loss))


def _max_consecutive_losses(trade_pnl: pd.Series) -> int:
    max_streak = 0
    streak = 0
    for pnl in trade_pnl:
        if pnl < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    return int(max_streak)


def _risk_stats(returns: pd.Series) -> Tuple[float, float, float, float, float]:
    if len(returns) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    var95 = float(np.percentile(returns, 5))
    var99 = float(np.percentile(returns, 1))
    cvar95 = float(returns[returns <= var95].mean()) if (returns <= var95).any() else var95

    eq = (1 + returns).cumprod()
    dd = (eq / eq.cummax() - 1.0).fillna(0.0)
    ulcer = float(np.sqrt(np.mean((dd * 100.0) ** 2)))

    p95 = float(np.percentile(returns, 95))
    p5 = float(np.percentile(returns, 5))
    tail_ratio = float(p95 / abs(p5)) if p5 != 0 else 0.0
    return var95, var99, cvar95, ulcer, tail_ratio


def _annualization_factor_hourly() -> float:
    # 6 major tradable hourly bars/day x 252 days
    return math.sqrt(252 * 6)


def compute_metrics(portfolio: Any, trades: pd.DataFrame) -> StrategyMetrics:
    value = portfolio.value()
    returns = value.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    total_return_pct = float((value.iloc[-1] / value.iloc[0] - 1.0) * 100.0) if len(value) > 1 else 0.0
    dd = (value / value.cummax() - 1.0).min() if len(value) > 0 else 0.0
    max_drawdown_pct = float(abs(dd) * 100.0)

    ann = _annualization_factor_hourly()
    mean_r = float(returns.mean()) if len(returns) else 0.0
    std_r = float(returns.std(ddof=0)) if len(returns) else 0.0
    sharpe = float((mean_r / std_r) * ann) if std_r > 0 else 0.0

    downside = returns[returns < 0]
    downside_std = float(downside.std(ddof=0)) if len(downside) else 0.0
    sortino = float((mean_r / downside_std) * ann) if downside_std > 0 else 0.0

    if len(returns) > 0 and max_drawdown_pct > 0:
        annual_return = float((1.0 + total_return_pct / 100.0) ** (252 * 6 / len(returns)) - 1.0)
        calmar = float(annual_return / (max_drawdown_pct / 100.0))
    else:
        calmar = 0.0

    pnl = trades["pnl"] if not trades.empty else pd.Series(dtype=float)
    pf = _profit_factor(pnl) if len(pnl) else 0.0

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    win_rate_pct = float((len(wins) / len(pnl)) * 100.0) if len(pnl) else 0.0
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(abs(losses.mean())) if len(losses) else 0.0
    avg_win_loss_ratio = float(avg_win / avg_loss) if avg_loss > 0 else 0.0

    max_consec_losses = _max_consecutive_losses(pnl) if len(pnl) else 0
    net_profit = float(pnl.sum()) if len(pnl) else 0.0

    peak = value.cummax()
    dd_money = float((peak - value).max()) if len(value) else 0.0
    recovery_factor = float(net_profit / dd_money) if dd_money > 0 else 0.0

    loss_rate = 1.0 - (win_rate_pct / 100.0)
    expectancy = float((avg_win * (win_rate_pct / 100.0)) - (avg_loss * loss_rate))

    avg_holding = float(trades["holding_hours"].mean()) if not trades.empty else 0.0
    profit_per_trade = float(pnl.mean()) if len(pnl) else 0.0

    var95, var99, cvar95, ulcer, tail_ratio = _risk_stats(returns)

    return StrategyMetrics(
        profit_factor=pf,
        total_return_pct=total_return_pct,
        max_drawdown_pct=max_drawdown_pct,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        win_rate_pct=win_rate_pct,
        avg_win_loss_ratio=avg_win_loss_ratio,
        max_consecutive_losses=max_consec_losses,
        recovery_factor=recovery_factor,
        expectancy=expectancy,
        total_trades=int(len(pnl)),
        avg_holding_hours=avg_holding,
        profit_per_trade=profit_per_trade,
        var_95=var95,
        var_99=var99,
        cvar_95=cvar95,
        ulcer_index=ulcer,
        tail_ratio=tail_ratio,
    )


def per_symbol_breakdown(trades: pd.DataFrame, rotation_history: Dict[str, List[str]]) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["symbol", "pnl", "pf", "wr_pct", "trades", "selected_count", "profitable_selected"])

    rows = []
    selected_counts: Dict[str, int] = {}
    for selected in rotation_history.values():
        for sym in selected:
            selected_counts[sym] = selected_counts.get(sym, 0) + 1

    for sym, g in trades.groupby("symbol"):
        pf = _profit_factor(g["pnl"])
        wr = float((g["pnl"] > 0).mean() * 100.0)
        pnl = float(g["pnl"].sum())
        rows.append(
            {
                "symbol": sym,
                "pnl": pnl,
                "pf": pf,
                "wr_pct": wr,
                "trades": int(len(g)),
                "selected_count": int(selected_counts.get(sym, 0)),
                "profitable_selected": int(pnl > 0),
            }
        )

    out = pd.DataFrame(rows).sort_values("pnl", ascending=False).reset_index(drop=True)
    return out


# -----------------------------------------------------------------------------
# Core execution
# -----------------------------------------------------------------------------

def align_window(data: Dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for sym, df in data.items():
        sub = df[(df.index >= start) & (df.index <= end)].copy()
        if len(sub) >= 120:
            out[sym] = sub
    return out


def run_strategy(
    universe_data: Dict[str, pd.DataFrame],
    nifty_data: pd.DataFrame,
    params: Dict[str, float],
) -> BacktestRun:
    if vbt is None:  # pragma: no cover
        raise RuntimeError(f"vectorbt import failed: {_VBT_IMPORT_ERROR}")

    if nifty_data is None or nifty_data.empty or "Close" not in nifty_data.columns:
        idx = pd.DatetimeIndex(sorted(set().union(*[df.index for df in universe_data.values()])))
        regime_df = pd.DataFrame(
            {
                "regime": "RANGING",
                "size_factor": 0.5,
                "prefer_long": 0,
                "prefer_short": 0,
            },
            index=idx,
        )
    else:
        regime_df = detect_regime(nifty_data)

    features: Dict[str, pd.DataFrame] = {}
    for sym, df in universe_data.items():
        feat = build_symbol_features(df, params, regime_df)
        if len(feat) >= 120:
            features[sym] = feat

    if len(features) < 5:
        raise RuntimeError("Not enough symbols with usable data after feature build")

    top_n_mask, _, rotation_history = build_rotation_masks(features, top_n=TRADE_TOP_N, track_n=ROTATION_TRACK_N)

    symbols = sorted(features.keys())
    index = pd.DatetimeIndex(sorted(set().union(*[df.index for df in features.values()])))

    close_wide = pd.DataFrame(index=index, columns=symbols, dtype=float)
    entries = pd.DataFrame(False, index=index, columns=symbols)
    exits = pd.DataFrame(False, index=index, columns=symbols)
    short_entries = pd.DataFrame(False, index=index, columns=symbols)
    short_exits = pd.DataFrame(False, index=index, columns=symbols)
    size_amount = pd.DataFrame(0.0, index=index, columns=symbols)
    fee_pct = pd.DataFrame(0.0, index=index, columns=symbols)

    for sym in symbols:
        feat = features[sym]
        selected = top_n_mask[sym].reindex(feat.index).fillna(False)

        e, x, se, sx, s_amt, fee = build_symbol_orders(sym, feat, selected, params)

        close_wide.loc[feat.index, sym] = feat["Close"]
        entries.loc[feat.index, sym] = e
        exits.loc[feat.index, sym] = x
        short_entries.loc[feat.index, sym] = se
        short_exits.loc[feat.index, sym] = sx
        size_amount.loc[feat.index, sym] = s_amt
        fee_pct.loc[feat.index, sym] = fee

    close_wide = close_wide.ffill().dropna(how="all")
    idx = close_wide.index

    entries = entries.reindex(idx).fillna(False)
    exits = exits.reindex(idx).fillna(False)
    short_entries = short_entries.reindex(idx).fillna(False)
    short_exits = short_exits.reindex(idx).fillna(False)
    size_amount = size_amount.reindex(idx).fillna(0.0)
    fee_pct = fee_pct.reindex(idx).fillna(0.0)

    portfolio = vbt.Portfolio.from_signals(
        close=close_wide,
        entries=entries,
        exits=exits,
        short_entries=short_entries,
        short_exits=short_exits,
        init_cash=CAPITAL,
        fees=fee_pct,
        slippage=FEES["slippage_pct"],
        size=size_amount,
        size_type="amount",
        accumulate=False,
        direction="both",
        cash_sharing=True,
        freq="1h",
    )

    trades = extract_trades(portfolio, symbols=symbols)
    metrics = compute_metrics(portfolio, trades)
    returns = portfolio.value().pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    ps = per_symbol_breakdown(trades, rotation_history)

    return BacktestRun(
        portfolio=portfolio,
        metrics=metrics,
        trades=trades,
        returns=returns,
        rotation_history=rotation_history,
        per_symbol=ps,
    )


# -----------------------------------------------------------------------------
# Walk-forward + optimization
# -----------------------------------------------------------------------------

def _iter_param_grid(grid: Optional[Dict[str, Sequence[float]]] = None) -> Iterable[Dict[str, float]]:
    source = PARAM_GRID if grid is None else grid
    keys = list(source.keys())
    vals = [source[k] for k in keys]
    for combo in itertools.product(*vals):
        p = {k: float(v) for k, v in zip(keys, combo)}
        if not (p["ema_fast"] < p["ema_mid"] < p["ema_slow"]):
            continue
        yield p


def _boundary_hit(
    best_params: Dict[str, float],
    grid: Optional[Dict[str, Sequence[float]]] = None,
) -> bool:
    source = PARAM_GRID if grid is None else grid
    for key, value in best_params.items():
        values = [float(v) for v in source[key]]
        if value in (float(min(values)), float(max(values))):
            return True
    return False


def _expand_grid_once(
    grid: Dict[str, Sequence[float]],
    best_params: Dict[str, float],
) -> Dict[str, Sequence[float]]:
    expanded: Dict[str, Sequence[float]] = {}
    for key, values in grid.items():
        vals = sorted(float(v) for v in values)
        edge = float(best_params[key])
        step = vals[1] - vals[0] if len(vals) >= 2 else max(abs(vals[0]) * 0.25, 1.0)

        if edge == vals[0]:
            lower = edge - step
            if key in ("atr_sl_mult", "atr_tp_mult"):
                lower = max(0.5, lower)
            elif key == "adx_threshold":
                lower = max(5.0, lower)
            else:
                lower = max(1.0, lower)
            if not any(np.isclose(lower, v) for v in vals):
                vals.insert(0, lower)

        if edge == vals[-1]:
            upper = edge + step
            if not any(np.isclose(upper, v) for v in vals):
                vals.append(upper)

        expanded[key] = sorted(vals)
    return expanded


def _fold_ranges(index: pd.DatetimeIndex, n_folds: int, train_ratio: float) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    ranges = []
    n = len(index)
    for fold in range(n_folds):
        s = int(fold * n / n_folds)
        e = int((fold + 1) * n / n_folds)
        fold_idx = index[s:e]
        if len(fold_idx) < 200:
            continue
        split = int(len(fold_idx) * train_ratio)
        train_idx = fold_idx[:split]
        test_idx = fold_idx[split:]
        if len(train_idx) < 120 or len(test_idx) < 80:
            continue
        ranges.append((train_idx[0], train_idx[-1], test_idx[0], test_idx[-1]))
    return ranges


def optimize_params(
    train_universe: Dict[str, pd.DataFrame],
    train_nifty: pd.DataFrame,
) -> Tuple[Dict[str, float], bool]:
    def evaluate_grid(
        grid: Dict[str, Sequence[float]],
    ) -> Tuple[Dict[str, float], float, Tuple[float, float, float, float, float]]:
        local_best_params = dict(DEFAULT_PARAMS)
        local_best_score = -np.inf
        local_best_tie = (-np.inf, -np.inf, -np.inf, -np.inf, -np.inf)

        for candidate in _iter_param_grid(grid):
            try:
                run = run_strategy(train_universe, train_nifty, candidate)
            except Exception as exc:
                log(f"[OPT] candidate skipped {candidate} due to: {exc}")
                continue

            m = run.metrics
            if m.total_trades < 25:
                continue

            score = float(m.calmar)
            if not np.isfinite(score):
                continue

            tie = (
                float(m.profit_factor),
                float(m.sharpe),
                float(m.total_return_pct),
                float(m.win_rate_pct),
                float(m.total_trades),
            )
            if (score > local_best_score) or (np.isclose(score, local_best_score) and tie > local_best_tie):
                local_best_score = score
                local_best_tie = tie
                local_best_params = dict(candidate)

        return local_best_params, local_best_score, local_best_tie

    base_grid = {k: [float(v) for v in vals] for k, vals in PARAM_GRID.items()}
    best_params, best_score, best_tie = evaluate_grid(base_grid)
    boundary_hit = _boundary_hit(best_params, base_grid)

    if boundary_hit:
        expanded_grid = _expand_grid_once(base_grid, best_params)
        if expanded_grid != base_grid:
            log(f"[OPT] boundary hit for {best_params}; extending grid and re-running once")
            ext_params, ext_score, ext_tie = evaluate_grid(expanded_grid)
            if (ext_score > best_score) or (np.isclose(ext_score, best_score) and ext_tie > best_tie):
                best_params = ext_params
            boundary_hit = _boundary_hit(best_params, expanded_grid)

    return best_params, boundary_hit


def walk_forward_backtest(
    universe_data: Dict[str, pd.DataFrame],
    nifty_data: pd.DataFrame,
    n_folds: int = N_FOLDS,
    train_ratio: float = TRAIN_RATIO,
) -> List[FoldResult]:
    master_index = pd.DatetimeIndex(sorted(set().union(*[df.index for df in universe_data.values()])))
    folds = _fold_ranges(master_index, n_folds=n_folds, train_ratio=train_ratio)
    results: List[FoldResult] = []

    for i, (tr_s, tr_e, te_s, te_e) in enumerate(folds, start=1):
        log(f"[WF] fold={i} train={tr_s}..{tr_e} test={te_s}..{te_e}")

        train_universe = align_window(universe_data, tr_s, tr_e)
        train_nifty = nifty_data[(nifty_data.index >= tr_s) & (nifty_data.index <= tr_e)]

        test_universe = align_window(universe_data, te_s, te_e)
        test_nifty = nifty_data[(nifty_data.index >= te_s) & (nifty_data.index <= te_e)]

        if len(train_universe) < 5 or len(test_universe) < 5:
            log(f"[WF] fold={i} skipped due to insufficient symbols")
            continue

        best_params, boundary_hit = optimize_params(train_universe, train_nifty)
        log(f"[WF] fold={i} best={best_params} boundary_hit={boundary_hit}")

        test_run = run_strategy(test_universe, test_nifty, best_params)

        results.append(
            FoldResult(
                fold=i,
                train_start=tr_s,
                train_end=tr_e,
                test_start=te_s,
                test_end=te_e,
                best_params=best_params,
                boundary_hit=boundary_hit,
                test_run=test_run,
            )
        )

    return results


# -----------------------------------------------------------------------------
# Monte Carlo
# -----------------------------------------------------------------------------

def _dd_from_pnl_sequence(pnl_seq: np.ndarray, init_capital: float = CAPITAL) -> float:
    equity = init_capital + np.cumsum(pnl_seq)
    peak = np.maximum.accumulate(equity)
    dd = (equity / peak - 1.0).min() if len(equity) else 0.0
    return abs(float(dd) * 100.0)


def monte_carlo_validation(trades_df: pd.DataFrame, n_simulations: int = MC_SIMS) -> Dict[str, float]:
    if trades_df.empty:
        return {
            "pf_5": 0.0,
            "pf_50": 0.0,
            "pf_95": 0.0,
            "dd_5": 0.0,
            "dd_50": 0.0,
            "dd_95": 0.0,
            "ruin_prob": 1.0,
        }

    trade_pnl = trades_df["pnl"].to_numpy(dtype=float)
    n = len(trade_pnl)

    pf_list: List[float] = []
    dd_list: List[float] = []

    for _ in range(n_simulations):
        sample = np.random.choice(trade_pnl, size=n, replace=True)
        gross_win = sample[sample > 0].sum()
        gross_loss = sample[sample < 0].sum()
        pf = float(gross_win / abs(gross_loss)) if gross_loss != 0 else (float("inf") if gross_win > 0 else 0.0)
        dd = _dd_from_pnl_sequence(sample)
        pf_list.append(pf)
        dd_list.append(dd)

    pf_arr = np.array(pf_list, dtype=float)
    dd_arr = np.array(dd_list, dtype=float)

    ruin_prob = float((dd_arr > 20.0).mean())
    return {
        "pf_5": float(np.percentile(pf_arr, 5)),
        "pf_50": float(np.percentile(pf_arr, 50)),
        "pf_95": float(np.percentile(pf_arr, 95)),
        "dd_5": float(np.percentile(dd_arr, 5)),
        "dd_50": float(np.percentile(dd_arr, 50)),
        "dd_95": float(np.percentile(dd_arr, 95)),
        "ruin_prob": ruin_prob,
    }


# -----------------------------------------------------------------------------
# Reporting + gates
# -----------------------------------------------------------------------------

def _mode_params(param_list: List[Dict[str, float]]) -> Dict[str, float]:
    if not param_list:
        return dict(DEFAULT_PARAMS)
    out: Dict[str, float] = {}
    for key in PARAM_GRID.keys():
        vals = [p[key] for p in param_list]
        uniq, cnt = np.unique(vals, return_counts=True)
        out[key] = float(uniq[np.argmax(cnt)])
    return out


def _combine_oos_metrics(
    folds: List[FoldResult],
) -> Tuple[StrategyMetrics, pd.DataFrame, pd.Series, pd.DataFrame]:
    all_trades = pd.concat([f.test_run.trades.assign(fold=f.fold) for f in folds], ignore_index=True) if folds else pd.DataFrame()
    all_returns = pd.concat([f.test_run.returns for f in folds]).sort_index() if folds else pd.Series(dtype=float)
    selection_counts: Dict[str, int] = {}
    for fold in folds:
        for selected in fold.test_run.rotation_history.values():
            for sym in selected:
                selection_counts[sym] = selection_counts.get(sym, 0) + 1

    if len(all_returns):
        equity = CAPITAL * (1.0 + all_returns).cumprod()
    else:
        equity = pd.Series([CAPITAL], index=[pd.Timestamp.now(tz="Asia/Kolkata")])

    pseudo_portfolio = type("PseudoPortfolio", (), {"value": lambda self=None: equity})
    metrics = compute_metrics(pseudo_portfolio, all_trades)

    if all_trades.empty:
        rotation_effectiveness = pd.DataFrame(
            columns=["symbol", "pnl", "pf", "wr_pct", "trades", "selected_count", "profitable_selected"]
        )
    else:
        grouped = (
            all_trades.groupby("symbol")
            .agg(
                pnl=("pnl", "sum"),
                wr_pct=("pnl", lambda x: (x > 0).mean() * 100.0),
                trades=("pnl", "count"),
            )
            .sort_values("pnl", ascending=False)
        )
        grouped["pf"] = grouped.index.map(
            all_trades.groupby("symbol")["pnl"].apply(_profit_factor)
        )
        grouped["selected_count"] = grouped.index.map(lambda s: selection_counts.get(str(s), 0))
        grouped["profitable_selected"] = (grouped["pnl"] > 0).astype(int)
        rotation_effectiveness = grouped.reset_index()

    return metrics, all_trades, all_returns, rotation_effectiveness


def _passes_all_gates(
    folds: List[FoldResult],
    oos_metrics: StrategyMetrics,
    mc: Dict[str, float],
    frozen_params: Dict[str, float],
) -> bool:
    checks: List[bool] = []

    for f in folds:
        m = f.test_run.metrics
        checks.append(m.profit_factor > GATES["pf_per_fold_min"])
        checks.append(m.max_drawdown_pct < GATES["dd_per_fold_max"])

    checks.append(oos_metrics.total_trades >= GATES["total_oos_trades_min"])
    avg_sharpe = float(np.mean([f.test_run.metrics.sharpe for f in folds])) if folds else 0.0
    checks.append(avg_sharpe > GATES["sharpe_oos_avg_min"])
    checks.append(oos_metrics.win_rate_pct > GATES["win_rate_min"])
    checks.append(oos_metrics.avg_win_loss_ratio > GATES["avg_win_loss_ratio_min"])
    checks.append(oos_metrics.max_consecutive_losses < GATES["max_consec_losses_max"])

    checks.append(mc["pf_5"] > GATES["mc_pf_5th_min"])
    checks.append(mc["dd_95"] < GATES["mc_dd_95th_max"])
    checks.append(len(frozen_params) <= GATES["param_count_max"])

    return all(checks)


def print_report(
    folds: List[FoldResult],
    oos_metrics: StrategyMetrics,
    all_trades: pd.DataFrame,
    rotation_effectiveness: pd.DataFrame,
    mc: Dict[str, float],
    frozen_params: Dict[str, float],
) -> None:
    print("\n" + "═" * 55)
    print("  HOURLY ROTATOR STRATEGY — BACKTEST RESULTS")
    print("═" * 55)
    print("\nWalk-Forward Results (5 folds):")

    for f in folds:
        m = f.test_run.metrics
        print(
            f"  Fold {f.fold}: PF={m.profit_factor:.2f}  DD={m.max_drawdown_pct:.1f}%  "
            f"Sharpe={m.sharpe:.2f}  Trades={m.total_trades}  WR={m.win_rate_pct:.0f}%"
        )

    print("\nMonte Carlo (1000 resamples):")
    print(f"  PF:   5th={mc['pf_5']:.2f}  50th={mc['pf_50']:.2f}  95th={mc['pf_95']:.2f}")
    print(f"  DD:   5th={mc['dd_5']:.1f}%  50th={mc['dd_50']:.1f}%  95th={mc['dd_95']:.1f}%")
    print(f"  Ruin: {mc['ruin_prob'] * 100:.2f}%")

    print("\nOverall OOS Metrics:")
    print(f"  Total Return:       {oos_metrics.total_return_pct:+.1f}%")
    print(f"  Profit Factor:      {oos_metrics.profit_factor:.2f}")
    print(f"  Max Drawdown:       {oos_metrics.max_drawdown_pct:.1f}%")
    print(f"  Sharpe Ratio:       {oos_metrics.sharpe:.2f}")
    print(f"  Sortino Ratio:      {oos_metrics.sortino:.2f}")
    print(f"  Calmar Ratio:       {oos_metrics.calmar:.2f}")
    print(f"  Win Rate:           {oos_metrics.win_rate_pct:.1f}%")
    print(f"  Avg Win/Avg Loss:   {oos_metrics.avg_win_loss_ratio:.2f}")
    print(f"  Total Trades:       {oos_metrics.total_trades}")
    print(f"  Avg Holding:        {oos_metrics.avg_holding_hours:.2f} hours")

    if not all_trades.empty:
        sym_rows = (
            all_trades.groupby("symbol")
            .agg(pnl=("pnl", "sum"), wr=("pnl", lambda x: (x > 0).mean() * 100), trades=("pnl", "count"))
            .sort_values("pnl", ascending=False)
            .head(5)
        )
        print("\nTop 5 Symbols by P&L:")
        for sym, row in sym_rows.iterrows():
            pnl = float(row["pnl"])
            wr = float(row["wr"])
            tr = int(row["trades"])
            pf = _profit_factor(all_trades.loc[all_trades["symbol"] == sym, "pnl"])
            print(f"  {sym:<14} ₹{pnl:+,.0f}  PF={pf:.2f}  WR={wr:.0f}%  Trades={tr}")

    if not rotation_effectiveness.empty:
        print("\nRotation Effectiveness:")
        cols = ["symbol", "selected_count", "profitable_selected", "pnl", "pf", "wr_pct", "trades"]
        for _, row in rotation_effectiveness[cols].head(5).iterrows():
            print(
                f"  {row['symbol']:<14} selected={int(row['selected_count'])} "
                f"profitable={int(row['profitable_selected'])} "
                f"P&L=₹{float(row['pnl']):+,.0f} PF={float(row['pf']):.2f} "
                f"WR={float(row['wr_pct']):.0f}% Trades={int(row['trades'])}"
            )

    print("\nFROZEN Parameters:")
    print(
        f"  ema_fast={int(frozen_params['ema_fast'])}, "
        f"ema_mid={int(frozen_params['ema_mid'])}, "
        f"ema_slow={int(frozen_params['ema_slow'])}"
    )
    print(
        f"  atr_sl_mult={frozen_params['atr_sl_mult']:.1f}, "
        f"atr_tp_mult={frozen_params['atr_tp_mult']:.1f}, "
        f"adx_threshold={int(frozen_params['adx_threshold'])}"
    )

    verdict = _passes_all_gates(folds, oos_metrics, mc, frozen_params)
    print()
    print("  ALL GATES PASSED ✓ — Ready for Dhan Cloud deployment" if verdict else "  GATES FAILED ✗ — Review parameters / constraints")
    print("═" * 55)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    if vbt is None:
        raise RuntimeError(
            "vectorbt is required for this backtest file. "
            f"Import error: {_VBT_IMPORT_ERROR}"
        )

    log("Fetching 2y hourly universe data from yfinance...")
    universe_data = fetch_universe(UNIVERSE, period="2y", interval="1h")
    if len(universe_data) < 10:
        raise RuntimeError("Too few symbols fetched; aborting.")

    log("Fetching NIFTY50 regime proxy data...")
    nifty_df = fetch_symbol(NIFTY_SYMBOL, period="2y", interval="1h")
    if nifty_df.empty:
        log("NIFTY50 fetch failed; defaulting regime filter to RANGING.")

    log("Running 5-fold walk-forward with train/test freeze...")
    wf_results = walk_forward_backtest(universe_data, nifty_df, n_folds=N_FOLDS, train_ratio=TRAIN_RATIO)
    if not wf_results:
        raise RuntimeError("Walk-forward produced no usable folds.")

    frozen_params = _mode_params([f.best_params for f in wf_results])

    oos_metrics, all_trades, _, rotation_effectiveness = _combine_oos_metrics(wf_results)
    log("Running Monte Carlo bootstrap (1000 resamples)...")
    mc = monte_carlo_validation(all_trades, n_simulations=MC_SIMS)

    print_report(wf_results, oos_metrics, all_trades, rotation_effectiveness, mc, frozen_params)


if __name__ == "__main__":
    main()
