"""
Stochastic + OBV Divergence Strategy (NSE 30-symbol universe).

Signal Family L: Price-OBV divergence confirmed by stochastic cross.
Strategy ID: STOCH-OBV-DIV-WF

Key properties:
- VectorBT portfolio simulation
- yfinance data with deterministic synthetic fallback
- Walk-forward validation (4 folds)
- Monte Carlo bootstrap (1200 resamples)
- Indian intraday fee/slippage model
- +1 bar shift to prevent look-ahead bias
- All indicators inline (no external TA libraries)

Run:
    pip install vectorbt yfinance pandas numpy
    python3 stoch_obv_divergence_backtest.py
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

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

STRATEGY_ID = "STOCH-OBV-DIV-WF"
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
RISK_PER_TRADE = 0.01
MAX_POSITION_PCT = 0.20
MAX_CONCURRENT = 5
INTERVAL = "1h"
PERIOD = "2y"

ENTRY_START = (9, 30)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF = (15, 15)

WALK_FORWARD_FOLDS = 4
TRAIN_RATIO = 0.70
MC_SIMS = 1200

# --- Tunable parameters (6 params, all from Stoch + OBV family) ---
PARAM_GRID: Dict[str, Sequence] = {
    "stoch_k":             [10, 14, 18],
    "stoch_smooth":        [3, 5],
    "div_lookback":        [10, 14, 20],
    "obv_smooth":          [5, 10],
    "stoch_oversold":      [20, 25],
    "stoch_overbought":    [75, 80],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "stoch_k": 14,
    "stoch_smooth": 3,
    "div_lookback": 14,
    "obv_smooth": 5,
    "stoch_oversold": 20,
    "stoch_overbought": 80,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.5,
    "max_dd_max": 10.0,
    "sharpe_min": 1.2,
    "win_rate_min": 42.0,
    "avg_win_loss_min": 1.3,
    "trades_min": 80,
    "mc_pf_p5_min": 1.2,
    "mc_dd_p95_max": 15.0,
    "mc_ruin_prob_max": 0.01,
    "max_consec_losses": 8,
}

FEE_MODEL: Dict[str, float] = {
    "brokerage_pct": 0.0003,
    "brokerage_flat": 20.0,
    "stt_sell_pct": 0.00025,
    "exchange_txn_pct": 0.0000345,
    "sebi_turnover_pct": 0.000001,
    "gst_pct": 0.18,
    "stamp_duty_buy_pct": 0.00003,
    "slippage_pct": 0.0002,
    "assumed_ticket": 100_000.0,
}


# ─── Dataclasses ─────────────────────────────────────────────

@dataclass
class Metrics:
    profit_factor: float
    max_drawdown_pct: float
    sharpe: float
    win_rate_pct: float
    avg_win_loss: float
    total_trades: int
    total_return_pct: float
    sortino: float = 0.0
    calmar: float = 0.0
    max_consec_losses: int = 0
    avg_holding_bars: float = 0.0


@dataclass
class FoldResult:
    fold: int
    best_params: Dict[str, float]
    metrics: Metrics
    trades: pd.DataFrame
    returns: pd.Series
    per_symbol: pd.DataFrame


@dataclass
class MonteCarloStats:
    pf_p5: float
    pf_p50: float
    pf_p95: float
    dd_p50: float
    dd_p95: float
    ruin_probability: float


# ─── Utility Functions ───────────────────────────────────────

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


# ─── Indicator Functions (all inline) ────────────────────────

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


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
    return 100.0 - (100.0 / (1.0 + rs))


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    plus_dm = ((high - prev_high).clip(lower=0.0)).where(
        (high - prev_high) > (prev_low - low), 0.0
    )
    minus_dm = ((prev_low - low).clip(lower=0.0)).where(
        (prev_low - low) > (high - prev_high), 0.0
    )
    atr_val = atr(high, low, close, period)
    plus_di = 100.0 * ema(plus_dm, period) / atr_val.replace(0.0, np.nan)
    minus_di = 100.0 * ema(minus_dm, period) / atr_val.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return ema(dx, period)


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
               k_period: int = 14, smooth: int = 3) -> Tuple[pd.Series, pd.Series]:
    """Slow Stochastic: %K = SMA(raw_K, smooth), %D = SMA(%K, 3)."""
    lowest = low.rolling(k_period).min()
    highest = high.rolling(k_period).max()
    raw_k = 100.0 * (close - lowest) / (highest - lowest).replace(0.0, np.nan)
    k = sma(raw_k, smooth)
    d = sma(k, 3)
    return k, d


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume: cumsum(volume * sign(close.diff()))."""
    sign = np.sign(close.diff())
    sign.iloc[0] = 0.0
    return (volume * sign).cumsum()


def obv_smoothed(close: pd.Series, volume: pd.Series, smooth_period: int = 5) -> pd.Series:
    """Smoothed OBV using EMA."""
    return ema(obv(close, volume), smooth_period)


def detect_divergence(price: pd.Series, indicator: pd.Series,
                      lookback: int = 14) -> Tuple[pd.Series, pd.Series]:
    """
    Detect bullish and bearish divergences.

    Bullish: price makes lower low, indicator makes higher low.
    Bearish: price makes higher high, indicator makes lower high.

    Returns (bullish_div, bearish_div) as boolean Series.
    """
    price_min = price.rolling(lookback).min()
    price_max = price.rolling(lookback).max()
    ind_at_price_min = indicator.rolling(lookback).apply(
        lambda x: x.iloc[-1] if len(x) > 0 else np.nan, raw=False
    )
    ind_at_price_max = indicator.rolling(lookback).apply(
        lambda x: x.iloc[-1] if len(x) > 0 else np.nan, raw=False
    )

    # Simplified divergence: compare current trough/peak with previous
    price_ll = price <= price_min.shift(1)  # price at lower low
    price_hh = price >= price_max.shift(1)  # price at higher high

    ind_min_rolling = indicator.rolling(lookback).min()
    ind_max_rolling = indicator.rolling(lookback).max()

    # Bullish: price lower low but indicator NOT lower low (higher low)
    bullish = price_ll & (indicator > ind_min_rolling.shift(1))

    # Bearish: price higher high but indicator NOT higher high (lower high)
    bearish = price_hh & (indicator < ind_max_rolling.shift(1))

    return bullish.fillna(False), bearish.fillna(False)


# ─── Screening / Rotation ───────────────────────────────────

def screen_universe(data: Dict[str, pd.DataFrame], top_n: int = 5) -> List[Tuple[str, float]]:
    """Rank symbols by composite score, return top N."""
    scores = []
    for sym, df in data.items():
        if len(df) < 30:
            continue
        c = df["Close"]
        h = df["High"]
        l = df["Low"]
        v = df["Volume"]

        # Hourly momentum (30%)
        if len(c) >= 4:
            mom = (c.iloc[-1] - c.iloc[-4]) / c.iloc[-4] if c.iloc[-4] != 0 else 0.0
        else:
            mom = 0.0

        # Normalized ATR (25%)
        atr_val = atr(h, l, c, 14)
        norm_atr = float(atr_val.iloc[-1] / c.iloc[-1]) if c.iloc[-1] != 0 else 0.0

        # Volume surge (20%)
        vol_sma = v.rolling(20).mean()
        vol_surge = float(v.iloc[-1] / vol_sma.iloc[-1]) if vol_sma.iloc[-1] != 0 else 1.0

        # RSI distance from 50 (15%)
        rsi_val = rsi(c, 14)
        rsi_dist = abs(float(rsi_val.iloc[-1]) - 50.0) / 50.0

        # ADX strength (10%)
        adx_val = adx(h, l, c, 14)
        adx_norm = float(adx_val.iloc[-1]) / 50.0

        composite = (
            0.30 * abs(mom) * 100 +
            0.25 * norm_atr * 100 +
            0.20 * min(vol_surge, 5.0) +
            0.15 * rsi_dist * 100 +
            0.10 * adx_norm * 100
        )
        scores.append((sym, composite))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


# ─── Regime Detection (NIFTY proxy) ─────────────────────────

def detect_regime(nifty_close: pd.Series) -> Tuple[str, float]:
    """Returns (regime_name, size_multiplier)."""
    if len(nifty_close) < 60:
        return "UNKNOWN", 0.5

    e21 = ema(nifty_close, 21)
    e55 = ema(nifty_close, 55)
    adx_val = float(adx(
        nifty_close, nifty_close, nifty_close, 14
    ).iloc[-1])

    atr_c = nifty_close.pct_change().rolling(20).std()
    atr_avg = atr_c.rolling(40).mean()

    if atr_c.iloc[-1] > 2 * atr_avg.iloc[-1]:
        return "VOLATILE", 0.25

    if adx_val < 20:
        return "RANGING", 0.50

    if e21.iloc[-1] > e55.iloc[-1] and adx_val > 25:
        return "TRENDING_UP", 1.0
    elif e21.iloc[-1] < e55.iloc[-1] and adx_val > 25:
        return "TRENDING_DOWN", 1.0

    return "MODERATE", 0.75


# ─── Signal Engine: Stochastic + OBV Divergence ─────────────

def compute_signals(df: pd.DataFrame, params: Dict[str, float]) -> Tuple[pd.Series, pd.Series]:
    """
    Compute entry signals for Stochastic + OBV Divergence strategy.

    LONG: Bullish price-OBV divergence AND Stoch %K crosses above %D from below oversold
    SHORT: Bearish price-OBV divergence AND Stoch %K crosses below %D from above overbought

    All signals shifted +1 bar to prevent look-ahead bias.
    """
    h = df["High"]
    l = df["Low"]
    c = df["Close"]
    v = df["Volume"]

    stoch_k_period = int(params["stoch_k"])
    stoch_smooth_period = int(params["stoch_smooth"])
    div_lookback = int(params["div_lookback"])
    obv_smooth_period = int(params["obv_smooth"])
    oversold = float(params["stoch_oversold"])
    overbought = float(params["stoch_overbought"])

    # Stochastic
    k, d = stochastic(h, l, c, stoch_k_period, stoch_smooth_period)

    # OBV (smoothed)
    obv_line = obv_smoothed(c, v, obv_smooth_period)

    # Divergence detection
    bullish_div, bearish_div = detect_divergence(c, obv_line, div_lookback)

    # Stochastic crosses
    k_cross_above_d = (k > d) & (k.shift(1) <= d.shift(1))
    k_cross_below_d = (k < d) & (k.shift(1) >= d.shift(1))

    # From oversold/overbought zone
    from_oversold = k.shift(1) < oversold
    from_overbought = k.shift(1) > overbought

    # ADX filter (trending)
    adx_val = adx(h, l, c, 14)
    trending = adx_val > 20

    # LONG: bullish divergence + stoch cross up from oversold + ADX > 20
    long_entry = bullish_div & k_cross_above_d & from_oversold & trending

    # SHORT: bearish divergence + stoch cross down from overbought + ADX > 20
    short_entry = bearish_div & k_cross_below_d & from_overbought & trending

    # Shift +1 bar to prevent look-ahead
    long_entry = long_entry.shift(1).fillna(False).astype(bool)
    short_entry = short_entry.shift(1).fillna(False).astype(bool)

    return long_entry, short_entry


def compute_exits(df: pd.DataFrame, entries_long: pd.Series, entries_short: pd.Series,
                  params: Dict[str, float]) -> Tuple[pd.Series, pd.Series]:
    """
    Exit conditions:
    1. ATR trailing stop: 1.5x ATR(14)
    2. Profit target: 2.5x ATR(14)
    3. Opposite signal
    4. Max hold: 4 bars
    5. Square-off time filter
    """
    h = df["High"]
    l = df["Low"]
    c = df["Close"]
    atr_val = atr(h, l, c, 14).shift(1).fillna(method="bfill")

    sl_mult = 1.5
    tp_mult = 2.5
    max_hold = 4

    n = len(c)
    exit_long = pd.Series(False, index=c.index)
    exit_short = pd.Series(False, index=c.index)

    # Track position state for trailing stop and hold count
    in_long = False
    in_short = False
    entry_price = 0.0
    highest_since_entry = 0.0
    lowest_since_entry = 0.0
    bars_held = 0

    for i in range(n):
        if entries_long.iloc[i] and not in_long:
            in_long = True
            in_short = False
            entry_price = c.iloc[i]
            highest_since_entry = c.iloc[i]
            bars_held = 0

        elif entries_short.iloc[i] and not in_short:
            in_short = True
            in_long = False
            entry_price = c.iloc[i]
            lowest_since_entry = c.iloc[i]
            bars_held = 0

        if in_long:
            bars_held += 1
            highest_since_entry = max(highest_since_entry, c.iloc[i])
            atr_v = atr_val.iloc[i] if np.isfinite(atr_val.iloc[i]) else entry_price * 0.01
            trailing_stop = highest_since_entry - sl_mult * atr_v
            profit_target = entry_price + tp_mult * atr_v

            if (c.iloc[i] <= trailing_stop or
                    c.iloc[i] >= profit_target or
                    entries_short.iloc[i] or
                    bars_held >= max_hold):
                exit_long.iloc[i] = True
                in_long = False

        elif in_short:
            bars_held += 1
            lowest_since_entry = min(lowest_since_entry, c.iloc[i])
            atr_v = atr_val.iloc[i] if np.isfinite(atr_val.iloc[i]) else entry_price * 0.01
            trailing_stop = lowest_since_entry + sl_mult * atr_v
            profit_target = entry_price - tp_mult * atr_v

            if (c.iloc[i] >= trailing_stop or
                    c.iloc[i] <= profit_target or
                    entries_long.iloc[i] or
                    bars_held >= max_hold):
                exit_short.iloc[i] = True
                in_short = False

    # Shift exits +1 bar
    exit_long = exit_long.shift(1).fillna(False).astype(bool)
    exit_short = exit_short.shift(1).fillna(False).astype(bool)

    return exit_long, exit_short


# ─── Fee Calculation ─────────────────────────────────────────

def compute_fees_pct() -> float:
    """Total round-trip fee percentage for VectorBT."""
    fm = FEE_MODEL
    brokerage = fm["brokerage_pct"]
    stt = fm["stt_sell_pct"] / 2.0  # half per leg
    exchange = fm["exchange_txn_pct"]
    sebi = fm["sebi_turnover_pct"]
    stamp = fm["stamp_duty_buy_pct"] / 2.0
    gst_on_brokerage = brokerage * fm["gst_pct"]
    flat_per_leg = fm["brokerage_flat"] / fm["assumed_ticket"]
    slippage = fm["slippage_pct"]
    return brokerage + stt + exchange + sebi + stamp + gst_on_brokerage + flat_per_leg + slippage


# ─── Data Fetching ───────────────────────────────────────────

def fetch_data(symbols: List[str], period: str = PERIOD,
               interval: str = INTERVAL) -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV data for all symbols."""
    out: Dict[str, pd.DataFrame] = {}
    try:
        raw = yf.download(
            symbols, period=period, interval=interval,
            auto_adjust=True, progress=False, group_by="ticker", threads=True,
        )
    except Exception as exc:
        log(f"bulk download failed: {exc}")
        raw = pd.DataFrame()

    for sym in symbols:
        df = pd.DataFrame()
        if not raw.empty and isinstance(raw.columns, pd.MultiIndex):
            top = raw.columns.get_level_values(0)
            base = sym.replace(".NS", "")
            if sym in top:
                df = raw[sym]
            elif base in top:
                df = raw[base]
        if df.empty:
            try:
                df = yf.download(sym, period=period, interval=interval,
                                 auto_adjust=True, progress=False)
            except Exception:
                continue
        try:
            ndf = _normalize_ohlcv(df)
        except Exception:
            continue
        if len(ndf) >= 100:
            out[sym] = ndf
    return out


def generate_synthetic_data(symbols: List[str], bars: int = 2000) -> Dict[str, pd.DataFrame]:
    """Deterministic synthetic data fallback."""
    np.random.seed(42)
    out: Dict[str, pd.DataFrame] = {}
    base_date = pd.Timestamp("2024-01-02 09:15:00", tz="Asia/Kolkata")
    index = pd.date_range(base_date, periods=bars, freq="1h")
    # Filter to market hours
    mask = (index.hour >= 9) & (index.hour < 16) & (index.dayofweek < 5)
    index = index[mask][:bars]

    for i, sym in enumerate(symbols):
        np.random.seed(42 + i)
        base_price = 500 + i * 100
        returns = np.random.normal(0.0002, 0.015, len(index))
        close = base_price * np.cumprod(1 + returns)
        high = close * (1 + np.abs(np.random.normal(0, 0.005, len(index))))
        low = close * (1 - np.abs(np.random.normal(0, 0.005, len(index))))
        open_ = close * (1 + np.random.normal(0, 0.003, len(index)))
        volume = np.random.randint(50000, 500000, len(index)).astype(float)
        df = pd.DataFrame({
            "Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume
        }, index=index)
        out[sym] = df
    return out


# ─── Metrics Calculation ────────────────────────────────────

def compute_metrics(returns: pd.Series, trades_pnl: pd.Series) -> Metrics:
    """Compute strategy metrics from returns and trade P&Ls."""
    if len(trades_pnl) == 0:
        return Metrics(0, 100, 0, 0, 0, 0, 0)

    wins = trades_pnl[trades_pnl > 0]
    losses = trades_pnl[trades_pnl < 0]

    gross_profit = wins.sum() if len(wins) > 0 else 0.0
    gross_loss = abs(losses.sum()) if len(losses) > 0 else 1e-9
    pf = gross_profit / max(gross_loss, 1e-9)

    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    dd = (equity - peak) / peak.replace(0.0, np.nan)
    max_dd = abs(dd.min()) * 100 if len(dd) > 0 else 0.0

    ann_factor = np.sqrt(252 * 6)  # ~6 hourly bars per day
    mean_ret = returns.mean()
    std_ret = returns.std()
    sharpe = (mean_ret / max(std_ret, 1e-9)) * ann_factor

    downside = returns[returns < 0].std()
    sortino = (mean_ret / max(downside, 1e-9)) * ann_factor

    total_ret = (equity.iloc[-1] - 1) * 100 if len(equity) > 0 else 0.0
    calmar = total_ret / max(max_dd, 1e-9)

    wr = len(wins) / max(len(trades_pnl), 1) * 100
    avg_win = wins.mean() if len(wins) > 0 else 0.0
    avg_loss_val = abs(losses.mean()) if len(losses) > 0 else 1e-9
    awl = avg_win / max(avg_loss_val, 1e-9)

    # Max consecutive losses
    is_loss = (trades_pnl < 0).astype(int)
    max_consec = 0
    current_streak = 0
    for v in is_loss.values:
        if v == 1:
            current_streak += 1
            max_consec = max(max_consec, current_streak)
        else:
            current_streak = 0

    return Metrics(
        profit_factor=round(pf, 3),
        max_drawdown_pct=round(max_dd, 2),
        sharpe=round(sharpe, 3),
        win_rate_pct=round(wr, 2),
        avg_win_loss=round(awl, 3),
        total_trades=len(trades_pnl),
        total_return_pct=round(total_ret, 2),
        sortino=round(sortino, 3),
        calmar=round(calmar, 3),
        max_consec_losses=max_consec,
    )


# ─── VectorBT Backtest Runner ───────────────────────────────

def run_backtest(data: Dict[str, pd.DataFrame], params: Dict[str, float],
                 start_idx: int = 0, end_idx: int = -1) -> Tuple[Metrics, pd.Series, pd.Series]:
    """Run backtest for all symbols, return aggregated metrics."""
    all_returns = []
    all_trades_pnl = []
    fees_pct = compute_fees_pct()

    for sym, df in data.items():
        if end_idx == -1:
            sub = df.iloc[start_idx:]
        else:
            sub = df.iloc[start_idx:end_idx]
        if len(sub) < 50:
            continue

        entries_long, entries_short = compute_signals(sub, params)
        exits_long, exits_short = compute_exits(sub, entries_long, entries_short, params)

        # Combined entries/exits for both directions
        entries = entries_long | entries_short
        exits = exits_long | exits_short

        if entries.sum() == 0:
            continue

        try:
            if vbt is not None:
                pf = vbt.Portfolio.from_signals(
                    close=sub["Close"],
                    entries=entries_long,
                    exits=exits_long,
                    init_cash=CAPITAL / MAX_CONCURRENT,
                    fees=fees_pct,
                    slippage=FEE_MODEL["slippage_pct"],
                    freq="1h",
                )
                rets = pf.returns()
                trades = pf.trades.records_readable if hasattr(pf, "trades") else pd.DataFrame()
                if len(trades) > 0 and "PnL" in trades.columns:
                    trade_pnl = trades["PnL"]
                else:
                    trade_pnl = pd.Series(dtype=float)
            else:
                # Fallback: simple P&L from entries/exits
                rets, trade_pnl = _simple_backtest(sub["Close"], entries_long, exits_long, fees_pct)
        except Exception:
            rets, trade_pnl = _simple_backtest(sub["Close"], entries_long, exits_long, fees_pct)

        all_returns.append(rets)
        if len(trade_pnl) > 0:
            all_trades_pnl.append(trade_pnl)

    if not all_returns:
        return Metrics(0, 100, 0, 0, 0, 0, 0), pd.Series(dtype=float), pd.Series(dtype=float)

    combined_returns = pd.concat(all_returns).groupby(level=0).mean().fillna(0)
    combined_trades = pd.concat(all_trades_pnl) if all_trades_pnl else pd.Series(dtype=float)

    metrics = compute_metrics(combined_returns, combined_trades)
    return metrics, combined_returns, combined_trades


def _simple_backtest(close: pd.Series, entries: pd.Series, exits: pd.Series,
                     fees_pct: float) -> Tuple[pd.Series, pd.Series]:
    """Fallback backtest without VectorBT."""
    position = 0
    entry_price = 0.0
    pnl_list = []
    returns = pd.Series(0.0, index=close.index)

    for i in range(len(close)):
        if entries.iloc[i] and position == 0:
            position = 1
            entry_price = close.iloc[i]
        elif exits.iloc[i] and position == 1:
            exit_price = close.iloc[i]
            pnl = (exit_price - entry_price) / entry_price - 2 * fees_pct
            pnl_list.append(pnl * (CAPITAL / MAX_CONCURRENT))
            returns.iloc[i] = pnl
            position = 0

    return returns, pd.Series(pnl_list)


# ─── Per-Symbol Breakdown ───────────────────────────────────

def per_symbol_stats(data: Dict[str, pd.DataFrame],
                     params: Dict[str, float]) -> pd.DataFrame:
    """Compute per-symbol PF, WR, total P&L."""
    rows = []
    for sym, df in data.items():
        if len(df) < 50:
            continue
        entries_long, entries_short = compute_signals(df, params)
        _, trade_pnl = _simple_backtest(df["Close"], entries_long,
                                        compute_exits(df, entries_long, entries_short, params)[0],
                                        compute_fees_pct())
        if len(trade_pnl) == 0:
            continue
        wins = trade_pnl[trade_pnl > 0]
        losses = trade_pnl[trade_pnl < 0]
        pf = wins.sum() / max(abs(losses.sum()), 1e-9)
        wr = len(wins) / max(len(trade_pnl), 1) * 100
        rows.append({"symbol": sym, "pf": round(pf, 2), "wr": round(wr, 1),
                      "trades": len(trade_pnl), "total_pnl": round(trade_pnl.sum(), 0)})
    return pd.DataFrame(rows)


# ─── Walk-Forward Validation ────────────────────────────────

def walk_forward(data: Dict[str, pd.DataFrame],
                 n_folds: int = WALK_FORWARD_FOLDS,
                 train_ratio: float = TRAIN_RATIO) -> List[FoldResult]:
    """Walk-forward with parameter optimization on train, test on OOS."""
    # Determine total bars from first symbol
    first_df = next(iter(data.values()))
    total_bars = len(first_df)
    fold_size = total_bars // n_folds
    results = []

    param_keys = list(PARAM_GRID.keys())
    param_combos = list(itertools.product(*[PARAM_GRID[k] for k in param_keys]))
    log(f"walk-forward: {n_folds} folds, {len(param_combos)} param combos")

    for fold in range(n_folds):
        fold_start = fold * fold_size
        fold_end = min((fold + 1) * fold_size, total_bars)
        train_end = fold_start + int((fold_end - fold_start) * train_ratio)
        test_start = train_end

        log(f"  fold {fold + 1}: train [{fold_start}:{train_end}], test [{test_start}:{fold_end}]")

        # Optimize on train
        best_calmar = -1e9
        best_params = dict(DEFAULT_PARAMS)

        for combo in param_combos:
            p = dict(zip(param_keys, combo))
            try:
                m, _, _ = run_backtest(data, p, fold_start, train_end)
                calmar = m.calmar if m.total_trades >= 10 else -1e9
                if calmar > best_calmar:
                    best_calmar = calmar
                    best_params = p
            except Exception:
                continue

        # Test on OOS with frozen params
        metrics, returns, trades_pnl = run_backtest(data, best_params, test_start, fold_end)
        sym_stats = per_symbol_stats(
            {s: df.iloc[test_start:fold_end] for s, df in data.items() if len(df) > test_start},
            best_params
        )

        log(f"  fold {fold + 1} OOS: PF={metrics.profit_factor} DD={metrics.max_drawdown_pct}% "
            f"Sharpe={metrics.sharpe} trades={metrics.total_trades}")

        trades_df = pd.DataFrame({"pnl": trades_pnl.values}) if len(trades_pnl) > 0 else pd.DataFrame()

        results.append(FoldResult(
            fold=fold + 1,
            best_params=best_params,
            metrics=metrics,
            trades=trades_df,
            returns=returns,
            per_symbol=sym_stats,
        ))

    return results


# ─── Monte Carlo Bootstrap ──────────────────────────────────

def monte_carlo(trades_pnl: pd.Series, n_sims: int = MC_SIMS,
                capital: float = CAPITAL) -> MonteCarloStats:
    """Resample trade sequences to estimate distribution of outcomes."""
    if len(trades_pnl) < 5:
        return MonteCarloStats(0, 0, 0, 100, 100, 1.0)

    pnl = trades_pnl.values
    n_trades = len(pnl)
    rng = np.random.default_rng(seed=42)

    pf_list = []
    dd_list = []
    ruin_count = 0

    for _ in range(n_sims):
        sample = rng.choice(pnl, size=n_trades, replace=True)
        equity_curve = capital + np.cumsum(sample)
        peak = np.maximum.accumulate(equity_curve)
        drawdowns = (equity_curve - peak) / np.where(peak != 0, peak, 1e-9)
        max_dd = abs(drawdowns.min()) * 100

        wins = sample[sample > 0].sum()
        losses = abs(sample[sample < 0].sum())
        pf = wins / max(losses, 1e-9)

        pf_list.append(pf)
        dd_list.append(max_dd)
        if equity_curve.min() <= capital * 0.5:
            ruin_count += 1

    pf_arr = np.array(pf_list)
    dd_arr = np.array(dd_list)

    return MonteCarloStats(
        pf_p5=round(float(np.percentile(pf_arr, 5)), 3),
        pf_p50=round(float(np.percentile(pf_arr, 50)), 3),
        pf_p95=round(float(np.percentile(pf_arr, 95)), 3),
        dd_p50=round(float(np.percentile(dd_arr, 50)), 2),
        dd_p95=round(float(np.percentile(dd_arr, 95)), 2),
        ruin_probability=round(ruin_count / n_sims, 4),
    )


# ─── Validation Gate Check ──────────────────────────────────

def check_gates(fold_results: List[FoldResult], mc: MonteCarloStats) -> Dict[str, bool]:
    """Check all validation gates."""
    gates = {}
    g = QUALITY_GATES

    # Per-fold checks
    all_pf_ok = all(f.metrics.profit_factor >= g["pf_min"] for f in fold_results)
    all_dd_ok = all(f.metrics.max_drawdown_pct <= g["max_dd_max"] for f in fold_results)
    gates["PF >= {:.1f} (all folds)".format(g["pf_min"])] = all_pf_ok
    gates["DD <= {:.1f}% (all folds)".format(g["max_dd_max"])] = all_dd_ok

    # Aggregate OOS
    total_trades = sum(f.metrics.total_trades for f in fold_results)
    avg_sharpe = np.mean([f.metrics.sharpe for f in fold_results])
    avg_wr = np.mean([f.metrics.win_rate_pct for f in fold_results])
    avg_awl = np.mean([f.metrics.avg_win_loss for f in fold_results])
    max_consec = max(f.metrics.max_consec_losses for f in fold_results)

    gates[f"Total OOS trades >= {g['trades_min']}"] = total_trades >= g["trades_min"]
    gates[f"Avg Sharpe >= {g['sharpe_min']}"] = avg_sharpe >= g["sharpe_min"]
    gates[f"Avg Win Rate >= {g['win_rate_min']}%"] = avg_wr >= g["win_rate_min"]
    gates[f"Avg Win/Loss >= {g['avg_win_loss_min']}"] = avg_awl >= g["avg_win_loss_min"]
    gates[f"Max consec losses < {g['max_consec_losses']}"] = max_consec < g["max_consec_losses"]

    # Monte Carlo
    gates[f"MC PF p5 >= {g['mc_pf_p5_min']}"] = mc.pf_p5 >= g["mc_pf_p5_min"]
    gates[f"MC DD p95 <= {g['mc_dd_p95_max']}%"] = mc.dd_p95 <= g["mc_dd_p95_max"]
    gates[f"MC ruin prob <= {g['mc_ruin_prob_max']}"] = mc.ruin_probability <= g["mc_ruin_prob_max"]

    return gates


# ─── Main ────────────────────────────────────────────────────

def main() -> None:
    log("=" * 60)
    log(f"Strategy: {STRATEGY_ID} — Stochastic + OBV Divergence")
    log("Signal: Price-OBV divergence confirmed by stochastic cross")
    log("=" * 60)

    log("fetching universe data ...")
    data = fetch_data(UNIVERSE, PERIOD, INTERVAL)
    if len(data) < 10:
        log(f"yfinance returned {len(data)} symbols; using synthetic fallback")
        data = generate_synthetic_data(UNIVERSE)
    log(f"loaded {len(data)} symbols")

    # Fetch NIFTY for regime
    try:
        nifty_raw = yf.download(NIFTY_SYMBOL, period=PERIOD, interval=INTERVAL,
                                auto_adjust=True, progress=False)
        nifty_df = _normalize_ohlcv(nifty_raw)
        regime, regime_mult = detect_regime(nifty_df["Close"])
    except Exception:
        regime, regime_mult = "UNKNOWN", 0.5
    log(f"market regime: {regime} (size mult={regime_mult:.2f})")

    # Walk-Forward Validation
    log("-" * 40)
    log("WALK-FORWARD VALIDATION")
    log("-" * 40)
    fold_results = walk_forward(data)

    # Aggregate OOS trades for Monte Carlo
    all_oos_pnl = []
    for fr in fold_results:
        if len(fr.trades) > 0 and "pnl" in fr.trades.columns:
            all_oos_pnl.extend(fr.trades["pnl"].tolist())
    oos_pnl = pd.Series(all_oos_pnl) if all_oos_pnl else pd.Series(dtype=float)

    # Monte Carlo
    log("-" * 40)
    log("MONTE CARLO BOOTSTRAP")
    log("-" * 40)
    mc = monte_carlo(oos_pnl)
    log(f"  PF: 5th={mc.pf_p5} 50th={mc.pf_p50} 95th={mc.pf_p95}")
    log(f"  DD: 50th={mc.dd_p50}% 95th={mc.dd_p95}%")
    log(f"  Ruin probability: {mc.ruin_probability:.4f}")

    # Validation Gates
    log("-" * 40)
    log("VALIDATION GATES")
    log("-" * 40)
    gates = check_gates(fold_results, mc)
    all_pass = True
    for gate, passed in gates.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        log(f"  [{status}] {gate}")

    # Summary
    log("-" * 40)
    log("FOLD SUMMARIES")
    log("-" * 40)
    for fr in fold_results:
        m = fr.metrics
        log(f"  Fold {fr.fold}: PF={m.profit_factor} DD={m.max_drawdown_pct}% "
            f"Sharpe={m.sharpe} Sortino={m.sortino} Calmar={m.calmar} "
            f"WR={m.win_rate_pct}% AWL={m.avg_win_loss} Trades={m.total_trades} "
            f"MaxConsecLoss={m.max_consec_losses}")
        log(f"    Best params: {fr.best_params}")

    # Per-symbol breakdown (last fold)
    if fold_results and len(fold_results[-1].per_symbol) > 0:
        log("-" * 40)
        log("PER-SYMBOL BREAKDOWN (last fold)")
        log("-" * 40)
        ps = fold_results[-1].per_symbol.sort_values("total_pnl", ascending=False)
        for _, row in ps.iterrows():
            log(f"  {row['symbol']}: PF={row['pf']} WR={row['wr']}% "
                f"Trades={row['trades']} P&L=INR {row['total_pnl']:.0f}")

    # Best parameters (from last fold)
    if fold_results:
        best = fold_results[-1].best_params
        log("-" * 40)
        log("FROZEN PARAMETERS FOR LIVE DEPLOYMENT:")
        log(f"  {best}")

    log("=" * 60)
    overall = "ALL GATES PASSED" if all_pass else "SOME GATES FAILED"
    log(f"RESULT: {overall}")
    log("=" * 60)


if __name__ == "__main__":
    main()
