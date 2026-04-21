"""
ATR channel trend-following v2 strategy (NSE 30-symbol universe).

- VectorBT portfolio simulation
- yfinance quick probe + deterministic synthetic fallback
- Walk-forward validation
- Monte Carlo bootstrap on out-of-sample trades
- Indian intraday fee model + explicit quality gates

Run:
    pip install vectorbt yfinance pandas numpy
    python3 atr_channel_trend_v2_backtest.py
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

STRATEGY_ID = "ATR-CHANNEL-TREND-V2-WF"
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
MAX_POSITION_PCT = 0.10
INTERVAL = "30m"
PERIOD = "90d"

ENTRY_START = (9, 50)
ENTRY_CUTOFF = (14, 40)
SQUARE_OFF = (15, 15)

WALK_FORWARD_FOLDS = 3
TRAIN_RATIO = 0.68
MC_SIMS = 1200

PARAM_GRID: Dict[str, Sequence[float]] = {
    "atr_mult": [1.3, 1.6],
    "breakout_buffer": [0.0007, 0.0014],
    "vol_ratio_min": [0.90, 1.05],
    "top_n": [4, 5],
    "sl_atr": [1.5, 1.8],
    "tp_atr": [2.6, 3.2],
    "trend_slope_min": [0.00035, 0.00070],
    "regime_vol_q": [0.70],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "atr_mult": 1.5,
    "breakout_buffer": 0.0010,
    "vol_ratio_min": 1.00,
    "top_n": 5,
    "sl_atr": 1.6,
    "tp_atr": 3.0,
    "trend_slope_min": 0.00055,
    "regime_vol_q": 0.70,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.15,
    "max_dd_max": 18.0,
    "sharpe_min": 0.80,
    "win_rate_min": 38.0,
    "avg_win_loss_min": 1.10,
    "trades_min": 60,
    "mc_pf_p5_min": 0.90,
    "mc_dd_p95_max": 30.0,
    "mc_ruin_prob_max": 0.18,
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


def blended_fee_pct() -> float:
    brokerage = FEE_MODEL["brokerage_pct"]
    txn = FEE_MODEL["exchange_txn_pct"]
    sebi = FEE_MODEL["sebi_turnover_pct"]
    stt_half = FEE_MODEL["stt_sell_pct"] / 2.0
    stamp_half = FEE_MODEL["stamp_duty_buy_pct"] / 2.0
    gst = FEE_MODEL["gst_pct"] * (brokerage + txn)
    slippage = FEE_MODEL["slippage_pct"]
    return brokerage + txn + sebi + stt_half + stamp_half + gst + slippage


def synthetic_universe(symbols: Sequence[str], bars: int = 3600) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(20260413)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("30min")
    idx = pd.date_range(end=end_ts, periods=bars, freq="30min")
    idx = idx[market_time_mask(idx).values]

    day = pd.Series(idx.tz_convert("Asia/Kolkata").date, index=idx)
    first_bar = pd.Series(1, index=idx).groupby(day).cumsum() == 1

    regime = np.sign(np.sin(np.linspace(0, 22 * np.pi, len(idx))))
    regime[regime == 0] = 1.0
    market_noise = rng.normal(0.0, 0.0017, len(idx))

    def make_price_series(start: float, beta: float, idio_scale: float) -> pd.Series:
        price = np.zeros(len(idx), dtype=float)
        price[0] = start
        prev_ret = 0.0

        for i in range(1, len(idx)):
            day_changed = day.iloc[i] != day.iloc[i - 1]
            if day_changed:
                gap = rng.normal(0.0, 0.0045) + regime[i] * rng.normal(0.0012, 0.0008)
                price[i] = max(1.0, price[i - 1] * (1.0 + gap))
                prev_ret = 0.0
                continue

            drift = regime[i] * 0.00028
            ret_i = beta * market_noise[i] + drift + (0.32 * prev_ret) + rng.normal(0.0, idio_scale)
            price[i] = max(1.0, price[i - 1] * (1.0 + ret_i))
            prev_ret = ret_i

        return pd.Series(price, index=idx)

    nifty_close = make_price_series(22400.0, beta=1.0, idio_scale=0.0008)
    nifty = pd.DataFrame(index=idx)
    nifty["Close"] = nifty_close
    nifty["Open"] = nifty["Close"].shift(1).fillna(nifty["Close"]) * (1 + rng.normal(0, 0.0008, len(idx)))
    nifty.loc[first_bar, "Open"] = nifty.loc[first_bar, "Close"] * (1 + rng.normal(0, 0.0006, int(first_bar.sum())))
    width = np.abs(rng.normal(0.0015, 0.0006, len(idx)))
    nifty["High"] = np.maximum(nifty["Open"], nifty["Close"]) * (1.0 + width)
    nifty["Low"] = np.minimum(nifty["Open"], nifty["Close"]) * (1.0 - width)
    nifty["Volume"] = rng.integers(1_100_000, 3_500_000, len(idx))

    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        beta = rng.uniform(0.65, 1.35)
        idio = rng.uniform(0.0010, 0.0033)
        close = make_price_series(rng.uniform(120, 2800), beta=beta, idio_scale=idio)

        df = pd.DataFrame(index=idx)
        df["Close"] = close
        df["Open"] = df["Close"].shift(1).fillna(df["Close"]) * (1 + rng.normal(0, 0.0011, len(idx)))
        df.loc[first_bar, "Open"] = df.loc[first_bar, "Close"] * (1 + rng.normal(0, 0.0009, int(first_bar.sum())))
        span = np.abs(rng.normal(0.0017, 0.0007, len(idx)))
        df["High"] = np.maximum(df["Open"], df["Close"]) * (1.0 + span)
        df["Low"] = np.minimum(df["Open"], df["Close"]) * (1.0 - span)

        base_vol = rng.integers(180_000, 2_500_000)
        momentum_boost = np.where(np.sign(np.diff(np.r_[df["Close"].iloc[0], df["Close"]])) == regime, 1.25, 0.95)
        df["Volume"] = np.clip(base_vol * momentum_boost * (1.0 + rng.normal(0.0, 0.22, len(idx))), 40_000, None)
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

        if len(ndf) >= 280:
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


def market_regime(nifty_df: pd.DataFrame, idx: pd.DatetimeIndex, params: Dict[str, float]) -> pd.Series:
    n = nifty_df.reindex(idx).ffill().dropna()
    c = n["Close"]
    h = n["High"]
    l = n["Low"]

    e34 = ema(c, 34)
    e144 = ema(c, 144)
    tr = atr(h, l, c, 14)
    rv = c.pct_change().rolling(24).std()
    rv_q = rv.rolling(220).quantile(float(params["regime_vol_q"])).fillna(rv.median())

    trend_mag = ((e34 - e144).abs() / c.replace(0.0, np.nan)).fillna(0.0)
    slope = e144.pct_change(8).fillna(0.0).abs()
    atr_pct = (tr / c.replace(0.0, np.nan)).fillna(0.0)

    strong = (trend_mag > 0.0055) & (slope > float(params["trend_slope_min"]) * 0.8) & (rv < rv_q * 1.35)
    stressed = (rv > rv_q * 1.60) | (atr_pct > atr_pct.rolling(160).quantile(0.85).fillna(atr_pct.median()))

    mult = pd.Series(0.62, index=n.index)
    mult.loc[strong] = 1.02
    mult.loc[stressed] = 0.38

    return mult.reindex(idx).fillna(0.62).shift(1).fillna(0.62)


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

    atr_mult = float(params["atr_mult"])
    breakout_buffer = float(params["breakout_buffer"])
    vol_ratio_min = float(params["vol_ratio_min"])
    trend_slope_min = float(params["trend_slope_min"])
    sl_atr = float(params["sl_atr"])
    tp_atr = float(params["tp_atr"])

    nifty_close = nifty_df.reindex(idx).ffill()["Close"]
    nifty_mom = nifty_close.pct_change(20).fillna(0.0)

    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        h = frame["High"]
        l = frame["Low"]
        c = frame["Close"]
        v = frame["Volume"]

        e21 = ema(c, 21)
        e34 = ema(c, 34)
        e89 = ema(c, 89)
        atr_s = atr(h, l, c, 14)

        upper = e34 + (atr_mult * atr_s)
        lower = e34 - (atr_mult * atr_s)

        breakout_up = (c > upper * (1.0 + breakout_buffer)) & (c.shift(1) <= upper.shift(1) * (1.0 + breakout_buffer))
        breakout_dn = (c < lower * (1.0 - breakout_buffer)) & (c.shift(1) >= lower.shift(1) * (1.0 - breakout_buffer))

        vol_ratio = v / v.rolling(34).median().replace(0.0, np.nan)
        trend_strength = ((e21 - e89) / c.replace(0.0, np.nan)).fillna(0.0)
        slow_slope = e89.pct_change(8).fillna(0.0)
        rel_strength = c.pct_change(20).fillna(0.0) - nifty_mom
        channel_width = ((upper - lower) / c.replace(0.0, np.nan)).fillna(0.0)

        long_cond = (
            breakout_up
            & (e21 > e89)
            & (slow_slope > trend_slope_min)
            & (vol_ratio > vol_ratio_min)
            & (rel_strength > -0.01)
            & (regime_mult > 0.45)
        )
        short_cond = (
            breakout_dn
            & (e21 < e89)
            & (slow_slope < -trend_slope_min)
            & (vol_ratio > vol_ratio_min)
            & (rel_strength < 0.01)
            & (regime_mult > 0.45)
        )

        long_exit = (
            (c < e34)
            | (e21 < e89)
            | (c < upper.shift(1))
            | (rel_strength < -0.03)
            | (regime_mult < 0.32)
        )
        short_exit = (
            (c > e34)
            | (e21 > e89)
            | (c > lower.shift(1))
            | (rel_strength > 0.03)
            | (regime_mult < 0.32)
        )

        break_up_score = ((c - upper) / atr_s.replace(0.0, np.nan)).clip(lower=0.0, upper=4.0).fillna(0.0)
        break_dn_score = ((lower - c) / atr_s.replace(0.0, np.nan)).clip(lower=0.0, upper=4.0).fillna(0.0)
        trend_up_score = (trend_strength * 300.0).clip(lower=-2.0, upper=4.0)
        trend_dn_score = (-trend_strength * 300.0).clip(lower=-2.0, upper=4.0)
        vol_score = vol_ratio.clip(lower=0.0, upper=3.0).fillna(0.0)
        rs_up_score = (rel_strength * 120.0).clip(lower=-2.0, upper=3.0)
        rs_dn_score = (-rel_strength * 120.0).clip(lower=-2.0, upper=3.0)
        width_score = (channel_width * 500.0).clip(lower=0.0, upper=3.0)

        long_score = (
            0.34 * break_up_score
            + 0.24 * trend_up_score
            + 0.18 * vol_score
            + 0.14 * rs_up_score
            + 0.10 * width_score
        ) * regime_mult

        short_score = (
            0.34 * break_dn_score
            + 0.24 * trend_dn_score
            + 0.18 * vol_score
            + 0.14 * rs_dn_score
            + 0.10 * width_score
        ) * regime_mult

        atr_pct = (atr_s / c.replace(0.0, np.nan)).clip(lower=0.0012, upper=0.05)
        sl_pct = (atr_pct * sl_atr).clip(lower=0.0035, upper=0.12)
        tp_dynamic = tp_atr + (trend_strength.abs() * 150.0).clip(lower=0.0, upper=1.2)
        tp_pct = (atr_pct * tp_dynamic).clip(lower=0.0060, upper=0.22)

        confidence = (pd.concat([long_score, short_score], axis=1).max(axis=1) / 2.8).clip(lower=0.40, upper=1.40)
        risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * confidence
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

    long_ranks = long_score_df.where(long_raw, np.nan).rank(axis=1, method="first", ascending=False)
    short_ranks = short_score_df.where(short_raw, np.nan).rank(axis=1, method="first", ascending=False)

    top_n = int(params["top_n"])
    long_sel = long_raw & (long_ranks <= top_n)
    short_sel = short_raw & (short_ranks <= top_n)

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

    ann = math.sqrt(252 * 13)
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

    regime = market_regime(nifty_df, idx, params)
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
        freq="30min",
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
    if m.total_trades < 35:
        return -1e9
    penalty_dd = max(0.0, m.max_drawdown_pct - 16.0) * 0.09
    return (m.profit_factor * 2.0) + (m.sharpe * 0.9) + (m.win_rate_pct * 0.015) - penalty_dd


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 550:
        raise ValueError("not enough bars for walk-forward")

    split0 = int(len(idx) * TRAIN_RATIO)
    test_chunk = max(140, int((len(idx) - split0) / WALK_FORWARD_FOLDS))

    combos = parameter_grid(PARAM_GRID)
    folds: List[FoldResult] = []

    for fold in range(WALK_FORWARD_FOLDS):
        train_end_i = split0 + fold * test_chunk
        test_start_i = train_end_i
        test_end_i = min(test_start_i + test_chunk, len(idx) - 1)
        if test_end_i <= test_start_i + 80:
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
        ann = math.sqrt(252 * 13)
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
