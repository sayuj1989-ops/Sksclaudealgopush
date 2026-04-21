"""
Volatility expansion with squeeze-release strategy for NSE 30-symbol universe.

Key properties:
- VectorBT portfolio simulation
- Mandatory yfinance quick probe + deterministic synthetic fallback
- Walk-forward validation
- Monte Carlo bootstrap on out-of-sample trade returns
- Indian intraday fee/slippage model
- +1 bar signal shift to avoid look-ahead bias

Run:
    pip install vectorbt yfinance pandas numpy
    python3 volatility_expansion_squeeze_backtest.py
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

STRATEGY_ID = "VOL-EXP-SQZ-WF"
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
RISK_PER_TRADE = 0.006
MAX_POSITION_PCT = 0.20
INTERVAL = "30m"
PERIOD = "90d"

ENTRY_START = (9, 45)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)

TOP_N_BASE = 3
WALK_FORWARD_FOLDS = 3
TRAIN_RATIO = 0.68
MC_SIMS = 1500

PARAM_GRID: Dict[str, Sequence[float]] = {
    "compression_q": [0.16, 0.22, 0.28],
    "release_min": [0.12, 0.18],
    "volume_min": [1.00, 1.15],
    "sl_atr": [1.45, 1.80],
    "tp_atr": [2.10, 2.60],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "compression_q": 0.22,
    "release_min": 0.15,
    "volume_min": 1.10,
    "sl_atr": 1.65,
    "tp_atr": 2.40,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.12,
    "max_dd_max": 15.0,
    "sharpe_min": 0.80,
    "win_rate_min": 41.0,
    "avg_win_loss_min": 1.05,
    "trades_min": 45,
    "mc_pf_p5_min": 0.82,
    "mc_dd_p95_max": 30.0,
    "mc_ruin_prob_max": 0.22,
}

FEE_MODEL: Dict[str, float] = {
    "brokerage_pct": 0.0003,
    "exchange_txn_pct": 0.0000345,
    "sebi_turnover_pct": 0.000001,
    "stt_sell_pct": 0.00025,
    "stamp_duty_buy_pct": 0.00003,
    "gst_pct": 0.18,
    "slippage_pct": 0.00020,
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
    need = ["Open", "High", "Low", "Close", "Volume"]
    out = out[need].dropna()
    out = _ensure_ist_index(out)
    out = out[market_time_mask(out.index).values]
    return out


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=max(3, period // 4)).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def blended_fee_pct() -> float:
    ticket = FEE_MODEL["assumed_ticket"]
    uncapped_brokerage = FEE_MODEL["brokerage_pct"] * ticket
    brokerage = min(uncapped_brokerage, 20.0) / ticket
    txn = FEE_MODEL["exchange_txn_pct"]
    sebi = FEE_MODEL["sebi_turnover_pct"]
    gst = FEE_MODEL["gst_pct"] * (brokerage + txn)
    taxes_half_turn = 0.5 * (FEE_MODEL["stt_sell_pct"] + FEE_MODEL["stamp_duty_buy_pct"])
    return brokerage + txn + sebi + gst + taxes_half_turn + FEE_MODEL["slippage_pct"]


def synthetic_universe(symbols: Sequence[str], bars: int = 3400) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(2026041321)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("30min")
    idx = pd.date_range(end=end_ts, periods=bars, freq="30min")
    idx = idx[market_time_mask(idx).values]

    n = len(idx)
    t = np.linspace(0.0, 14.0, n)
    vol_wave = 0.0011 + 0.0012 * (np.sin(t) ** 2)
    drift = 0.00008 * np.sign(np.sin(t * 0.55))
    market_ret = drift + rng.normal(0.0, vol_wave, n)

    def make_ohlcv(close_s: pd.Series, vol_low: int, vol_high: int) -> pd.DataFrame:
        c = close_s
        o = c.shift(1).fillna(c.iloc[0]) * (1.0 + rng.normal(0.0, 0.0007, len(c)))
        width = np.abs(rng.normal(0.0017, 0.0006, len(c)))
        h = np.maximum(o, c) * (1.0 + width)
        l = np.minimum(o, c) * (1.0 - width)
        v = rng.integers(vol_low, vol_high, len(c))
        return pd.DataFrame({"Open": o.values, "High": h.values, "Low": l.values, "Close": c.values, "Volume": v}, index=idx)

    log_mkt = np.log(22450.0) + np.cumsum(market_ret)
    nifty_close = pd.Series(np.exp(log_mkt), index=idx)
    nifty = make_ohlcv(nifty_close, 1_200_000, 3_200_000)

    out: Dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols):
        beta = rng.uniform(0.70, 1.30)
        idio_base = rng.uniform(0.0009, 0.0024)
        burst = (np.sin(t * rng.uniform(1.2, 2.4) + i * 0.4) > 0.7).astype(float)
        idio_vol = idio_base * (1.0 + 1.6 * burst)

        alpha = 0.00006 * np.sin(t * 0.9 + i * 0.33)
        noise = rng.normal(0.0, idio_vol, n)

        pulse = np.zeros(n)
        pulse_ix = rng.choice(np.arange(30, n - 30), size=max(22, n // 170), replace=False)
        pulse[pulse_ix] = rng.normal(0.0, 0.013, len(pulse_ix))
        pulse = pd.Series(pulse).rolling(3, min_periods=1).mean().to_numpy()

        log_px = np.log(rng.uniform(130.0, 2600.0)) + np.cumsum(beta * market_ret + alpha + noise + pulse)
        close = pd.Series(np.exp(log_px), index=idx)
        df = make_ohlcv(close, 75_000, 2_300_000)

        vol_boost = 1.0 + 0.7 * burst
        df["Volume"] = np.clip(df["Volume"].to_numpy(dtype=float) * vol_boost, 45_000, None)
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


def market_regime(nifty_df: pd.DataFrame, idx: pd.DatetimeIndex) -> Tuple[pd.Series, pd.Series]:
    n = nifty_df.reindex(idx).ffill().dropna()
    c = n["Close"]

    e34 = ema(c, 34)
    e144 = ema(c, 144)
    rv = c.pct_change().rolling(28).std().fillna(0.0)
    rv_q80 = rv.rolling(180).quantile(0.80).fillna(rv.quantile(0.80))
    rv_q92 = rv.rolling(180).quantile(0.92).fillna(rv.quantile(0.92))

    risk_on = (e34 > e144) & (rv <= rv_q80 * 1.10)
    stressed = rv >= rv_q92

    mult = pd.Series(0.85, index=idx, dtype=float)
    mult[risk_on] = 1.15
    mult[stressed] = 0.55

    top_n = pd.Series(TOP_N_BASE, index=idx, dtype=int)
    top_n[risk_on] = TOP_N_BASE + 1
    top_n[stressed] = max(1, TOP_N_BASE - 1)

    return mult, top_n


def entry_window_mask(idx: pd.DatetimeIndex) -> pd.Series:
    h = idx.hour
    m = idx.minute
    after_start = (h > ENTRY_START[0]) | ((h == ENTRY_START[0]) & (m >= ENTRY_START[1]))
    before_end = (h < ENTRY_CUTOFF[0]) | ((h == ENTRY_CUTOFF[0]) & (m <= ENTRY_CUTOFF[1]))
    return pd.Series(after_start & before_end, index=idx)


def square_off_mask(idx: pd.DatetimeIndex) -> pd.Series:
    h = idx.hour
    m = idx.minute
    return pd.Series((h > SQUARE_OFF[0]) | ((h == SQUARE_OFF[0]) & (m >= SQUARE_OFF[1])), index=idx)


def rotate_top_n(
    raw_signal_df: pd.DataFrame,
    score_df: pd.DataFrame,
    top_n_series: pd.Series,
) -> pd.DataFrame:
    ranks = score_df.rank(axis=1, ascending=False, method="first")
    top_cut = pd.DataFrame(np.repeat(top_n_series.values.reshape(-1, 1), len(score_df.columns), axis=1), index=score_df.index, columns=score_df.columns)
    return raw_signal_df & (ranks <= top_cut)


def build_signal_matrices(
    data: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
    params: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    regime_mult, top_n = market_regime(nifty_df, idx)
    entry_mask = entry_window_mask(idx)
    sq_mask = square_off_mask(idx)

    close_px = pd.DataFrame(index=idx)
    raw_long = pd.DataFrame(False, index=idx, columns=list(data.keys()))
    raw_short = pd.DataFrame(False, index=idx, columns=list(data.keys()))
    raw_exit_long = pd.DataFrame(False, index=idx, columns=list(data.keys()))
    raw_exit_short = pd.DataFrame(False, index=idx, columns=list(data.keys()))
    long_score = pd.DataFrame(0.0, index=idx, columns=list(data.keys()))
    short_score = pd.DataFrame(0.0, index=idx, columns=list(data.keys()))
    size_mat = pd.DataFrame(0.0, index=idx, columns=list(data.keys()))

    lb = 20

    for sym, df in data.items():
        w = df.reindex(idx).ffill().dropna()
        c = w["Close"]
        h = w["High"]
        l = w["Low"]
        v = w["Volume"]

        e21 = ema(c, 21)
        e55 = ema(c, 55)
        e144 = ema(c, 144)

        atr_v = atr(h, l, c, 14)
        atr_pct = (atr_v / c.replace(0.0, np.nan)).fillna(0.01).clip(lower=0.002)

        bb_mid = sma(c, 20)
        bb_std = c.rolling(20, min_periods=10).std().fillna(0.0)
        bb_up = bb_mid + 2.0 * bb_std
        bb_dn = bb_mid - 2.0 * bb_std
        bb_width = ((bb_up - bb_dn) / bb_mid.replace(0.0, np.nan)).fillna(0.0).clip(lower=0.0)

        kc_mid = ema(c, 20)
        kc_up = kc_mid + 1.5 * atr_v
        kc_dn = kc_mid - 1.5 * atr_v
        kc_width = ((kc_up - kc_dn) / kc_mid.replace(0.0, np.nan)).fillna(0.0).clip(lower=1e-8)

        compression = (bb_width / kc_width).clip(0.0, 5.0)
        comp_min = compression.rolling(120, min_periods=20).min()
        comp_max = compression.rolling(120, min_periods=20).max()
        comp_span = (comp_max - comp_min).replace(0.0, np.nan)
        compression_pct = ((compression - comp_min) / comp_span).fillna(0.5)

        width_delta = (bb_width - bb_width.rolling(5, min_periods=2).mean())
        width_delta = width_delta / bb_width.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
        width_delta = width_delta.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        vol_ratio = (v / v.rolling(20, min_periods=5).mean().replace(0.0, np.nan)).fillna(1.0)
        mom = c.pct_change(4).fillna(0.0)

        breakout_up = c > h.shift(1).rolling(lb, min_periods=5).max()
        breakout_dn = c < l.shift(1).rolling(lb, min_periods=5).min()

        released = (compression_pct.shift(1) <= params["compression_q"]) & (compression_pct > params["compression_q"])
        released &= width_delta > params["release_min"]

        trend_up = (e55 > e144) & (e21 > e55)
        trend_dn = (e55 < e144) & (e21 < e55)

        long_raw = released & breakout_up & trend_up & (vol_ratio >= params["volume_min"]) & (mom > 0.0)
        short_raw = released & breakout_dn & trend_dn & (vol_ratio >= params["volume_min"]) & (mom < 0.0)

        score_base = width_delta.clip(lower=0.0) * vol_ratio.clip(upper=3.0)
        long_alpha = ((e55 - e144) / c.replace(0.0, np.nan)).clip(lower=0.0).fillna(0.0)
        short_alpha = ((e144 - e55) / c.replace(0.0, np.nan)).clip(lower=0.0).fillna(0.0)

        long_score[sym] = (score_base * (1.0 + long_alpha * 90.0)).fillna(0.0)
        short_score[sym] = (score_base * (1.0 + short_alpha * 90.0)).fillna(0.0)

        long_exit = (c < e21) | (mom < -0.004) | (width_delta < -0.08)
        short_exit = (c > e21) | (mom > 0.004) | (width_delta < -0.08)

        dyn_floor = np.maximum(atr_pct.to_numpy(dtype=float), 0.0032)
        conv = np.maximum(score_base.fillna(0.0).to_numpy(dtype=float), 0.25)
        conv = np.clip(conv, 0.25, 1.8)
        rm = regime_mult.reindex(idx).to_numpy(dtype=float)

        pos_frac = (RISK_PER_TRADE * conv * rm) / dyn_floor
        pos_frac = np.clip(pos_frac, 0.0, MAX_POSITION_PCT)

        close_px[sym] = c
        raw_long[sym] = long_raw.fillna(False)
        raw_short[sym] = short_raw.fillna(False)
        raw_exit_long[sym] = long_exit.fillna(False)
        raw_exit_short[sym] = short_exit.fillna(False)
        size_mat[sym] = pos_frac

    long_entries = rotate_top_n(raw_long, long_score, top_n) & entry_mask.values.reshape(-1, 1)
    short_entries = rotate_top_n(raw_short, short_score, top_n) & entry_mask.values.reshape(-1, 1)

    long_exits = raw_exit_long | sq_mask.values.reshape(-1, 1)
    short_exits = raw_exit_short | sq_mask.values.reshape(-1, 1)

    long_entries = long_entries.shift(1).fillna(False)
    short_entries = short_entries.shift(1).fillna(False)
    long_exits = long_exits.shift(1).fillna(False)
    short_exits = short_exits.shift(1).fillna(False)
    size_shift = size_mat.shift(1).fillna(0.0)

    both = long_entries & short_entries
    if bool(both.any().any()):
        short_entries[both] = False

    return close_px, long_entries, long_exits, short_entries, short_exits, size_shift


def map_trade_columns(df: pd.DataFrame) -> Dict[str, str]:
    col_map: Dict[str, str] = {}
    for col in df.columns:
        key = str(col).lower()
        if key == "column":
            col_map["symbol"] = col
        elif key in {"entry idx", "entry_index", "entry timestamp", "entry_timestamp"}:
            col_map["entry_time"] = col
        elif key in {"exit idx", "exit_index", "exit timestamp", "exit_timestamp"}:
            col_map["exit_time"] = col
        elif key in {"pnl", "p&l"}:
            col_map["pnl"] = col
        elif key in {"return", "ret"}:
            col_map["ret"] = col
        elif key in {"direction", "side"}:
            col_map["direction"] = col
    return col_map


def extract_closed_trades(pf: Any, symbols: Sequence[str]) -> pd.DataFrame:
    trades_obj = pf.trades
    if hasattr(trades_obj, "records_readable"):
        raw = trades_obj.records_readable
    elif hasattr(trades_obj, "records"):
        raw = trades_obj.records
    else:
        raw = pd.DataFrame()

    trades_df = pd.DataFrame(raw)
    if trades_df.empty:
        return pd.DataFrame(columns=["symbol", "entry_time", "exit_time", "pnl", "ret", "direction"])

    col_map = map_trade_columns(trades_df)
    symbol_col = col_map.get("symbol")
    if symbol_col and pd.api.types.is_integer_dtype(trades_df[symbol_col]):
        mapper = {i: sym for i, sym in enumerate(symbols)}
        trades_df[symbol_col] = trades_df[symbol_col].map(mapper).fillna(trades_df[symbol_col].astype(str))

    out = pd.DataFrame()
    out["symbol"] = trades_df[col_map["symbol"]] if "symbol" in col_map else "UNK"
    out["entry_time"] = trades_df[col_map["entry_time"]] if "entry_time" in col_map else pd.NaT
    out["exit_time"] = trades_df[col_map["exit_time"]] if "exit_time" in col_map else pd.NaT
    out["pnl"] = pd.to_numeric(trades_df[col_map["pnl"]], errors="coerce") if "pnl" in col_map else 0.0
    out["ret"] = pd.to_numeric(trades_df[col_map["ret"]], errors="coerce") if "ret" in col_map else 0.0
    out["direction"] = trades_df[col_map["direction"]].astype(str) if "direction" in col_map else "NA"
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["pnl", "ret"])
    return out


def profit_factor(trade_pnl: pd.Series) -> float:
    gross_win = trade_pnl[trade_pnl > 0].sum()
    gross_loss = trade_pnl[trade_pnl < 0].sum()
    if gross_loss == 0:
        return float("inf") if gross_win > 0 else 0.0
    return float(gross_win / abs(gross_loss))


def compute_metrics(pf: Any, trades: pd.DataFrame) -> Metrics:
    rets = pf.returns().dropna()
    ann = math.sqrt(252 * 13)
    std = rets.std(ddof=0)
    sharpe = float((rets.mean() / std) * ann) if std > 0 else 0.0

    if len(rets):
        eq = (1.0 + rets).cumprod()
        dd = float(abs((eq / eq.cummax() - 1.0).min()) * 100.0)
        total_return = float((eq.iloc[-1] - 1.0) * 100.0)
    else:
        dd = 0.0
        total_return = 0.0

    pnl = trades["pnl"] if not trades.empty else pd.Series(dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    return Metrics(
        profit_factor=profit_factor(pnl) if len(pnl) else 0.0,
        max_drawdown_pct=dd,
        sharpe=sharpe,
        win_rate_pct=float((len(wins) / len(pnl)) * 100.0) if len(pnl) else 0.0,
        avg_win_loss=float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else 0.0,
        total_trades=int(len(pnl)),
        total_return_pct=total_return,
    )


def run_backtest(
    data: Dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    params: Dict[str, float],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> Tuple[Any, Metrics, pd.DataFrame, pd.Series, pd.Series]:
    idx_all = common_index(data, nifty_df)
    idx = idx_all[(idx_all >= start) & (idx_all <= end)]
    if len(idx) < 120:
        raise RuntimeError("insufficient_index_window")

    c, le, lx, se, sx, sz = build_signal_matrices(data, nifty_df, idx, params)

    pf = vbt.Portfolio.from_signals(
        close=c,
        entries=le,
        exits=lx,
        short_entries=se,
        short_exits=sx,
        size=sz,
        size_type="percent",
        init_cash=CAPITAL,
        fees=blended_fee_pct(),
        slippage=FEE_MODEL["slippage_pct"],
        cash_sharing=True,
        upon_opposite_entry="close",
        freq="30min",
    )

    trades = extract_closed_trades(pf, list(c.columns))
    metrics = compute_metrics(pf, trades)
    ret = pf.returns().dropna()
    per_symbol = trades.groupby("symbol")["pnl"].sum().sort_values(ascending=False) if not trades.empty else pd.Series(dtype=float)

    return pf, metrics, trades, ret, per_symbol


def parameter_grid(grid: Dict[str, Sequence[float]]) -> List[Dict[str, float]]:
    keys = list(grid.keys())
    values = list(grid.values())
    out: List[Dict[str, float]] = []
    for combo in itertools.product(*values):
        out.append({k: float(v) for k, v in zip(keys, combo)})
    return out


def score_metrics(m: Metrics) -> float:
    return (m.profit_factor * 2.3) + (m.sharpe * 0.9) - (m.max_drawdown_pct * 0.07) + (m.avg_win_loss * 0.6)


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 320:
        fallback_start = idx[int(len(idx) * 0.7)]
        fallback_end = idx[-1]
        _, test_m, test_trades, test_ret, per_sym = run_backtest(data, nifty_df, DEFAULT_PARAMS, fallback_start, fallback_end)
        return [
            FoldResult(
                fold=1,
                best_params=dict(DEFAULT_PARAMS),
                metrics=test_m,
                trades=test_trades,
                returns=test_ret,
                per_symbol=per_sym,
            )
        ]

    folds: List[FoldResult] = []
    n = len(idx)
    fold_span = max(160, n // WALK_FORWARD_FOLDS)
    grid = parameter_grid(PARAM_GRID)

    for fold in range(WALK_FORWARD_FOLDS):
        fold_start_i = fold * fold_span
        if fold_start_i + fold_span >= n - 1:
            break

        fold_end_i = min(n - 1, fold_start_i + fold_span)
        fold_idx = idx[fold_start_i:fold_end_i]
        if len(fold_idx) < 140:
            continue

        split_i = int(len(fold_idx) * TRAIN_RATIO)
        train_idx = fold_idx[:split_i]
        test_idx = fold_idx[split_i:]

        if len(train_idx) < 90 or len(test_idx) < 40:
            continue

        train_start = train_idx[0]
        train_end = train_idx[-1]
        test_start = test_idx[0]
        test_end = test_idx[-1]

        best_score = -1e18
        best_params = dict(DEFAULT_PARAMS)

        for params in grid:
            try:
                _, m, _, _, _ = run_backtest(data, nifty_df, params, train_start, train_end)
            except Exception:
                continue
            sc = score_metrics(m)
            if sc > best_score:
                best_score = sc
                best_params = dict(params)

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

    rng = np.random.default_rng(2026041322)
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
    print("Gate design note       : thresholds target robust squeeze-release expansion with controlled downside")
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
