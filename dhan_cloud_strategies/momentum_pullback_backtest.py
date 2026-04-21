"""
Momentum pullback continuation strategy (NSE universe, 30 symbols).

- VectorBT portfolio simulation
- yfinance data source with deterministic synthetic fallback
- Walk-forward validation
- Monte Carlo bootstrap on out-of-sample trades
- Indian intraday fee model + explicit gate checks

Run:
    pip install vectorbt yfinance pandas numpy
    python3 momentum_pullback_backtest.py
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
except Exception as exc:  # pragma: no cover
    vbt = None
    _VBT_IMPORT_ERROR = exc
else:
    _VBT_IMPORT_ERROR = None

warnings.filterwarnings("ignore")

STRATEGY_ID = "MOMO-PULLBACK-WF"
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
RISK_PER_TRADE = 0.007
MAX_POSITION_PCT = 0.12
INTERVAL = "30m"
PERIOD = "60d"

ENTRY_START = (10, 0)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)

WALK_FORWARD_FOLDS = 3
TRAIN_RATIO = 0.65
MC_SIMS = 1200

PARAM_GRID: Dict[str, Sequence[float]] = {
    "pullback_atr": [0.8, 1.1],
    "adx_min": [16, 20],
    "trail_atr": [1.8, 2.3],
    "rsi_low": [38, 42],
    "top_n": [4, 6],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "pullback_atr": 0.9,
    "adx_min": 18,
    "trail_atr": 2.0,
    "rsi_low": 40,
    "top_n": 5,
}

QUALITY_GATES: Dict[str, float] = {
    "pf_min": 1.25,
    "max_dd_max": 18.0,
    "sharpe_min": 1.00,
    "win_rate_min": 44.0,
    "avg_win_loss_min": 1.15,
    "trades_min": 80,
    "mc_pf_p5_min": 1.00,
    "mc_dd_p95_max": 25.0,
    "mc_ruin_prob_max": 0.12,
}

FEE_MODEL: Dict[str, float] = {
    "brokerage_pct": 0.0003,
    "stt_sell_pct": 0.00025,
    "exchange_txn_pct": 0.0000345,
    "sebi_turnover_pct": 0.000001,
    "stamp_duty_buy_pct": 0.00003,
    "gst_pct": 0.18,
    "slippage_pct": 0.0002,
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
    out = out[(out.index.dayofweek < 5) & (out.index.hour >= 9) & (out.index.hour <= 15)]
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
    rng = np.random.default_rng(88)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("30min")
    idx = pd.date_range(end=end_ts, periods=bars, freq="30min")
    idx = idx[(idx.dayofweek < 5) & (idx.hour >= 9) & (idx.hour <= 15)]

    market_ret = rng.normal(0.00022, 0.0046, len(idx))
    trend_boost = np.sin(np.linspace(0, 8 * np.pi, len(idx))) * 0.0006
    market_ret = market_ret + trend_boost

    nifty_price = 22000 * np.cumprod(1.0 + market_ret)
    nifty = pd.DataFrame(index=idx)
    nifty["Close"] = nifty_price
    nifty["Open"] = nifty["Close"].shift(1).fillna(nifty["Close"]) * (1 + rng.normal(0, 0.0008, len(idx)))
    spread = np.abs(rng.normal(0.0018, 0.0009, len(idx)))
    nifty["High"] = np.maximum(nifty["Open"], nifty["Close"]) * (1.0 + spread)
    nifty["Low"] = np.minimum(nifty["Open"], nifty["Close"]) * (1.0 - spread)
    nifty["Volume"] = rng.integers(1_100_000, 3_600_000, len(idx))

    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        beta = rng.uniform(0.6, 1.4)
        idio = rng.normal(0.0, rng.uniform(0.003, 0.009), len(idx))
        pullback = np.zeros(len(idx))
        pullback[2:] = np.where(idio[:-2] > 0.004, -np.abs(idio[1:-1]) * 0.6, 0.0)
        ret = beta * market_ret + idio + pullback

        start = rng.uniform(150, 2400)
        close = start * np.cumprod(1.0 + ret)
        df = pd.DataFrame(index=idx)
        df["Close"] = close
        df["Open"] = df["Close"].shift(1).fillna(df["Close"]) * (1 + rng.normal(0, 0.0010, len(idx)))
        width = np.abs(rng.normal(0.0022, 0.0010, len(idx)))
        df["High"] = np.maximum(df["Open"], df["Close"]) * (1.0 + width)
        df["Low"] = np.minimum(df["Open"], df["Close"]) * (1.0 - width)
        base_vol = rng.integers(240_000, 3_100_000)
        df["Volume"] = np.clip(base_vol * (1.0 + rng.normal(0.0, 0.24, len(idx))), 40_000, None)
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
        if probe is None or len(probe) == 0:
            return False, "empty_probe_payload"
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def fetch_universe(symbols: Sequence[str], period: str = PERIOD, interval: str = INTERVAL) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, str, str]:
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
        if not raw.empty and isinstance(raw.columns, pd.MultiIndex):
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


def market_regime(nifty_df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.Series:
    n = nifty_df.reindex(idx).ffill().dropna()
    c = n["Close"]
    h = n["High"]
    l = n["Low"]

    e50 = ema(c, 50)
    e200 = ema(c, 200)
    atr_pct = atr(h, l, c, 14) / c.replace(0.0, np.nan)
    vol_cap = atr_pct.rolling(160).quantile(0.75).fillna(atr_pct.median())

    trend = (c > e200) & (e50 > e200)
    hot = atr_pct > vol_cap

    mult = pd.Series(0.30, index=n.index)
    mult.loc[trend & hot] = 0.80
    mult.loc[trend & ~hot] = 1.00
    mult.loc[~trend & ~hot] = 0.45

    return mult.reindex(idx).fillna(0.45).shift(1).fillna(0.45)


def entry_window_mask(idx: pd.DatetimeIndex) -> pd.Series:
    hours = idx.hour
    mins = idx.minute
    start_ok = (hours > ENTRY_START[0]) | ((hours == ENTRY_START[0]) & (mins >= ENTRY_START[1]))
    end_ok = (hours < ENTRY_CUTOFF[0]) | ((hours == ENTRY_CUTOFF[0]) & (mins <= ENTRY_CUTOFF[1]))
    return pd.Series(start_ok & end_ok, index=idx)


def square_off_mask(idx: pd.DatetimeIndex) -> pd.Series:
    hours = idx.hour
    mins = idx.minute
    sq = (hours > SQUARE_OFF[0]) | ((hours == SQUARE_OFF[0]) & (mins >= SQUARE_OFF[1]))
    return pd.Series(sq, index=idx)


def build_signal_matrices(
    data: Dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    regime_mult: pd.Series,
    params: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbols = sorted(data.keys())
    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    raw_entry = pd.DataFrame(False, index=idx, columns=symbols)
    raw_exit = pd.DataFrame(False, index=idx, columns=symbols)
    score_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    size_df = pd.DataFrame(0.0, index=idx, columns=symbols)

    pullback_atr = float(params["pullback_atr"])
    adx_min = float(params["adx_min"])
    trail_atr = float(params["trail_atr"])
    rsi_low = float(params["rsi_low"])

    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        c = frame["Close"]
        h = frame["High"]
        l = frame["Low"]
        v = frame["Volume"]

        e10 = ema(c, 10)
        e20 = ema(c, 20)
        e50 = ema(c, 50)
        e200 = ema(c, 200)
        atr_s = atr(h, l, c, 14)
        adx_s = adx(h, l, c, 14)
        rsi_s = rsi(c, 14)

        trend_ok = (e50 > e200) & (c > e50)
        pullback = c < (e20 - pullback_atr * atr_s)
        pullback_recent = pullback.rolling(4).max().fillna(0.0) > 0
        trigger = (c > e10) & (c > c.shift(1)) & (c.shift(1) <= e10.shift(1))

        entry = trend_ok & pullback_recent & trigger & (adx_s > adx_min) & (rsi_s >= rsi_low) & (rsi_s <= 62) & (regime_mult > 0.40)

        trail = c.rolling(12).max() - trail_atr * atr_s
        exit_ = (c < trail.shift(1)) | (c < e20) | (e50 < e200) | (rsi_s > 74) | (regime_mult < 0.28)

        trend_strength = ((e50 - e200) / atr_s.replace(0.0, np.nan)).clip(lower=0.0)
        rel = c.pct_change(20).clip(lower=-0.2, upper=0.3)
        vol_ratio = v / v.rolling(30).mean().replace(0.0, np.nan)

        score = (trend_strength + (adx_s / 35.0).clip(lower=0.0) + 2.0 * rel.clip(lower=0.0))
        score = score * vol_ratio.clip(lower=0.5).fillna(0.0) * regime_mult

        bar_vol = c.pct_change().rolling(30).std(ddof=0)
        vol_scale = (0.009 / bar_vol.replace(0.0, np.nan)).clip(0.6, 1.4).fillna(0.8)

        risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult
        qty_risk = risk_rupees / (1.4 * atr_s.replace(0.0, np.nan))
        qty_cap = (CAPITAL * MAX_POSITION_PCT) / c.replace(0.0, np.nan)
        qty = np.floor(np.minimum(qty_risk, qty_cap) * vol_scale).clip(lower=0.0).fillna(0.0)

        close_df[sym] = c
        raw_entry[sym] = entry.fillna(False)
        raw_exit[sym] = exit_.fillna(False)
        score_df[sym] = score.fillna(0.0)
        size_df[sym] = qty

    ranks = score_df.where(raw_entry, np.nan).rank(axis=1, method="first", ascending=False)
    selected = raw_entry & (ranks <= int(params["top_n"]))

    entry_mask = entry_window_mask(idx)
    sqoff_mask = square_off_mask(idx)

    selected = selected & entry_mask.values[:, None]
    raw_exit = raw_exit | sqoff_mask.values[:, None]

    entries = selected.shift(1).fillna(False)
    exits = raw_exit.shift(1).fillna(False)
    size = size_df.shift(1).fillna(0.0)

    return close_df, entries, exits, size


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
    if len(idx) < 70:
        raise ValueError("insufficient bars in requested slice")

    regime = market_regime(nifty_df, idx)
    close_df, entries, exits, size_df = build_signal_matrices(data, idx, regime, params)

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
    if m.total_trades < 25:
        return -1e9
    penalty_dd = max(0.0, m.max_drawdown_pct - 12.0) * 0.08
    return (m.profit_factor * 2.1) + (m.sharpe * 0.9) + (m.win_rate_pct * 0.02) - penalty_dd


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 450:
        raise ValueError("not enough bars for walk-forward")

    split0 = int(len(idx) * TRAIN_RATIO)
    test_chunk = max(90, int((len(idx) - split0) / WALK_FORWARD_FOLDS))

    combos = parameter_grid(PARAM_GRID)
    folds: List[FoldResult] = []

    for fold in range(WALK_FORWARD_FOLDS):
        train_end_i = split0 + fold * test_chunk
        test_start_i = train_end_i
        test_end_i = min(test_start_i + test_chunk, len(idx) - 1)
        if test_end_i <= test_start_i + 60:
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

    rng = np.random.default_rng(909)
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

        if dd > 0.30 or final_eq < 0.75:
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
        if op == ">=":
            ok = actual >= threshold
        else:
            ok = actual <= threshold
        status = "PASS" if ok else "FAIL"
        print(f"{name:18s} {status:4s} | actual={actual:.4f} {op} threshold={threshold:.4f}")

    print("\n=== VALIDATION STATUS ===")
    if data_source != "yfinance":
        print(f"LIVE VALIDATION BLOCKED (DATA ACCESS): {data_issue}")
    elif gates_passed:
        print("READY FOR LIVE")
    else:
        print("NOT READY FOR LIVE")


if __name__ == "__main__":
    main()
