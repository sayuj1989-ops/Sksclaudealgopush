"""
CPR + Opening Range Breakout/Retest (NSE, 30 symbols)

- Strategy family: Opening range breakout + retest
- Signal core: Daily CPR bias + CPR width regime + OR breakout + retest confirmation
- Backtest engine: vectorbt using yfinance OHLCV
- Validation: Walk-forward + Monte Carlo bootstrap

Run:
    pip install vectorbt yfinance pandas numpy
    python3 cpr_orb_retest_backtest.py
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

STRATEGY_ID = "CPR-ORB-RETEST-WF"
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
RISK_PER_TRADE = 0.008
MAX_POSITION_PCT = 0.15
MAX_CONCURRENT = 6

ENTRY_START = (10, 15)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF = (15, 15)

PERIOD = "2y"
INTERVAL = "1h"

WALK_FORWARD_FOLDS = 4
TRAIN_RATIO = 0.65
MC_SIMS = 2000

PARAM_GRID: Dict[str, Sequence[float]] = {
    "or_bars": [1, 2],
    "atr_stop_mult": [1.4, 1.8],
    "atr_tp_mult": [2.0, 2.6],
    "cpr_width_max": [0.010, 0.014],
    "top_n": [4, 6],
}

DEFAULT_PARAMS: Dict[str, float] = {
    "or_bars": 2,
    "atr_stop_mult": 1.6,
    "atr_tp_mult": 2.3,
    "cpr_width_max": 0.012,
    "top_n": 5,
}

GATES: Dict[str, float] = {
    "pf_min": 1.35,
    "dd_max": 16.0,
    "sharpe_min": 1.10,
    "win_rate_min": 40.0,
    "avg_win_loss_min": 1.25,
    "trade_count_min": 90,
    "mc_pf_p5_min": 1.05,
    "mc_dd_p95_max": 24.0,
    "mc_ruin_prob_max": 0.08,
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


def vwap(df: pd.DataFrame) -> pd.Series:
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0.0, np.nan).fillna(1.0)
    return (typical * vol).cumsum() / vol.cumsum()


def blended_fee_pct() -> float:
    brokerage = FEE_MODEL["brokerage_pct"]
    txn = FEE_MODEL["exchange_txn_pct"]
    sebi = FEE_MODEL["sebi_turnover_pct"]
    stt_half = FEE_MODEL["stt_sell_pct"] / 2.0
    stamp_half = FEE_MODEL["stamp_duty_buy_pct"] / 2.0
    gst = FEE_MODEL["gst_pct"] * (brokerage + txn)
    slippage = FEE_MODEL["slippage_pct"]
    return brokerage + txn + sebi + stt_half + stamp_half + gst + slippage


def synthetic_universe(symbols: Sequence[str], bars: int = 6000) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(61)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("h")
    idx = pd.date_range(end=end_ts, periods=bars, freq="1h")
    idx = idx[(idx.dayofweek < 5) & (idx.hour >= 9) & (idx.hour <= 15)]

    market_ret = rng.normal(0.0002, 0.0058, len(idx))
    nifty_close = 22000 * np.cumprod(1.0 + market_ret)
    nifty = pd.DataFrame(index=idx)
    nifty["Close"] = nifty_close
    nifty["Open"] = nifty["Close"].shift(1).fillna(nifty["Close"]) * (1.0 + rng.normal(0.0, 0.0008, len(idx)))
    width_n = np.abs(rng.normal(0.0018, 0.0008, len(idx)))
    nifty["High"] = np.maximum(nifty["Open"], nifty["Close"]) * (1.0 + width_n)
    nifty["Low"] = np.minimum(nifty["Open"], nifty["Close"]) * (1.0 - width_n)
    nifty["Volume"] = rng.integers(1_000_000, 4_000_000, len(idx))

    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        beta = rng.uniform(0.6, 1.4)
        idio = rng.normal(0.0, rng.uniform(0.0038, 0.010), len(idx))
        close = rng.uniform(80, 3000) * np.cumprod(1.0 + beta * market_ret + idio)
        df = pd.DataFrame(index=idx)
        df["Close"] = close
        df["Open"] = df["Close"].shift(1).fillna(df["Close"]) * (1.0 + rng.normal(0.0, 0.0011, len(idx)))
        width = np.abs(rng.normal(0.0022, 0.0011, len(idx)))
        df["High"] = np.maximum(df["Open"], df["Close"]) * (1.0 + width)
        df["Low"] = np.minimum(df["Open"], df["Close"]) * (1.0 - width)
        base_vol = rng.integers(300_000, 4_500_000)
        df["Volume"] = np.clip(base_vol * (1.0 + rng.normal(0.0, 0.35, len(idx))), 60_000, None)
        out[sym] = df

    return out, nifty


def fetch_universe(symbols: Sequence[str]) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, str]:
    out: Dict[str, pd.DataFrame] = {}
    try:
        raw = yf.download(
            list(symbols),
            period=PERIOD,
            interval=INTERVAL,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=True,
        )
    except Exception as exc:
        log(f"bulk yfinance fetch failed: {exc}")
        raw = pd.DataFrame()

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
                df = yf.download(sym, period=PERIOD, interval=INTERVAL, auto_adjust=True, progress=False)
            except Exception:
                df = pd.DataFrame()

        try:
            ndf = _normalize_ohlcv(df)
        except Exception:
            continue

        if len(ndf) >= 240:
            out[sym] = ndf

    try:
        nraw = yf.download(NIFTY_SYMBOL, period=PERIOD, interval=INTERVAL, auto_adjust=True, progress=False)
        nifty_df = _normalize_ohlcv(nraw)
    except Exception:
        nifty_df = pd.DataFrame()

    if len(out) < 24 or nifty_df.empty:
        log("Insufficient yfinance coverage; using deterministic synthetic fallback.")
        synth_data, synth_nifty = synthetic_universe(symbols)
        return synth_data, synth_nifty, "synthetic_fallback"

    return out, nifty_df, "yfinance"


def common_index(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = nifty_df.index
    for df in data.values():
        idx = idx.intersection(df.index)
    return idx.sort_values()


def _daily_cpr(frame: pd.DataFrame) -> pd.DataFrame:
    daily = frame.resample("1D").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    pivot = (daily["High"] + daily["Low"] + daily["Close"]) / 3.0
    bc = (daily["High"] + daily["Low"]) / 2.0
    tc = 2.0 * pivot - bc
    cpr = pd.DataFrame(index=daily.index)
    cpr["pivot"] = pivot
    cpr["bc"] = np.minimum(tc, bc)
    cpr["tc"] = np.maximum(tc, bc)
    cpr["width"] = (cpr["tc"] - cpr["bc"]) / cpr["pivot"].replace(0.0, np.nan)
    return cpr


def _intraday_cpr(frame: pd.DataFrame) -> pd.DataFrame:
    cpr_day = _daily_cpr(frame).shift(1)
    mapped = cpr_day.reindex(frame.index.normalize(), method="ffill")
    mapped.index = frame.index
    return mapped


def _opening_range(frame: pd.DataFrame, bars: int) -> Tuple[pd.Series, pd.Series]:
    out_high = pd.Series(index=frame.index, dtype=float)
    out_low = pd.Series(index=frame.index, dtype=float)
    dts = frame.index.date
    for d in np.unique(dts):
        loc = np.where(dts == d)[0]
        if len(loc) == 0:
            continue
        end = min(bars, len(loc))
        day = frame.iloc[loc]
        or_high = float(day["High"].iloc[:end].max())
        or_low = float(day["Low"].iloc[:end].min())
        out_high.iloc[loc] = or_high
        out_low.iloc[loc] = or_low
    return out_high.ffill(), out_low.ffill()


def regime_multiplier(nifty_df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.Series:
    n = nifty_df.reindex(idx).ffill().dropna()
    cpr = _intraday_cpr(n)

    c = n["Close"]
    h = n["High"]
    l = n["Low"]
    dx = adx(h, l, c, 14)
    e20 = ema(c, 20)
    e50 = ema(c, 50)

    bull = (c > cpr["tc"]) & (e20 > e50) & (dx > 16)
    bear = (c < cpr["bc"]) & (e20 < e50) & (dx > 16)

    mult = pd.Series(0.35, index=n.index)
    mult.loc[bull | bear] = 1.0
    mult.loc[(dx > 14) & ~(bull | bear)] = 0.70

    return mult.reindex(idx).fillna(0.35).shift(1).fillna(0.35)


def entry_window(idx: pd.DatetimeIndex) -> pd.Series:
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


def build_matrices(
    data: Dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    regime: pd.Series,
    params: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    symbols = sorted(data.keys())
    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)

    raw_long = pd.DataFrame(False, index=idx, columns=symbols)
    raw_short = pd.DataFrame(False, index=idx, columns=symbols)
    raw_lx = pd.DataFrame(False, index=idx, columns=symbols)
    raw_sx = pd.DataFrame(False, index=idx, columns=symbols)
    score_df = pd.DataFrame(0.0, index=idx, columns=symbols)
    size_df = pd.DataFrame(0.0, index=idx, columns=symbols)

    or_bars = int(params["or_bars"])
    atr_sl = float(params["atr_stop_mult"])
    atr_tp = float(params["atr_tp_mult"])
    cpr_width_max = float(params["cpr_width_max"])

    for sym in symbols:
        f = data[sym].reindex(idx).ffill()
        c = f["Close"]
        h = f["High"]
        l = f["Low"]
        v = f["Volume"]

        cpr = _intraday_cpr(f)
        orh, orl = _opening_range(f, or_bars)

        e9 = ema(c, 9)
        e21 = ema(c, 21)
        a = atr(h, l, c, 14)
        dx = adx(h, l, c, 14)
        vw = vwap(f)
        vol_ratio = v / v.rolling(20).mean().replace(0.0, np.nan)

        cpr_width = cpr["width"].clip(lower=0.0).fillna(0.02)
        narrow_cpr = cpr_width <= cpr_width_max

        long_bias = (c > cpr["tc"]) & (e9 > e21)
        short_bias = (c < cpr["bc"]) & (e9 < e21)

        # Breakout then retest behavior on hourly bars.
        broke_up = c > (orh + 0.08 * a)
        broke_dn = c < (orl - 0.08 * a)
        retest_up = l <= (orh + 0.10 * a)
        retest_dn = h >= (orl - 0.10 * a)

        long_setup = long_bias & narrow_cpr & broke_up & retest_up & (dx > 16) & (c > vw) & (vol_ratio > 1.0)
        short_setup = short_bias & narrow_cpr & broke_dn & retest_dn & (dx > 16) & (c < vw) & (vol_ratio > 1.0)

        stop_l = c < (c - atr_sl * a).shift(1)
        stop_s = c > (c + atr_sl * a).shift(1)
        target_l = c > (c + atr_tp * a).shift(1)
        target_s = c < (c - atr_tp * a).shift(1)
        trend_flip_l = (c < cpr["pivot"]) | (e9 < e21)
        trend_flip_s = (c > cpr["pivot"]) | (e9 > e21)

        raw_long[sym] = (long_setup & (regime > 0.50)).fillna(False)
        # Keep backtest direction aligned to live executor: long-only deployment.
        raw_short[sym] = False
        raw_lx[sym] = (stop_l | target_l | trend_flip_l | (regime < 0.40)).fillna(False)
        raw_sx[sym] = False

        compression = (cpr_width_max - cpr_width).clip(lower=0.0)
        strength = ((c - orh) / a.replace(0.0, np.nan)).clip(lower=0.0)
        score = (strength * compression * vol_ratio.clip(lower=0.0).fillna(0.0) * regime)
        score_df[sym] = score.fillna(0.0)

        risk_amt = CAPITAL * RISK_PER_TRADE * regime
        qty_risk = risk_amt / (atr_sl * a.replace(0.0, np.nan))
        qty_cap = (CAPITAL * MAX_POSITION_PCT) / c.replace(0.0, np.nan)
        qty = np.floor(np.minimum(qty_risk, qty_cap)).clip(lower=0.0)
        size_df[sym] = qty.fillna(0.0)

        close_df[sym] = c

    rank = score_df.where(raw_long | raw_short, np.nan).rank(axis=1, method="first", ascending=False)
    top_mask = rank <= int(params["top_n"])

    raw_long = raw_long & top_mask
    raw_short = raw_short & top_mask

    ew = entry_window(idx)
    sq = square_off_mask(idx)

    raw_long = raw_long & ew.values[:, None]
    raw_short = raw_short & ew.values[:, None]
    raw_lx = raw_lx | sq.values[:, None]
    raw_sx = raw_sx | sq.values[:, None]

    # Mandatory anti-look-ahead shift.
    long_entries = raw_long.shift(1).fillna(False)
    short_entries = raw_short.shift(1).fillna(False)
    long_exits = raw_lx.shift(1).fillna(False)
    short_exits = raw_sx.shift(1).fillna(False)
    size_shifted = size_df.shift(1).fillna(0.0)

    return close_df, long_entries, long_exits, short_entries, short_exits, size_shifted


def _trade_colmap(df: pd.DataFrame) -> Dict[str, str]:
    norm = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}

    def pick(*aliases: str) -> str:
        for alias in aliases:
            k = alias.lower().replace(" ", "").replace("_", "")
            if k in norm:
                return norm[k]
        raise KeyError(f"missing alias {aliases}")

    return {
        "symbol": pick("Column", "col"),
        "pnl": pick("PnL", "Profit"),
        "ret": pick("Return", "ret"),
        "size": pick("Size", "Qty"),
        "status": pick("Status", "Trade Status"),
    }


def extract_closed_trades(pf: Any, symbols: Sequence[str]) -> pd.DataFrame:
    rec = pf.trades.records_readable
    if rec is None or len(rec) == 0:
        return pd.DataFrame(columns=["symbol", "pnl", "ret", "qty"])

    cols = _trade_colmap(rec)
    out = pd.DataFrame()

    def resolve_symbol(x: Any) -> str:
        if isinstance(x, (int, np.integer)) and 0 <= int(x) < len(symbols):
            return symbols[int(x)]
        return str(x)

    out["symbol"] = rec[cols["symbol"]].map(resolve_symbol)
    out["pnl"] = rec[cols["pnl"]].astype(float)
    out["ret"] = rec[cols["ret"]].astype(float)
    out["qty"] = rec[cols["size"]].astype(float).abs()
    status = rec[cols["status"]].astype(str).str.lower()
    out = out[status.str.contains("closed")].copy()
    return out.reset_index(drop=True)


def profit_factor(pnl: pd.Series) -> float:
    wins = pnl[pnl > 0].sum()
    losses = pnl[pnl < 0].sum()
    if losses == 0:
        return float("inf") if wins > 0 else 0.0
    return float(wins / abs(losses))


def compute_metrics(pf: Any, trades: pd.DataFrame) -> Metrics:
    equity = pf.value()
    ret = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    dd = (equity / equity.cummax() - 1.0).min() if len(equity) else 0.0

    ann = math.sqrt(252 * 6)
    sharpe = float((ret.mean() / ret.std(ddof=0)) * ann) if len(ret) and ret.std(ddof=0) > 0 else 0.0

    total_return = float((equity.iloc[-1] / equity.iloc[0] - 1.0) * 100.0) if len(equity) > 1 else 0.0

    pnl = trades["pnl"] if not trades.empty else pd.Series(dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    wr = float((len(wins) / len(pnl)) * 100.0) if len(pnl) else 0.0
    avg_wl = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else 0.0

    return Metrics(
        profit_factor=profit_factor(pnl) if len(pnl) else 0.0,
        max_drawdown_pct=float(abs(dd) * 100.0),
        sharpe=sharpe,
        win_rate_pct=wr,
        avg_win_loss=avg_wl,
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
    idx = common_index(data, nifty_df)
    idx = idx[(idx >= start) & (idx <= end)]
    if len(idx) < 80:
        raise ValueError("insufficient bars for run slice")

    regime = regime_multiplier(nifty_df, idx)
    close_df, le, lx, se, sx, size = build_matrices(data, idx, regime, params)

    pf = vbt.Portfolio.from_signals(
        close=close_df,
        entries=le,
        exits=lx,
        short_entries=se,
        short_exits=sx,
        size=size,
        size_type="amount",
        init_cash=CAPITAL,
        cash_sharing=True,
        fees=blended_fee_pct(),
        slippage=FEE_MODEL["slippage_pct"],
        fixed_fees=0.0,
        freq="1h",
    )

    symbols = list(close_df.columns)
    trades = extract_closed_trades(pf, symbols)
    m = compute_metrics(pf, trades)
    returns = pf.value().pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    per_symbol = trades.groupby("symbol")["pnl"].sum().sort_values(ascending=False) if not trades.empty else pd.Series(dtype=float)

    return pf, m, trades, returns, per_symbol


def param_combos(grid: Dict[str, Sequence[float]]) -> List[Dict[str, float]]:
    keys = list(grid.keys())
    out: List[Dict[str, float]] = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        out.append(dict(zip(keys, vals)))
    return out


def score_metrics(m: Metrics) -> float:
    if m.total_trades < 30:
        return -1e9
    return (m.profit_factor * 2.0) + (m.sharpe * 0.9) + (m.win_rate_pct * 0.02) - max(0.0, m.max_drawdown_pct - 14.0) * 0.10


def walk_forward(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> List[FoldResult]:
    idx = common_index(data, nifty_df)
    if len(idx) < 520:
        raise ValueError("not enough bars for walk-forward")

    split0 = int(len(idx) * TRAIN_RATIO)
    test_chunk = max(100, int((len(idx) - split0) / WALK_FORWARD_FOLDS))

    combos = param_combos(PARAM_GRID)
    folds: List[FoldResult] = []

    for i in range(WALK_FORWARD_FOLDS):
        train_end_i = split0 + i * test_chunk
        test_start_i = train_end_i
        test_end_i = min(test_start_i + test_chunk, len(idx) - 1)

        train_start = idx[0]
        train_end = idx[train_end_i - 1]
        test_start = idx[test_start_i]
        test_end = idx[test_end_i]

        best_params = dict(DEFAULT_PARAMS)
        best_score = -1e18

        for p in combos:
            try:
                _, m_train, _, _, _ = run_backtest(data, nifty_df, p, train_start, train_end)
            except Exception:
                continue
            s = score_metrics(m_train)
            if s > best_score:
                best_score = s
                best_params = p

        _, m_test, t_test, r_test, psym = run_backtest(data, nifty_df, best_params, test_start, test_end)
        folds.append(
            FoldResult(
                fold=i + 1,
                best_params=best_params,
                metrics=m_test,
                trades=t_test,
                returns=r_test,
                per_symbol=psym,
            )
        )

    return folds


def max_dd_from_returns(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    eq = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    return float(abs(np.min(dd)))


def monte_carlo_bootstrap(trade_returns: np.ndarray, sims: int = MC_SIMS) -> MonteCarloStats:
    arr = trade_returns[np.isfinite(trade_returns)]
    if len(arr) == 0:
        return MonteCarloStats(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    rng = np.random.default_rng(123)
    pfs: List[float] = []
    dds: List[float] = []
    ruins = 0

    for _ in range(sims):
        sample = rng.choice(arr, size=len(arr), replace=True)
        wins = sample[sample > 0].sum()
        losses = sample[sample < 0].sum()
        pf = float(wins / abs(losses)) if losses < 0 else (10.0 if wins > 0 else 0.0)

        dd = max_dd_from_returns(sample)
        final_eq = float(np.cumprod(1.0 + sample)[-1])

        pfs.append(min(pf, 10.0))
        dds.append(dd)

        if dd > 0.30 or final_eq < 0.75:
            ruins += 1

    return MonteCarloStats(
        pf_p5=float(np.percentile(pfs, 5)),
        pf_p50=float(np.percentile(pfs, 50)),
        pf_p95=float(np.percentile(pfs, 95)),
        dd_p50=float(np.percentile(dds, 50) * 100.0),
        dd_p95=float(np.percentile(dds, 95) * 100.0),
        ruin_probability=float(ruins / sims),
    )


def aggregate_folds(folds: List[FoldResult]) -> Tuple[Metrics, pd.DataFrame, pd.Series]:
    all_trades = pd.concat([f.trades for f in folds], ignore_index=True) if folds else pd.DataFrame()
    all_returns = pd.concat([f.returns for f in folds], axis=0).sort_index() if folds else pd.Series(dtype=float)

    if len(all_returns):
        ann = math.sqrt(252 * 6)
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

    m = Metrics(
        profit_factor=profit_factor(pnl) if len(pnl) else 0.0,
        max_drawdown_pct=dd,
        sharpe=sharpe,
        win_rate_pct=float((len(wins) / len(pnl)) * 100.0) if len(pnl) else 0.0,
        avg_win_loss=float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else 0.0,
        total_trades=int(len(pnl)),
        total_return_pct=total_return,
    )

    per_symbol = all_trades.groupby("symbol")["pnl"].sum().sort_values(ascending=False) if not all_trades.empty else pd.Series(dtype=float)
    return m, all_trades, per_symbol


def gate_report(metrics: Metrics, mc: MonteCarloStats, data_source: str) -> Tuple[bool, List[Tuple[str, str, float, float]]]:
    checks: List[Tuple[str, str, float, float]] = [
        ("Profit Factor", ">=", metrics.profit_factor, GATES["pf_min"]),
        ("Max Drawdown %", "<=", metrics.max_drawdown_pct, GATES["dd_max"]),
        ("Sharpe", ">=", metrics.sharpe, GATES["sharpe_min"]),
        ("Win Rate %", ">=", metrics.win_rate_pct, GATES["win_rate_min"]),
        ("Avg Win/Loss", ">=", metrics.avg_win_loss, GATES["avg_win_loss_min"]),
        ("Trade Count", ">=", float(metrics.total_trades), GATES["trade_count_min"]),
        ("MC PF p5", ">=", mc.pf_p5, GATES["mc_pf_p5_min"]),
        ("MC DD p95 %", "<=", mc.dd_p95, GATES["mc_dd_p95_max"]),
        ("MC Ruin Prob", "<=", mc.ruin_probability, GATES["mc_ruin_prob_max"]),
    ]

    verdict = True
    for _, op, actual, thr in checks:
        if op == ">=" and actual < thr:
            verdict = False
        if op == "<=" and actual > thr:
            verdict = False

    if data_source != "yfinance":
        verdict = False

    return verdict, checks


def main() -> None:
    if vbt is None:
        raise RuntimeError(f"vectorbt import failed: {_VBT_IMPORT_ERROR}")

    log("Fetching data...")
    data, nifty_df, data_source = fetch_universe(UNIVERSE)
    log(f"Data source: {data_source}; symbols fetched: {len(data)}")

    folds = walk_forward(data, nifty_df)
    agg, all_trades, per_symbol = aggregate_folds(folds)

    mc = monte_carlo_bootstrap(all_trades["ret"].to_numpy(dtype=float) if not all_trades.empty else np.array([]), sims=MC_SIMS)
    passed, checks = gate_report(agg, mc, data_source)

    print("\n=== WALK-FORWARD FOLD METRICS ===")
    rows = []
    for f in folds:
        rows.append(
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
    print(pd.DataFrame(rows).to_string(index=False))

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
        print("No closed trades")
    else:
        print(per_symbol.round(2).to_string())

    print("\n=== QUALITY GATES ===")
    for name, op, actual, thr in checks:
        ok = (actual >= thr) if op == ">=" else (actual <= thr)
        print(f"{name:18s} {'PASS' if ok else 'FAIL':4s} | actual={actual:.4f} {op} threshold={thr:.4f}")

    if data_source != "yfinance":
        print("Data source gate       FAIL | actual=synthetic_fallback requires yfinance")

    print("\n=== FINAL VERDICT ===")
    if passed:
        print("PASS: READY FOR LIVE")
    else:
        print("FAIL: NOT READY FOR LIVE")


if __name__ == "__main__":
    main()
