from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

try:
    from dhanhq import DhanContext, dhanhq
    HAS_V2 = True
except Exception:
    try:
        from dhanhq import dhanhq
        DhanContext = None
        HAS_V2 = False
    except Exception:
        dhanhq = None
        DhanContext = None
        HAS_V2 = False

STRATEGY_ID = "STAT-ZSCORE-REVERT-V2-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENTRY_START = (9, 30)
ENTRY_CUTOFF = (14, 55)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 165

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0058
MAX_POSITION_PCT = 0.22
Z_ENTRY = 1.75
Z_EXIT = 0.35
RSI2_LOW = 17
RSI2_HIGH = 83
VOL_IMPULSE_MIN = 0.90
SL_ATR = 1.30
TP_ATR = 1.65
DEFAULT_DEBUG_SOURCE = "yfinance"
DEFAULT_CACHE_DIR = "/Users/mac/sksoopenalgo/debug_cache"
DEFAULT_TRACE_PATH = "/Users/mac/sksoopenalgo/debug_outputs/stat_zscore_reversion_v2_live_trace.csv"

SYMBOL_MAP = {
    "RELIANCE.NS": ("2885", "NSE_EQ"),
    "TCS.NS": ("11536", "NSE_EQ"),
    "HDFCBANK.NS": ("1333", "NSE_EQ"),
    "INFY.NS": ("1594", "NSE_EQ"),
    "ICICIBANK.NS": ("4963", "NSE_EQ"),
    "HINDUNILVR.NS": ("1394", "NSE_EQ"),
    "SBIN.NS": ("3045", "NSE_EQ"),
    "BHARTIARTL.NS": ("10604", "NSE_EQ"),
    "ITC.NS": ("1660", "NSE_EQ"),
    "KOTAKBANK.NS": ("1922", "NSE_EQ"),
    "LT.NS": ("11483", "NSE_EQ"),
    "AXISBANK.NS": ("5900", "NSE_EQ"),
    "BAJFINANCE.NS": ("317", "NSE_EQ"),
    "MARUTI.NS": ("10999", "NSE_EQ"),
    "SUNPHARMA.NS": ("3351", "NSE_EQ"),
    "TATAMOTORS.NS": ("3456", "NSE_EQ"),
    "WIPRO.NS": ("3787", "NSE_EQ"),
    "HCLTECH.NS": ("7229", "NSE_EQ"),
    "ADANIENT.NS": ("25", "NSE_EQ"),
    "TITAN.NS": ("3506", "NSE_EQ"),
    "ULTRACEMCO.NS": ("11532", "NSE_EQ"),
    "NESTLEIND.NS": ("17963", "NSE_EQ"),
    "TECHM.NS": ("13538", "NSE_EQ"),
    "POWERGRID.NS": ("14977", "NSE_EQ"),
    "NTPC.NS": ("11630", "NSE_EQ"),
    "COALINDIA.NS": ("20374", "NSE_EQ"),
    "ONGC.NS": ("2475", "NSE_EQ"),
    "JSWSTEEL.NS": ("11723", "NSE_EQ"),
    "TATASTEEL.NS": ("3499", "NSE_EQ"),
    "HINDALCO.NS": ("1363", "NSE_EQ"),
}
SECURITY_TO_SYMBOL = {v[0]: k for k, v in SYMBOL_MAP.items()}


def now_ist() -> dt.datetime:
    return dt.datetime.now(tz=IST)


def log(msg: str) -> None:
    print(f"[{STRATEGY_ID}] {now_ist():%Y-%m-%d %H:%M:%S} {msg}")


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def _symbol_cache_name(symbol: str) -> str:
    return symbol.replace("^", "IDX_").replace(".", "_")


def make_client(client_id: str, access_token: str):
    if HAS_V2 and DhanContext is not None:
        try:
            return dhanhq(DhanContext(client_id, access_token))
        except TypeError:
            return dhanhq(DhanContext(client_id=client_id, access_token=access_token))
    return dhanhq(client_id, access_token)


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


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    day = pd.Series(df.index.date, index=df.index)
    num = (tp * df["Volume"]).groupby(day).cumsum()
    den = df["Volume"].groupby(day).cumsum().replace(0.0, np.nan)
    return (num / den).ffill()


def market_time_mask(index: pd.DatetimeIndex) -> pd.Series:
    h = index.hour
    m = index.minute
    open_ok = (h > 9) | ((h == 9) & (m >= 15))
    close_ok = (h < 15) | ((h == 15) & (m <= 30))
    return pd.Series((index.dayofweek < 5) & open_ok & close_ok, index=index)


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
    else:
        out.index = out.index.tz_convert("Asia/Kolkata")
    out = out[~out.index.duplicated(keep="last")]
    out = out[market_time_mask(out.index).values]
    return out.sort_index()


def synthetic_universe(symbols: List[str], bars: int = 700) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(2026041313)
    end_ts = pd.Timestamp.now(tz="Asia/Kolkata").floor("15min")
    idx = pd.date_range(end=end_ts, periods=bars, freq="15min")
    idx = idx[market_time_mask(idx).values]

    out: Dict[str, pd.DataFrame] = {}
    mkt = np.cumsum(rng.normal(0.0, 0.0014, len(idx)))
    for sym in symbols:
        beta = rng.uniform(0.7, 1.3)
        px = np.exp(np.log(rng.uniform(120.0, 2500.0)) + beta * mkt + np.cumsum(rng.normal(0.0, 0.0023, len(idx))))
        close = pd.Series(px, index=idx)
        open_px = close.shift(1).fillna(close.iloc[0]) * (1.0 + rng.normal(0.0, 0.0008, len(idx)))
        width = np.abs(rng.normal(0.0017, 0.0006, len(idx)))
        high = np.maximum(open_px, close) * (1.0 + width)
        low = np.minimum(open_px, close) * (1.0 - width)
        vol = rng.integers(70_000, 2_200_000, len(idx))
        out[sym] = pd.DataFrame(
            {"Open": open_px.values, "High": high.values, "Low": low.values, "Close": close.values, "Volume": vol},
            index=idx,
        )
    return out


def save_cache_snapshot(data: Dict[str, pd.DataFrame], cache_dir: str) -> None:
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    for sym, df in data.items():
        frame = df.copy()
        frame.index.name = "Datetime"
        frame.to_csv(path / f"{_symbol_cache_name(sym)}.csv")


def load_cache_snapshot(symbols: List[str], cache_dir: str) -> Dict[str, pd.DataFrame]:
    path = Path(cache_dir)
    if not path.exists():
        return {}

    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        fp = path / f"{_symbol_cache_name(sym)}.csv"
        if not fp.exists():
            continue
        try:
            raw = pd.read_csv(fp, index_col=0, parse_dates=True)
            out[sym] = normalize_ohlcv(raw)
        except Exception:
            continue
    return out


def append_trace_rows(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fp = Path(path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    write_header = not fp.exists()
    frame.to_csv(fp, mode="a", header=write_header, index=False)


def fetch_universe_data(
    symbols: List[str],
    period: str = "60d",
    interval: str = "15m",
    debug_source: str = DEFAULT_DEBUG_SOURCE,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> Dict[str, pd.DataFrame]:
    if debug_source == "synthetic":
        log("Using synthetic debug data source")
        return synthetic_universe(symbols)

    if debug_source == "cache":
        cached = load_cache_snapshot(symbols, cache_dir)
        if len(cached) >= 20:
            log(f"Using cached debug data source from {cache_dir}")
            return cached
        log("Cache mode requested but cache is unavailable/incomplete")
        return {}

    out: Dict[str, pd.DataFrame] = {}
    try:
        raw = yf.download(
            symbols,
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
            ndf = normalize_ohlcv(df)
        except Exception:
            continue

        if len(ndf) >= 250:
            out[sym] = ndf

    if len(out) >= 20:
        save_cache_snapshot(out, cache_dir)
    else:
        log(f"yfinance fetch incomplete: symbols={len(out)}")

    return out


def fetch_nifty(period: str = "60d", interval: str = "15m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def get_regime_context(nifty_df: pd.DataFrame) -> Tuple[str, float]:
    if nifty_df is None or len(nifty_df) < 260:
        return "MIXED", 0.64

    h = nifty_df["High"]
    l = nifty_df["Low"]
    c = nifty_df["Close"]
    e34 = ema(c, 34)
    e89 = ema(c, 89)

    trend_gap = ((e34 - e89).abs() / c.replace(0.0, np.nan)).fillna(0.0)
    adx14 = adx(h, l, c, 14).fillna(20.0)
    rv = c.pct_change().rolling(26).std().fillna(0.0)
    rv_q75 = rv.rolling(180).quantile(0.75).fillna(rv.quantile(0.75))

    i = -2
    tr = float(trend_gap.iloc[i]) if np.isfinite(trend_gap.iloc[i]) else 0.0
    adx_now = float(adx14.iloc[i]) if np.isfinite(adx14.iloc[i]) else 20.0
    vol = float(rv.iloc[i]) if np.isfinite(rv.iloc[i]) else 0.0
    vol75 = float(rv_q75.iloc[i]) if np.isfinite(rv_q75.iloc[i]) else vol

    if adx_now < 18.0 and tr < 0.0045:
        return "CHOPPY", 1.12
    if adx_now > 28.0 or tr > 0.0100:
        return "TRENDING", 0.48
    if vol > vol75 * 1.35:
        return "STRESSED", 0.33
    return "MIXED", 0.64


def select_daily_symbol(
    data: Dict[str, pd.DataFrame],
    default_symbol: str = "RELIANCE.NS",
) -> Tuple[str, float]:
    if not data:
        return default_symbol, 0.0

    symbols = sorted(data.keys())
    idx = data[symbols[0]].index
    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    volume_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        close_df[sym] = frame["Close"]
        volume_df[sym] = frame["Volume"]

    day_key = pd.Series(close_df.index.date, index=close_df.index)
    day_close = close_df.groupby(day_key).last()
    day_volume = volume_df.groupby(day_key).sum()
    day_ret = day_close.pct_change()

    shock = ((day_ret - day_ret.rolling(20).mean()) / day_ret.rolling(20).std(ddof=0).replace(0.0, np.nan)).fillna(0.0)
    reversal = (-day_ret * day_ret.shift(1)).rolling(8).mean().clip(lower=0.0).fillna(0.0)
    liq_rank = day_volume.rank(axis=1, pct=True).fillna(0.0)
    score_daily = (shock.abs() * (1.0 + reversal * 3.5) * (0.5 + liq_rank)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    score_daily = score_daily.shift(1)

    if score_daily.empty:
        return default_symbol, 0.0

    latest = score_daily.iloc[-1].fillna(0.0)
    if latest.max() <= 0.0:
        return default_symbol, 0.0

    sym = str(latest.idxmax())
    score = float(latest.max())
    return sym, score


def in_entry_window(ts: dt.datetime) -> bool:
    h = ts.hour
    m = ts.minute
    start_ok = (h > ENTRY_START[0]) or (h == ENTRY_START[0] and m >= ENTRY_START[1])
    end_ok = (h < ENTRY_CUTOFF[0]) or (h == ENTRY_CUTOFF[0] and m <= ENTRY_CUTOFF[1])
    return start_ok and end_ok


def is_square_off_time(ts: dt.datetime) -> bool:
    return (ts.hour > SQUARE_OFF[0]) or (ts.hour == SQUARE_OFF[0] and ts.minute >= SQUARE_OFF[1])


def c(row: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return default


def parse_entry_time(raw: Any) -> dt.datetime | None:
    if raw in (None, ""):
        return None
    try:
        ts = pd.to_datetime(raw)
    except Exception:
        return None

    if ts.tzinfo is None:
        try:
            ts = ts.tz_localize("Asia/Kolkata")
        except Exception:
            return None
    else:
        ts = ts.tz_convert("Asia/Kolkata")

    return ts.to_pydatetime()


def get_current_positions(dhan) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        resp = dhan.get_positions()
    except Exception as exc:
        log(f"positions fetch failed: {exc}")
        return out

    payload = resp
    if isinstance(resp, dict):
        payload = c(resp, "data", "positions", default=[])

    if not isinstance(payload, list):
        return out

    for row in payload:
        if not isinstance(row, dict):
            continue

        sec_id = str(c(row, "securityId", "security_id", "securityID", default="")).strip()
        qty_raw = c(row, "netQty", "net_qty", "quantity", "qty", "netQuantity", default=0)
        avg_raw = c(row, "costPrice", "avgPrice", "avg_price", "average_price", "buyAvg", default=0.0)

        try:
            qty = float(qty_raw)
        except Exception:
            qty = 0.0

        try:
            avg_price = float(avg_raw)
        except Exception:
            avg_price = 0.0

        if qty == 0:
            continue

        out.append(
            {
                "security_id": sec_id,
                "symbol": SECURITY_TO_SYMBOL.get(sec_id, ""),
                "qty": qty,
                "avg_price": avg_price,
                "entry_time": parse_entry_time(c(row, "entryTime", "entry_time", "createdAt", "updateTime", default=None)),
            }
        )

    return out


def place_market_order(
    dhan,
    security_id: str,
    exchange_segment: str,
    side: str,
    qty: int,
    dry_run: bool = False,
) -> bool:
    if qty <= 0:
        return False

    if dry_run:
        log(f"[DRY_RUN] order {security_id} {side} qty={qty}")
        return True

    try:
        dhan.place_order(
            security_id=str(security_id),
            exchange_segment=str(exchange_segment),
            transaction_type=str(side),
            quantity=int(qty),
            order_type="MARKET",
            product_type="INTRA",
            price=0,
            validity="DAY",
        )
        return True
    except TypeError:
        try:
            dhan.place_order(
                securityId=str(security_id),
                exchangeSegment=str(exchange_segment),
                transactionType=str(side),
                quantity=int(qty),
                orderType="MARKET",
                productType="INTRA",
                price=0,
                validity="DAY",
            )
            return True
        except Exception as exc:
            log(f"order rejected {security_id} {side} qty={qty}: {exc}")
            return False
    except Exception as exc:
        log(f"order failed {security_id} {side} qty={qty}: {exc}")
        return False


def compute_signal(symbol: str, df: pd.DataFrame, regime_mult: float, selector_score: float) -> Dict[str, Any] | None:
    if len(df) < 260:
        return None

    h = df["High"]
    l = df["Low"]
    close = df["Close"]
    vol = df["Volume"]
    tp = (h + l + close) / 3.0

    atr14 = atr(h, l, close, 14)
    vwap = session_vwap(df)
    rsi2 = rsi(close, 2)
    rsi14 = rsi(close, 14)

    robust_mid = tp.rolling(64).median()
    robust_mad = (tp - robust_mid).abs().rolling(64).median() * 1.4826
    robust_z = ((tp - robust_mid) / robust_mad.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    bb_mid = close.rolling(48).mean()
    bb_std = close.rolling(48).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std

    e13 = ema(close, 13)
    e55 = ema(close, 55)
    trend_strength = ((e13 - e55).abs() / close.replace(0.0, np.nan)).fillna(0.0)
    vol_impulse = vol / vol.rolling(32).median().replace(0.0, np.nan)

    i = -2
    px = float(close.iloc[i])
    atr_now = float(atr14.iloc[i]) if np.isfinite(atr14.iloc[i]) else 0.0
    if px <= 0 or atr_now <= 0:
        return None

    z_now = float(robust_z.iloc[i]) if np.isfinite(robust_z.iloc[i]) else 0.0
    rsi2_now = float(rsi2.iloc[i]) if np.isfinite(rsi2.iloc[i]) else 50.0
    rsi14_now = float(rsi14.iloc[i]) if np.isfinite(rsi14.iloc[i]) else 50.0
    v_now = float(vwap.iloc[i]) if np.isfinite(vwap.iloc[i]) else px
    vr_now = float(vol_impulse.iloc[i]) if np.isfinite(vol_impulse.iloc[i]) else 0.0
    tr_now = float(trend_strength.iloc[i]) if np.isfinite(trend_strength.iloc[i]) else 0.0
    bb_mid_now = float(bb_mid.iloc[i]) if np.isfinite(bb_mid.iloc[i]) else px
    bb_upper_now = float(bb_upper.iloc[i]) if np.isfinite(bb_upper.iloc[i]) else px
    bb_lower_now = float(bb_lower.iloc[i]) if np.isfinite(bb_lower.iloc[i]) else px

    long_cond = (
        z_now < -Z_ENTRY
        and rsi2_now < RSI2_LOW
        and rsi14_now < 48.0
        and px < v_now * 0.9990
        and vr_now > VOL_IMPULSE_MIN
        and regime_mult > 0.26
    )
    short_cond = (
        z_now > Z_ENTRY
        and rsi2_now > RSI2_HIGH
        and rsi14_now > 52.0
        and px > v_now * 1.0010
        and vr_now > VOL_IMPULSE_MIN
        and regime_mult > 0.26
    )

    long_exit = z_now > -Z_EXIT or rsi2_now > 62.0 or px > bb_mid_now or px > v_now or tr_now > 0.024 or regime_mult < 0.30
    short_exit = z_now < Z_EXIT or rsi2_now < 38.0 or px < bb_mid_now or px < v_now or tr_now > 0.024 or regime_mult < 0.30

    z_ext = min(max(abs(z_now) - Z_ENTRY, 0.0), 4.0)
    stretch = min(max(abs(v_now - px) / max(atr_now, 1e-6), 0.0), 4.0)
    anti_trend = min(max(1.0 / (1.0 + tr_now * 150.0), 0.16), 1.0)
    vol_score = min(max(vr_now, 0.0), 3.0)

    rsi_long_score = min(max((50.0 - rsi2_now) / 20.0, 0.0), 2.5)
    rsi_short_score = min(max((rsi2_now - 50.0) / 20.0, 0.0), 2.5)

    selector_boost = min(max(selector_score, 0.4), 1.8)
    long_score = (0.48 * z_ext + 0.25 * stretch + 0.17 * vol_score + 0.10 * rsi_long_score) * regime_mult * anti_trend * selector_boost
    short_score = (0.48 * z_ext + 0.25 * stretch + 0.17 * vol_score + 0.10 * rsi_short_score) * regime_mult * anti_trend * selector_boost

    side = "NONE"
    score = 0.0
    if long_score >= short_score and long_cond:
        side = "LONG"
        score = float(long_score)
    if short_score > long_score and short_cond:
        side = "SHORT"
        score = float(short_score)

    atr_pct = min(max(atr_now / px, 0.0015), 0.055)
    z_boost = min(max(abs(z_now) - Z_ENTRY, 0.0), 3.0)
    stop_pct = min(max(atr_pct * SL_ATR + z_boost * 0.0010, 0.0042), 0.12)
    target_pct = min(max(atr_pct * TP_ATR + z_boost * 0.0017, 0.0060), 0.22)

    return {
        "symbol": symbol,
        "entry_side": side,
        "long_exit": bool(long_exit),
        "short_exit": bool(short_exit),
        "score": float(score),
        "price": px,
        "stop_pct": stop_pct,
        "target_pct": target_pct,
        "zscore": z_now,
        "rsi2": rsi2_now,
        "rsi14": rsi14_now,
        "vol_impulse": vr_now,
        "trend_strength": tr_now,
        "selector_score": selector_score,
        "long_cond": bool(long_cond),
        "short_cond": bool(short_cond),
        "signal_time": df.index[i],
    }


def qty_for_order(price: float, stop_pct: float, score: float, regime_mult: float) -> int:
    if price <= 0 or stop_pct <= 0:
        return 0

    confidence = min(max(score / 2.0, 0.65), 1.85)
    vol_target = min(max(0.012 / stop_pct, 0.55), 1.45)
    risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * confidence * vol_target
    qty_risk = risk_rupees / (price * stop_pct)
    qty_cap = (CAPITAL * MAX_POSITION_PCT) / price
    return int(max(0, np.floor(min(qty_risk, qty_cap))))


def position_side(qty: float) -> str:
    if qty > 0:
        return "LONG"
    if qty < 0:
        return "SHORT"
    return "FLAT"


def square_off_positions(
    dhan,
    positions: List[Dict[str, Any]],
    dry_run: bool,
    trace_rows: List[Dict[str, Any]],
    regime_label: str,
    regime_mult: float,
) -> None:
    for pos in positions:
        qty = float(pos.get("qty", 0.0))
        sec_id = str(pos.get("security_id", "")).strip()
        sym = str(pos.get("symbol", ""))

        if qty == 0 or sec_id == "":
            continue

        side = "SELL" if qty > 0 else "BUY"
        ok = place_market_order(dhan, sec_id, "NSE_EQ", side, int(abs(qty)), dry_run=dry_run)
        if ok:
            log(f"square-off {sym or sec_id}: {side} {int(abs(qty))}")
            trace_rows.append(
                {
                    "run_time": now_ist().isoformat(),
                    "event": "square_off",
                    "symbol": sym or sec_id,
                    "side": side,
                    "qty": int(abs(qty)),
                    "regime_label": regime_label,
                    "regime_mult": regime_mult,
                }
            )


def manage_open_positions(
    dhan,
    positions: List[Dict[str, Any]],
    signals: Dict[str, Dict[str, Any]],
    now_ts: dt.datetime,
    dry_run: bool,
    trace_rows: List[Dict[str, Any]],
    regime_label: str,
    regime_mult: float,
) -> None:
    for pos in positions:
        qty = float(pos.get("qty", 0.0))
        sym = str(pos.get("symbol", ""))
        sec_id = str(pos.get("security_id", "")).strip()

        if qty == 0 or sec_id == "" or sym == "":
            continue

        sig = signals.get(sym)
        if sig is None:
            continue

        side = position_side(qty)
        price = float(sig.get("price", 0.0))
        stop_pct = float(sig.get("stop_pct", 0.0))
        target_pct = float(sig.get("target_pct", 0.0))
        avg_price = float(pos.get("avg_price", 0.0))

        if price <= 0 or avg_price <= 0:
            continue

        hit_stop = False
        hit_target = False

        if side == "LONG":
            hit_stop = price <= avg_price * (1.0 - stop_pct)
            hit_target = price >= avg_price * (1.0 + target_pct)
        if side == "SHORT":
            hit_stop = price >= avg_price * (1.0 + stop_pct)
            hit_target = price <= avg_price * (1.0 - target_pct)

        signal_flip = False
        if side == "LONG":
            signal_flip = bool(sig.get("long_exit", False) or sig.get("entry_side") == "SHORT")
        if side == "SHORT":
            signal_flip = bool(sig.get("short_exit", False) or sig.get("entry_side") == "LONG")

        time_stop = False
        entry_time = pos.get("entry_time")
        if isinstance(entry_time, dt.datetime):
            hold_minutes = (now_ts - entry_time).total_seconds() / 60.0
            if hold_minutes >= MAX_HOLD_MINUTES:
                time_stop = True

        if hit_stop or hit_target or signal_flip or time_stop:
            exit_side = "SELL" if side == "LONG" else "BUY"
            ok = place_market_order(dhan, sec_id, "NSE_EQ", exit_side, int(abs(qty)), dry_run=dry_run)
            if ok:
                log(
                    f"exit {sym}: {exit_side} {int(abs(qty))} "
                    f"(stop={hit_stop}, target={hit_target}, flip={signal_flip}, time={time_stop})"
                )
                trace_rows.append(
                    {
                        "run_time": now_ist().isoformat(),
                        "event": "exit",
                        "symbol": sym,
                        "side": exit_side,
                        "qty": int(abs(qty)),
                        "reason_stop": hit_stop,
                        "reason_target": hit_target,
                        "reason_flip": signal_flip,
                        "reason_time": time_stop,
                        "regime_label": regime_label,
                        "regime_mult": regime_mult,
                    }
                )


def main() -> None:
    if dhanhq is None:
        log("dhanhq package unavailable in runtime")
        return

    debug_source = str(globals().get("DEBUG_SOURCE", DEFAULT_DEBUG_SOURCE) or DEFAULT_DEBUG_SOURCE).strip().lower()
    if debug_source not in {"yfinance", "cache", "synthetic"}:
        debug_source = DEFAULT_DEBUG_SOURCE
    cache_dir = str(globals().get("DEBUG_CACHE_DIR", DEFAULT_CACHE_DIR) or DEFAULT_CACHE_DIR)
    trace_path = str(globals().get("DEBUG_TRACE_PATH", DEFAULT_TRACE_PATH) or DEFAULT_TRACE_PATH)
    dry_run = parse_bool(globals().get("DRY_RUN", False))

    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        log("Missing DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN")
        return

    dhan = make_client(client_id, access_token)

    symbols = list(SYMBOL_MAP.keys())
    data = fetch_universe_data(symbols, debug_source=debug_source, cache_dir=cache_dir)
    if len(data) < 20:
        log(f"Insufficient universe fetch: {len(data)} symbols")
        return

    selected_symbol, selector_raw = select_daily_symbol(data)
    if selected_symbol not in data:
        selected_symbol = sorted(data.keys())[0]
        selector_raw = 1.0
    selector_scale = min(max(selector_raw / 2.0, 0.4), 1.8)

    nifty_df = fetch_nifty()
    regime_label, regime_mult = get_regime_context(nifty_df)
    log(
        f"regime={regime_label} mult={regime_mult:.2f} symbols={len(data)} selected={selected_symbol} "
        f"debug_source={debug_source} dry_run={dry_run}"
    )

    signals: Dict[str, Dict[str, Any]] = {}
    trace_rows: List[Dict[str, Any]] = []
    run_time_iso = now_ist().isoformat()
    trace_rows.append(
        {
            "run_time": run_time_iso,
            "event": "run_start",
            "regime_label": regime_label,
            "regime_mult": regime_mult,
            "debug_source": debug_source,
            "dry_run": dry_run,
            "symbol_count": len(data),
            "selected_symbol": selected_symbol,
            "selector_score_raw": selector_raw,
            "selector_scale": selector_scale,
        }
    )
    for sym, df in data.items():
        sym_selector = selector_scale if sym == selected_symbol else 0.4
        sig = compute_signal(sym, df, regime_mult, sym_selector)
        if sig is not None:
            if sym != selected_symbol:
                sig["entry_side"] = "NONE"
                sig["score"] = 0.0
            signals[sym] = sig
            trace_rows.append(
                {
                    "run_time": run_time_iso,
                    "event": "candidate",
                    "symbol": sym,
                    "selected_symbol": selected_symbol,
                    "is_selected_symbol": sym == selected_symbol,
                    "entry_side": sig.get("entry_side"),
                    "score": float(sig.get("score", 0.0)),
                    "zscore": float(sig.get("zscore", 0.0)),
                    "rsi2": float(sig.get("rsi2", 0.0)),
                    "rsi14": float(sig.get("rsi14", 0.0)),
                    "vol_impulse": float(sig.get("vol_impulse", 0.0)),
                    "trend_strength": float(sig.get("trend_strength", 0.0)),
                    "selector_score": float(sig.get("selector_score", 0.0)),
                    "long_cond": bool(sig.get("long_cond", False)),
                    "short_cond": bool(sig.get("short_cond", False)),
                    "signal_time": str(sig.get("signal_time", "")),
                    "regime_label": regime_label,
                    "regime_mult": regime_mult,
                    "debug_source": debug_source,
                    "dry_run": dry_run,
                }
            )

    if not signals:
        log("No valid signals to evaluate")
        trace_rows.append(
            {
                "run_time": now_ist().isoformat(),
                "event": "no_valid_signals",
                "regime_label": regime_label,
                "regime_mult": regime_mult,
                "debug_source": debug_source,
                "dry_run": dry_run,
            }
        )
        append_trace_rows(trace_path, trace_rows)
        return

    current_ts = now_ist()
    positions = get_current_positions(dhan)

    if is_square_off_time(current_ts):
        log("Square-off window reached; closing open positions")
        square_off_positions(dhan, positions, dry_run, trace_rows, regime_label, regime_mult)
        append_trace_rows(trace_path, trace_rows)
        return

    manage_open_positions(dhan, positions, signals, current_ts, dry_run, trace_rows, regime_label, regime_mult)

    if not in_entry_window(current_ts):
        log("Outside entry window")
        append_trace_rows(trace_path, trace_rows)
        return

    refreshed_positions = get_current_positions(dhan)
    open_positions = [p for p in refreshed_positions if float(p.get("qty", 0.0)) != 0.0]
    if len(open_positions) >= 1:
        log(f"Single-symbol policy active; open positions={len(open_positions)}")
        append_trace_rows(trace_path, trace_rows)
        return

    candidates: List[Tuple[float, str, Dict[str, Any]]] = []
    for sym, sig in signals.items():
        side = sig.get("entry_side")
        if side in ("LONG", "SHORT"):
            candidates.append((float(sig.get("score", 0.0)), sym, sig))

    if not candidates:
        log("No entry candidates passed conditions")
        append_trace_rows(trace_path, trace_rows)
        return

    candidates.sort(key=lambda x: x[0], reverse=True)
    score, sym, sig = candidates[0]

    security_id, exchange_segment = SYMBOL_MAP[sym]
    side = "BUY" if sig.get("entry_side") == "LONG" else "SELL"
    price = float(sig.get("price", 0.0))
    stop_pct = float(sig.get("stop_pct", 0.0))
    qty = qty_for_order(price, stop_pct, score, regime_mult)

    if qty <= 0:
        log(f"Computed qty=0 for {sym}; skipping")
        trace_rows.append(
            {
                "run_time": now_ist().isoformat(),
                "event": "entry_skip_qty_zero",
                "symbol": sym,
                "entry_side": side,
                "score": score,
                "regime_label": regime_label,
                "regime_mult": regime_mult,
            }
        )
        append_trace_rows(trace_path, trace_rows)
        return

    ok = place_market_order(dhan, security_id, exchange_segment, side, qty, dry_run=dry_run)
    if ok:
        log(f"entry {sym}: {side} qty={qty} score={score:.2f} signal_bar={sig.get('signal_time')}")
        trace_rows.append(
            {
                "run_time": now_ist().isoformat(),
                "event": "entry",
                "symbol": sym,
                "entry_side": side,
                "qty": qty,
                "score": score,
                "signal_time": str(sig.get("signal_time", "")),
                "regime_label": regime_label,
                "regime_mult": regime_mult,
                "debug_source": debug_source,
                "dry_run": dry_run,
            }
        )

    append_trace_rows(trace_path, trace_rows)


if __name__ == "__main__":
    main()
