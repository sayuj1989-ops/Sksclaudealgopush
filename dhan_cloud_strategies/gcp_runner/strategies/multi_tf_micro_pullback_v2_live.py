from __future__ import annotations

import datetime as dt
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

STRATEGY_ID = "MTF-MICRO-PULLBACK-V2-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENTRY_START = (9, 35)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 195

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0060
MAX_POSITION_PCT = 0.10
MAX_CONCURRENT = 6
BASE_TOP_N = 5

PULLBACK_FLOOR = 0.26
PULLBACK_CEILING = 1.20
RECLAIM_BUFFER = 0.0004
HTF_ADX_MIN = 18.0
VOL_RATIO_MIN = 1.00
SL_ATR = 1.55
TP_ATR = 2.40
TRAIL_ATR = 1.65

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


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)
    tr = pd.concat(
        [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr_s = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)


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


def fetch_universe_data(symbols: List[str], period: str = "60d", interval: str = "15m") -> Dict[str, pd.DataFrame]:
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

        if len(ndf) >= 240:
            out[sym] = ndf

    return out


def fetch_nifty(period: str = "60d", interval: str = "15m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def get_regime_context(nifty_df: pd.DataFrame) -> Tuple[str, float]:
    if nifty_df is None or len(nifty_df) < 260:
        return "MIXED", 0.60

    c = nifty_df["Close"]
    h = nifty_df["High"]
    l = nifty_df["Low"]

    c60 = c.resample("60min").last().dropna()
    h60 = h.resample("60min").max().reindex(c60.index)
    l60 = l.resample("60min").min().reindex(c60.index)

    ef = ema(c60, 21)
    es = ema(c60, 89)
    slope = es.pct_change(5).fillna(0.0)
    adx60 = adx(h60, l60, c60, 14).fillna(0.0)

    rv = c60.pct_change().rolling(18).std()
    rv_q75 = rv.rolling(120).quantile(0.75).fillna(rv.median())
    rv_q90 = rv.rolling(120).quantile(0.90).fillna(rv.quantile(0.9))

    i = -2
    up = bool(ef.iloc[i] > es.iloc[i])
    dn = bool(ef.iloc[i] < es.iloc[i])
    slope_now = float(slope.iloc[i]) if np.isfinite(slope.iloc[i]) else 0.0
    adx_now = float(adx60.iloc[i]) if np.isfinite(adx60.iloc[i]) else 0.0
    rv_now = float(rv.iloc[i]) if np.isfinite(rv.iloc[i]) else 0.0
    rv75 = float(rv_q75.iloc[i]) if np.isfinite(rv_q75.iloc[i]) else rv_now
    rv90 = float(rv_q90.iloc[i]) if np.isfinite(rv_q90.iloc[i]) else rv_now

    if rv_now > rv90 * 1.05 or adx_now < 11.0:
        return "STRESSED", 0.38
    if up and slope_now > 0.0 and adx_now > 17.0 and rv_now < rv75 * 1.25:
        return "TRENDING_UP", 1.05
    if dn and slope_now < 0.0 and adx_now > 17.0 and rv_now < rv75 * 1.25:
        return "TRENDING_DOWN", 0.85
    return "MIXED", 0.60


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


def place_market_order(dhan, security_id: str, exchange_segment: str, side: str, qty: int) -> bool:
    if qty <= 0:
        return False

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


def compute_signal(symbol: str, df: pd.DataFrame, regime_mult: float, nifty_mom: float) -> Dict[str, Any] | None:
    if len(df) < 260:
        return None

    h = df["High"]
    l = df["Low"]
    o = df["Open"]
    close = df["Close"]
    vol = df["Volume"]

    e8 = ema(close, 8)
    e21 = ema(close, 21)
    e55 = ema(close, 55)
    rsi14 = rsi(close, 14)
    atr15 = atr(h, l, close, 14)
    vwap = session_vwap(df)

    roc4 = close.pct_change(4).fillna(0.0)
    roc20 = close.pct_change(20).fillna(0.0)
    rel_strength = roc20 - nifty_mom
    vol_ratio = vol / vol.rolling(26).median().replace(0.0, np.nan)

    c60 = close.resample("60min").last().dropna()
    h60 = h.resample("60min").max().reindex(c60.index)
    l60 = l.resample("60min").min().reindex(c60.index)
    ef60 = ema(c60, 20)
    es60 = ema(c60, 50)
    slope60 = es60.pct_change(4).fillna(0.0)
    adx60 = adx(h60, l60, c60, 14).fillna(0.0)
    spread60 = ((ef60 - es60) / c60.replace(0.0, np.nan)).fillna(0.0)

    trend_up_60 = ((ef60 > es60) & (slope60 > 0.0) & (adx60 > HTF_ADX_MIN)).reindex(df.index, method="ffill").fillna(False)
    trend_dn_60 = ((ef60 < es60) & (slope60 < 0.0) & (adx60 > HTF_ADX_MIN)).reindex(df.index, method="ffill").fillna(False)
    spread_60 = spread60.reindex(df.index, method="ffill").fillna(0.0)
    adx_60 = adx60.reindex(df.index, method="ffill").fillna(0.0)

    dist_to_ema = (e21 - close) / atr15.replace(0.0, np.nan)
    body = (close - o).abs()
    lower_wick = np.minimum(close, o) - l
    upper_wick = h - np.maximum(close, o)
    bull_reject = (lower_wick > body * 1.1) & (close > o)
    bear_reject = (upper_wick > body * 1.1) & (close < o)

    i = -2
    px = float(close.iloc[i])
    atr_now = float(atr15.iloc[i]) if np.isfinite(atr15.iloc[i]) else 0.0
    if px <= 0 or atr_now <= 0:
        return None

    dist = float(dist_to_ema.iloc[i]) if np.isfinite(dist_to_ema.iloc[i]) else 0.0
    trend_up = bool(trend_up_60.iloc[i])
    trend_dn = bool(trend_dn_60.iloc[i])

    prev_dist = float(dist_to_ema.iloc[i - 1]) if np.isfinite(dist_to_ema.iloc[i - 1]) else 0.0
    prev_rsi = float(rsi14.iloc[i - 1]) if np.isfinite(rsi14.iloc[i - 1]) else 50.0
    prev_close = float(close.iloc[i - 1])
    prev_e55 = float(e55.iloc[i - 1]) if np.isfinite(e55.iloc[i - 1]) else prev_close

    pullback_long_prev = (
        prev_dist >= PULLBACK_FLOOR
        and prev_dist <= PULLBACK_CEILING
        and prev_close > prev_e55 * 0.985
        and prev_rsi < 58.0
    )
    pullback_short_prev = (
        (-prev_dist) >= PULLBACK_FLOOR
        and (-prev_dist) <= PULLBACK_CEILING
        and prev_close < prev_e55 * 1.015
        and prev_rsi > 42.0
    )

    reclaim_up = px > float(e8.iloc[i]) * (1.0 + RECLAIM_BUFFER) and prev_close <= float(e21.iloc[i - 1]) * (1.0 + RECLAIM_BUFFER)
    reclaim_dn = px < float(e8.iloc[i]) * (1.0 - RECLAIM_BUFFER) and prev_close >= float(e21.iloc[i - 1]) * (1.0 - RECLAIM_BUFFER)

    vr = float(vol_ratio.iloc[i]) if np.isfinite(vol_ratio.iloc[i]) else 0.0
    mom4 = float(roc4.iloc[i]) if np.isfinite(roc4.iloc[i]) else 0.0
    rs = float(rel_strength.iloc[i]) if np.isfinite(rel_strength.iloc[i]) else 0.0
    vw = float(vwap.iloc[i]) if np.isfinite(vwap.iloc[i]) else px
    rsi_now = float(rsi14.iloc[i]) if np.isfinite(rsi14.iloc[i]) else 50.0

    long_cond = (
        trend_up
        and pullback_long_prev
        and bool(bull_reject.iloc[i - 1])
        and reclaim_up
        and mom4 > -0.002
        and vr > VOL_RATIO_MIN
        and px >= vw * 0.994
        and rs > -0.02
        and regime_mult > 0.34
    )
    short_cond = (
        trend_dn
        and pullback_short_prev
        and bool(bear_reject.iloc[i - 1])
        and reclaim_dn
        and mom4 < 0.002
        and vr > VOL_RATIO_MIN
        and px <= vw * 1.006
        and rs < 0.02
        and regime_mult > 0.34
    )

    trail_long = float((close.rolling(16).max() - TRAIL_ATR * atr15).iloc[i])
    trail_short = float((close.rolling(16).min() + TRAIL_ATR * atr15).iloc[i])

    long_exit = (
        px < trail_long
        or px < float(e55.iloc[i]) * 0.997
        or (px < float(e21.iloc[i]) and mom4 < -0.003)
        or rsi_now > 78.0
        or trend_dn
        or regime_mult < 0.32
    )
    short_exit = (
        px > trail_short
        or px > float(e55.iloc[i]) * 1.003
        or (px > float(e21.iloc[i]) and mom4 > 0.003)
        or rsi_now < 22.0
        or trend_up
        or regime_mult < 0.32
    )

    spread_now = float(spread_60.iloc[i]) if np.isfinite(spread_60.iloc[i]) else 0.0
    adx_now = float(adx_60.iloc[i]) if np.isfinite(adx_60.iloc[i]) else HTF_ADX_MIN

    pull_range = max(PULLBACK_CEILING - PULLBACK_FLOOR, 1e-6)
    trend_up_score = min(max(spread_now * 500.0, -2.0), 4.0)
    trend_dn_score = min(max(-spread_now * 500.0, -2.0), 4.0)
    adx_score = min(max((adx_now - HTF_ADX_MIN) / 8.0, 0.0), 2.5)
    pull_up_score = min(max((dist - PULLBACK_FLOOR) / pull_range, 0.0), 2.2)
    pull_dn_score = min(max(((-dist) - PULLBACK_FLOOR) / pull_range, 0.0), 2.2)
    reclaim_up_score = min(max((px - float(e8.iloc[i])) / max(atr_now, 1e-6), 0.0), 2.5)
    reclaim_dn_score = min(max((float(e8.iloc[i]) - px) / max(atr_now, 1e-6), 0.0), 2.5)
    vol_score = min(max(vr, 0.0), 3.0)
    rs_up_score = min(max(rs * 130.0, -2.0), 3.0)
    rs_dn_score = min(max(-rs * 130.0, -2.0), 3.0)

    long_score = (
        0.24 * trend_up_score
        + 0.20 * adx_score
        + 0.20 * pull_up_score
        + 0.14 * reclaim_up_score
        + 0.12 * vol_score
        + 0.10 * rs_up_score
    ) * regime_mult

    short_score = (
        0.24 * trend_dn_score
        + 0.20 * adx_score
        + 0.20 * pull_dn_score
        + 0.14 * reclaim_dn_score
        + 0.12 * vol_score
        + 0.10 * rs_dn_score
    ) * regime_mult

    side = "NONE"
    score = 0.0
    if long_score > short_score and long_cond:
        side = "LONG"
        score = float(long_score)
    if short_score > long_score and short_cond:
        side = "SHORT"
        score = float(short_score)

    atr_pct = min(max(atr_now / px, 0.0012), 0.05)
    stop_pct = min(max(atr_pct * SL_ATR, 0.0035), 0.12)
    trend_boost = min(max(abs(spread_now) * 90.0 + adx_now / 100.0, 0.0), 1.4)
    target_pct = min(max(atr_pct * (TP_ATR + trend_boost), 0.006), 0.22)
    realized_vol = float(close.pct_change().rolling(26).std().iloc[i] * np.sqrt(26))
    vol_target_mult = 0.85
    if np.isfinite(realized_vol) and realized_vol > 0:
        vol_target_mult = float(np.clip(0.018 / realized_vol, 0.55, 1.35))

    return {
        "symbol": symbol,
        "entry_side": side,
        "long_exit": bool(long_exit),
        "short_exit": bool(short_exit),
        "score": float(score),
        "price": px,
        "stop_pct": stop_pct,
        "target_pct": target_pct,
        "vol_target_mult": vol_target_mult,
        "above_ema": bool(px > float(e55.iloc[i])),
        "signal_time": df.index[i],
    }


def qty_for_order(price: float, stop_pct: float, score: float, regime_mult: float, vol_target_mult: float) -> int:
    if price <= 0 or stop_pct <= 0:
        return 0

    confidence = min(max(score / 2.3, 0.35), 1.50)
    vt = min(max(vol_target_mult, 0.55), 1.35)
    risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * confidence * vt
    qty_risk = risk_rupees / (price * stop_pct)
    qty_cap = (CAPITAL * MAX_POSITION_PCT) / price
    return int(max(0, np.floor(min(qty_risk, qty_cap))))


def position_side(qty: float) -> str:
    if qty > 0:
        return "LONG"
    if qty < 0:
        return "SHORT"
    return "FLAT"


def square_off_positions(dhan, positions: List[Dict[str, Any]]) -> None:
    for pos in positions:
        qty = float(pos.get("qty", 0.0))
        sec_id = str(pos.get("security_id", "")).strip()
        sym = str(pos.get("symbol", ""))

        if qty == 0 or sec_id == "":
            continue

        side = "SELL" if qty > 0 else "BUY"
        ok = place_market_order(dhan, sec_id, "NSE_EQ", side, int(abs(qty)))
        if ok:
            log(f"square-off {sym or sec_id}: {side} {int(abs(qty))}")


def manage_open_positions(dhan, positions: List[Dict[str, Any]], signals: Dict[str, Dict[str, Any]], now_ts: dt.datetime) -> None:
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
            ok = place_market_order(dhan, sec_id, "NSE_EQ", exit_side, int(abs(qty)))
            if ok:
                log(
                    f"exit {sym}: {exit_side} {int(abs(qty))} "
                    f"(stop={hit_stop}, target={hit_target}, flip={signal_flip}, time={time_stop})"
                )


def main() -> None:
    if dhanhq is None:
        log("dhanhq package unavailable in runtime")
        return

    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        log("Missing DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN")
        return

    dhan = make_client(client_id, access_token)

    symbols = list(SYMBOL_MAP.keys())
    data = fetch_universe_data(symbols)
    if len(data) < 20:
        log(f"Insufficient universe fetch: {len(data)} symbols")
        return

    nifty_df = fetch_nifty()
    regime_label, regime_mult = get_regime_context(nifty_df)

    nifty_mom = 0.0
    if len(nifty_df) >= 30:
        nifty_mom = float(nifty_df["Close"].pct_change(20).iloc[-2])

    log(f"regime={regime_label} mult={regime_mult:.2f} symbols={len(data)}")

    signals: Dict[str, Dict[str, Any]] = {}
    for sym, df in data.items():
        sig = compute_signal(sym, df, regime_mult, nifty_mom)
        if sig is not None:
            signals[sym] = sig

    if not signals:
        log("No valid signals to evaluate")
        return

    current_ts = now_ist()
    positions = get_current_positions(dhan)

    if is_square_off_time(current_ts):
        log("Square-off window reached; closing open positions")
        square_off_positions(dhan, positions)
        return

    manage_open_positions(dhan, positions, signals, current_ts)

    if not in_entry_window(current_ts):
        log("Outside entry window")
        return

    refreshed_positions = get_current_positions(dhan)
    open_symbols = {str(p.get("symbol", "")) for p in refreshed_positions if float(p.get("qty", 0.0)) != 0.0}

    breadth_values = [1.0 if bool(sig.get("above_ema", False)) else 0.0 for sig in signals.values()]
    breadth = float(np.mean(breadth_values)) if breadth_values else 0.50
    dynamic_cap = int(round(BASE_TOP_N * (0.70 + breadth) * min(max(regime_mult, 0.40), 1.10)))
    allowed_total = min(MAX_CONCURRENT, max(2, dynamic_cap))
    slots = max(0, allowed_total - len(open_symbols))
    if slots <= 0:
        log(f"No slots left: open={len(open_symbols)}, allowed={allowed_total}")
        return

    candidates: List[Tuple[float, str, Dict[str, Any]]] = []
    for sym, sig in signals.items():
        if sym in open_symbols:
            continue

        side = sig.get("entry_side")
        if side in ("LONG", "SHORT"):
            candidates.append((float(sig.get("score", 0.0)), sym, sig))

    candidates.sort(key=lambda x: x[0], reverse=True)

    for score, sym, sig in candidates[:slots]:
        security_id, exchange_segment = SYMBOL_MAP[sym]
        side = "BUY" if sig.get("entry_side") == "LONG" else "SELL"
        price = float(sig.get("price", 0.0))
        stop_pct = float(sig.get("stop_pct", 0.0))
        qty = qty_for_order(
            price,
            stop_pct,
            score,
            regime_mult,
            float(sig.get("vol_target_mult", 1.0)),
        )

        if qty <= 0:
            continue

        ok = place_market_order(dhan, security_id, exchange_segment, side, qty)
        if ok:
            log(f"entry {sym}: {side} qty={qty} score={score:.2f} signal_bar={sig.get('signal_time')}")


if __name__ == "__main__":
    main()
