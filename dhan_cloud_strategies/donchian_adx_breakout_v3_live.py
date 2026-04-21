from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional, Tuple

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

STRATEGY_ID = "DONCHIAN-ADX-BREAKOUT-V3-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (10, 0)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 270

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0063
MAX_POSITION_PCT = 0.105
MAX_CONCURRENT = 5

ENTRY_LEN = 20
TREND_LEN = 55
ADX_MIN = 18.0
ADX_RISE_MIN = 0.8
COMPRESSION_LB = 44
EXPANSION_MULT = 1.09
RETEST_BARS = 3
VOL_RATIO_MIN = 1.0
SL_ATR = 1.35
TP_ATR = 2.35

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


def c(row: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return default


def parse_entry_time(raw: Any) -> Optional[dt.datetime]:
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


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def adx_components(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    tr = atr(high, low, close, period)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / tr.replace(0.0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / tr.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_s = dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)
    return adx_s, plus_di.fillna(0.0), minus_di.fillna(0.0)


def donchian(high: pd.Series, low: pd.Series, period: int) -> Tuple[pd.Series, pd.Series]:
    up = high.rolling(period).max()
    dn = low.rolling(period).min()
    return up, dn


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


def fetch_universe_data(symbols: List[str], period: str = "90d", interval: str = "30m") -> Dict[str, pd.DataFrame]:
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

        if len(ndf) >= max(TREND_LEN + 40, 180):
            out[sym] = ndf

    return out


def fetch_nifty(period: str = "90d", interval: str = "30m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def get_regime_context(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> Tuple[str, float, int]:
    if nifty_df is None or len(nifty_df) < 220:
        return "UNKNOWN", 0.55, 3

    c_n = nifty_df["Close"]
    h_n = nifty_df["High"]
    l_n = nifty_df["Low"]

    e34 = ema(c_n, 34)
    e89 = ema(c_n, 89)
    e144 = ema(c_n, 144)
    adx_s, plus_di, minus_di = adx_components(h_n, l_n, c_n, 14)
    atr_pct = (atr(h_n, l_n, c_n, 14) / c_n.replace(0.0, np.nan)).fillna(0.0)
    atr_cap = atr_pct.rolling(220).quantile(0.70).fillna(atr_pct.quantile(0.70))

    breadth_vals: List[float] = []
    ret_parts: List[pd.Series] = []
    for sym in sorted(data.keys()):
        c_s = data[sym]["Close"]
        if len(c_s) < 90:
            continue
        breadth_vals.append(float(c_s.iloc[-2] > ema(c_s, 55).iloc[-2]))
        ret_parts.append(c_s.pct_change(12).fillna(0.0))
    breadth = float(np.mean(breadth_vals)) if breadth_vals else 0.5

    if ret_parts:
        disp_series = pd.concat(ret_parts, axis=1).std(axis=1, ddof=0).fillna(0.0)
        disp_now = float(disp_series.iloc[-2]) if len(disp_series) > 2 else 0.0
        disp_cap = float(disp_series.tail(180).quantile(0.85))
    else:
        disp_now = 0.0
        disp_cap = 0.0

    trend_strength = abs(float(e34.iloc[-2] - e89.iloc[-2])) / max(float(c_n.iloc[-2]), 1e-9)
    bull = (
        (float(e34.iloc[-2]) > float(e89.iloc[-2]))
        and (float(e89.iloc[-2]) > float(e144.iloc[-2]))
        and (float(plus_di.iloc[-2]) > float(minus_di.iloc[-2]))
    )
    bear = (
        (float(e34.iloc[-2]) < float(e89.iloc[-2]))
        and (float(e89.iloc[-2]) < float(e144.iloc[-2]))
        and (float(minus_di.iloc[-2]) > float(plus_di.iloc[-2]))
    )
    expansion = (float(atr_pct.iloc[-2]) > float(atr_cap.iloc[-2]) * 0.95) and (float(adx_s.iloc[-2]) > 18.0)
    compression = (float(adx_s.iloc[-2]) < 15.0) and (float(atr_pct.iloc[-2]) < float(atr_cap.iloc[-2]) * 0.72)

    regime_name = "MIXED"
    mult = 0.55
    top_n = 3

    if bull and expansion and breadth > 0.56:
        regime_name = "BULL_EXPANSION"
        mult = 1.18
        top_n = 5
    elif bear and expansion and breadth < 0.44:
        regime_name = "BEAR_EXPANSION"
        mult = 1.12
        top_n = 5
    elif trend_strength > 0.0060 and 0.47 <= breadth <= 0.53:
        regime_name = "BALANCED_TREND"
        mult = 0.84
        top_n = 4

    if compression:
        regime_name = "COMPRESSION"
        mult = 0.38
        top_n = 2

    if disp_now > disp_cap and mult > 0.50:
        regime_name += "_HI_DISP"
        mult *= 0.82
        top_n = max(2, top_n - 1)

    return regime_name, float(mult), int(top_n)


def in_entry_window(ts: dt.datetime) -> bool:
    h = ts.hour
    m = ts.minute
    start_ok = (h > ENTRY_START[0]) or (h == ENTRY_START[0] and m >= ENTRY_START[1])
    end_ok = (h < ENTRY_CUTOFF[0]) or (h == ENTRY_CUTOFF[0] and m <= ENTRY_CUTOFF[1])
    return start_ok and end_ok


def is_square_off_time(ts: dt.datetime) -> bool:
    return (ts.hour > SQUARE_OFF[0]) or (ts.hour == SQUARE_OFF[0] and ts.minute >= SQUARE_OFF[1])


def qty_for_order(price: float, stop_pct: float, score: float, regime_mult: float) -> int:
    if price <= 0 or stop_pct <= 0:
        return 0
    confidence = min(max(score / 2.8, 0.45), 1.75)
    risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * confidence
    qty_risk = risk_rupees / (price * stop_pct)
    qty_cap = (CAPITAL * MAX_POSITION_PCT) / price
    return int(max(0, np.floor(min(qty_risk, qty_cap))))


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
                "symbol": SECURITY_TO_SYMBOL.get(sec_id, str(c(row, "tradingSymbol", "symbol", default=""))),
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


def symbol_signal(symbol: str, frame: pd.DataFrame, nifty_mom: float, regime_mult: float) -> Optional[Dict[str, Any]]:
    if len(frame) < max(TREND_LEN + 60, 200):
        return None

    c_s = frame["Close"]
    h_s = frame["High"]
    l_s = frame["Low"]
    v_s = frame["Volume"]

    atr_s = atr(h_s, l_s, c_s, 14)
    adx_s, plus_di, minus_di = adx_components(h_s, l_s, c_s, 14)
    adx_slope = adx_s - adx_s.shift(4)

    e21 = ema(c_s, 21)
    e55 = ema(c_s, 55)
    e89 = ema(c_s, 89)

    entry_hi, entry_lo = donchian(h_s, l_s, ENTRY_LEN)
    trend_hi, trend_lo = donchian(h_s, l_s, TREND_LEN)
    trend_mid = (trend_hi + trend_lo) * 0.5

    vol_ratio = (v_s / v_s.rolling(20).mean().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    rel = c_s.pct_change(12).fillna(0.0) - nifty_mom
    atr_ratio = (atr_s / atr_s.rolling(COMPRESSION_LB).median().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    i = -2  # previous completed bar -> +1 bar execution behavior
    px = float(c_s.iloc[i])
    atr_now = max(float(atr_s.iloc[i]), 1e-6)

    entry_hi_prev = float(entry_hi.shift(1).iloc[i])
    entry_lo_prev = float(entry_lo.shift(1).iloc[i])
    trend_hi_prev = float(trend_hi.shift(1).iloc[i])
    trend_lo_prev = float(trend_lo.shift(1).iloc[i])
    trend_mid_now = float(trend_mid.iloc[i])

    breakout_up = px > entry_hi_prev
    breakout_dn = px < entry_lo_prev

    trend_up = (
        (float(e21.iloc[i]) > float(e55.iloc[i]))
        and (float(e55.iloc[i]) > float(e89.iloc[i]))
        and (px > trend_mid_now)
        and (float(plus_di.iloc[i]) > float(minus_di.iloc[i]))
        and (px > trend_hi_prev * 0.994)
    )
    trend_dn = (
        (float(e21.iloc[i]) < float(e55.iloc[i]))
        and (float(e55.iloc[i]) < float(e89.iloc[i]))
        and (px < trend_mid_now)
        and (float(minus_di.iloc[i]) > float(plus_di.iloc[i]))
        and (px < trend_lo_prev * 1.006)
    )

    retest_low = float(l_s.rolling(RETEST_BARS).min().shift(1).iloc[i])
    retest_high = float(h_s.rolling(RETEST_BARS).max().shift(1).iloc[i])
    retest_up = retest_low <= entry_hi_prev
    retest_dn = retest_high >= entry_lo_prev

    adx_ok = (float(adx_s.iloc[i]) > ADX_MIN) and (float(adx_slope.iloc[i]) > ADX_RISE_MIN)
    expansion = float(atr_ratio.iloc[i]) > EXPANSION_MULT
    vol_ok = float(vol_ratio.iloc[i]) >= VOL_RATIO_MIN

    long_cond = breakout_up and retest_up and trend_up and adx_ok and expansion and vol_ok and (float(rel.iloc[i]) > -0.025) and (regime_mult > 0.42)
    short_cond = breakout_dn and retest_dn and trend_dn and adx_ok and expansion and vol_ok and (float(rel.iloc[i]) < 0.025) and (regime_mult > 0.42)

    long_exit = (
        (px < trend_mid_now)
        or (px < entry_lo_prev)
        or (float(adx_slope.iloc[i]) < -2.0)
        or (float(plus_di.iloc[i]) < float(minus_di.iloc[i]) * 0.96)
        or (regime_mult < 0.40)
    )

    short_exit = (
        (px > trend_mid_now)
        or (px > entry_hi_prev)
        or (float(adx_slope.iloc[i]) < -2.0)
        or (float(minus_di.iloc[i]) < float(plus_di.iloc[i]) * 0.96)
        or (regime_mult < 0.40)
    )

    breakout_long = max((px - entry_hi_prev) / atr_now, 0.0)
    breakout_short = max((entry_lo_prev - px) / atr_now, 0.0)
    breakout_strength = max(breakout_long, breakout_short)

    adx_term = min(max((float(adx_s.iloc[i]) - ADX_MIN) / 10.0, 0.0), 3.0)
    di_term = min(max(abs(float(plus_di.iloc[i]) - float(minus_di.iloc[i])) / 25.0, 0.0), 2.5)
    expansion_term = min(max(float(atr_ratio.iloc[i]) - EXPANSION_MULT + 1.0, 0.3), 2.5)
    vol_term = min(max(float(vol_ratio.iloc[i]), 0.8), 3.0)
    rs_term = min(max(abs(float(rel.iloc[i])) * 70.0, 0.0), 2.5)

    long_score = (
        0.38 * breakout_long
        + 0.20 * adx_term
        + 0.15 * di_term
        + 0.12 * vol_term
        + 0.10 * expansion_term
        + 0.05 * rs_term
    ) * regime_mult
    short_score = (
        0.38 * breakout_short
        + 0.20 * adx_term
        + 0.15 * di_term
        + 0.12 * vol_term
        + 0.10 * expansion_term
        + 0.05 * rs_term
    ) * regime_mult

    side = "NONE"
    score = 0.0
    if long_cond and long_score >= short_score:
        side = "LONG"
        score = float(long_score)
    elif short_cond:
        side = "SHORT"
        score = float(short_score)

    atr_pct = min(max(atr_now / max(px, 1e-6), 0.0015), 0.05)
    stop_pct = min(max(atr_pct * SL_ATR, 0.0032), 0.085)
    target_pct = min(max(atr_pct * TP_ATR * (1.0 + 0.10 * (adx_term / 3.0)), 0.0060), 0.22)

    return {
        "symbol": symbol,
        "entry_side": side,
        "long_exit": bool(long_exit),
        "short_exit": bool(short_exit),
        "score": float(score),
        "price": px,
        "stop_pct": stop_pct,
        "target_pct": target_pct,
        "signal_time": frame.index[i],
    }


def build_signals(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame, regime_mult: float) -> Dict[str, Dict[str, Any]]:
    nifty_mom = 0.0
    if nifty_df is not None and len(nifty_df) > 20:
        nifty_mom = float(nifty_df["Close"].pct_change(12).iloc[-2])

    signals: Dict[str, Dict[str, Any]] = {}
    for sym, frame in data.items():
        sig = symbol_signal(sym, frame, nifty_mom, regime_mult)
        if sig is not None:
            signals[sym] = sig
    return signals


def manage_open_positions(
    dhan,
    positions: List[Dict[str, Any]],
    signals: Dict[str, Dict[str, Any]],
    now_ts: dt.datetime,
) -> None:
    for pos in positions:
        qty = float(pos.get("qty", 0.0))
        sym = str(pos.get("symbol", ""))
        sec_id = str(pos.get("security_id", "")).strip()
        if qty == 0 or sym == "" or sec_id == "":
            continue

        sig = signals.get(sym)
        if sig is None:
            continue

        side = "LONG" if qty > 0 else "SHORT"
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
        else:
            hit_stop = price >= avg_price * (1.0 + stop_pct)
            hit_target = price <= avg_price * (1.0 - target_pct)

        signal_exit = bool(sig.get("long_exit")) if side == "LONG" else bool(sig.get("short_exit"))

        hold_mins = 0.0
        et = pos.get("entry_time")
        if isinstance(et, dt.datetime):
            hold_mins = max(0.0, (now_ts - et).total_seconds() / 60.0)
        timed_exit = hold_mins >= MAX_HOLD_MINUTES

        if hit_stop or hit_target or signal_exit or timed_exit:
            exit_side = "SELL" if side == "LONG" else "BUY"
            ok = place_market_order(dhan, sec_id, "NSE_EQ", exit_side, int(abs(qty)))
            if ok:
                reason = "STOP" if hit_stop else "TARGET" if hit_target else "TIME" if timed_exit else "SIGNAL"
                log(f"exit {sym}: {exit_side} {int(abs(qty))} reason={reason}")


def main() -> None:
    client_id = str(globals().get("DHAN_CLIENT_ID", "")).strip()
    access_token = str(globals().get("DHAN_ACCESS_TOKEN", "")).strip()

    if client_id == "" or access_token == "":
        log("Missing credentials. Configure DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Dhan Cloud env.")
        return

    if dhanhq is None:
        log("dhanhq package not available in this runtime.")
        return

    dhan = make_client(client_id, access_token)
    now_ts = now_ist()

    symbols = list(SYMBOL_MAP.keys())
    data = fetch_universe_data(symbols)
    nifty_df = fetch_nifty()

    if len(data) < 20:
        log(f"insufficient symbols fetched ({len(data)}). skipping run")
        return

    regime_name, regime_mult, top_n = get_regime_context(data, nifty_df)
    log(f"regime={regime_name} mult={regime_mult:.2f} top_n={top_n} symbols={len(data)}")

    positions = get_current_positions(dhan)

    if is_square_off_time(now_ts):
        log("square-off window reached")
        square_off_positions(dhan, positions)
        return

    signals = build_signals(data, nifty_df, regime_mult)

    if positions:
        manage_open_positions(dhan, positions, signals, now_ts)
        positions = get_current_positions(dhan)

    if not in_entry_window(now_ts):
        log("outside entry window")
        return

    open_symbols = {str(p.get("symbol", "")) for p in positions if float(p.get("qty", 0.0)) != 0}
    capacity = max(0, MAX_CONCURRENT - len(open_symbols))
    if capacity <= 0:
        log("max concurrent positions reached")
        return

    candidates: List[Dict[str, Any]] = []
    for sym, sig in signals.items():
        if sym in open_symbols:
            continue
        side = str(sig.get("entry_side", "NONE"))
        if side not in ("LONG", "SHORT"):
            continue

        qty = qty_for_order(float(sig.get("price", 0.0)), float(sig.get("stop_pct", 0.0)), float(sig.get("score", 0.0)), regime_mult)
        if qty <= 0:
            continue

        sec_id, seg = SYMBOL_MAP[sym]
        order_side = "BUY" if side == "LONG" else "SELL"
        candidates.append(
            {
                "symbol": sym,
                "security_id": sec_id,
                "segment": seg,
                "order_side": order_side,
                "qty": qty,
                "score": float(sig.get("score", 0.0)),
                "signal_time": sig.get("signal_time"),
            }
        )

    if not candidates:
        log("no entry candidates")
        return

    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)
    take_n = min(len(candidates), top_n, capacity)

    for cand in candidates[:take_n]:
        ok = place_market_order(
            dhan,
            str(cand["security_id"]),
            str(cand["segment"]),
            str(cand["order_side"]),
            int(cand["qty"]),
        )
        if ok:
            log(
                "entry "
                f"{cand['symbol']} side={cand['order_side']} qty={cand['qty']} "
                f"score={cand['score']:.2f} signal_time={cand['signal_time']}"
            )


if __name__ == "__main__":
    main()
