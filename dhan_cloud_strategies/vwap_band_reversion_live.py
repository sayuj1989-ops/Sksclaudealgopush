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

STRATEGY_ID = "VWAP-BAND-MR-V2-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (9, 50)
ENTRY_CUTOFF = (14, 40)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 210

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0055
MAX_POSITION_PCT = 0.12
MAX_CONCURRENT = 6

DEV_ENTRY = 1.40
DEV_EXIT = 0.24
RSI_LOW = 26.0
RSI_HIGH = 74.0
VOL_RATIO_MIN = 0.95
SL_ATR = 1.35
TP_ATR = 1.90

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


def session_vwap(df: pd.DataFrame) -> pd.Series:
    date_key = df.index.tz_convert("Asia/Kolkata").date
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    num = (typical * df["Volume"]).groupby(date_key).cumsum()
    den = df["Volume"].groupby(date_key).cumsum().replace(0.0, np.nan)
    return (num / den).ffill()


def fetch_universe_data(symbols: List[str], period: str = "45d", interval: str = "15m") -> Dict[str, pd.DataFrame]:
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

        if len(ndf) >= 220:
            out[sym] = ndf

    return out


def fetch_nifty(period: str = "45d", interval: str = "15m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def get_regime_context(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> Tuple[str, float, int]:
    if nifty_df is None or len(nifty_df) < 200:
        return "UNKNOWN", 0.65, 4

    c_n = nifty_df["Close"]
    h_n = nifty_df["High"]
    l_n = nifty_df["Low"]

    e34 = ema(c_n, 34)
    e89 = ema(c_n, 89)
    dx = adx(h_n, l_n, c_n, 14)
    rv = c_n.pct_change().rolling(26).std().fillna(0.0)
    rv_cap = rv.rolling(220).quantile(0.78).fillna(rv.quantile(0.78))

    breadth_vals: List[float] = []
    for sym in sorted(data.keys()):
        c = data[sym]["Close"]
        if len(c) < 90:
            continue
        e55 = ema(c, 55)
        breadth_vals.append(float(c.iloc[-2] > e55.iloc[-2]))
    breadth = float(np.mean(breadth_vals)) if breadth_vals else 0.5

    trend_strength = abs(float(e34.iloc[-2] - e89.iloc[-2])) / max(float(c_n.iloc[-2]), 1e-9)
    trend_hot = (trend_strength > 0.010) and (float(dx.iloc[-2]) > 18.0)
    trend_soft = (trend_strength > 0.006) and (float(dx.iloc[-2]) > 14.0)
    vol_hot = float(rv.iloc[-2]) > float(rv_cap.iloc[-2])

    if trend_hot:
        return "TREND_HOT", 0.45, 3
    if trend_soft:
        return "TREND_SOFT", 0.62, 4
    if vol_hot:
        return "RANGE_VOL", 0.88, 4
    if 0.35 <= breadth <= 0.65:
        return "RANGE_CALM", 1.12, 6
    return "RANGE_MIXED", 0.95, 5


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
    confidence = min(max(score / 2.2, 0.45), 1.50)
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
    if len(frame) < 200:
        return None

    c_s = frame["Close"]
    h_s = frame["High"]
    l_s = frame["Low"]
    o_s = frame["Open"]
    v_s = frame["Volume"]

    atr_s = atr(h_s, l_s, c_s, 14)
    e21 = ema(c_s, 21)
    e55 = ema(c_s, 55)
    e200 = ema(c_s, 200)
    rvwap = session_vwap(frame)

    dist = (c_s - rvwap) / atr_s.replace(0.0, np.nan)
    rsi_fast = rsi(c_s, 5)
    rsi_mid = rsi(c_s, 14)
    vol_ratio = (v_s / v_s.rolling(36).mean().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    ret_std = c_s.pct_change().rolling(42).std().fillna(0.0)
    ret_cap = ret_std.rolling(220).quantile(0.84).fillna(ret_std.quantile(0.84))
    low_vol = ret_std <= (ret_cap * 1.20)

    rel = c_s.pct_change(12).fillna(0.0) - nifty_mom

    i = -2  # use previous completed bar for +1 bar execution behavior
    px = float(c_s.iloc[i])
    atr_now = max(float(atr_s.iloc[i]), 1e-6)
    dist_now = float(dist.iloc[i])

    bullish_reversal = bool((c_s.iloc[i] > o_s.iloc[i]) and (l_s.iloc[i] <= l_s.shift(1).rolling(4).min().iloc[i]))
    bearish_reversal = bool((c_s.iloc[i] < o_s.iloc[i]) and (h_s.iloc[i] >= h_s.shift(1).rolling(4).max().iloc[i]))

    long_cond = (
        (dist_now < -DEV_ENTRY)
        and (float(rsi_fast.iloc[i]) < RSI_LOW)
        and (float(rsi_mid.iloc[i]) < 50.0)
        and bullish_reversal
        and (px < float(e21.iloc[i]))
        and (px > float(e200.iloc[i]) * 0.86)
        and (float(vol_ratio.iloc[i]) >= VOL_RATIO_MIN)
        and bool(low_vol.iloc[i])
        and (float(rel.iloc[i]) > -0.018)
        and (regime_mult > 0.42)
    )

    short_cond = (
        (dist_now > DEV_ENTRY)
        and (float(rsi_fast.iloc[i]) > RSI_HIGH)
        and (float(rsi_mid.iloc[i]) > 50.0)
        and bearish_reversal
        and (px > float(e21.iloc[i]))
        and (px < float(e200.iloc[i]) * 1.14)
        and (float(vol_ratio.iloc[i]) >= VOL_RATIO_MIN)
        and bool(low_vol.iloc[i])
        and (float(rel.iloc[i]) < 0.018)
        and (regime_mult > 0.42)
    )

    long_exit = (
        (dist_now >= -DEV_EXIT)
        or (px > float(e21.iloc[i]))
        or (float(rsi_fast.iloc[i]) > 56.0)
        or (float(e21.iloc[i]) < float(e55.iloc[i]))
        or (regime_mult < 0.44)
    )

    short_exit = (
        (dist_now <= DEV_EXIT)
        or (px < float(e21.iloc[i]))
        or (float(rsi_fast.iloc[i]) < 44.0)
        or (float(e21.iloc[i]) > float(e55.iloc[i]))
        or (regime_mult < 0.44)
    )

    stretch = min(max(abs(dist_now), 0.0), 4.0)
    rsi_stretch = min(max(abs(float(rsi_fast.iloc[i]) - 50.0) / 50.0, 0.0), 1.0)
    vol_score = min(max(float(vol_ratio.iloc[i]), 0.7), 3.0)
    fade_score = min(max(abs(float(e21.iloc[i]) - px) / atr_now, 0.0), 3.5)
    rs_score = min(max(abs(float(rel.iloc[i])) * 150.0, 0.0), 2.5)

    score = (0.37 * stretch + 0.21 * rsi_stretch + 0.16 * fade_score + 0.14 * vol_score + 0.12 * rs_score) * regime_mult

    side = "NONE"
    if long_cond:
        side = "LONG"
    elif short_cond:
        side = "SHORT"

    atr_pct = min(max(atr_now / max(px, 1e-6), 0.0014), 0.06)
    stop_pct = min(max(atr_pct * SL_ATR, 0.0030), 0.08)
    target_pct = min(max(atr_pct * TP_ATR, 0.0048), 0.16)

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
        nifty_mom = float(nifty_df["Close"].pct_change(10).iloc[-2])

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
