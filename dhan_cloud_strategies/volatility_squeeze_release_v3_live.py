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

STRATEGY_ID = "VOL-SQZ-RELEASE-V3-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

INTERVAL = "15m"
PERIOD = "70d"
ENTRY_START = (9, 45)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 240

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0062
MAX_POSITION_PCT = 0.12
MAX_CONCURRENT = 6

SQUEEZE_Q = 0.22
RELEASE_Z = 1.00
MOM_MIN = 0.0018
VOL_RATIO_MIN = 1.10
SL_ATR = 1.40
TP_ATR = 2.20
TRAIL_ATR = 1.10
TOP_N_BASE = 4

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


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=max(4, period // 4)).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0)).abs()
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    date_key = df.index.tz_convert("Asia/Kolkata").date
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    num = (typical * df["Volume"]).groupby(date_key).cumsum()
    den = df["Volume"].groupby(date_key).cumsum().replace(0.0, np.nan)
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


def fetch_universe_data(symbols: List[str], period: str = PERIOD, interval: str = INTERVAL) -> Dict[str, pd.DataFrame]:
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


def fetch_nifty(period: str = PERIOD, interval: str = INTERVAL) -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def common_index(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = nifty_df.index
    for df in data.values():
        idx = idx.intersection(df.index)
    return idx.sort_values()


def get_regime_context(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame, idx: pd.DatetimeIndex) -> Tuple[str, float, int]:
    n = nifty_df.reindex(idx).ffill().dropna()
    if len(n) < 260:
        return "INSUFFICIENT", 0.72, 3

    c_n = n["Close"]
    h_n = n["High"]
    l_n = n["Low"]

    e20 = ema(c_n, 20)
    e55 = ema(c_n, 55)
    e144 = ema(c_n, 144)

    atr_pct = (atr(h_n, l_n, c_n, 14) / c_n.replace(0.0, np.nan)).fillna(0.0)
    rv = c_n.pct_change().rolling(18).std().fillna(0.0)

    rv_q85 = rv.rolling(220).quantile(0.85).fillna(rv.quantile(0.85))
    atr_q75 = atr_pct.rolling(220).quantile(0.75).fillna(atr_pct.quantile(0.75))

    breadth_vals: List[float] = []
    mom_vals: List[float] = []
    for sym in sorted(data.keys()):
        c_s = data[sym].reindex(idx).ffill()["Close"]
        if len(c_s) < 120:
            continue
        breadth_vals.append(float(c_s.iloc[-2] > ema(c_s, 34).iloc[-2]))
        mom_vals.append(float(c_s.pct_change(8).fillna(0.0).iloc[-2] > 0.0))

    breadth = float(np.mean(breadth_vals)) if breadth_vals else 0.50
    mom_breadth = float(np.mean(mom_vals)) if mom_vals else 0.50

    i = -2
    trend_strength = abs(float(e20.iloc[i] - e55.iloc[i])) / max(float(c_n.iloc[i]), 1e-9)
    expansion = (float(atr_pct.iloc[i]) > float(atr_q75.iloc[i]) * 0.96) and (float(rv.iloc[i]) < float(rv_q85.iloc[i]) * 1.25)
    stress = (float(rv.iloc[i]) > float(rv_q85.iloc[i]) * 1.06) and (float(atr_pct.iloc[i]) > float(atr_q75.iloc[i]) * 1.04)

    bull = (float(e20.iloc[i]) > float(e55.iloc[i])) and (float(e55.iloc[i]) > float(e144.iloc[i]))
    bear = (float(e20.iloc[i]) < float(e55.iloc[i])) and (float(e55.iloc[i]) < float(e144.iloc[i]))

    regime_name = "BALANCED"
    mult = 0.72
    top_n = 3

    if trend_strength > 0.0040 and 0.48 <= breadth <= 0.52 and 0.46 <= mom_breadth <= 0.54:
        regime_name = "BALANCED_TREND"
        mult = 0.92
        top_n = 4

    if bull and expansion and breadth > 0.57 and mom_breadth > 0.55:
        regime_name = "BULL_EXPANSION"
        mult = 1.20
        top_n = 6
    elif bear and expansion and breadth < 0.43 and mom_breadth < 0.45:
        regime_name = "BEAR_EXPANSION"
        mult = 1.15
        top_n = 5

    if stress:
        regime_name = "STRESS"
        mult = 0.42
        top_n = 2

    vol_pressure = float(rv.iloc[i] / max(float(rv_q85.iloc[i]), 1e-9))
    if vol_pressure > 1.40:
        regime_name += "_HI_VOL"
        mult *= 0.85
        top_n = max(1, top_n - 1)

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
    confidence = min(max(score / 2.8, 0.45), 1.80)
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
    if len(frame) < 220:
        return None

    c_s = frame["Close"]
    h_s = frame["High"]
    l_s = frame["Low"]
    v_s = frame["Volume"]

    atr_s = atr(h_s, l_s, c_s, 14)
    e13 = ema(c_s, 13)
    e34 = ema(c_s, 34)
    e89 = ema(c_s, 89)
    rsi_s = rsi(c_s, 14)
    vw = session_vwap(frame)

    bb_mid = sma(c_s, 20)
    bb_std = c_s.rolling(20, min_periods=8).std().fillna(0.0)
    bb_up = bb_mid + 2.0 * bb_std
    bb_dn = bb_mid - 2.0 * bb_std
    bb_width = ((bb_up - bb_dn) / bb_mid.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    kc_mid = ema(c_s, 20)
    kc_width = (3.0 * atr_s / kc_mid.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    squeeze_ratio = (bb_width / kc_width.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    sq_thresh = squeeze_ratio.rolling(120, min_periods=25).quantile(SQUEEZE_Q).fillna(squeeze_ratio.quantile(SQUEEZE_Q))
    squeeze_on = squeeze_ratio <= sq_thresh

    width_mean = bb_width.rolling(30, min_periods=8).mean()
    width_std = bb_width.rolling(30, min_periods=8).std(ddof=0).replace(0.0, np.nan)
    width_z = ((bb_width - width_mean) / width_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    rel_width = (bb_width / bb_width.rolling(20, min_periods=6).mean().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    vol_ratio = (v_s / v_s.rolling(20, min_periods=6).mean().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    mom3 = c_s.pct_change(3).fillna(0.0)
    mom8 = c_s.pct_change(8).fillna(0.0)
    rel_mom = (mom8 - nifty_mom).fillna(0.0)

    i = -2  # previous completed bar -> +1 bar execution behavior
    px = float(c_s.iloc[i])
    atr_now = max(float(atr_s.iloc[i]), 1e-6)

    release = bool(
        bool(squeeze_on.shift(1).iloc[i])
        and (not bool(squeeze_on.iloc[i]))
        and (float(width_z.iloc[i]) > RELEASE_Z)
        and (float(vol_ratio.iloc[i]) >= VOL_RATIO_MIN)
        and (float(rel_width.iloc[i]) > 1.04)
        and (30.0 <= float(rsi_s.iloc[i]) <= 70.0)
    )

    trend_up = (float(e13.iloc[i]) > float(e34.iloc[i])) and (float(e34.iloc[i]) > float(e89.iloc[i])) and (px > float(vw.iloc[i]) * 0.999)
    trend_dn = (float(e13.iloc[i]) < float(e34.iloc[i])) and (float(e34.iloc[i]) < float(e89.iloc[i])) and (px < float(vw.iloc[i]) * 1.001)

    long_cond = release and trend_up and (float(mom3.iloc[i]) > MOM_MIN) and (float(rel_mom.iloc[i]) > -0.020) and (regime_mult > 0.40)
    short_cond = release and trend_dn and (float(mom3.iloc[i]) < -MOM_MIN) and (float(rel_mom.iloc[i]) < 0.020) and (regime_mult > 0.40)

    trail_hi = float(c_s.rolling(18, min_periods=4).max().iloc[i])
    trail_lo = float(c_s.rolling(18, min_periods=4).min().iloc[i])

    long_exit = (
        (px < float(e13.iloc[i]))
        or (float(mom3.iloc[i]) < -MOM_MIN * 1.4)
        or (float(width_z.iloc[i]) < -0.28)
        or (px < float(vw.iloc[i]) * 0.996)
        or (px < trail_hi - TRAIL_ATR * atr_now)
        or (regime_mult < 0.38)
    )
    short_exit = (
        (px > float(e13.iloc[i]))
        or (float(mom3.iloc[i]) > MOM_MIN * 1.4)
        or (float(width_z.iloc[i]) < -0.28)
        or (px > float(vw.iloc[i]) * 1.004)
        or (px > trail_lo + TRAIL_ATR * atr_now)
        or (regime_mult < 0.38)
    )

    energy = min(max(float(width_z.iloc[i]), 0.0), 4.0)
    impulse = min(max(abs(float(mom3.iloc[i])) * 350.0, 0.0), 3.2)
    vol_term = min(max(float(vol_ratio.iloc[i]), 0.8), 3.2)
    trend_term = min(max(abs(float(e13.iloc[i] - e34.iloc[i])) / max(px, 1e-9) * 210.0, 0.0), 3.0)
    rs_term = min(max(abs(float(rel_mom.iloc[i])) * 120.0, 0.0), 2.5)

    score_core = (0.34 * energy) + (0.24 * impulse) + (0.18 * vol_term) + (0.16 * trend_term) + (0.08 * rs_term)
    score = score_core * regime_mult

    side = "NONE"
    if long_cond and not short_cond:
        side = "LONG"
    elif short_cond and not long_cond:
        side = "SHORT"
    elif long_cond and short_cond:
        side = "LONG" if float(mom3.iloc[i]) >= 0 else "SHORT"

    atr_pct = min(max(atr_now / max(px, 1e-6), 0.0018), 0.055)
    stop_pct = min(max(atr_pct * SL_ATR, 0.0030), 0.095)
    target_pct = min(max(atr_pct * TP_ATR * (1.0 + 0.12 * (impulse / 3.2)), 0.0058), 0.26)

    return {
        "symbol": symbol,
        "entry_side": side,
        "long_exit": bool(long_exit),
        "short_exit": bool(short_exit),
        "score": float(score),
        "price": px,
        "stop_pct": float(stop_pct),
        "target_pct": float(target_pct),
        "atr": float(atr_now),
        "trail_hi": float(trail_hi),
        "trail_lo": float(trail_lo),
        "signal_time": frame.index[i],
    }


def main() -> None:
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")

    if dhanhq is None:
        raise RuntimeError("dhanhq package unavailable in this runtime")
    if not client_id or not access_token:
        raise RuntimeError("Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN")

    dhan = make_client(client_id, access_token)
    symbols = list(SYMBOL_MAP.keys())

    log("Fetching universe data")
    data = fetch_universe_data(symbols)
    nifty_df = fetch_nifty()
    if len(data) < 20 or nifty_df.empty:
        raise RuntimeError(f"insufficient_live_data symbols={len(data)}")

    idx = common_index(data, nifty_df)
    if len(idx) < 220:
        raise RuntimeError("insufficient_common_index")

    decision_ts = idx[-2]
    regime_name, regime_mult, regime_top_n = get_regime_context(data, nifty_df, idx)
    top_n = max(1, min(MAX_CONCURRENT, int(round(regime_top_n * (TOP_N_BASE / 4.0)))))

    nifty_close = nifty_df.reindex(idx).ffill()["Close"]
    nifty_mom = float(nifty_close.pct_change(6).fillna(0.0).iloc[-2])

    log(
        f"Decision bar={decision_ts} regime={regime_name} mult={regime_mult:.2f} top_n={top_n} symbols={len(data)}"
    )

    positions = get_current_positions(dhan)

    if is_square_off_time(now_ist()):
        log("Square-off window reached; flattening positions")
        square_off_positions(dhan, positions)
        return

    signal_map: Dict[str, Dict[str, Any]] = {}
    for sym, frame in data.items():
        sig = symbol_signal(sym, frame.reindex(idx).ffill(), nifty_mom, regime_mult)
        if sig is not None:
            signal_map[sym] = sig

    for pos in positions:
        sym = str(pos.get("symbol", ""))
        sec_id = str(pos.get("security_id", "")).strip()
        qty = float(pos.get("qty", 0.0))
        avg = float(pos.get("avg_price", 0.0))
        entry_time = pos.get("entry_time")

        if sym not in signal_map or sec_id == "" or qty == 0.0:
            continue

        sig = signal_map[sym]
        px = float(sig["price"])
        stop_pct = float(sig["stop_pct"])
        target_pct = float(sig["target_pct"])
        atr_now = float(sig["atr"])
        trail_hi = float(sig["trail_hi"])
        trail_lo = float(sig["trail_lo"])

        held_minutes = 0.0
        if isinstance(entry_time, dt.datetime):
            held_minutes = max(0.0, (now_ist() - entry_time).total_seconds() / 60.0)

        abs_qty = int(abs(qty))
        if avg <= 0:
            avg = px

        if qty > 0:
            stop_hit = px <= avg * (1.0 - stop_pct)
            target_hit = px >= avg * (1.0 + target_pct)
            trail_hit = px <= trail_hi - TRAIL_ATR * atr_now
            signal_flip = bool(sig["long_exit"]) or (sig["entry_side"] == "SHORT")
            timeout = held_minutes >= MAX_HOLD_MINUTES
            if stop_hit or target_hit or trail_hit or signal_flip or timeout:
                ok = place_market_order(dhan, sec_id, "NSE_EQ", "SELL", abs_qty)
                if ok:
                    log(
                        f"exit long {sym} qty={abs_qty} stop={int(stop_hit)} tgt={int(target_hit)} "
                        f"trail={int(trail_hit)} flip={int(signal_flip)} timeout={int(timeout)}"
                    )
        else:
            stop_hit = px >= avg * (1.0 + stop_pct)
            target_hit = px <= avg * (1.0 - target_pct)
            trail_hit = px >= trail_lo + TRAIL_ATR * atr_now
            signal_flip = bool(sig["short_exit"]) or (sig["entry_side"] == "LONG")
            timeout = held_minutes >= MAX_HOLD_MINUTES
            if stop_hit or target_hit or trail_hit or signal_flip or timeout:
                ok = place_market_order(dhan, sec_id, "NSE_EQ", "BUY", abs_qty)
                if ok:
                    log(
                        f"exit short {sym} qty={abs_qty} stop={int(stop_hit)} tgt={int(target_hit)} "
                        f"trail={int(trail_hit)} flip={int(signal_flip)} timeout={int(timeout)}"
                    )

    if not in_entry_window(now_ist()):
        log("Outside entry window; entries skipped")
        return

    open_symbols = {str(p.get("symbol", "")) for p in positions}
    remaining = max(0, min(MAX_CONCURRENT, top_n) - len(open_symbols))
    if remaining <= 0:
        log("Max concurrent positions reached; entries skipped")
        return

    long_rows: List[Dict[str, Any]] = []
    short_rows: List[Dict[str, Any]] = []

    for sym, sig in signal_map.items():
        if sym in open_symbols:
            continue
        if sig["entry_side"] == "LONG" and sig["score"] > 0:
            long_rows.append(sig)
        elif sig["entry_side"] == "SHORT" and sig["score"] > 0:
            short_rows.append(sig)

    long_rows.sort(key=lambda x: float(x["score"]), reverse=True)
    short_rows.sort(key=lambda x: float(x["score"]), reverse=True)

    picks: List[Tuple[str, str, int, float, float]] = []
    li = 0
    si = 0

    while len(picks) < remaining and (li < len(long_rows) or si < len(short_rows)):
        l_score = float(long_rows[li]["score"]) if li < len(long_rows) else -1.0
        s_score = float(short_rows[si]["score"]) if si < len(short_rows) else -1.0

        if l_score >= s_score and li < len(long_rows):
            row = long_rows[li]
            li += 1
            qty = qty_for_order(float(row["price"]), float(row["stop_pct"]), float(row["score"]), regime_mult)
            if qty > 0:
                picks.append((str(row["symbol"]), "BUY", qty, float(row["score"]), float(row["stop_pct"])))
        elif si < len(short_rows):
            row = short_rows[si]
            si += 1
            qty = qty_for_order(float(row["price"]), float(row["stop_pct"]), float(row["score"]), regime_mult)
            if qty > 0:
                picks.append((str(row["symbol"]), "SELL", qty, float(row["score"]), float(row["stop_pct"])))
        else:
            break

    submitted = 0
    for sym, side, qty, score, stop_pct in picks:
        sec_id, exch = SYMBOL_MAP[sym]
        ok = place_market_order(dhan, sec_id, exch, side, qty)
        if ok:
            submitted += 1
            log(f"entry {side} {sym} qty={qty} score={score:.3f} stop_pct={stop_pct:.4f}")

    log(f"Cycle complete; entries_submitted={submitted} candidates={len(signal_map)}")


if __name__ == "__main__":
    main()
