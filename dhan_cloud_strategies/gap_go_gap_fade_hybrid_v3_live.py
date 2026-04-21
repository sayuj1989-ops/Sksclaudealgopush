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

STRATEGY_ID = "GAP-HYBRID-ADAPTIVE-V3-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

INTERVAL = "15m"
PERIOD = "75d"
ENTRY_START = (9, 35)
ENTRY_CUTOFF = (14, 40)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 210

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0063
MAX_POSITION_PCT = 0.13
MAX_CONCURRENT = 6

GAP_FOLLOW_MIN = 0.0042
GAP_FADE_MIN = 0.0061
DRIVE_MIN = 0.0012
VOL_RATIO_MIN = 1.12
SL_ATR = 1.35
TP_ATR = 2.35
TRAIL_ATR = 1.05
TOP_N_BASE = 4

SYMBOL_MAP: Dict[str, Tuple[str, str]] = {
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


def bar_number(index: pd.DatetimeIndex) -> pd.Series:
    day = pd.Series(index.tz_convert("Asia/Kolkata").date, index=index)
    return pd.Series(1, index=index).groupby(day).cumsum() - 1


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


def get_regime_context(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame, idx: pd.DatetimeIndex) -> Tuple[str, float, int, float]:
    n = nifty_df.reindex(idx).ffill().dropna()
    if len(n) < 260:
        return "INSUFFICIENT", 0.66, 3, 0.50

    c_n = n["Close"]
    h_n = n["High"]
    l_n = n["Low"]
    o_n = n["Open"]

    day = pd.Series(n.index.tz_convert("Asia/Kolkata").date, index=n.index)
    day_open = o_n.groupby(day).transform("first")
    prev_close_daily = c_n.groupby(day).last().shift(1)
    prev_close = day.map(prev_close_daily)

    gap_pct = (day_open / prev_close.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    e21 = ema(c_n, 21)
    e55 = ema(c_n, 55)
    e144 = ema(c_n, 144)

    rv = c_n.pct_change().rolling(20).std().fillna(0.0)
    atr_pct = (atr(h_n, l_n, c_n, 14) / c_n.replace(0.0, np.nan)).fillna(0.0)

    rv_q85 = rv.rolling(220).quantile(0.85).fillna(rv.quantile(0.85))
    atr_q75 = atr_pct.rolling(220).quantile(0.75).fillna(atr_pct.quantile(0.75))

    breadth_vals: List[float] = []
    rel_mom_vals: List[float] = []

    base_ret = c_n.pct_change(6).fillna(0.0)
    for sym in sorted(data.keys()):
        c_s = data[sym].reindex(idx).ffill()["Close"]
        if len(c_s) < 120:
            continue
        breadth_vals.append(float(c_s.iloc[-2] > ema(c_s, 34).iloc[-2]))
        rel_mom_vals.append(float(c_s.pct_change(6).fillna(0.0).iloc[-2] - base_ret.iloc[-2]))

    breadth = float(np.mean(breadth_vals)) if breadth_vals else 0.50
    rel_mom = float(np.mean(rel_mom_vals)) if rel_mom_vals else 0.0

    i = -2
    trend_up = (float(e21.iloc[i]) > float(e55.iloc[i])) and (float(e55.iloc[i]) > float(e144.iloc[i]))
    trend_dn = (float(e21.iloc[i]) < float(e55.iloc[i])) and (float(e55.iloc[i]) < float(e144.iloc[i]))

    high_vol = (float(rv.iloc[i]) > float(rv_q85.iloc[i]) * 1.06) or (float(atr_pct.iloc[i]) > float(atr_q75.iloc[i]) * 1.08)

    gap_hist_q = float(gap_pct.abs().rolling(120).quantile(0.82).fillna(0.010).iloc[i])
    gap_stress = abs(float(gap_pct.iloc[i])) > gap_hist_q

    regime_name = "BALANCED"
    mult = 0.66
    top_n = 3
    follow_bias = 0.50

    if trend_up and breadth > 0.57 and (not high_vol):
        regime_name = "TREND_FOLLOW_UP"
        mult = 1.08
        top_n = 6
        follow_bias = 0.72
    elif trend_dn and breadth < 0.43 and (not high_vol):
        regime_name = "TREND_FOLLOW_DN"
        mult = 1.02
        top_n = 5
        follow_bias = 0.70
    elif (not trend_up) and (not trend_dn) and (0.44 <= breadth <= 0.56) and (not high_vol):
        regime_name = "BALANCED_FADE"
        mult = 0.82
        top_n = 4
        follow_bias = 0.35

    if high_vol:
        regime_name = "RISK_OFF"
        mult = 0.40
        top_n = 2
        follow_bias = 0.20

    aligned_shock = gap_stress and ((gap_pct.iloc[i] > 0 and breadth > 0.54) or (gap_pct.iloc[i] < 0 and breadth < 0.46))
    if aligned_shock:
        regime_name = regime_name + "_ALIGNED_GAP"
        mult = min(1.20, mult * 1.07)
        follow_bias = min(0.85, follow_bias + 0.10)
    elif gap_stress:
        regime_name = regime_name + "_OPPOSED_GAP"
        mult = max(0.32, mult * 0.82)
        follow_bias = max(0.10, follow_bias - 0.12)

    follow_bias = min(0.90, max(0.08, follow_bias + rel_mom * 1.3))
    return regime_name, float(mult), int(top_n), float(follow_bias)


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
    confidence = min(max(score / 3.0, 0.35), 1.65)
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


def symbol_signal(symbol: str, frame: pd.DataFrame, nifty_mom: float, regime_mult: float, follow_bias: float) -> Optional[Dict[str, Any]]:
    if len(frame) < 220:
        return None

    o = frame["Open"]
    h = frame["High"]
    l = frame["Low"]
    c = frame["Close"]
    v = frame["Volume"]

    day = pd.Series(frame.index.tz_convert("Asia/Kolkata").date, index=frame.index)
    bnum = bar_number(frame.index)

    day_open = o.groupby(day).transform("first")
    prev_close_daily = c.groupby(day).last().shift(1)
    prev_close = day.map(prev_close_daily).astype(float)

    gap_pct = (day_open / prev_close.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    or_seed_high = h.where(bnum < 2)
    or_seed_low = l.where(bnum < 2)
    or_high = or_seed_high.groupby(day).transform("max").ffill()
    or_low = or_seed_low.groupby(day).transform("min").ffill()
    or_mid = (or_high + or_low) / 2.0

    vwap = session_vwap(frame)
    e13 = ema(c, 13)
    e34 = ema(c, 34)
    e89 = ema(c, 89)
    atr_s = atr(h, l, c, 14)
    rsi_s = rsi(c, 14)

    rel_vol = (v / v.rolling(24, min_periods=6).median().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    ret3 = c.pct_change(3).fillna(0.0)
    ret6 = c.pct_change(6).fillna(0.0)
    rel_mom = (ret6 - nifty_mom).fillna(0.0)
    drive = ((c - day_open) / day_open.replace(0.0, np.nan)).fillna(0.0)

    upper_wick = ((h - np.maximum(c, o)) / atr_s.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    lower_wick = ((np.minimum(c, o) - l) / atr_s.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    i = -2  # previous completed bar => +1 bar execution behavior
    px = float(c.iloc[i])
    atr_now = max(float(atr_s.iloc[i]), 1e-6)

    ready = bool(bnum.iloc[i] >= 2)
    early = bool(bnum.iloc[i] <= 10)
    midday = bool(4 <= bnum.iloc[i] <= 16)

    follow_mode = follow_bias > 0.52
    fade_mode = follow_bias < 0.58

    long_follow = (
        float(gap_pct.iloc[i]) > GAP_FOLLOW_MIN
        and ready
        and early
        and px > float(or_high.iloc[i]) * 1.0004
        and px > float(vwap.iloc[i])
        and float(e13.iloc[i]) > float(e34.iloc[i])
        and float(e34.iloc[i]) > float(e89.iloc[i])
        and float(drive.iloc[i]) > DRIVE_MIN
        and float(rel_vol.iloc[i]) >= VOL_RATIO_MIN
        and float(rel_mom.iloc[i]) > -0.020
        and follow_mode
        and regime_mult > 0.42
    )
    short_follow = (
        float(gap_pct.iloc[i]) < -GAP_FOLLOW_MIN
        and ready
        and early
        and px < float(or_low.iloc[i]) * 0.9996
        and px < float(vwap.iloc[i])
        and float(e13.iloc[i]) < float(e34.iloc[i])
        and float(e34.iloc[i]) < float(e89.iloc[i])
        and float(drive.iloc[i]) < -DRIVE_MIN
        and float(rel_vol.iloc[i]) >= VOL_RATIO_MIN
        and float(rel_mom.iloc[i]) < 0.020
        and follow_mode
        and regime_mult > 0.42
    )

    long_fade = (
        float(gap_pct.iloc[i]) < -GAP_FADE_MIN
        and ready
        and midday
        and px > float(or_mid.iloc[i])
        and px > float(vwap.iloc[i]) * 0.999
        and float(lower_wick.iloc[i]) > 0.18
        and float(rsi_s.iloc[i]) < 63.0
        and float(ret3.iloc[i]) > -0.008
        and fade_mode
        and regime_mult > 0.34
    )
    short_fade = (
        float(gap_pct.iloc[i]) > GAP_FADE_MIN
        and ready
        and midday
        and px < float(or_mid.iloc[i])
        and px < float(vwap.iloc[i]) * 1.001
        and float(upper_wick.iloc[i]) > 0.18
        and float(rsi_s.iloc[i]) > 37.0
        and float(ret3.iloc[i]) < 0.008
        and fade_mode
        and regime_mult > 0.34
    )

    long_cond = long_follow or long_fade
    short_cond = short_follow or short_fade

    trail_hi = float(c.rolling(16, min_periods=4).max().iloc[i])
    trail_lo = float(c.rolling(16, min_periods=4).min().iloc[i])

    long_exit = (
        (px < float(e13.iloc[i]))
        or (px < float(vwap.iloc[i]) * 0.997)
        or (px < float(or_mid.iloc[i]))
        or (float(ret3.iloc[i]) < -0.012)
        or (px < trail_hi - TRAIL_ATR * atr_now)
        or (regime_mult < 0.32)
    )
    short_exit = (
        (px > float(e13.iloc[i]))
        or (px > float(vwap.iloc[i]) * 1.003)
        or (px > float(or_mid.iloc[i]))
        or (float(ret3.iloc[i]) > 0.012)
        or (px > trail_lo + TRAIL_ATR * atr_now)
        or (regime_mult < 0.32)
    )

    gap_score = min(max(abs(float(gap_pct.iloc[i])) / max(GAP_FOLLOW_MIN, 1e-6), 0.0), 4.2)
    vol_score = min(max(float(rel_vol.iloc[i]), 0.7), 3.2)
    drive_score = min(max(abs(float(drive.iloc[i])) * 260.0, 0.0), 3.0)
    trend_score = min(max(abs(float(e13.iloc[i] - e34.iloc[i])) / max(px, 1e-9) * 250.0, 0.0), 3.0)
    rev_score = min(max(abs(px - float(vwap.iloc[i])) / max(atr_now, 1e-6), 0.0), 3.5)

    follow_long_score = 0.36 * gap_score + 0.22 * drive_score + 0.20 * vol_score + 0.14 * trend_score + 0.08 * min(max(float(rel_mom.iloc[i]) * 90.0, -2.0), 2.0)
    follow_short_score = 0.36 * gap_score + 0.22 * drive_score + 0.20 * vol_score + 0.14 * trend_score + 0.08 * min(max(-float(rel_mom.iloc[i]) * 90.0, -2.0), 2.0)

    fade_long_score = 0.38 * gap_score + 0.28 * rev_score + 0.18 * min(max(float(lower_wick.iloc[i]) * 2.0, 0.0), 2.5) + 0.16 * min(max(-float(ret3.iloc[i]) * 120.0, -2.0), 2.0)
    fade_short_score = 0.38 * gap_score + 0.28 * rev_score + 0.18 * min(max(float(upper_wick.iloc[i]) * 2.0, 0.0), 2.5) + 0.16 * min(max(float(ret3.iloc[i]) * 120.0, -2.0), 2.0)

    long_score = 0.0
    short_score = 0.0
    mode = "NONE"

    if long_follow:
        long_score = follow_long_score * (0.72 + follow_bias)
        mode = "FOLLOW"
    elif long_fade:
        long_score = fade_long_score * (1.20 - follow_bias)
        mode = "FADE"

    if short_follow:
        short_score = follow_short_score * (0.72 + follow_bias)
        mode = "FOLLOW"
    elif short_fade:
        short_score = fade_short_score * (1.20 - follow_bias)
        mode = "FADE"

    side = "NONE"
    score = 0.0
    if long_cond and (not short_cond):
        side = "LONG"
        score = float(long_score)
    elif short_cond and (not long_cond):
        side = "SHORT"
        score = float(short_score)
    elif long_cond and short_cond:
        if long_score >= short_score:
            side = "LONG"
            score = float(long_score)
        else:
            side = "SHORT"
            score = float(short_score)

    atr_pct = min(max(atr_now / max(px, 1e-6), 0.0015), 0.060)
    mode_mix = 1.0
    if mode == "FADE":
        mode_mix = 0.82
    elif mode == "FOLLOW":
        mode_mix = 1.08

    stop_pct = min(max(atr_pct * SL_ATR * mode_mix, 0.0030), 0.11)
    target_pct = min(max(atr_pct * TP_ATR * (2.0 - mode_mix), 0.0050), 0.22)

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
    regime_name, regime_mult, regime_top_n, follow_bias = get_regime_context(data, nifty_df, idx)
    top_n = max(1, min(MAX_CONCURRENT, int(round(regime_top_n * (TOP_N_BASE / 4.0)))))

    nifty_close = nifty_df.reindex(idx).ffill()["Close"]
    nifty_mom = float(nifty_close.pct_change(6).fillna(0.0).iloc[-2])

    log(
        f"Decision bar={decision_ts} regime={regime_name} mult={regime_mult:.2f} follow_bias={follow_bias:.2f} top_n={top_n} symbols={len(data)}"
    )

    positions = get_current_positions(dhan)

    if is_square_off_time(now_ist()):
        log("Square-off window reached; flattening positions")
        square_off_positions(dhan, positions)
        return

    signal_map: Dict[str, Dict[str, Any]] = {}
    for sym, frame in data.items():
        sig = symbol_signal(sym, frame.reindex(idx).ffill(), nifty_mom, regime_mult, follow_bias)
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
