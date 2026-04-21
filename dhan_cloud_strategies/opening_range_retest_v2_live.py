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

STRATEGY_ID = "ORB-RETEST-AUCTION-V2-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (10, 0)
ENTRY_CUTOFF = (14, 35)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 240

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0062
MAX_POSITION_PCT = 0.13
MAX_CONCURRENT = 6
TOP_N = 4

OR_BARS = 2
BREAKOUT_BUFFER_ATR = 0.12
RETEST_TOL_ATR = 0.16
VOL_RATIO_MIN = 1.08
IMBALANCE_THRESHOLD = 0.10
SL_ATR = 1.35
TP_ATR = 2.20
OR_WIDTH_MIN = 0.0012
OR_WIDTH_MAX = 0.0190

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


def opening_range(high: pd.Series, low: pd.Series, bars: int) -> Tuple[pd.Series, pd.Series]:
    day_key = pd.Series(high.index.date, index=high.index)
    orh = pd.Series(index=high.index, dtype=float)
    orl = pd.Series(index=high.index, dtype=float)

    for _, ix in day_key.groupby(day_key).groups.items():
        loc = list(ix)
        if not loc:
            continue
        take = loc[: min(int(bars), len(loc))]
        h_val = float(high.loc[take].max())
        l_val = float(low.loc[take].min())
        orh.loc[loc] = h_val
        orl.loc[loc] = l_val

    return orh.ffill(), orl.ffill()


def opening_imbalance(df: pd.DataFrame, bars: int) -> pd.Series:
    day_key = pd.Series(df.index.date, index=df.index)
    out = pd.Series(index=df.index, dtype=float)

    for _, ix in day_key.groupby(day_key).groups.items():
        loc = list(ix)
        if not loc:
            continue
        take = loc[: min(int(bars), len(loc))]
        open_px = float(df.loc[take[0], "Open"])
        close_px = float(df.loc[take[-1], "Close"])
        hi = float(df.loc[take, "High"].max())
        lo = float(df.loc[take, "Low"].min())
        rng = max(hi - lo, 1e-9)
        out.loc[loc] = (close_px - open_px) / rng

    return out.ffill().clip(-2.0, 2.0)


def fetch_universe_data(symbols: List[str], period: str = "90d", interval: str = "15m") -> Dict[str, pd.DataFrame]:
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
        if len(ndf) >= 260:
            out[sym] = ndf

    return out


def fetch_nifty(period: str = "90d", interval: str = "15m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def get_regime_context(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> Tuple[str, float, float]:
    if nifty_df is None or len(nifty_df) < 240:
        return "MIXED", 0.64, 4.0

    c_n = nifty_df["Close"]
    h_n = nifty_df["High"]
    l_n = nifty_df["Low"]

    e21 = ema(c_n, 21)
    e89 = ema(c_n, 89)
    trend_strength = abs(float(e21.iloc[-2] - e89.iloc[-2])) / max(float(c_n.iloc[-2]), 1e-6)

    dx = adx(h_n, l_n, c_n, 14)
    dx_now = float(dx.iloc[-2]) if np.isfinite(dx.iloc[-2]) else 0.0

    rv = c_n.pct_change().rolling(24).std(ddof=0)
    rv_q80 = rv.rolling(220).quantile(0.80).fillna(rv.quantile(0.80))
    rv_q92 = rv.rolling(220).quantile(0.92).fillna(rv.quantile(0.92))
    rv_now = float(rv.iloc[-2]) if np.isfinite(rv.iloc[-2]) else 0.0
    rv_80 = float(rv_q80.iloc[-2]) if np.isfinite(rv_q80.iloc[-2]) else rv_now
    rv_92 = float(rv_q92.iloc[-2]) if np.isfinite(rv_q92.iloc[-2]) else rv_now

    breadth_vals: List[float] = []
    for sym, df in data.items():
        if len(df) < 120:
            continue
        c = df["Close"]
        breadth_vals.append(1.0 if float(c.iloc[-2]) > float(ema(c, 34).iloc[-2]) else 0.0)
    breadth = float(np.mean(breadth_vals)) if breadth_vals else 0.5

    if trend_strength > 0.003 and dx_now > 16 and rv_now <= rv_80 and 0.25 <= breadth <= 0.78:
        return "BREAKOUT_FRIENDLY", 1.08, 5.0
    if rv_now <= rv_92 and dx_now > 11:
        return "MIXED", 0.76, 4.0
    return "STRESSED", 0.46, 3.0


def compute_signal(symbol: str, df: pd.DataFrame, regime_mult: float, nifty_mom: float) -> Dict[str, Any] | None:
    if len(df) < 260:
        return None

    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    o = df["Open"]
    v = df["Volume"]

    atr_s = atr(h, l, c, 14)
    e13 = ema(c, 13)
    e48 = ema(c, 48)
    vw = session_vwap(df)

    vol_ratio = (v / v.rolling(36).mean().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    gap = (o - c.shift(1)) / c.shift(1).replace(0.0, np.nan)
    rs = c.pct_change(6).fillna(0.0) - nifty_mom

    orb_h, orb_l = opening_range(h, l, OR_BARS)
    orb_mid = (orb_h + orb_l) / 2.0
    orb_width = ((orb_h - orb_l) / c.replace(0.0, np.nan)).fillna(0.0)
    imb = opening_imbalance(df, OR_BARS)

    breakout_up = c > (orb_h + BREAKOUT_BUFFER_ATR * atr_s)
    breakout_dn = c < (orb_l - BREAKOUT_BUFFER_ATR * atr_s)

    prior_break_up = breakout_up.rolling(6, min_periods=1).max().shift(1).fillna(0.0) > 0
    prior_break_dn = breakout_dn.rolling(6, min_periods=1).max().shift(1).fillna(0.0) > 0

    retest_up = (l <= (orb_h + RETEST_TOL_ATR * atr_s)) & (c >= orb_h) & (c >= orb_mid)
    retest_dn = (h >= (orb_l - RETEST_TOL_ATR * atr_s)) & (c <= orb_l) & (c <= orb_mid)

    trend_up = (e13 > e48) & (c > vw)
    trend_dn = (e13 < e48) & (c < vw)
    width_ok = orb_width.between(OR_WIDTH_MIN, OR_WIDTH_MAX)

    i = -2
    px = float(c.iloc[i])
    atr_now = float(atr_s.iloc[i]) if np.isfinite(atr_s.iloc[i]) else 0.0
    if px <= 0 or atr_now <= 0:
        return None

    long_cond = bool(
        prior_break_up.iloc[i]
        and retest_up.iloc[i]
        and trend_up.iloc[i]
        and width_ok.iloc[i]
        and float(vol_ratio.iloc[i]) > VOL_RATIO_MIN
        and float(imb.iloc[i]) > IMBALANCE_THRESHOLD
        and float(gap.iloc[i]) > -0.020
        and float(rs.iloc[i]) > -0.004
        and regime_mult > 0.50
    )

    short_cond = bool(
        prior_break_dn.iloc[i]
        and retest_dn.iloc[i]
        and trend_dn.iloc[i]
        and width_ok.iloc[i]
        and float(vol_ratio.iloc[i]) > VOL_RATIO_MIN
        and float(imb.iloc[i]) < -IMBALANCE_THRESHOLD
        and float(gap.iloc[i]) < 0.020
        and float(rs.iloc[i]) < 0.004
        and regime_mult > 0.50
    )

    range_failure = bool((px < float(orb_mid.iloc[i])) and (px > float(orb_l.iloc[i])) and (px < float(orb_h.iloc[i])))
    range_failure_short = bool((px > float(orb_mid.iloc[i])) and (px > float(orb_l.iloc[i])) and (px < float(orb_h.iloc[i])))
    vol_crush = bool(float(vol_ratio.iloc[i]) < 0.72)

    long_exit = bool(
        range_failure
        or px < float(vw.iloc[i])
        or float(e13.iloc[i]) < float(e48.iloc[i])
        or float(imb.iloc[i]) < -0.05
        or float(rs.iloc[i]) < -0.006
        or vol_crush
        or regime_mult < 0.48
    )

    short_exit = bool(
        range_failure_short
        or px > float(vw.iloc[i])
        or float(e13.iloc[i]) > float(e48.iloc[i])
        or float(imb.iloc[i]) > 0.05
        or float(rs.iloc[i]) > 0.006
        or vol_crush
        or regime_mult < 0.48
    )

    atr_safe = max(atr_now, 1e-9)
    break_strength = min(max((px - float(orb_h.iloc[i])) / atr_safe, 0.0), 4.0)
    rev_break_strength = min(max((float(orb_l.iloc[i]) - px) / atr_safe, 0.0), 4.0)
    retest_up_score = min(max(1.2 - abs(px - float(orb_h.iloc[i])) / (RETEST_TOL_ATR * atr_safe + 1e-9), 0.0), 1.2)
    retest_dn_score = min(max(1.2 - abs(px - float(orb_l.iloc[i])) / (RETEST_TOL_ATR * atr_safe + 1e-9), 0.0), 1.2)

    imb_score = min(max(abs(float(imb.iloc[i])), 0.0), 2.0)
    width_now = max(float(orb_width.iloc[i]), 1e-9)
    width_score = min(max(OR_WIDTH_MAX / width_now, 0.4), 2.0)
    rs_score = min(max(abs(float(rs.iloc[i])) * 210.0, 0.0), 3.0)
    trend_score = min(max(abs(float(e13.iloc[i] - e48.iloc[i])) / max(px, 1e-6) * 850.0, 0.0), 3.2)
    vol_score = min(max(float(vol_ratio.iloc[i]), 0.6), 3.0)

    long_score = (
        0.28 * break_strength
        + 0.18 * retest_up_score
        + 0.16 * imb_score
        + 0.14 * trend_score
        + 0.12 * rs_score
        + 0.12 * vol_score
    ) * width_score * regime_mult

    short_score = (
        0.28 * rev_break_strength
        + 0.18 * retest_dn_score
        + 0.16 * imb_score
        + 0.14 * trend_score
        + 0.12 * rs_score
        + 0.12 * vol_score
    ) * width_score * regime_mult

    side = "NONE"
    score = 0.0
    if long_cond and (long_score >= short_score):
        side = "LONG"
        score = float(long_score)
    elif short_cond:
        side = "SHORT"
        score = float(short_score)

    atr_pct = min(max(atr_now / px, 0.0012), 0.06)
    stop_pct = min(max(atr_pct * SL_ATR, 0.0030), 0.095)
    target_pct = min(max(atr_pct * TP_ATR, 0.0045), 0.16)

    return {
        "symbol": symbol,
        "entry_side": side,
        "long_exit": long_exit,
        "short_exit": short_exit,
        "score": score,
        "price": px,
        "stop_pct": stop_pct,
        "target_pct": target_pct,
        "signal_time": df.index[i],
    }


def qty_for_order(price: float, stop_pct: float, score: float, regime_mult: float) -> int:
    if price <= 0 or stop_pct <= 0:
        return 0
    confidence = min(max(score / 2.3, 0.40), 1.45)
    risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * confidence
    qty_risk = risk_rupees / (price * stop_pct)
    qty_cap = (CAPITAL * MAX_POSITION_PCT) / price
    return int(max(0, np.floor(min(qty_risk, qty_cap))))


def position_side(qty: float) -> str:
    if qty > 0:
        return "LONG"
    if qty < 0:
        return "SHORT"
    return "FLAT"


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


def in_entry_window(ts: dt.datetime) -> bool:
    h = ts.hour
    m = ts.minute
    start_ok = (h > ENTRY_START[0]) or (h == ENTRY_START[0] and m >= ENTRY_START[1])
    end_ok = (h < ENTRY_CUTOFF[0]) or (h == ENTRY_CUTOFF[0] and m <= ENTRY_CUTOFF[1])
    return start_ok and end_ok


def is_square_off_time(ts: dt.datetime) -> bool:
    return (ts.hour > SQUARE_OFF[0]) or (ts.hour == SQUARE_OFF[0] and ts.minute >= SQUARE_OFF[1])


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
    nifty_mom = 0.0
    if len(nifty_df) >= 40:
        nifty_mom = float(nifty_df["Close"].pct_change(6).iloc[-2])

    regime_label, regime_mult, top_n_regime = get_regime_context(data, nifty_df)
    log(f"regime={regime_label} mult={regime_mult:.2f} top_n={top_n_regime:.0f} symbols={len(data)}")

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

    score_vals = [max(0.0, float(sig.get("score", 0.0))) for sig in signals.values()]
    median_score = float(np.median(score_vals)) if score_vals else 0.0
    pressure = float(np.mean([1.0 if s > median_score else 0.0 for s in score_vals])) if score_vals else 0.0

    dynamic_cap = int(max(2, round(min(8.0, top_n_regime * (0.72 + 0.62 * pressure)))))
    allowed_total = min(MAX_CONCURRENT, dynamic_cap)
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
        qty = qty_for_order(price, stop_pct, score, regime_mult)
        if qty <= 0:
            continue
        ok = place_market_order(dhan, security_id, exchange_segment, side, qty)
        if ok:
            log(f"entry {sym}: {side} qty={qty} score={score:.2f} signal_bar={sig.get('signal_time')}")


if __name__ == "__main__":
    main()
