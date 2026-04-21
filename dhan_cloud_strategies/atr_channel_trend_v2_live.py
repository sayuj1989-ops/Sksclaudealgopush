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

STRATEGY_ID = "ATR-CHANNEL-TREND-V2-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENTRY_START = (9, 50)
ENTRY_CUTOFF = (14, 40)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 240

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0065
MAX_POSITION_PCT = 0.10
MAX_CONCURRENT = 6
TOP_N = 5

ATR_MULT = 1.5
BREAKOUT_BUFFER = 0.0010
VOL_RATIO_MIN = 1.0
TREND_SLOPE_MIN = 0.00055
SL_ATR = 1.6
TP_ATR = 3.0
REGIME_VOL_Q = 0.70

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


def fetch_universe_data(symbols: List[str], period: str = "60d", interval: str = "30m") -> Dict[str, pd.DataFrame]:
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


def fetch_nifty(period: str = "60d", interval: str = "30m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def get_regime_context(nifty_df: pd.DataFrame) -> Tuple[str, float]:
    if nifty_df is None or len(nifty_df) < 220:
        return "MIXED", 0.60

    c = nifty_df["Close"]
    h = nifty_df["High"]
    l = nifty_df["Low"]

    e34 = ema(c, 34)
    e144 = ema(c, 144)
    rv = c.pct_change().rolling(24).std()
    rv_q = rv.rolling(220).quantile(REGIME_VOL_Q).fillna(rv.median())
    atr_pct = (atr(h, l, c, 14) / c.replace(0.0, np.nan)).fillna(0.0)

    i = -2
    trend_mag = abs(float(e34.iloc[i] - e144.iloc[i])) / max(float(c.iloc[i]), 1e-6)
    slope = abs(float(e144.iloc[i] / e144.iloc[i - 8] - 1.0)) if i - 8 >= -len(e144) else 0.0
    rv_now = float(rv.iloc[i]) if np.isfinite(rv.iloc[i]) else 0.0
    rv_lim = float(rv_q.iloc[i]) if np.isfinite(rv_q.iloc[i]) else rv_now
    atr_now = float(atr_pct.iloc[i]) if np.isfinite(atr_pct.iloc[i]) else 0.0

    if trend_mag > 0.0055 and slope > TREND_SLOPE_MIN * 0.8 and rv_now < rv_lim * 1.35:
        return "TRENDING", 1.02
    if rv_now > rv_lim * 1.60 or atr_now > float(atr_pct.rolling(140).quantile(0.85).iloc[i]):
        return "STRESSED", 0.38
    return "MIXED", 0.62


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
    if len(df) < 220:
        return None

    h = df["High"]
    l = df["Low"]
    close = df["Close"]
    vol = df["Volume"]

    e21 = ema(close, 21)
    e34 = ema(close, 34)
    e89 = ema(close, 89)
    atr_s = atr(h, l, close, 14)

    upper = e34 + ATR_MULT * atr_s
    lower = e34 - ATR_MULT * atr_s

    vol_ratio = vol / vol.rolling(34).median().replace(0.0, np.nan)
    trend_strength = ((e21 - e89) / close.replace(0.0, np.nan)).fillna(0.0)
    slow_slope = e89.pct_change(8).fillna(0.0)
    rel_strength = close.pct_change(20).fillna(0.0) - nifty_mom

    i = -2
    px = float(close.iloc[i])
    px_prev = float(close.iloc[i - 1])
    atr_now = float(atr_s.iloc[i]) if np.isfinite(atr_s.iloc[i]) else 0.0
    if px <= 0 or atr_now <= 0:
        return None

    up = float(upper.iloc[i])
    up_prev = float(upper.iloc[i - 1])
    dn = float(lower.iloc[i])
    dn_prev = float(lower.iloc[i - 1])

    breakout_up = px > up * (1.0 + BREAKOUT_BUFFER) and px_prev <= up_prev * (1.0 + BREAKOUT_BUFFER)
    breakout_dn = px < dn * (1.0 - BREAKOUT_BUFFER) and px_prev >= dn_prev * (1.0 - BREAKOUT_BUFFER)

    vr = float(vol_ratio.iloc[i]) if np.isfinite(vol_ratio.iloc[i]) else 0.0
    tr = float(trend_strength.iloc[i]) if np.isfinite(trend_strength.iloc[i]) else 0.0
    slope = float(slow_slope.iloc[i]) if np.isfinite(slow_slope.iloc[i]) else 0.0
    rs = float(rel_strength.iloc[i]) if np.isfinite(rel_strength.iloc[i]) else 0.0

    long_cond = breakout_up and tr > 0 and slope > TREND_SLOPE_MIN and vr > VOL_RATIO_MIN and rs > -0.01 and regime_mult > 0.45
    short_cond = breakout_dn and tr < 0 and slope < -TREND_SLOPE_MIN and vr > VOL_RATIO_MIN and rs < 0.01 and regime_mult > 0.45

    long_exit = px < float(e34.iloc[i]) or tr < -0.001 or px < up_prev or rs < -0.03 or regime_mult < 0.32
    short_exit = px > float(e34.iloc[i]) or tr > 0.001 or px > dn_prev or rs > 0.03 or regime_mult < 0.32

    break_up_score = min(max((px - up) / max(atr_now, 1e-6), 0.0), 4.0)
    break_dn_score = min(max((dn - px) / max(atr_now, 1e-6), 0.0), 4.0)
    trend_up_score = min(max(tr * 300.0, -2.0), 4.0)
    trend_dn_score = min(max(-tr * 300.0, -2.0), 4.0)
    vol_score = min(max(vr, 0.0), 3.0)
    rs_up_score = min(max(rs * 120.0, -2.0), 3.0)
    rs_dn_score = min(max(-rs * 120.0, -2.0), 3.0)

    long_score = (0.34 * break_up_score + 0.24 * trend_up_score + 0.18 * vol_score + 0.24 * rs_up_score) * regime_mult
    short_score = (0.34 * break_dn_score + 0.24 * trend_dn_score + 0.18 * vol_score + 0.24 * rs_dn_score) * regime_mult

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
    trend_boost = min(max(abs(tr) * 150.0, 0.0), 1.2)
    target_pct = min(max(atr_pct * (TP_ATR + trend_boost), 0.006), 0.22)

    return {
        "symbol": symbol,
        "entry_side": side,
        "long_exit": bool(long_exit),
        "short_exit": bool(short_exit),
        "score": float(score),
        "price": px,
        "stop_pct": stop_pct,
        "target_pct": target_pct,
        "signal_time": df.index[i],
    }


def qty_for_order(price: float, stop_pct: float, score: float, regime_mult: float) -> int:
    if price <= 0 or stop_pct <= 0:
        return 0
    confidence = min(max(score / 2.6, 0.40), 1.40)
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

    dynamic_cap = int(max(2, round(TOP_N * regime_mult + 1)))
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
