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

STRATEGY_ID = "GAP-HYBRID-V2-AUCTION-IMBALANCE-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENTRY_START = (9, 45)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 270

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0065
MAX_POSITION_PCT = 0.10
MAX_CONCURRENT = 6
TOP_N = 5

GAP_SURPRISE_MIN = 1.30
DRIVE_MIN = 0.0018
RETEST_BUFFER = 0.0011
VOL_SHOCK_MIN = 1.12
FADE_EXTENSION_MIN = 0.65
SL_ATR = 1.35
TP_ATR = 2.10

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
        if len(ndf) >= 240:
            out[sym] = ndf
    return out


def fetch_nifty(period: str = "45d", interval: str = "15m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def get_regime_context(nifty_df: pd.DataFrame) -> Tuple[str, float, bool, bool]:
    if nifty_df is None or len(nifty_df) < 280:
        return "NEUTRAL", 0.66, False, True

    c = nifty_df["Close"]
    h = nifty_df["High"]
    l = nifty_df["Low"]
    o = nifty_df["Open"]
    day = pd.Series(nifty_df.index.tz_convert("Asia/Kolkata").date, index=nifty_df.index)
    bnum = bar_number(nifty_df.index)

    day_open = o.groupby(day).transform("first")
    prev_close_daily = c.groupby(day).last().shift(1)
    prev_close = day.map(prev_close_daily)
    gap_pct = (day_open / prev_close.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    e21 = ema(c, 21)
    e55 = ema(c, 55)
    dx = adx(h, l, c, 14)
    rv_short = c.pct_change().rolling(24).std(ddof=0).fillna(0.0)
    rv_long = c.pct_change().rolling(160).std(ddof=0).fillna(rv_short.median())
    impulse = ((c - day_open) / day_open.replace(0.0, np.nan)).fillna(0.0)

    i = -2
    vol_stress = bool(rv_short.iloc[i] > rv_long.iloc[i] * 1.35)
    trend_strength = bool(
        (dx.iloc[i] > 18.0)
        and (abs(float(e21.iloc[i] - e55.iloc[i])) / max(float(c.iloc[i]), 1e-9) > 0.0045)
    )
    trend_up = bool(e21.iloc[i] > e55.iloc[i])
    trend_dn = bool(e21.iloc[i] < e55.iloc[i])
    gap = float(gap_pct.iloc[i])
    imp = float(impulse.iloc[i])
    early = int(bnum.iloc[i]) >= 2

    follow = False
    if abs(gap) > 0.0038 and early and trend_strength:
        if gap > 0 and trend_up and imp > -0.0022:
            follow = True
        if gap < 0 and trend_dn and imp < 0.0022:
            follow = True

    fade = abs(gap) > 0.0038 and (not trend_strength) and int(bnum.iloc[i]) <= 10
    if vol_stress:
        return "RISK_OFF", 0.42, False, False
    if follow:
        return "GAP_FOLLOW", 1.08, True, False
    if fade:
        return "GAP_FADE", 0.82, False, True
    return "NEUTRAL", 0.66, False, True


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


def compute_signal(symbol: str, df: pd.DataFrame, follow_bias: bool, fade_bias: bool, regime_mult: float) -> Dict[str, Any] | None:
    if len(df) < 260:
        return None

    o = df["Open"]
    h = df["High"]
    l = df["Low"]
    close = df["Close"]
    vol = df["Volume"]
    day = pd.Series(df.index.tz_convert("Asia/Kolkata").date, index=df.index)
    bnum = pd.Series(1, index=df.index).groupby(day).cumsum() - 1

    day_open = o.groupby(day).transform("first")
    prev_close_daily = close.groupby(day).last().shift(1)
    prev_close = day.map(prev_close_daily).astype(float)
    gap = (day_open / prev_close.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    day_gap = gap.groupby(day).transform("first")
    gap_daily = day_gap.groupby(day).first()
    gap_ref_daily = gap_daily.abs().rolling(25, min_periods=5).median().replace(0.0, np.nan)
    gap_ref = day.map(gap_ref_daily).astype(float)
    gap_surprise = (day_gap.abs() / gap_ref.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 5.5)

    or_high = h.where(bnum < 3).groupby(day).transform("max").ffill()
    or_low = l.where(bnum < 3).groupby(day).transform("min").ffill()
    vwap = session_vwap(df)
    e13 = ema(close, 13)
    e34 = ema(close, 34)
    e89 = ema(close, 89)
    atr_s = atr(h, l, close, 14)
    vol_shock = (vol / vol.rolling(30).median().replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    momentum = close.pct_change(4).fillna(0.0)
    drive = ((close - day_open) / day_open.replace(0.0, np.nan)).fillna(0.0)
    stretch = ((close - vwap) / atr_s.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    trend_strength = ((e13 - e34) / close.replace(0.0, np.nan)).fillna(0.0)

    breakout_retest_long = (
        (close > or_high * (1.0 + RETEST_BUFFER))
        & (l.rolling(3).min() <= or_high * (1.0 + RETEST_BUFFER * 1.2))
    )
    breakout_retest_short = (
        (close < or_low * (1.0 - RETEST_BUFFER))
        & (h.rolling(3).max() >= or_low * (1.0 - RETEST_BUFFER * 1.2))
    )

    i = -2
    if int(bnum.iloc[i]) < 3:
        return None

    px = float(close.iloc[i])
    av = float(atr_s.iloc[i]) if np.isfinite(atr_s.iloc[i]) else 0.0
    if px <= 0 or av <= 0:
        return None

    gp = float(day_gap.iloc[i])
    gs = float(gap_surprise.iloc[i]) if np.isfinite(gap_surprise.iloc[i]) else 0.0
    vh = float(vol_shock.iloc[i]) if np.isfinite(vol_shock.iloc[i]) else 0.0
    dr = float(drive.iloc[i]) if np.isfinite(drive.iloc[i]) else 0.0
    vpx = float(vwap.iloc[i])
    e13i = float(e13.iloc[i])
    e34i = float(e34.iloc[i])
    e89i = float(e89.iloc[i])
    or_hi = float(or_high.iloc[i])
    or_lo = float(or_low.iloc[i])
    mom = float(momentum.iloc[i]) if np.isfinite(momentum.iloc[i]) else 0.0
    st = float(stretch.iloc[i]) if np.isfinite(stretch.iloc[i]) else 0.0
    tr = float(trend_strength.iloc[i]) if np.isfinite(trend_strength.iloc[i]) else 0.0
    prev = float(prev_close.iloc[i]) if np.isfinite(prev_close.iloc[i]) else 0.0
    fade_window = int(bnum.iloc[i]) <= 15
    adaptive_follow = bool(follow_bias or ((regime_mult > 0.62) and (gs > GAP_SURPRISE_MIN * 1.10)))
    adaptive_fade = bool(fade_bias or (gs > GAP_SURPRISE_MIN * 1.30))

    long_follow = (
        gp > 0
        and gs >= GAP_SURPRISE_MIN * 0.85
        and bool(breakout_retest_long.iloc[i] or (px > or_hi * 1.001))
        and dr > DRIVE_MIN * 0.70
        and px > vpx
        and e13i > e34i
        and vh >= VOL_SHOCK_MIN * 0.92
        and adaptive_follow
    )
    short_follow = (
        gp < 0
        and gs >= GAP_SURPRISE_MIN * 0.85
        and bool(breakout_retest_short.iloc[i] or (px < or_lo * 0.999))
        and dr < -DRIVE_MIN * 0.70
        and px < vpx
        and e13i < e34i
        and vh >= VOL_SHOCK_MIN * 0.92
        and adaptive_follow
    )
    long_fade = (
        gp < 0
        and gs >= GAP_SURPRISE_MIN * FADE_EXTENSION_MIN * 0.85
        and fade_window
        and st < -FADE_EXTENSION_MIN * 0.75
        and px > vpx * 0.997
        and mom > -0.03
        and adaptive_fade
    )
    short_fade = (
        gp > 0
        and gs >= GAP_SURPRISE_MIN * FADE_EXTENSION_MIN * 0.85
        and fade_window
        and st > FADE_EXTENSION_MIN * 0.75
        and px < vpx * 1.003
        and mom < 0.03
        and adaptive_fade
    )

    long_exit = (
        px < vpx * 0.999
        or e13i < e34i
        or px < or_lo
        or (gp < 0 and prev > 0 and px >= prev * 0.9993)
        or int(bnum.iloc[i]) >= 18
        or regime_mult < 0.34
    )
    short_exit = (
        px > vpx * 1.001
        or e13i > e34i
        or px > or_hi
        or (gp > 0 and prev > 0 and px <= prev * 1.0007)
        or int(bnum.iloc[i]) >= 18
        or regime_mult < 0.34
    )

    gap_score = min(max(gs, 0.0), 5.0)
    vol_score = min(max(vh, 0.0), 3.0)
    drive_score = min(abs(dr) * 260.0, 3.5)
    rev_edge = min(abs(st), 3.5)

    long_score = 0.0
    short_score = 0.0
    if long_follow:
        long_score = (
            0.42 * gap_score
            + 0.24 * drive_score
            + 0.22 * vol_score
            + 0.12 * min(max(tr * 320.0, -2.0), 3.0)
        ) * regime_mult
    if short_follow:
        short_score = (
            0.42 * gap_score
            + 0.24 * drive_score
            + 0.22 * vol_score
            + 0.12 * min(max(-tr * 320.0, -2.0), 3.0)
        ) * regime_mult
    if long_fade:
        long_score = (0.50 * gap_score + 0.30 * rev_edge + 0.20 * min(max(-mom * 220.0, -2.0), 3.0)) * (1.35 - regime_mult)
    if short_fade:
        short_score = (0.50 * gap_score + 0.30 * rev_edge + 0.20 * min(max(mom * 220.0, -2.0), 3.0)) * (1.35 - regime_mult)

    side = "NONE"
    score = 0.0
    is_fade_trade = False
    if long_score > short_score and (long_follow or long_fade):
        side = "LONG"
        score = float(long_score)
        is_fade_trade = bool(long_fade)
    if short_score > long_score and (short_follow or short_fade):
        side = "SHORT"
        score = float(short_score)
        is_fade_trade = bool(short_fade)

    atr_pct = min(max(av / px, 0.0010), 0.050)
    stop_pct = min(max(atr_pct * SL_ATR, 0.0030), 0.095)
    tp_mult = TP_ATR + min(gs * 0.18, 0.90)
    if is_fade_trade:
        tp_mult = min(max(tp_mult * 0.72, 1.10), 2.40)
    target_pct = min(max(atr_pct * tp_mult, 0.0040), 0.16)

    return {
        "symbol": symbol,
        "entry_side": side,
        "long_exit": bool(long_exit),
        "short_exit": bool(short_exit),
        "score": float(score),
        "price": px,
        "stop_pct": stop_pct,
        "target_pct": target_pct,
        "gap_surprise": float(gs),
        "vol_shock": float(vh),
        "signal_time": df.index[i],
    }


def qty_for_order(price: float, stop_pct: float, score: float, regime_mult: float, vol_shock: float) -> int:
    if price <= 0 or stop_pct <= 0:
        return 0
    confidence = min(max(score / 2.8, 0.35), 1.40)
    liq_mult = min(max(vol_shock / 1.25, 0.70), 1.25)
    risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult * confidence * liq_mult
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

    regime_label, regime_mult, follow_bias, fade_bias = get_regime_context(fetch_nifty())
    log(
        f"regime={regime_label} mult={regime_mult:.2f} "
        f"follow_bias={int(follow_bias)} fade_bias={int(fade_bias)} symbols={len(data)}"
    )

    signals: Dict[str, Dict[str, Any]] = {}
    for sym, df in data.items():
        sig = compute_signal(sym, df, follow_bias, fade_bias, regime_mult)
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

    sig_vals = list(signals.values())
    gap_breadth = float(np.mean([1.0 if float(s.get("gap_surprise", 0.0)) >= GAP_SURPRISE_MIN else 0.0 for s in sig_vals])) if sig_vals else 0.0
    liq_med = float(np.median([float(s.get("vol_shock", 1.0)) for s in sig_vals])) if sig_vals else 1.0
    dynamic_cap = int(
        np.clip(
            TOP_N
            + (1 if gap_breadth > 0.20 else 0)
            + (1 if liq_med > (VOL_SHOCK_MIN + 0.08) else 0)
            - (1 if regime_mult < 0.45 else 0),
            2,
            8,
        )
    )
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
        vol_shock = float(sig.get("vol_shock", 1.0))
        qty = qty_for_order(price, stop_pct, score, regime_mult, vol_shock)
        if qty <= 0:
            continue
        ok = place_market_order(dhan, security_id, exchange_segment, side, qty)
        if ok:
            log(f"entry {sym}: {side} qty={qty} score={score:.2f} signal_bar={sig.get('signal_time')}")


if __name__ == "__main__":
    main()
