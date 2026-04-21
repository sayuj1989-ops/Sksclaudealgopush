import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf

try:
    from dhanhq import DhanContext, dhanhq
    HAS_V2 = True
except ImportError:
    from dhanhq import dhanhq
    DhanContext = None
    HAS_V2 = False

STRATEGY_ID = "CPR-ORB-RETEST-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (10, 15)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF = (15, 15)

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.008
MAX_POSITION_PCT = 0.15
MAX_CONCURRENT = 6
TOP_N = 5

OR_BARS = 2
ATR_STOP_MULT = 1.6
ATR_TP_MULT = 2.3
CPR_WIDTH_MAX = 0.012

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


def vwap(df: pd.DataFrame) -> pd.Series:
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0.0, np.nan).fillna(1.0)
    return (typical * vol).cumsum() / vol.cumsum()


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
    else:
        out.index = out.index.tz_convert("Asia/Kolkata")
    out = out[(out.index.dayofweek < 5) & (out.index.hour >= 9) & (out.index.hour <= 15)]
    return out.sort_index()


def fetch_universe_data(symbols: list[str], period: str = "90d", interval: str = "1h") -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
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


def fetch_nifty(period: str = "90d", interval: str = "1h") -> pd.DataFrame:
    try:
        raw = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(raw)
    except Exception:
        return pd.DataFrame()


def daily_cpr(frame: pd.DataFrame) -> pd.DataFrame:
    daily = frame.resample("1D").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    pivot = (daily["High"] + daily["Low"] + daily["Close"]) / 3.0
    bc = (daily["High"] + daily["Low"]) / 2.0
    tc = 2.0 * pivot - bc
    out = pd.DataFrame(index=daily.index)
    out["pivot"] = pivot
    out["bc"] = np.minimum(tc, bc)
    out["tc"] = np.maximum(tc, bc)
    out["width"] = (out["tc"] - out["bc"]) / out["pivot"].replace(0.0, np.nan)
    return out


def intraday_cpr(frame: pd.DataFrame) -> pd.DataFrame:
    day = daily_cpr(frame).shift(1)
    mapped = day.reindex(frame.index.normalize(), method="ffill")
    mapped.index = frame.index
    return mapped


def opening_range(frame: pd.DataFrame, bars: int) -> tuple[pd.Series, pd.Series]:
    highs = pd.Series(index=frame.index, dtype=float)
    lows = pd.Series(index=frame.index, dtype=float)
    dts = frame.index.date
    for d in np.unique(dts):
        loc = np.where(dts == d)[0]
        if len(loc) == 0:
            continue
        end = min(bars, len(loc))
        day = frame.iloc[loc]
        highs.iloc[loc] = float(day["High"].iloc[:end].max())
        lows.iloc[loc] = float(day["Low"].iloc[:end].min())
    return highs.ffill(), lows.ffill()


def get_regime_multiplier(nifty_df: pd.DataFrame) -> tuple[str, float]:
    if nifty_df is None or len(nifty_df) < 200:
        return "RISK_OFF", 0.35

    c = nifty_df["Close"]
    h = nifty_df["High"]
    l = nifty_df["Low"]
    cpr = intraday_cpr(nifty_df)

    e20 = ema(c, 20)
    e50 = ema(c, 50)
    dx = adx(h, l, c, 14)

    if bool((c.iloc[-2] > cpr["tc"].iloc[-2]) and (e20.iloc[-2] > e50.iloc[-2]) and (dx.iloc[-2] > 16)):
        return "BULL_TREND", 1.0
    if bool((c.iloc[-2] < cpr["bc"].iloc[-2]) and (e20.iloc[-2] < e50.iloc[-2]) and (dx.iloc[-2] > 16)):
        return "BEAR_TREND", 1.0
    if bool(dx.iloc[-2] > 14):
        return "MIXED", 0.70
    return "RISK_OFF", 0.35


def in_entry_window(ts: dt.datetime) -> bool:
    h = ts.hour
    m = ts.minute
    start_ok = (h > ENTRY_START[0]) or (h == ENTRY_START[0] and m >= ENTRY_START[1])
    end_ok = (h < ENTRY_CUTOFF[0]) or (h == ENTRY_CUTOFF[0] and m <= ENTRY_CUTOFF[1])
    return start_ok and end_ok


def is_square_off_time(ts: dt.datetime) -> bool:
    return (ts.hour > SQUARE_OFF[0]) or (ts.hour == SQUARE_OFF[0] and ts.minute >= SQUARE_OFF[1])


def get_current_positions(dhan) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    try:
        resp = dhan.get_positions()
    except Exception as exc:
        log(f"positions fetch failed: {exc}")
        return out

    if isinstance(resp, dict):
        rows = resp.get("data", [])
    elif isinstance(resp, list):
        rows = resp
    else:
        rows = []

    sec_to_sym = {sec: sym for sym, (sec, _) in SYMBOL_MAP.items()}

    for row in rows:
        net_qty = int(float(row.get("netQty", row.get("net_qty", 0)) or 0))
        if net_qty == 0:
            continue

        sec_id = str(row.get("securityId", row.get("security_id", "")) or "")
        symbol = sec_to_sym.get(sec_id)
        if not symbol:
            continue

        avg_price = float(row.get("costPrice", row.get("buyAvg", row.get("sellAvg", 0))) or 0.0)
        out[symbol] = {"net_qty": float(net_qty), "avg_price": avg_price, "security_id": sec_id}

    return out


def place_market_order(dhan, security_id: str, side: str, qty: int) -> bool:
    if qty <= 0:
        return False

    primary = {
        "security_id": security_id,
        "exchange_segment": "NSE_EQ",
        "transaction_type": side,
        "quantity": int(qty),
        "order_type": "MARKET",
        "product_type": "INTRA",
        "validity": "DAY",
        "price": 0,
        "trigger_price": 0,
    }

    try:
        dhan.place_order(**primary)
        return True
    except Exception:
        alt = {
            "securityId": security_id,
            "exchangeSegment": "NSE_EQ",
            "transactionType": side,
            "quantity": int(qty),
            "orderType": "MARKET",
            "productType": "INTRA",
            "validity": "DAY",
            "price": 0,
            "triggerPrice": 0,
        }
        try:
            dhan.place_order(**alt)
            return True
        except Exception as exc:
            log(f"order failed side={side} sec={security_id} qty={qty}: {exc}")
            return False


def compute_symbol_signal(df: pd.DataFrame, regime_mult: float) -> dict[str, float]:
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    cpr = intraday_cpr(df)
    orh, orl = opening_range(df, OR_BARS)

    e9 = ema(c, 9)
    e21 = ema(c, 21)
    a = atr(h, l, c, 14)
    dx = adx(h, l, c, 14)
    vw = vwap(df)
    vol_ratio = v / v.rolling(20).mean().replace(0.0, np.nan)

    narrow = cpr["width"].fillna(0.02) <= CPR_WIDTH_MAX

    long_bias = (c > cpr["tc"]) & (e9 > e21)
    short_bias = (c < cpr["bc"]) & (e9 < e21)

    broke_up = c > (orh + 0.08 * a)
    broke_dn = c < (orl - 0.08 * a)
    retest_up = l <= (orh + 0.10 * a)
    retest_dn = h >= (orl - 0.10 * a)

    raw_long_entry = long_bias & narrow & broke_up & retest_up & (dx > 16) & (c > vw) & (vol_ratio > 1.0) & (regime_mult > 0.5)
    raw_short_entry = short_bias & narrow & broke_dn & retest_dn & (dx > 16) & (c < vw) & (vol_ratio > 1.0) & (regime_mult > 0.5)

    raw_long_exit = (c < cpr["pivot"]) | (e9 < e21) | (regime_mult < 0.4)
    raw_short_exit = (c > cpr["pivot"]) | (e9 > e21) | (regime_mult < 0.4)

    # Shift by +1 bar to avoid look-ahead in live decisioning.
    long_entry = bool(raw_long_entry.shift(1).fillna(False).iloc[-1])
    short_entry = bool(raw_short_entry.shift(1).fillna(False).iloc[-1])
    long_exit = bool(raw_long_exit.shift(1).fillna(False).iloc[-1])
    short_exit = bool(raw_short_exit.shift(1).fillna(False).iloc[-1])

    compression = (CPR_WIDTH_MAX - cpr["width"].fillna(0.02)).clip(lower=0.0)
    strength = ((c - orh) / a.replace(0.0, np.nan)).clip(lower=0.0)
    short_strength = ((orl - c) / a.replace(0.0, np.nan)).clip(lower=0.0)
    score_series = np.maximum(strength, short_strength) * compression * vol_ratio.clip(lower=0.0).fillna(0.0) * regime_mult
    score = float(score_series.shift(1).fillna(0.0).iloc[-1])

    risk_amt = CAPITAL * RISK_PER_TRADE * regime_mult
    qty_risk = risk_amt / (ATR_STOP_MULT * a.replace(0.0, np.nan))
    qty_cap = (CAPITAL * MAX_POSITION_PCT) / c.replace(0.0, np.nan)
    qty = int(np.floor(np.minimum(qty_risk, qty_cap).shift(1).fillna(0.0).iloc[-1]))

    return {
        "long_entry": float(long_entry),
        "short_entry": float(short_entry),
        "long_exit": float(long_exit),
        "short_exit": float(short_exit),
        "score": score,
        "qty": float(max(qty, 0)),
        "close": float(c.iloc[-1]),
    }


def square_off_all(dhan, positions: dict[str, dict[str, float]]) -> None:
    for symbol, pos in positions.items():
        net_qty = int(pos["net_qty"])
        if net_qty == 0:
            continue
        side = "SELL" if net_qty > 0 else "BUY"
        ok = place_market_order(dhan, str(pos["security_id"]), side, abs(net_qty))
        if ok:
            log(f"square-off {symbol}: {side} {abs(net_qty)}")


def main() -> None:
    client_id = str(globals().get("DHAN_CLIENT_ID", ""))
    access_token = str(globals().get("DHAN_ACCESS_TOKEN", ""))

    if not client_id or not access_token:
        log("Missing DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN")
        return

    dhan = make_client(client_id, access_token)
    now = now_ist()

    universe_data = fetch_universe_data(list(SYMBOL_MAP.keys()), period="90d", interval="1h")
    if len(universe_data) < 20:
        log(f"Insufficient universe data fetched: {len(universe_data)}")
        return

    nifty_df = fetch_nifty(period="90d", interval="1h")
    regime_label, regime_mult = get_regime_multiplier(nifty_df)
    log(f"regime={regime_label} mult={regime_mult:.2f}")

    positions = get_current_positions(dhan)

    if is_square_off_time(now):
        log("square-off window active")
        square_off_all(dhan, positions)
        return

    # Exit checks for existing longs.
    for symbol, pos in list(positions.items()):
        df = universe_data.get(symbol)
        if df is None or len(df) < 100:
            continue
        sig = compute_symbol_signal(df, regime_mult)
        net_qty = int(pos["net_qty"])
        if net_qty > 0 and bool(sig["long_exit"]):
            ok = place_market_order(dhan, str(pos["security_id"]), "SELL", abs(net_qty))
            if ok:
                log(f"exit long {symbol}: SELL {abs(net_qty)}")
        elif net_qty < 0 and bool(sig["short_exit"]):
            ok = place_market_order(dhan, str(pos["security_id"]), "BUY", abs(net_qty))
            if ok:
                log(f"exit short {symbol}: BUY {abs(net_qty)}")

    if not in_entry_window(now):
        log("outside entry window")
        return

    if regime_mult <= 0.5:
        log("risk-off regime, skipping new entries")
        return

    refreshed_positions = get_current_positions(dhan)
    open_symbols = set(refreshed_positions.keys())
    slots_left = max(MAX_CONCURRENT - len(open_symbols), 0)
    if slots_left <= 0:
        log("no free position slots")
        return

    candidates: list[tuple[float, str, int, str]] = []

    for symbol, df in universe_data.items():
        if symbol in open_symbols:
            continue

        sig = compute_symbol_signal(df, regime_mult)
        long_entry = bool(sig["long_entry"])
        qty = int(sig["qty"])
        score = float(sig["score"])

        if long_entry and qty > 0:
            sec_id = SYMBOL_MAP[symbol][0]
            candidates.append((score, symbol, qty, sec_id))

    candidates.sort(key=lambda x: x[0], reverse=True)
    picks = candidates[: min(TOP_N, slots_left)]

    for score, symbol, qty, sec_id in picks:
        ok = place_market_order(dhan, sec_id, "BUY", qty)
        if ok:
            log(f"entry long {symbol}: BUY {qty} score={score:.3f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"fatal error: {exc}")
