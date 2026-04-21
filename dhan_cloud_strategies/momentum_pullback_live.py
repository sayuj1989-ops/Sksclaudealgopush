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

STRATEGY_ID = "MOMO-PULLBACK-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (10, 0)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.007
MAX_POSITION_PCT = 0.12
MAX_CONCURRENT = 6
TOP_N = 5

PULLBACK_ATR = 0.9
ADX_MIN = 18.0
TRAIL_ATR = 2.0
RSI_LOW = 40.0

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


def fetch_universe_data(symbols: list[str], period: str = "45d", interval: str = "30m") -> dict[str, pd.DataFrame]:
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

        if len(ndf) >= 180:
            out[sym] = ndf

    return out


def fetch_nifty(period: str = "45d", interval: str = "30m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def get_regime_multiplier(nifty_df: pd.DataFrame) -> tuple[str, float]:
    if nifty_df is None or len(nifty_df) < 220:
        return "MIXED", 0.45

    c = nifty_df["Close"]
    h = nifty_df["High"]
    l = nifty_df["Low"]

    e50 = ema(c, 50)
    e200 = ema(c, 200)
    atr_pct = atr(h, l, c, 14) / c.replace(0.0, np.nan)
    vol_cap = atr_pct.rolling(160).quantile(0.75).fillna(atr_pct.median())

    trend = bool((c.iloc[-2] > e200.iloc[-2]) and (e50.iloc[-2] > e200.iloc[-2]))
    hot = bool(atr_pct.iloc[-2] > vol_cap.iloc[-2])

    if trend and hot:
        return "TREND_HOT", 0.80
    if trend and (not hot):
        return "TREND_CALM", 1.00
    if (not trend) and (not hot):
        return "RANGE_CALM", 0.45
    return "RANGE_HOT", 0.30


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

    sec_to_sym = {}
    for sym, pair in SYMBOL_MAP.items():
        sec_to_sym[pair[0]] = sym

    for row in rows:
        net_qty = int(float(row.get("netQty", row.get("net_qty", 0)) or 0))
        if net_qty == 0:
            continue

        sec_id = str(row.get("securityId", row.get("security_id", "")) or "")
        symbol = sec_to_sym.get(sec_id)
        if not symbol:
            continue

        avg_price = float(row.get("costPrice", row.get("buyAvg", row.get("sellAvg", 0))) or 0.0)
        out[symbol] = {
            "net_qty": float(net_qty),
            "avg_price": avg_price,
            "security_id": sec_id,
        }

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

    e10 = ema(c, 10)
    e20 = ema(c, 20)
    e50 = ema(c, 50)
    e200 = ema(c, 200)
    atr_s = atr(h, l, c, 14)
    adx_s = adx(h, l, c, 14)
    rsi_s = rsi(c, 14)
    vol_ratio = v / v.rolling(30).mean().replace(0.0, np.nan)

    trend_ok = (e50 > e200) & (c > e50)
    pullback = c < (e20 - PULLBACK_ATR * atr_s)
    pullback_recent = pullback.rolling(4).max().fillna(0.0) > 0
    trigger = (c > e10) & (c > c.shift(1)) & (c.shift(1) <= e10.shift(1))

    raw_entry = trend_ok & pullback_recent & trigger & (adx_s > ADX_MIN) & (rsi_s >= RSI_LOW) & (rsi_s <= 62) & (regime_mult > 0.40)

    trail = c.rolling(12).max() - TRAIL_ATR * atr_s
    raw_exit = (c < trail.shift(1)) | (c < e20) | (e50 < e200) | (rsi_s > 74) | (regime_mult < 0.28)

    trend_strength = ((e50 - e200) / atr_s.replace(0.0, np.nan)).clip(lower=0.0)
    rel = c.pct_change(20).clip(lower=-0.2, upper=0.3)
    score_series = (trend_strength + (adx_s / 35.0).clip(lower=0.0) + 2.0 * rel.clip(lower=0.0))
    score_series = score_series * vol_ratio.clip(lower=0.5).fillna(0.0) * regime_mult

    bar_vol = c.pct_change().rolling(30).std(ddof=0)
    vol_scale = (0.009 / bar_vol.replace(0.0, np.nan)).clip(0.6, 1.4).fillna(0.8)

    risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult
    qty_risk = risk_rupees / (1.4 * atr_s.replace(0.0, np.nan))
    qty_cap = (CAPITAL * MAX_POSITION_PCT) / c.replace(0.0, np.nan)
    qty_series = np.floor(np.minimum(qty_risk, qty_cap) * vol_scale).clip(lower=0.0).fillna(0.0)

    entry = bool(raw_entry.shift(1).fillna(False).iloc[-1])
    exit_ = bool(raw_exit.shift(1).fillna(False).iloc[-1])
    score = float(score_series.shift(1).fillna(0.0).iloc[-1])
    qty = int(qty_series.shift(1).fillna(0.0).iloc[-1])

    return {
        "entry": float(entry),
        "exit": float(exit_),
        "score": score,
        "qty": float(qty),
    }


def square_off_all(dhan, positions: dict[str, dict[str, float]]) -> None:
    for symbol, pos in positions.items():
        net_qty = int(pos["net_qty"])
        if net_qty == 0:
            continue

        side = "SELL"
        if net_qty < 0:
            side = "BUY"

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

    universe_data = fetch_universe_data(list(SYMBOL_MAP.keys()), period="45d", interval="30m")
    if len(universe_data) < 20:
        log(f"Insufficient data fetched: {len(universe_data)} symbols")
        return

    nifty_df = fetch_nifty(period="45d", interval="30m")
    regime_label, regime_mult = get_regime_multiplier(nifty_df)
    log(f"regime={regime_label} regime_mult={regime_mult:.2f}")

    positions = get_current_positions(dhan)

    if is_square_off_time(now):
        log("square-off window reached")
        square_off_all(dhan, positions)
        return

    for symbol, pos in list(positions.items()):
        df = universe_data.get(symbol)
        if df is None or len(df) < 140:
            continue

        sig = compute_symbol_signal(df, regime_mult)
        if bool(sig["exit"]):
            side = "SELL"
            if int(pos["net_qty"]) < 0:
                side = "BUY"

            qty = abs(int(pos["net_qty"]))
            ok = place_market_order(dhan, str(pos["security_id"]), side, qty)
            if ok:
                log(f"exit {symbol}: {side} {qty}")

    if not in_entry_window(now):
        log("outside entry window")
        return

    if regime_mult <= 0.40:
        log("regime risk-off, skipping new entries")
        return

    open_symbols = set(get_current_positions(dhan).keys())
    slots_left = max(MAX_CONCURRENT - len(open_symbols), 0)
    if slots_left <= 0:
        log("no open slots")
        return

    candidates: list[tuple[float, str, int, str]] = []

    for symbol, df in universe_data.items():
        if symbol in open_symbols:
            continue

        sig = compute_symbol_signal(df, regime_mult)
        entry = bool(sig["entry"])
        qty = int(sig["qty"])
        score = float(sig["score"])

        if entry and qty > 0:
            sec_id = SYMBOL_MAP[symbol][0]
            candidates.append((score, symbol, qty, sec_id))

    candidates.sort(key=lambda x: x[0], reverse=True)
    picks = candidates[: min(TOP_N, slots_left)]

    for score, symbol, qty, sec_id in picks:
        ok = place_market_order(dhan, sec_id, "BUY", qty)
        if ok:
            log(f"entry {symbol}: BUY {qty} score={score:.3f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"fatal error: {exc}")
