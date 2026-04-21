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

STRATEGY_ID = "SQUEEZE-EXPANSION-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (10, 0)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0075
MAX_POSITION_PCT = 0.11
MAX_CONCURRENT = 6
TOP_N = 5

BB_LEN = 20
BB_STD = 2.0
KC_MULT = 1.5
MOM_ENTRY = 0.25
TRAIL_ATR_MULT = 2.4
ATR_STOP_MULT = 1.9
TARGET_BAR_VOL = 0.0085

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


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def bollinger(close: pd.Series, length: int, std_mult: float) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    mid = sma(close, length)
    std = close.rolling(length).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    width = (upper - lower) / mid.replace(0.0, np.nan)
    return upper, mid, lower, width


def keltner(close: pd.Series, high: pd.Series, low: pd.Series, length: int, mult: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = ema(close, length)
    span = atr(high, low, close, length)
    return mid + mult * span, mid, mid - mult * span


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
        return "RISK_OFF", 0.35

    c = nifty_df["Close"]
    h = nifty_df["High"]
    l = nifty_df["Low"]

    e50 = ema(c, 50)
    e200 = ema(c, 200)
    atr_pct = atr(h, l, c, 14) / c.replace(0.0, np.nan)
    atr_cap = atr_pct.rolling(120).quantile(0.75).fillna(atr_pct.median())

    trend = bool((c.iloc[-2] > e200.iloc[-2]) and (e50.iloc[-2] > e200.iloc[-2]))
    calm = bool(atr_pct.iloc[-2] < atr_cap.iloc[-2])

    if trend and calm:
        return "TREND_CALM", 1.00
    if trend and not calm:
        return "TREND_VOL", 0.75
    if (not trend) and calm:
        return "RANGE_CALM", 0.55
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

    bb_upper, bb_mid, bb_lower, bb_width = bollinger(c, BB_LEN, BB_STD)
    kc_upper, kc_mid, kc_lower = keltner(c, h, l, BB_LEN, KC_MULT)
    atr_s = atr(h, l, c, 14)

    squeeze_on = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    release = squeeze_on.shift(1).fillna(False) & (~squeeze_on)
    vol_ratio = v / v.rolling(20).mean().replace(0.0, np.nan)
    mom = (c - c.rolling(20).mean()) / atr_s.replace(0.0, np.nan)
    mom = mom.ewm(span=5, adjust=False).mean()
    e80 = ema(c, 80)

    raw_entry = release & (c > bb_upper.shift(1)) & (c > e80) & (vol_ratio > 1.10) & (mom > MOM_ENTRY) & (regime_mult > 0.45)

    trailing = c.rolling(14).max() - TRAIL_ATR_MULT * atr_s
    vol_crush = bb_width < bb_width.rolling(120).quantile(0.35)
    raw_exit = (c < kc_mid.shift(1)) | (c < trailing.shift(1)) | (mom < -0.15) | vol_crush | (regime_mult < 0.35)

    width_boost = (bb_width / bb_width.rolling(120).median().replace(0.0, np.nan)).clip(lower=0.0)
    score_series = ((c - bb_upper.shift(1)) / atr_s.replace(0.0, np.nan)).clip(lower=0.0)
    score_series = score_series * vol_ratio.clip(lower=0.0).fillna(0.0) * width_boost.fillna(0.0) * regime_mult

    bar_vol = c.pct_change().rolling(30).std(ddof=0)
    vol_scale = (TARGET_BAR_VOL / bar_vol.replace(0.0, np.nan)).clip(0.50, 1.50).fillna(0.80)

    risk_rupees = CAPITAL * RISK_PER_TRADE * regime_mult
    qty_risk = risk_rupees / (ATR_STOP_MULT * atr_s.replace(0.0, np.nan))
    qty_cap = (CAPITAL * MAX_POSITION_PCT) / c.replace(0.0, np.nan)
    qty_series = np.floor(np.minimum(qty_risk, qty_cap) * vol_scale).clip(lower=0.0).fillna(0.0)

    # Shift +1 bar to avoid look-ahead.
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
        if df is None or len(df) < BB_LEN + 40:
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

    if regime_mult <= 0.45:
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
