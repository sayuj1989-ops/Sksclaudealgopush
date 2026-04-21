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

STRATEGY_ID = "LINREG-CHANNEL-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (9, 30)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF = (15, 15)

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.01
MAX_POSITION_PCT = 0.20
MAX_CONCURRENT = 5
MAX_HOLD_BARS = 4

# Frozen params from backtest walk-forward optimization
LINREG_PERIOD = 20
CHANNEL_STD = 2.0
R_SQ_THRESHOLD = 0.5
SLOPE_MIN_PCT = 0.002
CHANNEL_ENTRY_PCT = 0.20
ADX_TREND_MIN = 20

SL_ATR_MULT = 1.5
TP_ATR_MULT = 2.5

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
UNIVERSE = list(SYMBOL_MAP.keys())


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


# ─── Indicators (inline, no external TA libs) ───────────────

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


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    plus_dm = ((high - prev_high).clip(lower=0.0)).where(
        (high - prev_high) > (prev_low - low), 0.0
    )
    minus_dm = ((prev_low - low).clip(lower=0.0)).where(
        (prev_low - low) > (high - prev_high), 0.0
    )
    atr_val = atr(high, low, close, period)
    plus_di = 100.0 * ema(plus_dm, period) / atr_val.replace(0.0, np.nan)
    minus_di = 100.0 * ema(minus_dm, period) / atr_val.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return ema(dx, period)


# ─── Linear Regression Channel ──────────────────────────────

def linreg_channel(close: pd.Series, period: int = 20,
                   num_std: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series,
                                                    pd.Series, pd.Series]:
    close_arr = close.values.astype(float)
    n = len(close_arr)
    p = period

    x = np.arange(p, dtype=float)
    sum_x = x.sum()
    sum_x2 = (x ** 2).sum()
    denom = p * sum_x2 - sum_x ** 2

    slopes = np.full(n, np.nan)
    r_squareds = np.full(n, np.nan)
    reg_values = np.full(n, np.nan)
    std_errs = np.full(n, np.nan)

    for i in range(p - 1, n):
        y = close_arr[i - p + 1: i + 1]
        sum_y = y.sum()
        sum_xy = (x * y).sum()

        b = (p * sum_xy - sum_x * sum_y) / denom
        a = (sum_y - b * sum_x) / p

        y_hat = a + b * x
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - sum_y / p) ** 2)
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        se = np.sqrt(ss_res / max(p - 2, 1))

        slopes[i] = b
        r_squareds[i] = max(r2, 0.0)
        reg_values[i] = a + b * (p - 1)
        std_errs[i] = se

    slope_s = pd.Series(slopes, index=close.index)
    r_sq_s = pd.Series(r_squareds, index=close.index)
    reg_s = pd.Series(reg_values, index=close.index)
    se_s = pd.Series(std_errs, index=close.index)

    upper = reg_s + num_std * se_s
    lower = reg_s - num_std * se_s

    return reg_s, upper, lower, slope_s, r_sq_s


# ─── Data Handling ───────────────────────────────────────────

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


def fetch_universe_data(symbols, period="60d", interval="1h"):
    out: Dict[str, pd.DataFrame] = {}
    try:
        raw = yf.download(
            symbols, period=period, interval=interval,
            auto_adjust=True, progress=False, group_by="ticker", threads=True,
        )
    except Exception as exc:
        log(f"bulk fetch failed: {exc}")
        raw = pd.DataFrame()

    for sym in symbols:
        df = pd.DataFrame()
        if not raw.empty and isinstance(raw.columns, pd.MultiIndex):
            top = raw.columns.get_level_values(0)
            base = sym.replace(".NS", "")
            if sym in top:
                df = raw[sym]
            elif base in top:
                df = raw[base]
        if df.empty:
            try:
                df = yf.download(sym, period=period, interval=interval,
                                 auto_adjust=True, progress=False)
            except Exception:
                continue
        try:
            ndf = normalize_ohlcv(df)
        except Exception:
            continue
        if len(ndf) >= 50:
            out[sym] = ndf
    return out


# ─── Regime Detection ───────────────────────────────────────

def regime_multiplier(nifty_close: Optional[pd.Series]) -> float:
    if nifty_close is None or len(nifty_close) < 60:
        return 0.5
    e21 = ema(nifty_close, 21)
    e55 = ema(nifty_close, 55)
    atr_c = nifty_close.pct_change().rolling(20).std()
    atr_avg = atr_c.rolling(40).mean()
    if atr_c.iloc[-1] > 2 * atr_avg.iloc[-1]:
        return 0.25
    adx_series = adx(nifty_close, nifty_close, nifty_close, 14)
    if adx_series.iloc[-1] < 20:
        return 0.50
    return 1.0


# ─── Universe Screening ─────────────────────────────────────

def screen_universe(data: Dict[str, pd.DataFrame], top_n: int = 5) -> List[Tuple[str, float]]:
    scores = []
    for sym, df in data.items():
        if len(df) < 30:
            continue
        cl = df["Close"]
        h = df["High"]
        l = df["Low"]
        v = df["Volume"]

        mom = (cl.iloc[-1] - cl.iloc[-4]) / cl.iloc[-4] if len(cl) >= 4 and cl.iloc[-4] != 0 else 0.0
        atr_val = atr(h, l, cl, 14)
        norm_atr = float(atr_val.iloc[-1] / cl.iloc[-1]) if cl.iloc[-1] != 0 else 0.0
        vol_sma_val = v.rolling(20).mean()
        vol_surge = float(v.iloc[-1] / vol_sma_val.iloc[-1]) if vol_sma_val.iloc[-1] != 0 else 1.0
        rsi_val = rsi(cl, 14)
        rsi_dist = abs(float(rsi_val.iloc[-1]) - 50.0) / 50.0
        adx_val = adx(h, l, cl, 14)
        adx_norm = float(adx_val.iloc[-1]) / 50.0

        composite = (
            0.30 * abs(mom) * 100 +
            0.25 * norm_atr * 100 +
            0.20 * min(vol_surge, 5.0) +
            0.15 * rsi_dist * 100 +
            0.10 * adx_norm * 100
        )
        scores.append((sym, composite))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


# ─── Signal Engine ───────────────────────────────────────────

def compute_signal(df: pd.DataFrame) -> int:
    min_bars = max(LINREG_PERIOD + 5, 30)
    if len(df) < min_bars:
        return 0

    cl = df["Close"]
    h = df["High"]
    l = df["Low"]

    reg_val, upper, lower, slope, r_sq = linreg_channel(cl, LINREG_PERIOD, CHANNEL_STD)
    adx_val = adx(h, l, cl, 14)

    i = -2
    if not np.isfinite(reg_val.iloc[i]):
        return 0

    price = float(cl.iloc[i])
    reg_v = float(reg_val.iloc[i])
    up_v = float(upper.iloc[i])
    lo_v = float(lower.iloc[i])
    slope_v = float(slope.iloc[i])
    r_sq_v = float(r_sq.iloc[i])
    adx_v = float(adx_val.iloc[i]) if np.isfinite(adx_val.iloc[i]) else 0.0

    if not np.isfinite(slope_v) or not np.isfinite(r_sq_v):
        return 0

    slope_norm = slope_v / price if price != 0 else 0.0
    ch_width = up_v - lo_v
    ch_pos = (price - lo_v) / ch_width if ch_width > 0 else 0.5

    uptrend = slope_norm > SLOPE_MIN_PCT
    downtrend = slope_norm < -SLOPE_MIN_PCT
    quality = r_sq_v > R_SQ_THRESHOLD
    trending = adx_v > ADX_TREND_MIN

    if uptrend and quality and trending:
        if ch_pos < CHANNEL_ENTRY_PCT or price > up_v:
            return 1

    if downtrend and quality and trending:
        if ch_pos > (1.0 - CHANNEL_ENTRY_PCT) or price < lo_v:
            return -1

    return 0


def should_exit(df: pd.DataFrame, entry_price: float, qty: int) -> bool:
    if len(df) < 20:
        return True

    cl = df["Close"]
    h = df["High"]
    l = df["Low"]
    atr_val = atr(h, l, cl, 14)

    current_price = float(cl.iloc[-1])
    current_atr = float(atr_val.iloc[-1]) if np.isfinite(atr_val.iloc[-1]) else entry_price * 0.01

    reg_val, _, _, slope, _ = linreg_channel(cl, LINREG_PERIOD, CHANNEL_STD)

    if qty > 0:
        if len(cl) >= 4:
            trailing_stop = max(cl.iloc[-4:].max()) - SL_ATR_MULT * current_atr
        else:
            trailing_stop = entry_price - SL_ATR_MULT * current_atr
        profit_target = entry_price + TP_ATR_MULT * current_atr
        if current_price <= trailing_stop or current_price >= profit_target:
            return True
        if (np.isfinite(reg_val.iloc[-1]) and np.isfinite(slope.iloc[-1])
                and slope.iloc[-1] > 0 and current_price > reg_val.iloc[-1]):
            return True
    elif qty < 0:
        if len(cl) >= 4:
            trailing_stop = min(cl.iloc[-4:].min()) + SL_ATR_MULT * current_atr
        else:
            trailing_stop = entry_price + SL_ATR_MULT * current_atr
        profit_target = entry_price - TP_ATR_MULT * current_atr
        if current_price >= trailing_stop or current_price <= profit_target:
            return True
        if (np.isfinite(reg_val.iloc[-1]) and np.isfinite(slope.iloc[-1])
                and slope.iloc[-1] < 0 and current_price < reg_val.iloc[-1]):
            return True

    signal = compute_signal(df)
    if qty > 0 and signal == -1:
        return True
    if qty < 0 and signal == 1:
        return True

    return False


# ─── Position Sizing ────────────────────────────────────────

def position_size(capital, entry_price, atr_value, num_positions, regime_mult=1.0):
    risk_per_trade = capital * RISK_PER_TRADE * regime_mult
    max_pos = capital / max(num_positions, 1)
    max_pos = min(max_pos, capital * MAX_POSITION_PCT)
    sl_distance = max(SL_ATR_MULT * atr_value, entry_price * 0.003)
    qty_by_risk = risk_per_trade / sl_distance
    qty_by_capital = max_pos / entry_price
    return int(max(1, min(qty_by_risk, qty_by_capital)))


# ─── Order Execution ────────────────────────────────────────

def place_market_order(dhan, security_id, exchange_segment, side, qty):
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


# ─── Position Management ────────────────────────────────────

def get_positions(dhan) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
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
        if sec_id == "":
            continue
        sym = SECURITY_TO_SYMBOL.get(sec_id, "")
        if sym == "":
            continue
        qty_raw = c(row, "netQty", "net_qty", "quantity", "qty", "netQuantity", default=0)
        avg_raw = c(row, "costPrice", "avgPrice", "avg_price", "average_price", default=0.0)
        try:
            qty = float(qty_raw)
        except Exception:
            qty = 0.0
        try:
            avg = float(avg_raw)
        except Exception:
            avg = 0.0
        if qty == 0.0:
            continue
        out[sym] = {"qty": qty, "avg_price": avg, "security_id": sec_id,
                     "exchange_segment": SYMBOL_MAP[sym][1]}
    return out


def close_position(dhan, sym: str, pos: Dict[str, Any]) -> None:
    qty = float(pos.get("qty", 0.0))
    if qty == 0.0:
        return
    sec_id, exch = SYMBOL_MAP[sym]
    side = "SELL" if qty > 0 else "BUY"
    ok = place_market_order(dhan, sec_id, exch, side, int(abs(qty)))
    if ok:
        log(f"exit {sym}: {side} {int(abs(qty))}")


def in_entry_window(ts: dt.datetime) -> bool:
    h, m = ts.hour, ts.minute
    start_ok = (h > ENTRY_START[0]) or (h == ENTRY_START[0] and m >= ENTRY_START[1])
    end_ok = (h < ENTRY_CUTOFF[0]) or (h == ENTRY_CUTOFF[0] and m <= ENTRY_CUTOFF[1])
    return start_ok and end_ok


def is_square_off(ts: dt.datetime) -> bool:
    return (ts.hour > SQUARE_OFF[0]) or (ts.hour == SQUARE_OFF[0] and ts.minute >= SQUARE_OFF[1])


# ─── Main ────────────────────────────────────────────────────

def main() -> None:
    if dhanhq is None:
        log("dhanhq package unavailable")
        return

    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        log("Missing DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN")
        return

    dhan = make_client(client_id, access_token)
    now = now_ist()
    log(f"run start — {now:%H:%M}")

    if is_square_off(now):
        log("square-off window — closing all positions")
        positions = get_positions(dhan)
        for sym, pos in positions.items():
            close_position(dhan, sym, pos)
        return

    data = fetch_universe_data(UNIVERSE, period="60d", interval="1h")
    if len(data) < 15:
        log(f"insufficient data: {len(data)} symbols")
        return
    log(f"loaded {len(data)} symbols")

    try:
        nifty_raw = yf.download("^NSEI", period="60d", interval="1h",
                                auto_adjust=True, progress=False)
        nifty_df = normalize_ohlcv(nifty_raw)
        r_mult = regime_multiplier(nifty_df["Close"])
    except Exception:
        r_mult = 0.5
    log(f"regime_mult={r_mult:.2f}")

    ranked = screen_universe(data, top_n=MAX_CONCURRENT + 2)
    top_symbols = [s for s, _ in ranked]
    log(f"top symbols: {top_symbols}")

    positions = get_positions(dhan)
    log(f"open positions: {list(positions.keys())}")

    for sym, pos in list(positions.items()):
        if sym not in data:
            continue
        entry_price = float(pos.get("avg_price", 0))
        qty = int(pos.get("qty", 0))
        if entry_price > 0 and should_exit(data[sym], entry_price, qty):
            close_position(dhan, sym, pos)
            log(f"exit signal for {sym}")

    if not in_entry_window(now):
        log("outside entry window")
        return

    positions = get_positions(dhan)
    open_count = len(positions)
    slots = max(0, MAX_CONCURRENT - open_count)

    if slots <= 0:
        log(f"no slots available: {open_count}/{MAX_CONCURRENT}")
        return

    entries_placed = 0
    for sym in top_symbols:
        if entries_placed >= slots:
            break
        if sym in positions:
            continue
        if sym not in data:
            continue

        signal = compute_signal(data[sym])
        if signal == 0:
            continue

        df = data[sym]
        entry_price = float(df["Close"].iloc[-1])
        atr_val = atr(df["High"], df["Low"], df["Close"], 14)
        current_atr = float(atr_val.iloc[-1]) if np.isfinite(atr_val.iloc[-1]) else entry_price * 0.01

        qty = position_size(CAPITAL, entry_price, current_atr,
                            MAX_CONCURRENT, r_mult)

        sec_id, exch = SYMBOL_MAP[sym]
        side = "BUY" if signal == 1 else "SELL"

        ok = place_market_order(dhan, sec_id, exch, side, qty)
        if ok:
            log(f"entry {sym}: {side} qty={qty} price~{entry_price:.1f} "
                f"atr={current_atr:.1f} signal={'LONG' if signal == 1 else 'SHORT'}")
            entries_placed += 1

    if entries_placed == 0:
        log("no new entries placed")
    else:
        log(f"placed {entries_placed} new entries")


if __name__ == "__main__":
    main()
