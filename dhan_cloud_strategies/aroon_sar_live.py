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

STRATEGY_ID = "AROON-SAR-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (9, 30)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF = (15, 15)

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.01
MAX_POSITION_PCT = 0.20
MAX_CONCURRENT = 5
MAX_HOLD_BARS = 4

AROON_PERIOD = 25
SAR_AF_START = 0.02
SAR_AF_STEP = 0.02
SAR_AF_MAX = 0.20
OSC_THRESHOLD = 50
ATR_TRAIL_MULT = 1.5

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


# ─── Aroon Oscillator ──────────────────────────────────────

def aroon_oscillator(high: pd.Series, low: pd.Series, period: int = 25) -> pd.Series:
    n = len(high)
    osc = pd.Series(np.nan, index=high.index)
    h_vals = high.values
    l_vals = low.values

    for i in range(period, n):
        window_h = h_vals[i - period:i + 1]
        window_l = l_vals[i - period:i + 1]
        bars_since_high = period - int(np.argmax(window_h))
        bars_since_low = period - int(np.argmin(window_l))
        aroon_up = 100.0 * (period - bars_since_high) / period
        aroon_down = 100.0 * (period - bars_since_low) / period
        osc.iloc[i] = aroon_up - aroon_down

    return osc


# ─── Parabolic SAR ─────────────────────────────────────────

def parabolic_sar(high: pd.Series, low: pd.Series, close: pd.Series,
                  af_start: float = 0.02, af_step: float = 0.02,
                  af_max: float = 0.20) -> Tuple[pd.Series, pd.Series]:
    n = len(close)
    sar = np.full(n, np.nan)
    direction = np.full(n, 0.0)

    h = high.values
    l = low.values
    cl = close.values

    if n < 3:
        return pd.Series(sar, index=close.index), pd.Series(direction, index=close.index)

    is_long = cl[1] >= cl[0]
    af = af_start
    ep = h[0] if is_long else l[0]
    current_sar = l[0] if is_long else h[0]

    for i in range(2, n):
        prev_sar = current_sar
        current_sar = prev_sar + af * (ep - prev_sar)

        if is_long:
            current_sar = min(current_sar, l[i - 1], l[i - 2])
            if l[i] < current_sar:
                is_long = False
                current_sar = ep
                ep = l[i]
                af = af_start
            else:
                if h[i] > ep:
                    ep = h[i]
                    af = min(af + af_step, af_max)
        else:
            current_sar = max(current_sar, h[i - 1], h[i - 2])
            if h[i] > current_sar:
                is_long = True
                current_sar = ep
                ep = h[i]
                af = af_start
            else:
                if l[i] < ep:
                    ep = l[i]
                    af = min(af + af_step, af_max)

        sar[i] = current_sar
        direction[i] = 1.0 if is_long else -1.0

    return pd.Series(sar, index=close.index), pd.Series(direction, index=close.index)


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
        if len(ndf) >= 60:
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


# ─── Signal Engine: Aroon Oscillator + Parabolic SAR ────────

def compute_signal(df: pd.DataFrame) -> int:
    min_bars = AROON_PERIOD + 10
    if len(df) < min_bars:
        return 0

    cl = df["Close"]
    h = df["High"]
    l = df["Low"]

    aroon_osc = aroon_oscillator(h, l, AROON_PERIOD)
    _, sar_dir = parabolic_sar(h, l, cl, SAR_AF_START, SAR_AF_STEP, SAR_AF_MAX)
    adx_val = adx(h, l, cl, 14)

    i = -2

    if not all(np.isfinite(s.iloc[i]) for s in [aroon_osc, sar_dir, adx_val]):
        return 0

    osc_v = float(aroon_osc.iloc[i])
    osc_prev = float(aroon_osc.iloc[i - 1]) if np.isfinite(aroon_osc.iloc[i - 1]) else 0.0
    sar_v = float(sar_dir.iloc[i])
    sar_prev = float(sar_dir.iloc[i - 1]) if np.isfinite(sar_dir.iloc[i - 1]) else 0.0
    adx_v = float(adx_val.iloc[i])

    if adx_v < 20:
        return 0

    osc_cross_up = osc_v > OSC_THRESHOLD and osc_prev <= OSC_THRESHOLD
    osc_strong_up = osc_v > OSC_THRESHOLD
    sar_flip_bull = sar_v == 1.0 and sar_prev == -1.0
    sar_bullish = sar_v == 1.0

    osc_cross_down = osc_v < -OSC_THRESHOLD and osc_prev >= -OSC_THRESHOLD
    osc_strong_down = osc_v < -OSC_THRESHOLD
    sar_flip_bear = sar_v == -1.0 and sar_prev == 1.0
    sar_bearish = sar_v == -1.0

    if (osc_cross_up or osc_strong_up) and (sar_flip_bull or sar_bullish):
        return 1
    if (osc_cross_down or osc_strong_down) and (sar_flip_bear or sar_bearish):
        return -1
    return 0


def should_exit(df: pd.DataFrame, entry_price: float, qty: int) -> bool:
    if len(df) < 30:
        return True

    cl = df["Close"]
    h = df["High"]
    l = df["Low"]
    atr_val = atr(h, l, cl, 14)

    current_price = float(cl.iloc[-1])
    current_atr = float(atr_val.iloc[-1]) if np.isfinite(atr_val.iloc[-1]) else entry_price * 0.01

    aroon_osc = aroon_oscillator(h, l, AROON_PERIOD)
    _, sar_dir = parabolic_sar(h, l, cl, SAR_AF_START, SAR_AF_STEP, SAR_AF_MAX)

    osc_v = float(aroon_osc.iloc[-1]) if np.isfinite(aroon_osc.iloc[-1]) else 0.0
    sar_v = float(sar_dir.iloc[-1]) if np.isfinite(sar_dir.iloc[-1]) else 0.0

    if qty > 0:
        if len(cl) >= 4:
            trailing_stop = float(cl.iloc[-4:].max()) - SL_ATR_MULT * current_atr
        else:
            trailing_stop = entry_price - SL_ATR_MULT * current_atr
        profit_target = entry_price + TP_ATR_MULT * current_atr

        sar_flipped = sar_v == -1.0
        aroon_exhausted = osc_v < 0

        if current_price <= trailing_stop or current_price >= profit_target:
            return True
        if sar_flipped or aroon_exhausted:
            return True

    elif qty < 0:
        if len(cl) >= 4:
            trailing_stop = float(cl.iloc[-4:].min()) + SL_ATR_MULT * current_atr
        else:
            trailing_stop = entry_price + SL_ATR_MULT * current_atr
        profit_target = entry_price - TP_ATR_MULT * current_atr

        sar_flipped = sar_v == 1.0
        aroon_exhausted = osc_v > 0

        if current_price >= trailing_stop or current_price <= profit_target:
            return True
        if sar_flipped or aroon_exhausted:
            return True

    return False


# ─── Position Sizing ───────────────────────────────────────

def position_size(capital: float, entry_price: float, atr_value: float,
                  num_positions: int, regime_mult: float = 1.0) -> int:
    risk = capital * RISK_PER_TRADE * regime_mult
    sl_dist = max(SL_ATR_MULT * atr_value, entry_price * 0.003)
    qty_risk = risk / sl_dist
    max_alloc = capital * MAX_POSITION_PCT
    qty_cap = max_alloc / entry_price
    return max(1, int(min(qty_risk, qty_cap)))


# ─── Dhan Order Execution ──────────────────────────────────

def get_current_positions(dhan) -> Dict[str, Tuple[int, float]]:
    try:
        positions = dhan.get_positions()
    except Exception as exc:
        log(f"get_positions failed: {exc}")
        return {}
    result: Dict[str, Tuple[int, float]] = {}
    for p in (positions.get("data") or []):
        net = int(c(p, "netQty", "net_qty", default=0))
        if net == 0:
            continue
        sec_id = str(c(p, "securityId", "security_id", default=""))
        avg_price = float(c(p, "averagePrice", "average_price", "buyAvg", "buy_avg", default=0))
        sym = SECURITY_TO_SYMBOL.get(sec_id)
        if sym:
            result[sym] = (net, avg_price)
    return result


def place_order(dhan, symbol: str, qty: int, direction: int) -> None:
    if symbol not in SYMBOL_MAP:
        log(f"  unknown symbol {symbol}")
        return
    sec_id, exchange = SYMBOL_MAP[symbol]
    tx_type = "BUY" if direction > 0 else "SELL"
    try:
        resp = dhan.place_order(
            security_id=sec_id,
            exchange_segment=exchange,
            transaction_type=tx_type,
            quantity=qty,
            order_type="MARKET",
            product_type="INTRADAY",
            price=0,
        )
        oid = resp.get("data", {}).get("orderId", "?") if isinstance(resp, dict) else "?"
        log(f"  {tx_type} {qty} {symbol} -> orderId={oid}")
    except Exception as exc:
        log(f"  order failed {tx_type} {qty} {symbol}: {exc}")


def close_all_positions(dhan) -> None:
    positions = get_current_positions(dhan)
    if not positions:
        log("  no positions to close")
        return
    for sym, (net_qty, _) in positions.items():
        direction = -1 if net_qty > 0 else 1
        place_order(dhan, sym, abs(net_qty), direction)
        log(f"  closed {sym} qty={net_qty}")


# ─── Main ────────────────────────────────────────────────────

def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN")

    dhan = make_client(client_id, access_token)
    now = now_ist()
    log(f"run at {now:%H:%M:%S} IST")

    h, m = now.hour, now.minute
    if now.weekday() >= 5:
        log("weekend — skip")
        return
    if (h, m) < ENTRY_START:
        log("pre-market — skip")
        return

    if h > SQUARE_OFF[0] or (h == SQUARE_OFF[0] and m >= SQUARE_OFF[1]):
        log("square-off window")
        close_all_positions(dhan)
        return

    log("fetching universe data ...")
    universe_data = fetch_universe_data(UNIVERSE, period="60d", interval="1h")
    log(f"loaded {len(universe_data)} symbols")

    if len(universe_data) < 5:
        log("insufficient data — skip")
        return

    nifty_close: Optional[pd.Series] = None
    try:
        nifty_raw = yf.download("^NSEI", period="60d", interval="1h",
                                auto_adjust=True, progress=False)
        nifty_df = normalize_ohlcv(nifty_raw)
        nifty_close = nifty_df["Close"]
    except Exception:
        pass
    r_mult = regime_multiplier(nifty_close)
    log(f"regime multiplier: {r_mult:.2f}")

    ranked = screen_universe(universe_data)
    top_syms = [s for s, _ in ranked[:MAX_CONCURRENT]]
    log(f"top symbols: {top_syms}")

    existing = get_current_positions(dhan)
    log(f"open positions: {existing}")

    for sym in list(existing.keys()):
        net_qty, avg_price = existing[sym]
        df = universe_data.get(sym)
        if df is None or should_exit(df, avg_price, net_qty):
            direction = -1 if net_qty > 0 else 1
            place_order(dhan, sym, abs(net_qty), direction)
            log(f"  exit {sym} qty={net_qty}")

    after_cutoff = (h, m) >= ENTRY_CUTOFF
    if after_cutoff:
        log("past entry cutoff — no new entries")
        return

    n_open = len(existing)
    for sym in top_syms:
        if sym in existing:
            continue
        if n_open >= MAX_CONCURRENT:
            break

        df = universe_data.get(sym)
        if df is None or len(df) < AROON_PERIOD + 10:
            continue

        signal = compute_signal(df)
        if signal == 0:
            continue

        current_price = float(df["Close"].iloc[-1])
        atr_val = atr(df["High"], df["Low"], df["Close"], 14)
        current_atr = float(atr_val.iloc[-1]) if np.isfinite(atr_val.iloc[-1]) else current_price * 0.01

        qty = position_size(CAPITAL, current_price, current_atr, MAX_CONCURRENT, r_mult)
        if qty < 1:
            continue

        place_order(dhan, sym, qty, signal)
        n_open += 1
        log(f"  entry {sym} signal={signal} qty={qty} price~{current_price:.1f}")

    log("run complete")


main()
