"""
AO-AC-WILLIAMS-WF  —  Awesome Oscillator + Accelerator Oscillator (Bill Williams Momentum)
Live trading file for Dhan Cloud Beta

Schedule: RECURRING DAILY at 10:20, 11:20, 12:20, 13:20, 14:20, 15:15 IST
Dependencies: yfinance, pandas, numpy, dhanhq
Env Variables: DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN
"""

import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
import traceback

# ─── dhanhq v1/v2 compatibility ────────────────────────────────────────────

try:
    from dhanhq import DhanContext, dhanhq
    _V2 = True
except ImportError:
    from dhanhq import dhanhq
    DhanContext = None
    _V2 = False

def make_client(client_id, access_token):
    if _V2 and DhanContext:
        try:
            return dhanhq(DhanContext(client_id, access_token))
        except TypeError:
            return dhanhq(DhanContext(client_id=client_id, access_token=access_token))
    return dhanhq(client_id, access_token)

# ─── Constants ──────────────────────────────────────────────────────────────

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENTRY_START  = (9, 30)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF   = (15, 15)
MAX_CONCURRENT = 5
INIT_CAPITAL = 500_000
RISK_PER_TRADE = 0.01

# FROZEN params from backtest walk-forward optimization
AO_FAST         = 5
AO_SLOW         = 34
AC_SMOOTH       = 5
AO_CONFIRM_BARS = 1
ADX_THRESHOLD   = 20
ATR_TRAIL_MULT  = 1.5

UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS", "TITAN.NS",
    "ULTRACEMCO.NS", "NESTLEIND.NS", "TECHM.NS", "POWERGRID.NS", "NTPC.NS",
    "COALINDIA.NS", "ONGC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "HINDALCO.NS",
]

SYMBOL_MAP = {
    "RELIANCE.NS": ("2885", "NSE_EQ"), "TCS.NS": ("11536", "NSE_EQ"),
    "HDFCBANK.NS": ("1333", "NSE_EQ"), "INFY.NS": ("1594", "NSE_EQ"),
    "ICICIBANK.NS": ("4963", "NSE_EQ"), "HINDUNILVR.NS": ("1394", "NSE_EQ"),
    "SBIN.NS": ("3045", "NSE_EQ"), "BHARTIARTL.NS": ("10604", "NSE_EQ"),
    "ITC.NS": ("1660", "NSE_EQ"), "KOTAKBANK.NS": ("1922", "NSE_EQ"),
    "LT.NS": ("11483", "NSE_EQ"), "AXISBANK.NS": ("5900", "NSE_EQ"),
    "BAJFINANCE.NS": ("317", "NSE_EQ"), "MARUTI.NS": ("10999", "NSE_EQ"),
    "SUNPHARMA.NS": ("3351", "NSE_EQ"), "TATAMOTORS.NS": ("3456", "NSE_EQ"),
    "WIPRO.NS": ("3787", "NSE_EQ"), "HCLTECH.NS": ("7229", "NSE_EQ"),
    "ADANIENT.NS": ("25", "NSE_EQ"), "TITAN.NS": ("3506", "NSE_EQ"),
    "ULTRACEMCO.NS": ("11532", "NSE_EQ"), "NESTLEIND.NS": ("17963", "NSE_EQ"),
    "TECHM.NS": ("13538", "NSE_EQ"), "POWERGRID.NS": ("14977", "NSE_EQ"),
    "NTPC.NS": ("11630", "NSE_EQ"), "COALINDIA.NS": ("20374", "NSE_EQ"),
    "ONGC.NS": ("2475", "NSE_EQ"), "JSWSTEEL.NS": ("11723", "NSE_EQ"),
    "TATASTEEL.NS": ("3499", "NSE_EQ"), "HINDALCO.NS": ("1363", "NSE_EQ"),
}

# ─── Time Helpers ───────────────────────────────────────────────────────────

def now_ist():
    return dt.datetime.now(tz=IST)

def is_square_off(now):
    return (now.hour, now.minute) >= SQUARE_OFF

def is_entry_window(now):
    t = (now.hour, now.minute)
    return ENTRY_START <= t <= ENTRY_CUTOFF

# ─── Indicator Functions ────────────────────────────────────────────────────

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def sma(series, period):
    return series.rolling(period).mean()

def atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def adx(high, low, close, period=14):
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    mask = plus_dm < minus_dm
    plus_dm[mask] = 0
    mask2 = minus_dm < plus_dm
    minus_dm[mask2] = 0
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_val = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr_val
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr_val
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False).mean()


def awesome_oscillator(high, low, fast_period=5, slow_period=34):
    median_price = (high + low) / 2
    return sma(median_price, fast_period) - sma(median_price, slow_period)


def accelerator_oscillator(ao_series, smooth_period=5):
    return ao_series - sma(ao_series, smooth_period)


# ─── Signal Computation ────────────────────────────────────────────────────

def compute_signal(df):
    """Returns +1 (long), -1 (short), or 0 (no signal). Uses shifted signals."""
    if len(df) < 60:
        return 0

    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    ao = awesome_oscillator(high, low, AO_FAST, AO_SLOW)
    ac = accelerator_oscillator(ao, AC_SMOOTH)
    adx_val = adx(high, low, close, 14)

    ao_prev = ao.shift(1)
    ac_prev = ac.shift(1)

    # AO zero-cross
    ao_cross_up = (ao > 0) & (ao_prev <= 0)
    ao_cross_down = (ao < 0) & (ao_prev >= 0)

    if AO_CONFIRM_BARS > 1:
        ao_above = ao > 0
        ao_below = ao < 0
        sustained_up = ao_above.copy()
        sustained_down = ao_below.copy()
        for lag in range(1, AO_CONFIRM_BARS):
            sustained_up = sustained_up & ao_above.shift(lag).fillna(False)
            sustained_down = sustained_down & ao_below.shift(lag).fillna(False)
        ao_cross_up = sustained_up & (~sustained_up.shift(1).fillna(False))
        ao_cross_down = sustained_down & (~sustained_down.shift(1).fillna(False))

    ac_bullish = (ac > 0) & (ac > ac_prev)
    ac_bearish = (ac < 0) & (ac < ac_prev)
    trending = adx_val > ADX_THRESHOLD

    long_signal = ao_cross_up & ac_bullish & trending
    short_signal = ao_cross_down & ac_bearish & trending

    # Shift +1 for look-ahead prevention
    long_signal = long_signal.shift(1).fillna(False)
    short_signal = short_signal.shift(1).fillna(False)

    if long_signal.iloc[-1]:
        return 1
    elif short_signal.iloc[-1]:
        return -1
    return 0


def should_exit(df, entry_price, direction, bars_held):
    if len(df) < 20:
        return False

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    current_price = close.iloc[-1]
    atr_val = atr(high, low, close, 14).iloc[-1]
    if np.isnan(atr_val) or atr_val <= 0:
        atr_val = current_price * 0.01

    # ATR trailing stop
    sl_distance = ATR_TRAIL_MULT * atr_val
    if direction > 0 and current_price < entry_price - sl_distance:
        return True
    if direction < 0 and current_price > entry_price + sl_distance:
        return True

    # Profit target (2.5x ATR)
    tp_distance = 2.5 * atr_val
    if direction > 0 and current_price > entry_price + tp_distance:
        return True
    if direction < 0 and current_price < entry_price - tp_distance:
        return True

    # Max holding period: 4 bars
    if bars_held >= 4:
        return True

    # Opposite signal
    signal = compute_signal(df)
    if direction > 0 and signal == -1:
        return True
    if direction < 0 and signal == 1:
        return True

    return False


# ─── Screening ──────────────────────────────────────────────────────────────

def compute_screening_score(df):
    close = df["Close"]
    volume = df["Volume"]
    high = df["High"]
    low = df["Low"]

    if len(close) < 25:
        return 0

    momentum = close.pct_change(3).iloc[-1]
    atr_val = atr(high, low, close, 14)
    norm_atr = (atr_val / close).iloc[-1]
    vol_sma = sma(volume, 20)
    vol_surge = (volume / vol_sma.replace(0, np.nan)).iloc[-1]
    rsi_val = rsi(close, 14).iloc[-1]
    rsi_dist = abs(rsi_val - 50)
    adx_val = adx(high, low, close, 14).iloc[-1]

    vals = [momentum, norm_atr, vol_surge, rsi_dist, adx_val]
    if any(np.isnan(v) for v in vals):
        return 0

    return (0.30 * momentum + 0.25 * norm_atr + 0.20 * min(vol_surge / 3, 1) +
            0.15 * (rsi_dist / 50) + 0.10 * (adx_val / 50))


# ─── Position Sizing ───────────────────────────────────────────────────────

def calc_qty(capital, entry_price, atr_value, num_positions):
    risk_amount = capital * RISK_PER_TRADE
    max_position = capital / max(num_positions, 1)
    sl_distance = max(ATR_TRAIL_MULT * atr_value, entry_price * 0.003)
    qty_by_risk = risk_amount / sl_distance
    qty_by_capital = max_position / entry_price
    qty = int(min(qty_by_risk, qty_by_capital))
    return max(qty, 1)


# ─── Position Tracking ─────────────────────────────────────────────────────

def get_current_positions(dhan):
    result = {}
    try:
        positions = dhan.get_positions()
        for p in (positions.get("data") or []):
            net = int(p.get("netQty", 0))
            if net != 0:
                sec_id = str(p.get("securityId", ""))
                for sym, (sid, _) in SYMBOL_MAP.items():
                    if sid == sec_id:
                        result[sym] = net
                        break
    except Exception as e:
        print(f"  Error fetching positions: {e}")
    return result


def close_all_positions(dhan):
    print("  [SQUARE-OFF] Closing all positions...")
    positions = get_current_positions(dhan)
    for sym, net_qty in positions.items():
        if net_qty == 0:
            continue
        sec_id, exchange = SYMBOL_MAP.get(sym, (None, None))
        if not sec_id:
            continue
        side = dhan.SELL if net_qty > 0 else dhan.BUY
        qty = abs(net_qty)
        try:
            resp = dhan.place_order(
                security_id=sec_id,
                exchange_segment=exchange,
                transaction_type=side,
                quantity=qty,
                order_type=dhan.MARKET,
                product_type=dhan.INTRA,
                price=0,
            )
            status = resp.get("status", "unknown") if isinstance(resp, dict) else "sent"
            print(f"    Close {sym} qty={qty} side={'SELL' if side == dhan.SELL else 'BUY'} -> {status}")
        except Exception as e:
            print(f"    Error closing {sym}: {e}")


def place_entry(dhan, sym, direction, qty):
    sec_id, exchange = SYMBOL_MAP.get(sym, (None, None))
    if not sec_id:
        print(f"    {sym}: no security ID mapping")
        return
    side = dhan.BUY if direction > 0 else dhan.SELL
    try:
        resp = dhan.place_order(
            security_id=sec_id,
            exchange_segment=exchange,
            transaction_type=side,
            quantity=qty,
            order_type=dhan.MARKET,
            product_type=dhan.INTRA,
            price=0,
        )
        status = resp.get("status", "unknown") if isinstance(resp, dict) else "sent"
        print(f"    ENTRY {sym} dir={direction} qty={qty} -> {status}")
    except Exception as e:
        print(f"    Error entering {sym}: {e}")


def place_exit(dhan, sym, net_qty):
    sec_id, exchange = SYMBOL_MAP.get(sym, (None, None))
    if not sec_id:
        return
    side = dhan.SELL if net_qty > 0 else dhan.BUY
    qty = abs(net_qty)
    try:
        resp = dhan.place_order(
            security_id=sec_id,
            exchange_segment=exchange,
            transaction_type=side,
            quantity=qty,
            order_type=dhan.MARKET,
            product_type=dhan.INTRA,
            price=0,
        )
        status = resp.get("status", "unknown") if isinstance(resp, dict) else "sent"
        print(f"    EXIT {sym} qty={qty} -> {status}")
    except Exception as e:
        print(f"    Error exiting {sym}: {e}")


# ─── Data Fetching ──────────────────────────────────────────────────────────

def fetch_universe_data(symbols, period="60d", interval="1h"):
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df is not None and len(df) > 30:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.droplevel(1)
                data[sym] = df
        except Exception:
            pass
    return data


# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Dhan Cloud env vars")

    dhan = make_client(client_id, access_token)
    now = now_ist()
    print(f"AO-AC-WILLIAMS-WF | {now.strftime('%Y-%m-%d %H:%M IST')}")

    if now.weekday() >= 5:
        print("  Weekend — skipping.")
        return

    if is_square_off(now):
        close_all_positions(dhan)
        return

    print("  Fetching universe data...")
    universe_data = fetch_universe_data(UNIVERSE, period="60d", interval="1h")
    print(f"  Loaded {len(universe_data)} symbols")

    if len(universe_data) < 5:
        print("  Too few symbols loaded — skipping.")
        return

    # Screen and rank
    scores = {}
    for sym, df in universe_data.items():
        scores[sym] = compute_screening_score(df)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_symbols = [s for s, _ in ranked[:MAX_CONCURRENT]]
    print(f"  Top symbols: {', '.join([s.replace('.NS','') for s in top_symbols])}")

    existing = get_current_positions(dhan)
    print(f"  Open positions: {len(existing)}")

    if not is_entry_window(now) and not existing:
        print("  Outside entry window and no positions — skipping.")
        return

    # Check exits on existing positions
    for sym, net_qty in list(existing.items()):
        df = universe_data.get(sym)
        if df is None or len(df) < 30:
            continue
        entry_est = df["Close"].iloc[-4] if len(df) >= 4 else df["Close"].iloc[-1]
        direction = 1 if net_qty > 0 else -1
        bars_held = 2  # approximate — no persistent state
        if should_exit(df, entry_est, direction, bars_held):
            print(f"  Exit signal for {sym.replace('.NS','')}")
            place_exit(dhan, sym, net_qty)

    # Refresh positions after exits
    existing = get_current_positions(dhan)

    if not is_entry_window(now):
        print("  Past entry cutoff — only managing exits.")
        return

    # New entries
    open_count = len(existing)
    for sym in top_symbols:
        if open_count >= MAX_CONCURRENT:
            break
        if sym in existing:
            continue

        df = universe_data.get(sym)
        if df is None or len(df) < 60:
            continue

        signal = compute_signal(df)
        if signal == 0:
            continue

        close_price = df["Close"].iloc[-1]
        atr_val = atr(df["High"], df["Low"], df["Close"], 14).iloc[-1]
        if np.isnan(atr_val):
            atr_val = close_price * 0.01

        qty = calc_qty(INIT_CAPITAL, close_price, atr_val, MAX_CONCURRENT)
        print(f"  Signal: {sym.replace('.NS','')} dir={signal} qty={qty}")
        place_entry(dhan, sym, signal, qty)
        open_count += 1

    print("  Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"FATAL: {e}")
        traceback.print_exc()
