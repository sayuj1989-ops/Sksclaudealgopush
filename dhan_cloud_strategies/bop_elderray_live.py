"""
BOP-ELDERRAY-WF  —  Balance of Power + Elder Ray Bull/Bear Power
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
BOP_SMOOTH_PERIOD   = 14
BOP_THRESHOLD       = 0.10
ER_EMA_PERIOD       = 13
ER_BULL_RISING_BARS = 2
ADX_THRESHOLD       = 20
ATR_TRAIL_MULT      = 1.5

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

def time_tuple(t):
    return (t.hour, t.minute)

def is_square_off(now):
    return time_tuple(now) >= SQUARE_OFF

def is_entry_window(now):
    return ENTRY_START <= time_tuple(now) <= ENTRY_CUTOFF

# ─── Indicator Functions (inline, no TA libs) ──────────────────────────────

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

def balance_of_power(open_, high, low, close, smooth_period=14):
    range_ = (high - low).replace(0, np.nan)
    raw_bop = (close - open_) / range_
    raw_bop = raw_bop.fillna(0).clip(-1, 1)
    return sma(raw_bop, smooth_period)

def elder_ray(close, high, low, ema_period=13):
    ema_line = ema(close, ema_period)
    bull_power = high - ema_line
    bear_power = low - ema_line
    return bull_power, bear_power

# ─── Screening ──────────────────────────────────────────────────────────────

def compute_composite_score(df):
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    momentum = c.pct_change(3).iloc[-1] if len(c) >= 4 else 0
    atr_val = atr(h, l, c, 14)
    norm_vol = (atr_val / c).iloc[-1] if len(c) >= 15 else 0
    vol_surge = (v.iloc[-1] / sma(v, 20).iloc[-1]) if len(v) >= 21 and sma(v, 20).iloc[-1] > 0 else 0
    rsi_val = rsi(c, 14).iloc[-1] if len(c) >= 15 else 50
    rsi_dist = abs(rsi_val - 50) / 50
    adx_val = adx(h, l, c, 14).iloc[-1] if len(c) >= 28 else 0

    score = (0.30 * momentum + 0.25 * norm_vol + 0.20 * vol_surge +
             0.15 * rsi_dist + 0.10 * (adx_val / 100))
    return score if np.isfinite(score) else 0

# ─── Signal Engine ──────────────────────────────────────────────────────────

def compute_signal(df):
    """Returns +1 (long), -1 (short), or 0 (no signal)."""
    if len(df) < 40:
        return 0

    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    bop = balance_of_power(o, h, l, c, BOP_SMOOTH_PERIOD)
    bull_pwr, bear_pwr = elder_ray(c, h, l, ER_EMA_PERIOD)
    adx_val = adx(h, l, c, 14)

    bop_now = bop.iloc[-2]
    bop_prev = bop.iloc[-3] if len(bop) >= 3 else 0
    bull_now = bull_pwr.iloc[-2]
    bear_now = bear_pwr.iloc[-2]
    adx_now = adx_val.iloc[-2]

    bull_rising = all(
        bull_pwr.iloc[-2 - i] > bull_pwr.iloc[-3 - i]
        for i in range(ER_BULL_RISING_BARS)
        if -3 - i >= -len(bull_pwr)
    )
    bear_falling = all(
        bear_pwr.iloc[-2 - i] < bear_pwr.iloc[-3 - i]
        for i in range(ER_BULL_RISING_BARS)
        if -3 - i >= -len(bear_pwr)
    )

    trending = adx_now > ADX_THRESHOLD

    if bop_now > BOP_THRESHOLD and bull_now > 0 and bull_rising and trending:
        return 1
    if bop_now < -BOP_THRESHOLD and bear_now < 0 and bear_falling and trending:
        return -1
    return 0

def should_exit(df, direction):
    """Check if position should be exited based on signal reversal."""
    if len(df) < 30:
        return False

    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    bop = balance_of_power(o, h, l, c, BOP_SMOOTH_PERIOD)
    bull_pwr, bear_pwr = elder_ray(c, h, l, ER_EMA_PERIOD)

    bop_now = bop.iloc[-2]
    bull_now = bull_pwr.iloc[-2]
    bear_now = bear_pwr.iloc[-2]

    if direction > 0:
        return bop_now < 0 or bull_now < 0
    else:
        return bop_now > 0 or bear_now > 0

# ─── Position Sizing ────────────────────────────────────────────────────────

def position_size(capital, entry_price, atr_value, num_positions):
    risk_per_trade = capital * RISK_PER_TRADE
    max_position = capital / max(num_positions, 1)
    sl_distance = max(ATR_TRAIL_MULT * atr_value, entry_price * 0.003)
    qty_by_risk = risk_per_trade / sl_distance
    qty_by_capital = max_position / entry_price
    return max(int(min(qty_by_risk, qty_by_capital)), 1)

# ─── Data Fetching ──────────────────────────────────────────────────────────

def fetch_universe_data(symbols, period="60d", interval="1h"):
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df is not None and len(df) > 30:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                data[sym] = df
        except Exception:
            pass
    return data

# ─── Dhan Position Management ──────────────────────────────────────────────

def get_current_positions(dhan):
    positions = dhan.get_positions()
    result = {}
    for p in (positions.get("data") or []):
        net = int(p.get("netQty", 0))
        if net != 0:
            sec_id = str(p.get("securityId", ""))
            for sym, (sid, _) in SYMBOL_MAP.items():
                if sid == sec_id:
                    result[sym] = net
                    break
    return result

def place_order(dhan, symbol, qty, direction):
    if symbol not in SYMBOL_MAP:
        print(f"  [SKIP] {symbol} not in SYMBOL_MAP")
        return
    sec_id, exchange = SYMBOL_MAP[symbol]
    tx_type = dhan.BUY if direction > 0 else dhan.SELL

    ticker = symbol.replace(".NS", "")
    print(f"  [ORDER] {ticker} {'BUY' if direction > 0 else 'SELL'} qty={qty}")

    try:
        resp = dhan.place_order(
            security_id=sec_id,
            exchange_segment=exchange,
            transaction_type=tx_type,
            quantity=qty,
            order_type=dhan.MARKET,
            product_type=dhan.INTRA,
            price=0,
        )
        status = resp.get("status", "unknown")
        order_id = resp.get("data", {}).get("orderId", "N/A") if isinstance(resp.get("data"), dict) else "N/A"
        print(f"    -> status={status}, orderId={order_id}")
    except Exception as e:
        print(f"    -> ERROR: {e}")

def close_position(dhan, symbol, qty):
    direction = -1 if qty > 0 else 1
    place_order(dhan, symbol, abs(qty), direction)

def close_all_positions(dhan):
    print("[SQUARE-OFF] Closing all positions...")
    positions = get_current_positions(dhan)
    if not positions:
        print("  No open positions to close.")
        return
    for sym, qty in positions.items():
        close_position(dhan, sym, qty)

# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Dhan Cloud env vars")

    dhan = make_client(client_id, access_token)
    now = now_ist()

    print(f"[BOP-ELDERRAY-WF] {now.strftime('%Y-%m-%d %H:%M:%S')} IST")

    if now.weekday() >= 5:
        print("  Weekend — skipping.")
        return

    if is_square_off(now):
        close_all_positions(dhan)
        return

    if not is_entry_window(now):
        print(f"  Outside entry window ({ENTRY_START}-{ENTRY_CUTOFF}). Checking exits only.")

    print("[1] Fetching universe data...")
    universe_data = fetch_universe_data(UNIVERSE, period="60d", interval="1h")
    print(f"  Loaded {len(universe_data)} / {len(UNIVERSE)} symbols")

    print("[2] Screening and ranking...")
    scores = []
    for sym, df in universe_data.items():
        try:
            s = compute_composite_score(df)
            scores.append((sym, s))
        except Exception:
            pass
    scores.sort(key=lambda x: x[1], reverse=True)

    top_symbols = [s for s, _ in scores[:MAX_CONCURRENT]]
    print(f"  Top {MAX_CONCURRENT}: {[s.replace('.NS','') for s in top_symbols]}")

    print("[3] Checking current positions...")
    existing = get_current_positions(dhan)
    print(f"  Open positions: {len(existing)}")
    for sym, qty in existing.items():
        print(f"    {sym.replace('.NS','')}: {qty}")

    funds = dhan.get_fund_limits()
    available = 0
    for item in (funds.get("data") or []):
        if item.get("type") == "Cash" or item.get("type") == "Limit":
            available = max(available, float(item.get("availabelBalance", 0)))
    if available == 0:
        available = INIT_CAPITAL
    print(f"  Available capital: ₹{available:,.0f}")

    print("[4] Processing signals...")
    for sym in top_symbols:
        ticker = sym.replace(".NS", "")

        if sym in existing:
            df = universe_data.get(sym)
            if df is not None:
                direction = 1 if existing[sym] > 0 else -1
                if should_exit(df, direction):
                    print(f"  [{ticker}] EXIT signal — closing position")
                    close_position(dhan, sym, existing[sym])
                else:
                    print(f"  [{ticker}] HOLD (no exit signal)")
            continue

        if not is_entry_window(now):
            continue

        if len(existing) >= MAX_CONCURRENT:
            print(f"  [{ticker}] SKIP — max concurrent positions reached")
            continue

        df = universe_data.get(sym)
        if df is None:
            continue

        signal = compute_signal(df)
        if signal == 0:
            print(f"  [{ticker}] No signal")
            continue

        c = df["Close"]
        h = df["High"]
        l = df["Low"]
        atr_val = atr(h, l, c, 14).iloc[-1]
        entry_price = c.iloc[-1]
        qty = position_size(available, entry_price, atr_val, MAX_CONCURRENT)

        print(f"  [{ticker}] {'LONG' if signal > 0 else 'SHORT'} signal | "
              f"price={entry_price:.1f} | atr={atr_val:.1f} | qty={qty}")
        place_order(dhan, sym, qty, signal)

    for sym, qty in existing.items():
        if sym not in top_symbols:
            df = universe_data.get(sym)
            if df is not None:
                direction = 1 if qty > 0 else -1
                if should_exit(df, direction):
                    ticker = sym.replace(".NS", "")
                    print(f"  [{ticker}] EXIT (dropped from top + exit signal)")
                    close_position(dhan, sym, qty)

    print("[DONE]")


try:
    main()
except Exception as e:
    print(f"[FATAL] {e}")
    traceback.print_exc()
