#!/usr/bin/env python3
"""
ROOFING-VIDYA-CYCLE-WF  —  Strategy #54  (Live / Dhan Cloud Beta)
Ehlers Roofing Filter (bandpass cycle extractor) + VIDYA (Chande |CMO|-adaptive MA)

Schedule: RECURRING DAILY 10:20, 11:20, 12:20, 13:20, 14:20, 15:15 IST
Dependencies: yfinance, pandas, numpy, dhanhq
Env Variables: DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN
"""

import datetime as dt
import math
import numpy as np
import pandas as pd
import yfinance as yf

try:
    from dhanhq import DhanContext, dhanhq
    _V2 = True
except ImportError:
    from dhanhq import dhanhq
    DhanContext = None
    _V2 = False

# ── Constants ─────────────────────────────────────────────────────────────────

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENTRY_START  = (9, 30)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF   = (15, 15)

MAX_CONCURRENT = 5
CAPITAL = 500_000
RISK_PER_TRADE = 0.01

FROZEN_PARAMS = {
    "hp_period": 48,
    "lp_period": 10,
    "cmo_period": 14,
    "vidya_fast": 2,
    "vidya_slow": 30,
    "adx_threshold": 20,
}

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

# ── Dhan Client ───────────────────────────────────────────────────────────────

def make_client(client_id, access_token):
    if _V2 and DhanContext:
        try:
            return dhanhq(DhanContext(client_id, access_token))
        except TypeError:
            return dhanhq(DhanContext(client_id=client_id, access_token=access_token))
    return dhanhq(client_id, access_token)

# ── Time Helpers ──────────────────────────────────────────────────────────────

def now_ist():
    return dt.datetime.now(tz=IST)

def is_square_off(now):
    return (now.hour, now.minute) >= SQUARE_OFF

def is_entry_window(now):
    return ENTRY_START <= (now.hour, now.minute) <= ENTRY_CUTOFF

# ── Inline Indicators ─────────────────────────────────────────────────────────

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def sma(series, period):
    return series.rolling(period).mean()

def atr(high, low, close, period=14):
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()

def adx(high, low, close, period=14):
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(span=period, adjust=False).mean() / atr_s
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(span=period, adjust=False).mean() / atr_s
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10) * 100
    return dx.ewm(span=period, adjust=False).mean()

def rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-10))

def cmo(close, period):
    delta = close.diff()
    up = delta.clip(lower=0).rolling(period).sum()
    down = (-delta.clip(upper=0)).rolling(period).sum()
    return 100 * (up - down) / (up + down + 1e-10)

def vidya(close, cmo_period=14, fast_period=2, slow_period=30):
    cmo_vals = cmo(close, cmo_period)
    fast_sc = 2.0 / (fast_period + 1)
    slow_sc = 2.0 / (slow_period + 1)
    out = np.full(len(close), np.nan)
    c = close.values
    cm = cmo_vals.values
    start = cmo_period + 1
    if start < len(c):
        out[start] = c[start]
        for i in range(start + 1, len(c)):
            if np.isnan(cm[i]) or np.isnan(out[i - 1]):
                out[i] = c[i]
                continue
            abs_cmo = min(abs(cm[i]) / 100.0, 1.0)
            alpha = abs_cmo * (fast_sc - slow_sc) + slow_sc
            out[i] = alpha * c[i] + (1.0 - alpha) * out[i - 1]
    return pd.Series(out, index=close.index)

def ehlers_supersmoother(series, period):
    a1 = math.exp(-math.sqrt(2) * math.pi / period)
    b1 = 2.0 * a1 * math.cos(math.sqrt(2) * math.pi / period)
    c2 = b1
    c3 = -a1 * a1
    c1 = 1.0 - c2 - c3
    vals = series.values.copy().astype(float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        if i < 2:
            out[i] = vals[i] if not np.isnan(vals[i]) else 0.0
        else:
            v = vals[i] if not np.isnan(vals[i]) else 0.0
            v1 = vals[i - 1] if not np.isnan(vals[i - 1]) else 0.0
            out[i] = c1 * (v + v1) / 2.0 + c2 * out[i - 1] + c3 * out[i - 2]
    return pd.Series(out, index=series.index)

def ehlers_highpass(series, period):
    a1 = math.exp(-math.sqrt(2) * math.pi / period)
    b1 = 2.0 * a1 * math.cos(math.sqrt(2) * math.pi / period)
    c2 = b1
    c3 = -a1 * a1
    c1 = (1.0 + c2 - c3) / 4.0
    vals = series.values.copy().astype(float)
    out = np.full(len(vals), 0.0)
    for i in range(2, len(vals)):
        if np.isnan(vals[i]) or np.isnan(vals[i - 1]) or np.isnan(vals[i - 2]):
            out[i] = 0.0
            continue
        out[i] = c1 * (vals[i] - 2.0 * vals[i - 1] + vals[i - 2]) + c2 * out[i - 1] + c3 * out[i - 2]
    return pd.Series(out, index=series.index)

def roofing_filter(close, hp_period=48, lp_period=10):
    return ehlers_supersmoother(ehlers_highpass(close, hp_period), lp_period)

# ── Signal Engine ─────────────────────────────────────────────────────────────

def compute_signal(df, params=None):
    """Returns +1 (long), -1 (short), or 0 (no signal). Uses shifted signals."""
    p = {**FROZEN_PARAMS, **(params or {})}
    if len(df) < 60:
        return 0

    c = df["Close"]
    h = df["High"]
    l = df["Low"]

    rf = roofing_filter(c, p["hp_period"], p["lp_period"])
    vid = vidya(c, p["cmo_period"], p["vidya_fast"], p["vidya_slow"])
    vid_slope = vid - vid.shift(1)
    adx_val = adx(h, l, c, 14)

    rf_now = rf.iloc[-2] if len(rf) >= 2 else 0
    rf_prev = rf.iloc[-3] if len(rf) >= 3 else 0
    vid_now = vid.iloc[-2] if len(vid) >= 2 else np.nan
    vid_slope_now = vid_slope.iloc[-2] if len(vid_slope) >= 2 else 0
    close_now = c.iloc[-2] if len(c) >= 2 else 0
    adx_now = adx_val.iloc[-2] if len(adx_val) >= 2 else 0

    if np.isnan(vid_now) or np.isnan(adx_now):
        return 0

    adx_ok = adx_now > p["adx_threshold"]
    rf_cross_up = (rf_now > 0) and (rf_prev <= 0)
    rf_cross_down = (rf_now < 0) and (rf_prev >= 0)

    if rf_cross_up and (close_now > vid_now) and (vid_slope_now > 0) and adx_ok:
        return 1
    if rf_cross_down and (close_now < vid_now) and (vid_slope_now < 0) and adx_ok:
        return -1
    return 0

def should_exit(df, position_side, params=None):
    """Check if existing position should be exited."""
    p = {**FROZEN_PARAMS, **(params or {})}
    if len(df) < 10:
        return False

    c = df["Close"]
    h = df["High"]
    l = df["Low"]

    rf = roofing_filter(c, p["hp_period"], p["lp_period"])
    vid = vidya(c, p["cmo_period"], p["vidya_fast"], p["vidya_slow"])

    rf_now = rf.iloc[-2] if len(rf) >= 2 else 0
    rf_prev = rf.iloc[-3] if len(rf) >= 3 else 0
    vid_now = vid.iloc[-2] if len(vid) >= 2 else np.nan
    close_now = c.iloc[-2] if len(c) >= 2 else 0

    if np.isnan(vid_now):
        return True

    if position_side > 0:
        return (rf_now < 0 and rf_prev >= 0) or (close_now < vid_now)
    else:
        return (rf_now > 0 and rf_prev <= 0) or (close_now > vid_now)

# ── Screening ─────────────────────────────────────────────────────────────────

def screen_universe(all_data):
    scores = []
    for sym, df in all_data.items():
        if df is None or len(df) < 30:
            continue
        c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
        mom = (c.iloc[-1] - c.iloc[-4]) / c.iloc[-4] if len(c) >= 4 else 0
        atr_val = atr(h, l, c, 14)
        norm_atr = atr_val.iloc[-1] / c.iloc[-1] if c.iloc[-1] > 0 else 0
        vol_surge = v.iloc[-1] / (v.rolling(20).mean().iloc[-1] + 1e-10) if len(v) >= 20 else 1
        rsi_val = rsi(c, 14)
        rsi_dist = abs(rsi_val.iloc[-1] - 50) if not np.isnan(rsi_val.iloc[-1]) else 0
        adx_val = adx(h, l, c, 14)
        adx_raw = adx_val.iloc[-1] if not np.isnan(adx_val.iloc[-1]) else 0
        score = 0.30 * mom + 0.25 * norm_atr + 0.20 * (vol_surge / 5) + 0.15 * (rsi_dist / 50) + 0.10 * (adx_raw / 50)
        scores.append((sym, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores

# ── Position Sizing ───────────────────────────────────────────────────────────

def calc_qty(entry_price, atr_value, capital_per_slot):
    sl_dist = max(1.5 * atr_value, entry_price * 0.003)
    risk_amount = CAPITAL * RISK_PER_TRADE
    qty_by_risk = int(risk_amount / sl_dist)
    qty_by_capital = int(capital_per_slot / entry_price)
    return max(min(qty_by_risk, qty_by_capital), 1)

# ── Data Fetch ────────────────────────────────────────────────────────────────

def fetch_universe_data(symbols, period="60d", interval="1h"):
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if len(df) > 50:
                data[sym] = df.copy()
        except Exception:
            pass
    return data

# ── Dhan Operations ───────────────────────────────────────────────────────────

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

def place_order(dhan, symbol, qty, side):
    if symbol not in SYMBOL_MAP:
        print(f"  SKIP {symbol}: not in SYMBOL_MAP")
        return
    sec_id, exchange = SYMBOL_MAP[symbol]
    tx_type = dhan.BUY if side > 0 else dhan.SELL
    tag = "ROOFING_VIDYA"
    try:
        resp = dhan.place_order(
            security_id=sec_id,
            exchange_segment=exchange,
            transaction_type=tx_type,
            quantity=qty,
            order_type=dhan.MARKET,
            product_type=dhan.INTRA,
            price=0,
            tag=tag,
        )
        status = resp.get("status", "unknown")
        oid = resp.get("data", {}).get("orderId", "n/a") if isinstance(resp.get("data"), dict) else "n/a"
        print(f"  ORDER {symbol}: {'BUY' if side > 0 else 'SELL'} {qty} -> {status} (id={oid})")
    except Exception as e:
        print(f"  ORDER ERROR {symbol}: {e}")

def close_all_positions(dhan):
    print("SQUARE-OFF: closing all positions")
    positions = get_current_positions(dhan)
    for sym, qty in positions.items():
        side = -1 if qty > 0 else 1
        place_order(dhan, sym, abs(qty), side)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Dhan Cloud env")

    dhan = make_client(client_id, access_token)
    now = now_ist()
    print(f"ROOFING-VIDYA-CYCLE #{54} | {now:%Y-%m-%d %H:%M} IST")

    if is_square_off(now):
        close_all_positions(dhan)
        return

    if not is_entry_window(now):
        print(f"Outside entry window ({ENTRY_START}-{ENTRY_CUTOFF}). Checking exits only.")

    universe_data = fetch_universe_data(UNIVERSE, period="60d", interval="1h")
    print(f"Data loaded: {len(universe_data)} symbols")

    if len(universe_data) < 5:
        print("WARNING: insufficient data, skipping")
        return

    ranked = screen_universe(universe_data)
    top_symbols = [s for s, _ in ranked[:MAX_CONCURRENT]]
    print(f"Top ranked: {[s.replace('.NS','') for s in top_symbols]}")

    existing = get_current_positions(dhan)
    print(f"Current positions: {len(existing)} open")

    for sym in list(existing.keys()):
        if sym in universe_data:
            if should_exit(universe_data[sym], existing[sym]):
                print(f"  EXIT {sym}: signal reversal")
                place_order(dhan, sym, abs(existing[sym]), -1 if existing[sym] > 0 else 1)
                del existing[sym]

    if is_entry_window(now):
        n_open = len(existing)
        slots_available = MAX_CONCURRENT - n_open
        capital_per_slot = CAPITAL / MAX_CONCURRENT

        for sym, score in ranked:
            if slots_available <= 0:
                break
            if sym in existing:
                continue
            if sym not in universe_data:
                continue

            df = universe_data[sym]
            signal = compute_signal(df)
            if signal == 0:
                continue

            c = df["Close"].iloc[-1]
            atr_val = atr(df["High"], df["Low"], df["Close"], 14).iloc[-1]
            qty = calc_qty(c, atr_val, capital_per_slot)

            print(f"  ENTRY {sym}: {'LONG' if signal > 0 else 'SHORT'} qty={qty} @ ~{c:.1f}")
            place_order(dhan, sym, qty, signal)
            slots_available -= 1

    final_positions = get_current_positions(dhan)
    print(f"Session end: {len(final_positions)} positions open")

if __name__ == "__main__":
    main()
