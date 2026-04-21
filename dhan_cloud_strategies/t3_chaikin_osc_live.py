#!/usr/bin/env python3
"""
T3-CHAIK-OSC-WF  —  Strategy #55  (LIVE / Dhan Cloud Beta)
T3 Tillson Moving Average + Chaikin Oscillator

Schedule: RECURRING DAILY at 10:20, 11:20, 12:20, 13:20, 14:20, 15:15 IST
Dependencies: yfinance, pandas, numpy, dhanhq
Env Variables: DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN

Frozen parameters from walk-forward optimization.
"""

import datetime as dt
import math
import numpy as np
import pandas as pd
import yfinance as yf

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

# ── Frozen parameters (from backtest walk-forward best fold) ──────────
PARAMS = {
    "t3_period": 8,
    "t3_vfactor": 0.7,
    "co_fast": 3,
    "co_slow": 10,
    "adx_threshold": 20,
    "atr_trail_mult": 1.5,
}

TP_MULT = 2.5
MAX_CONCURRENT = 5
INIT_CASH = 500_000
RISK_PCT = 0.01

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

PAPER_TRADE = True


# ── dhanhq SDK compatibility ─────────────────────────────────────────
try:
    from dhanhq import DhanContext, dhanhq as DhanHQ
    _V2 = True
except ImportError:
    from dhanhq import dhanhq as DhanHQ
    DhanContext = None
    _V2 = False


def make_client(client_id, access_token):
    if _V2 and DhanContext:
        try:
            return DhanHQ(DhanContext(client_id, access_token))
        except TypeError:
            return DhanHQ(DhanContext(client_id=client_id, access_token=access_token))
    return DhanHQ(client_id, access_token)


def now_ist():
    return dt.datetime.now(tz=IST)


def is_square_off(now):
    return (now.hour, now.minute) >= (15, 15)


def in_entry_window(now):
    return (9, 30) <= (now.hour, now.minute) <= (14, 30)


# ── Indicators (inline, no external TA) ──────────────────────────────

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def t3(close, period, vfactor):
    vf = vfactor
    c1 = -(vf ** 3)
    c2 = 3 * vf ** 2 + 3 * vf ** 3
    c3 = -6 * vf ** 2 - 3 * vf - 3 * vf ** 3
    c4 = 1 + 3 * vf + vf ** 3 + 3 * vf ** 2
    e1 = ema(close, period)
    e2 = ema(e1, period)
    e3 = ema(e2, period)
    e4 = ema(e3, period)
    e5 = ema(e4, period)
    e6 = ema(e5, period)
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def ad_line(high, low, close, volume):
    hl_range = high - low
    clv = ((close - low) - (high - close)) / hl_range.replace(0, np.nan)
    clv = clv.fillna(0)
    return (clv * volume).cumsum()


def chaikin_oscillator(high, low, close, volume, fast, slow):
    ad = ad_line(high, low, close, volume)
    return ema(ad, fast) - ema(ad, slow)


def atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def adx(high, low, close, period=14):
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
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


def rsi(close, period=14):
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


# ── Screening ─────────────────────────────────────────────────────────

def compute_score(df):
    c, v, h, l = df["Close"], df["Volume"], df["High"], df["Low"]
    if len(c) < 21:
        return -999
    mom = c.pct_change(3).iloc[-1]
    atr_val = atr(h, l, c, 14)
    vol_norm = (atr_val / c).iloc[-1]
    v_sma = v.rolling(20).mean()
    vol_surge = (v / v_sma).iloc[-1] if v_sma.iloc[-1] > 0 else 1
    rsi_dist = abs(rsi(c, 14).iloc[-1] - 50) / 50
    adx_val = adx(h, l, c, 14).iloc[-1] / 100
    return 0.30 * mom + 0.25 * vol_norm + 0.20 * vol_surge + 0.15 * rsi_dist + 0.10 * adx_val


# ── Signal ────────────────────────────────────────────────────────────

def compute_signal(df, params):
    """Returns +1 (long), -1 (short), 0 (flat) for the CURRENT bar."""
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    t3_val = t3(c, params["t3_period"], params["t3_vfactor"])
    co = chaikin_oscillator(h, l, c, v, params["co_fast"], params["co_slow"])
    adx_val = adx(h, l, c, 14)

    t3_slope = t3_val.diff()
    co_slope = co.diff()

    last = -1
    if (t3_slope.iloc[last] > 0 and c.iloc[last] > t3_val.iloc[last]
            and co.iloc[last] > 0 and co_slope.iloc[last] > 0
            and adx_val.iloc[last] > params["adx_threshold"]):
        return 1
    if (t3_slope.iloc[last] < 0 and c.iloc[last] < t3_val.iloc[last]
            and co.iloc[last] < 0 and co_slope.iloc[last] < 0
            and adx_val.iloc[last] > params["adx_threshold"]):
        return -1
    return 0


def should_exit(df, params, direction, entry_price, bars_held):
    """Check exit conditions for an existing position."""
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    atr_val = atr(h, l, c, 14).iloc[-1]

    if bars_held >= 4:
        return True

    if direction == 1:
        highest = h.iloc[-bars_held:].max() if bars_held > 0 else c.iloc[-1]
        trail_stop = highest - params["atr_trail_mult"] * atr_val
        tp = entry_price + TP_MULT * atr_val
        if c.iloc[-1] < trail_stop or c.iloc[-1] >= tp:
            return True
    elif direction == -1:
        lowest = l.iloc[-bars_held:].min() if bars_held > 0 else c.iloc[-1]
        trail_stop = lowest + params["atr_trail_mult"] * atr_val
        tp = entry_price - TP_MULT * atr_val
        if c.iloc[-1] > trail_stop or c.iloc[-1] <= tp:
            return True

    opp_signal = compute_signal(df, params)
    if (direction == 1 and opp_signal == -1) or (direction == -1 and opp_signal == 1):
        return True

    return False


# ── Position sizing ───────────────────────────────────────────────────

def calc_qty(capital, entry_price, atr_val, num_positions):
    risk_amount = capital * RISK_PCT
    max_position = capital / max(num_positions, 1)
    sl_dist = max(PARAMS["atr_trail_mult"] * atr_val, entry_price * 0.003)
    qty_risk = risk_amount / sl_dist
    qty_cap = max_position / entry_price
    return max(1, int(min(qty_risk, qty_cap)))


# ── Dhan helpers ──────────────────────────────────────────────────────

def get_positions(dhan):
    positions = dhan.get_positions()
    result = {}
    for p in (positions.get("data") or []):
        net = int(p.get("netQty", 0))
        if net != 0:
            sec_id = str(p.get("securityId", ""))
            for sym, (sid, _) in SYMBOL_MAP.items():
                if sid == sec_id:
                    result[sym] = {
                        "qty": net,
                        "avg_price": float(p.get("avgCostPrice") or p.get("buyAvg") or 0),
                    }
                    break
    return result


def get_funds(dhan):
    try:
        resp = dhan.get_fund_limits()
        data = resp.get("data", {}) if isinstance(resp, dict) else {}
        return float(data.get("availabelBalance", data.get("available_balance", INIT_CASH)))
    except Exception:
        return INIT_CASH


def place_order(dhan, symbol, qty, side, price=None):
    sec_id, exchange = SYMBOL_MAP.get(symbol, (None, None))
    if not sec_id:
        log(f"  Unknown symbol {symbol}")
        return None

    order_type = "MARKET"
    txn = "BUY" if side == "BUY" else "SELL"

    if PAPER_TRADE:
        log(f"  [PAPER] {txn} {qty} {symbol} @ market")
        return {"paper": True}

    try:
        resp = dhan.place_order(
            transaction_type=txn,
            exchange_segment=exchange,
            product_type="CNC",
            order_type=order_type,
            validity="DAY",
            security_id=sec_id,
            quantity=qty,
            price=0,
        )
        log(f"  ORDER {txn} {qty} {symbol}: {resp}")
        return resp
    except Exception as e:
        log(f"  ORDER ERROR {symbol}: {e}")
        return None


def close_all_positions(dhan):
    positions = get_positions(dhan)
    for sym, info in positions.items():
        qty = info["qty"]
        if qty > 0:
            place_order(dhan, sym, abs(qty), "SELL")
        elif qty < 0:
            place_order(dhan, sym, abs(qty), "BUY")
    if positions:
        log(f"  Square-off: closed {len(positions)} positions")


# ── Logging ───────────────────────────────────────────────────────────

def log(msg):
    ts = now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
    print(f"[{ts}] {msg}")


# ── Data ──────────────────────────────────────────────────────────────

def fetch_universe(symbols, period="60d", interval="1h"):
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df.empty or len(df) < 50:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df.dropna(subset=["Close", "Volume"], inplace=True)
            if len(df) >= 50:
                data[sym] = df
        except Exception:
            continue
    return data


# ── Main ──────────────────────────────────────────────────────────────

def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        import os
        client_id = os.environ.get("DHAN_CLIENT_ID", "")
        access_token = os.environ.get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN")

    dhan = make_client(client_id, access_token)
    now = now_ist()
    log(f"T3-CHAIK-OSC  run @ {now.strftime('%H:%M')}")

    if now.weekday() >= 5:
        log("Weekend — skipping")
        return

    if is_square_off(now):
        log("15:15 square-off window")
        close_all_positions(dhan)
        return

    if not in_entry_window(now):
        log(f"Outside entry window (09:30-14:30), time={now.strftime('%H:%M')}")
        return

    log("Fetching universe data ...")
    universe_data = fetch_universe(UNIVERSE, period="60d", interval="1h")
    log(f"  Loaded {len(universe_data)} symbols")

    if len(universe_data) < 5:
        log("Too few symbols loaded, aborting")
        return

    scores = []
    for sym, df in universe_data.items():
        s = compute_score(df)
        if s > -999:
            scores.append((sym, s))
    scores.sort(key=lambda x: x[1], reverse=True)
    top_symbols = [s for s, _ in scores[:MAX_CONCURRENT]]
    log(f"  Top {MAX_CONCURRENT}: {top_symbols}")

    existing = get_positions(dhan)
    log(f"  Open positions: {list(existing.keys())}")

    capital = get_funds(dhan) if not PAPER_TRADE else INIT_CASH
    n_open = len(existing)

    for sym in top_symbols:
        if sym in existing:
            info = existing[sym]
            direction = 1 if info["qty"] > 0 else -1
            df = universe_data.get(sym)
            if df is None:
                continue
            if should_exit(df, PARAMS, direction, info["avg_price"], 1):
                side = "SELL" if direction == 1 else "BUY"
                place_order(dhan, sym, abs(info["qty"]), side)
                log(f"  EXIT {sym} (exit signal)")
                n_open -= 1
            continue

        if n_open >= MAX_CONCURRENT:
            continue

        df = universe_data.get(sym)
        if df is None:
            continue

        signal = compute_signal(df, PARAMS)
        if signal == 0:
            continue

        atr_val = atr(df["High"], df["Low"], df["Close"], 14).iloc[-1]
        price = df["Close"].iloc[-1]
        qty = calc_qty(capital, price, atr_val, MAX_CONCURRENT - n_open)

        if signal == 1:
            place_order(dhan, sym, qty, "BUY")
            log(f"  LONG {sym}  qty={qty}  price~{price:.1f}")
            n_open += 1
        elif signal == -1:
            place_order(dhan, sym, qty, "SELL")
            log(f"  SHORT {sym}  qty={qty}  price~{price:.1f}")
            n_open += 1

    for sym in list(existing.keys()):
        if sym not in top_symbols:
            info = existing[sym]
            df = universe_data.get(sym)
            if df is not None:
                direction = 1 if info["qty"] > 0 else -1
                if should_exit(df, PARAMS, direction, info["avg_price"], 1):
                    side = "SELL" if direction == 1 else "BUY"
                    place_order(dhan, sym, abs(info["qty"]), side)
                    log(f"  EXIT {sym} (dropped from top + exit signal)")

    log("Run complete.")


if __name__ == "__main__":
    main()
