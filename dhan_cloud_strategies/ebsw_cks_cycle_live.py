#!/usr/bin/env python3
"""
EBSW-CKS-CYCLE-WF  —  Strategy #56  (LIVE / Dhan Cloud Beta)
Ehlers Even Better Sinewave + Chande Kroll Stop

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
    "ebsw_hp_period": 40,
    "cks_atr_period": 10,
    "cks_atr_mult": 1.5,
    "cks_stop_period": 9,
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


# ── Time helpers ──────────────────────────────────────────────────────
def now_ist():
    return dt.datetime.now(tz=IST)


def is_square_off(now):
    return (now.hour > 15) or (now.hour == 15 and now.minute >= 15)


def is_entry_window(now):
    t = now.hour * 60 + now.minute
    return 9 * 60 + 30 <= t <= 14 * 60 + 30


# ── Indicators (inline, no external TA libs) ──────────────────────────
def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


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


def ehlers_even_better_sinewave(close, hp_period=40):
    n = len(close)
    cl = close.values.astype(float)

    hp = np.zeros(n)
    filt = np.zeros(n)
    sine = np.zeros(n)
    leadsine = np.zeros(n)

    alpha1 = (1 - np.sin(2 * np.pi / hp_period)) / np.cos(2 * np.pi / hp_period)

    for i in range(2, n):
        hp[i] = 0.5 * (1 + alpha1) * (cl[i] - cl[i - 1]) + alpha1 * hp[i - 1]

    a1 = np.exp(-np.sqrt(2) * np.pi / 10)
    b1 = 2 * a1 * np.cos(np.sqrt(2) * np.pi / 10)
    c2 = b1
    c3 = -(a1 * a1)
    c1 = 1 - c2 - c3

    for i in range(2, n):
        filt[i] = c1 * (hp[i] + hp[i - 1]) / 2 + c2 * filt[i - 1] + c3 * filt[i - 2]

    dc_period = np.full(n, 20.0)

    for i in range(50, n):
        corr_max = 0.0
        best_period = 20.0

        for period_test in range(10, 49):
            sx = 0.0
            sy = 0.0
            sxx = 0.0
            syy = 0.0
            sxy = 0.0
            for k in range(period_test):
                if i - k < 0 or i - k - period_test < 0:
                    break
                x = filt[i - k]
                y = filt[i - k - period_test]
                sx += x
                sy += y
                sxx += x * x
                syy += y * y
                sxy += x * y
            denom_x = period_test * sxx - sx * sx
            denom_y = period_test * syy - sy * sy
            if denom_x > 0 and denom_y > 0:
                corr = (period_test * sxy - sx * sy) / np.sqrt(denom_x * denom_y)
            else:
                corr = 0.0

            cosine_part = np.cos(2 * np.pi * period_test / 48)
            sq_corr = corr * (0.5 + 0.5 * cosine_part)

            if sq_corr > corr_max:
                corr_max = sq_corr
                best_period = float(period_test)

        dc_period[i] = 0.2 * best_period + 0.8 * dc_period[i - 1]

        dom = max(dc_period[i], 6.0)
        sine[i] = np.sin(2 * np.pi / dom)
        leadsine[i] = np.sin(2 * np.pi / dom + np.pi / 4)

    return (
        pd.Series(sine, index=close.index),
        pd.Series(leadsine, index=close.index),
    )


def chande_kroll_stop(high, low, close, atr_period=10, atr_mult=1.5, stop_period=9):
    atr_val = atr(high, low, close, atr_period)
    hh = high.rolling(atr_period, min_periods=1).max()
    ll = low.rolling(atr_period, min_periods=1).min()
    first_high_stop = hh - atr_mult * atr_val
    first_low_stop = ll + atr_mult * atr_val
    stop_high = first_high_stop.rolling(stop_period, min_periods=1).max()
    stop_low = first_low_stop.rolling(stop_period, min_periods=1).min()
    return stop_high, stop_low


# ── Screening ─────────────────────────────────────────────────────────
def compute_composite_score(df):
    c = df["Close"]
    v = df["Volume"]
    h = df["High"]
    l = df["Low"]

    mom = c.pct_change(3).iloc[-1] if len(c) > 3 else 0
    atr_val = atr(h, l, c, 14)
    vol_norm = (atr_val / c).iloc[-1] if len(c) > 14 else 0
    v_sma = v.rolling(20).mean()
    vol_surge = (v / v_sma).iloc[-1] if len(v) > 20 else 1
    rsi_dist = abs(rsi(c, 14).iloc[-1] - 50) / 50 if len(c) > 14 else 0
    adx_val = adx(h, l, c, 14).iloc[-1] if len(c) > 14 else 0

    return 0.30 * mom + 0.25 * vol_norm + 0.20 * vol_surge + 0.15 * rsi_dist + 0.10 * (adx_val / 100)


# ── Signal engine ─────────────────────────────────────────────────────
def compute_signal(df):
    c = df["Close"]
    h = df["High"]
    l = df["Low"]

    if len(df) < 60:
        return 0

    sine, leadsine = ehlers_even_better_sinewave(c, PARAMS["ebsw_hp_period"])
    stop_high, stop_low = chande_kroll_stop(
        h, l, c,
        PARAMS["cks_atr_period"], PARAMS["cks_atr_mult"], PARAMS["cks_stop_period"],
    )
    adx_val = adx(h, l, c, 14)

    sine_prev = sine.iloc[-2]
    lead_prev = leadsine.iloc[-2]
    sine_cur = sine.iloc[-1]
    lead_cur = leadsine.iloc[-1]

    cross_up = (sine_prev <= lead_prev) and (sine_cur > lead_cur)
    cross_down = (sine_prev >= lead_prev) and (sine_cur < lead_cur)

    price = c.iloc[-1]
    sh = stop_high.iloc[-1]
    sl_val = stop_low.iloc[-1]
    adx_ok = adx_val.iloc[-1] > PARAMS["adx_threshold"]

    if cross_up and price > sh and adx_ok:
        return 1
    if cross_down and price < sl_val and adx_ok:
        return -1
    return 0


# ── Position helpers ──────────────────────────────────────────────────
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


def position_size(capital, entry_price, atr_value, num_positions):
    risk_per_trade = RISK_PCT * capital
    max_position = capital / max(num_positions, 1)
    sl_distance = max(1.5 * atr_value, entry_price * 0.003)
    qty_by_risk = risk_per_trade / sl_distance
    qty_by_capital = max_position / entry_price
    return max(1, int(min(qty_by_risk, qty_by_capital)))


def fetch_universe_data(symbols, period="60d", interval="1h"):
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df.empty or len(df) < 60:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df.dropna(subset=["Close", "Volume"], inplace=True)
            if len(df) >= 60:
                data[sym] = df
        except Exception:
            continue
    return data


def screen_universe(all_data):
    scores = []
    for sym, df in all_data.items():
        try:
            sc = compute_composite_score(df)
            if not (np.isnan(sc) or np.isinf(sc)):
                scores.append((sym, sc))
        except Exception:
            continue
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores


def place_order(dhan, symbol, qty, direction, paper=True):
    if symbol not in SYMBOL_MAP:
        print(f"  [SKIP] {symbol} not in SYMBOL_MAP")
        return
    sec_id, exchange = SYMBOL_MAP[symbol]
    side = "BUY" if (direction == 1 and qty > 0) or (direction == -1 and qty < 0) else "SELL"
    abs_qty = abs(qty)

    tag = "[PAPER]" if paper else "[LIVE]"
    print(f"  {tag} {side} {abs_qty} x {symbol} (sec={sec_id}, exch={exchange})")

    if paper:
        return

    try:
        from dhanhq import orderupdate as ou
        resp = dhan.place_order(
            security_id=sec_id,
            exchange_segment=exchange,
            transaction_type=ou.BUY if side == "BUY" else ou.SELL,
            quantity=abs_qty,
            order_type=ou.MARKET,
            product_type=ou.INTRA,
            price=0,
        )
        print(f"    -> {resp}")
    except Exception:
        try:
            resp = dhan.place_order(
                security_id=sec_id,
                exchange_segment=exchange,
                transaction_type=side,
                quantity=abs_qty,
                order_type="MARKET",
                product_type="INTRA",
                price=0,
            )
            print(f"    -> {resp}")
        except Exception as e2:
            print(f"    [ERROR] order failed: {e2}")


def close_all_positions(dhan, paper=True):
    positions = get_current_positions(dhan)
    if not positions:
        print("  No open positions to close.")
        return
    for sym, qty in positions.items():
        direction = -1 if qty > 0 else 1
        place_order(dhan, sym, qty, direction, paper=paper)
    print(f"  Closed {len(positions)} positions at square-off.")


# ── Main ──────────────────────────────────────────────────────────────
def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN")

    dhan = make_client(client_id, access_token)
    now = now_ist()
    print(f"[EBSW-CKS-CYCLE] {now.strftime('%Y-%m-%d %H:%M:%S')} IST")

    if is_square_off(now):
        print("  Square-off window — closing all positions")
        close_all_positions(dhan, paper=PAPER_TRADE)
        return

    if not is_entry_window(now):
        print("  Outside entry window (09:30-14:30). Skipping.")
        return

    print("  Fetching universe data ...")
    all_data = fetch_universe_data(UNIVERSE, period="60d", interval="1h")
    print(f"  Loaded {len(all_data)} symbols")

    if len(all_data) < 10:
        print("  ERROR: fewer than 10 symbols loaded. Skipping.")
        return

    ranked = screen_universe(all_data)
    top_symbols = ranked[:MAX_CONCURRENT]
    print(f"  Top {len(top_symbols)}: {[s for s, _ in top_symbols]}")

    existing = get_current_positions(dhan)
    print(f"  Current positions: {existing}")

    funds_resp = dhan.get_fund_limits()
    available = INIT_CASH
    if isinstance(funds_resp, dict) and funds_resp.get("data"):
        for f in funds_resp["data"]:
            if f.get("availabelBalance"):
                try:
                    available = float(f["availabelBalance"])
                except (ValueError, TypeError):
                    pass
                break
    print(f"  Available capital: {available:,.0f}")

    for sym, score in top_symbols:
        if sym in existing:
            print(f"  [{sym}] Already in position ({existing[sym]} qty)")
            continue

        df = all_data.get(sym)
        if df is None or len(df) < 60:
            continue

        signal = compute_signal(df)
        if signal == 0:
            continue

        atr_val = atr(df["High"], df["Low"], df["Close"], 14).iloc[-1]
        price = df["Close"].iloc[-1]
        qty = position_size(available, price, atr_val, MAX_CONCURRENT)
        direction_str = "LONG" if signal == 1 else "SHORT"
        print(f"  [{sym}] Signal={direction_str}, Score={score:.4f}, Qty={qty}, Price={price:.2f}")
        place_order(dhan, sym, qty, signal, paper=PAPER_TRADE)

    for sym, qty in existing.items():
        if sym not in [s for s, _ in top_symbols]:
            df = all_data.get(sym)
            if df is not None and len(df) >= 60:
                signal = compute_signal(df)
                if (qty > 0 and signal == -1) or (qty < 0 and signal == 1):
                    print(f"  [{sym}] Exit signal — closing position")
                    place_order(dhan, sym, qty, -1 if qty > 0 else 1, paper=PAPER_TRADE)

    print("  Done.")


if __name__ == "__main__":
    main()
