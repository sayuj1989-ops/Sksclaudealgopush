"""
MESA-MAMA-FAMA-HT-WF — MESA Adaptive Moving Average + Hilbert Transform Trend
Live trading file for Dhan Cloud Beta (strategy #44)

Dhan Cloud Beta setup:
  Dependencies: yfinance, pandas, numpy, dhanhq
  Env Variables: DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN
  Schedule: RECURRING DAILY at 10:20, 11:20, 12:20, 13:20, 14:20, 15:15 IST
"""

import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf

# ─── dhanhq v1 / v2 compatibility ────────────────────────────────────────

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


# ─── IST helpers ──────────────────────────────────────────────────────────

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENTRY_START = (9, 30)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF = (15, 15)


def now_ist():
    return dt.datetime.now(tz=IST)


def is_square_off(now):
    return (now.hour, now.minute) >= SQUARE_OFF


def is_entry_window(now):
    return ENTRY_START <= (now.hour, now.minute) <= ENTRY_CUTOFF


# ─── Symbol Map (30-stock universe) ──────────────────────────────────────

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

UNIVERSE = list(SYMBOL_MAP.keys())

# ─── Frozen Parameters (from backtest walk-forward) ──────────────────────

FAST_LIMIT = 0.5
SLOW_LIMIT = 0.05
SPREAD_PCT = 0.002
DC_TREND_THRESH = 20
CONFIRM_BARS = 3
ADX_THRESHOLD = 20
ATR_TRAIL_MULT = 1.5
ATR_PROFIT_MULT = 2.5
MAX_CONCURRENT = 5
CAPITAL = 500_000
RISK_PCT = 0.01
STRATEGY_TAG = "MESA-MAMA-FAMA"

# ─── Indicator Functions (inline, no external TA libs) ───────────────────


def _sma(s, p):
    return s.rolling(p, min_periods=p).mean()


def _ema(s, p):
    return s.ewm(span=p, adjust=False).mean()


def _atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def _adx(high, low, close, period=14):
    pdm = high.diff()
    mdm = -low.diff()
    pdm = pdm.where((pdm > mdm) & (pdm > 0), 0.0)
    mdm = mdm.where((mdm > pdm) & (mdm > 0), 0.0)
    a = _atr(high, low, close, period).replace(0, np.nan)
    pdi = 100 * _ema(pdm, period) / a
    mdi = 100 * _ema(mdm, period) / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return _ema(dx, period)


def _rsi(close, period=14):
    d = close.diff()
    g = d.where(d > 0, 0.0)
    l = (-d).where(d < 0, 0.0)
    rs = _ema(g, period) / _ema(l, period).replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def mesa_mama_fama(close, fast_limit, slow_limit):
    """Ehlers MESA Adaptive Moving Average with Hilbert Transform."""
    n = len(close)
    vals = close.values.astype(float)

    mama_out = np.full(n, np.nan)
    fama_out = np.full(n, np.nan)
    period_out = np.full(n, np.nan)

    smooth = np.zeros(n)
    detrend = np.zeros(n)
    I1 = np.zeros(n)
    Q1 = np.zeros(n)
    jI = np.zeros(n)
    jQ = np.zeros(n)
    I2 = np.zeros(n)
    Q2 = np.zeros(n)
    Re = np.zeros(n)
    Im = np.zeros(n)
    per = np.zeros(n)
    sm_per = np.zeros(n)
    ph = np.zeros(n)

    HT_A = 0.0962
    HT_B = 0.5769

    for i in range(n):
        if i < 6:
            v = vals[i] if not np.isnan(vals[i]) else 0.0
            smooth[i] = v
            mama_out[i] = v if not np.isnan(vals[i]) else np.nan
            fama_out[i] = v if not np.isnan(vals[i]) else np.nan
            per[i] = 6.0
            sm_per[i] = 6.0
            continue

        if np.isnan(vals[i]):
            mama_out[i] = mama_out[i - 1]
            fama_out[i] = fama_out[i - 1]
            per[i] = per[i - 1]
            sm_per[i] = sm_per[i - 1]
            continue

        smooth[i] = (4 * vals[i] + 3 * vals[i - 1] + 2 * vals[i - 2] + vals[i - 3]) / 10.0
        adj = 0.075 * per[i - 1] + 0.54

        detrend[i] = (HT_A * smooth[i] + HT_B * smooth[i - 2]
                       - HT_B * smooth[i - 4] - HT_A * smooth[i - 6]) * adj

        Q1[i] = (HT_A * detrend[i] + HT_B * detrend[i - 2]
                  - HT_B * detrend[i - 4] - HT_A * detrend[i - 6]) * adj
        I1[i] = detrend[i - 3]

        jI[i] = (HT_A * I1[i] + HT_B * I1[i - 2]
                  - HT_B * I1[i - 4] - HT_A * I1[i - 6]) * adj
        jQ[i] = (HT_A * Q1[i] + HT_B * Q1[i - 2]
                  - HT_B * Q1[i - 4] - HT_A * Q1[i - 6]) * adj

        I2[i] = I1[i] - jQ[i]
        Q2[i] = Q1[i] + jI[i]
        I2[i] = 0.2 * I2[i] + 0.8 * I2[i - 1]
        Q2[i] = 0.2 * Q2[i] + 0.8 * Q2[i - 1]

        Re[i] = I2[i] * I2[i - 1] + Q2[i] * Q2[i - 1]
        Im[i] = I2[i] * Q2[i - 1] - Q2[i] * I2[i - 1]
        Re[i] = 0.2 * Re[i] + 0.8 * Re[i - 1]
        Im[i] = 0.2 * Im[i] + 0.8 * Im[i - 1]

        if Im[i] != 0.0 and Re[i] != 0.0:
            per[i] = 2.0 * np.pi / abs(np.arctan(Im[i] / Re[i]))
        else:
            per[i] = per[i - 1]

        if per[i] > 1.5 * per[i - 1]:
            per[i] = 1.5 * per[i - 1]
        if per[i] < 0.67 * per[i - 1]:
            per[i] = 0.67 * per[i - 1]
        per[i] = max(min(per[i], 50.0), 6.0)

        sm_per[i] = 0.33 * per[i] + 0.67 * sm_per[i - 1]

        if I1[i] != 0.0:
            ph[i] = np.degrees(np.arctan(Q1[i] / I1[i]))
        else:
            ph[i] = ph[i - 1]

        delta_phase = ph[i - 1] - ph[i]
        if delta_phase < 1.0:
            delta_phase = 1.0

        alpha = fast_limit / delta_phase
        alpha = max(min(alpha, fast_limit), slow_limit)

        mama_out[i] = alpha * vals[i] + (1.0 - alpha) * mama_out[i - 1]
        fama_out[i] = 0.5 * alpha * mama_out[i] + (1.0 - 0.5 * alpha) * fama_out[i - 1]
        period_out[i] = sm_per[i]

    return (
        pd.Series(mama_out, index=close.index),
        pd.Series(fama_out, index=close.index),
        pd.Series(period_out, index=close.index),
    )


# ─── Signal Engine ────────────────────────────────────────────────────────


def compute_signal(close, high, low, volume):
    """Returns (+1, atr) for long, (-1, atr) for short, (0, atr) for no signal."""
    min_bars = 60
    if len(close) < min_bars:
        return 0, 0.0

    mama, fama, dc_period = mesa_mama_fama(close, FAST_LIMIT, SLOW_LIMIT)
    adx_val = _adx(high, low, close, 14)
    atr_val = _atr(high, low, close, 14)

    prev = -2

    spread = abs(mama.iloc[prev] - fama.iloc[prev])
    min_spread = close.iloc[prev] * SPREAD_PCT

    mama_above_now = mama.iloc[prev] > fama.iloc[prev]
    mama_above_prev = mama.iloc[prev - 1] > fama.iloc[prev - 1]
    mama_below_now = mama.iloc[prev] < fama.iloc[prev]
    mama_below_prev = mama.iloc[prev - 1] < fama.iloc[prev - 1]

    mama_cross_up = mama_above_now and not mama_above_prev
    mama_cross_dn = mama_below_now and not mama_below_prev

    streak_ok_long = True
    streak_ok_short = True
    for j in range(CONFIRM_BARS):
        idx = prev - j
        if idx < -len(mama):
            streak_ok_long = False
            streak_ok_short = False
            break
        if mama.iloc[idx] <= fama.iloc[idx]:
            streak_ok_long = False
        if mama.iloc[idx] >= fama.iloc[idx]:
            streak_ok_short = False

    spread_ok = spread > min_spread
    trending = dc_period.iloc[prev] > DC_TREND_THRESH
    adx_ok = adx_val.iloc[prev] > ADX_THRESHOLD
    current_atr = atr_val.iloc[-1] if not np.isnan(atr_val.iloc[-1]) else 0.0

    long_sig = (mama_cross_up or streak_ok_long) and spread_ok and trending and adx_ok
    short_sig = (mama_cross_dn or streak_ok_short) and spread_ok and trending and adx_ok

    if long_sig:
        return 1, current_atr
    if short_sig:
        return -1, current_atr
    return 0, current_atr


# ─── Screening / Rotation ────────────────────────────────────────────────


def screen_universe(universe_data):
    scores = {}
    for sym, df in universe_data.items():
        if len(df) < 30:
            continue
        c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
        mom = c.pct_change(3).iloc[-1]
        atr_n = (_atr(h, l, c, 14) / c).iloc[-1]
        vol_s = (v / _sma(v, 20)).iloc[-1] if _sma(v, 20).iloc[-1] > 0 else 0
        rsi_d = abs(_rsi(c, 14).iloc[-1] - 50)
        adx_v = _adx(h, l, c, 14).iloc[-1]

        if any(np.isnan(x) for x in [mom, atr_n, vol_s, rsi_d, adx_v]):
            continue
        scores[sym] = 0.30 * mom + 0.25 * atr_n + 0.20 * vol_s + 0.15 * rsi_d + 0.10 * adx_v

    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return ranked


# ─── Position Management ─────────────────────────────────────────────────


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


def calc_qty(entry_price, atr_val, num_open):
    risk = RISK_PCT * CAPITAL
    max_pos = CAPITAL / MAX_CONCURRENT
    sl_dist = max(ATR_TRAIL_MULT * atr_val, entry_price * 0.003)
    qty_risk = risk / sl_dist
    qty_cap = max_pos / entry_price
    return max(int(min(qty_risk, qty_cap)), 1)


def place_order(dhan, sym, qty, side):
    sec_id, exchange = SYMBOL_MAP[sym]
    txn = dhan.BUY if side == "BUY" else dhan.SELL
    tag = sym.replace(".NS", "")
    try:
        resp = dhan.place_order(
            security_id=sec_id,
            exchange_segment=exchange,
            transaction_type=txn,
            quantity=qty,
            order_type=dhan.MARKET,
            product_type=dhan.INTRA,
            price=0,
            tag=f"{STRATEGY_TAG}_{tag}"[:20],
        )
        status = resp.get("status", "unknown")
        oid = resp.get("data", {}).get("orderId", "?") if isinstance(resp.get("data"), dict) else "?"
        print(f"  ORDER {side} {qty} {sym} -> {status} (id={oid})")
        return resp
    except Exception as e:
        print(f"  ORDER ERROR {side} {sym}: {e}")
        return None


def close_all_positions(dhan):
    positions = get_current_positions(dhan)
    if not positions:
        print("  No open positions to close.")
        return
    for sym, net_qty in positions.items():
        side = "SELL" if net_qty > 0 else "BUY"
        place_order(dhan, sym, abs(net_qty), side)
    print(f"  Closed {len(positions)} position(s) at square-off.")


def fetch_universe_data(symbols, period="60d", interval="1h"):
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df is not None and len(df) > 30:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                data[sym] = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        except Exception:
            pass
    return data


# ─── Main ─────────────────────────────────────────────────────────────────


def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Dhan Cloud Env Variables")

    dhan = make_client(client_id, access_token)
    now = now_ist()
    print(f"\n[{STRATEGY_TAG}] {now.strftime('%Y-%m-%d %H:%M IST')}")

    if now.weekday() >= 5:
        print("  Weekend — skip.")
        return

    if is_square_off(now):
        print("  Square-off window — closing all positions.")
        close_all_positions(dhan)
        return

    if not is_entry_window(now):
        print("  Outside entry window — skip.")
        return

    print("  Fetching universe data...")
    universe_data = fetch_universe_data(UNIVERSE, period="60d", interval="1h")
    print(f"  Loaded {len(universe_data)} symbols")

    if len(universe_data) < 5:
        print("  Too few symbols loaded — skip.")
        return

    ranked = screen_universe(universe_data)
    top_symbols = [s for s, _ in ranked[:MAX_CONCURRENT]]
    print(f"  Top {MAX_CONCURRENT}: {', '.join(s.replace('.NS','') for s in top_symbols)}")

    existing = get_current_positions(dhan)
    num_open = len(existing)
    print(f"  Open positions: {num_open}")

    for sym in top_symbols:
        if sym in existing:
            df = universe_data.get(sym)
            if df is not None:
                sig, atr_val = compute_signal(
                    df["Close"], df["High"], df["Low"], df["Volume"]
                )
                net = existing[sym]
                if (net > 0 and sig == -1) or (net < 0 and sig == 1):
                    side = "SELL" if net > 0 else "BUY"
                    print(f"  Exit signal for {sym}")
                    place_order(dhan, sym, abs(net), side)
                    num_open -= 1
            continue

        if num_open >= MAX_CONCURRENT:
            continue

        df = universe_data.get(sym)
        if df is None:
            continue

        sig, atr_val = compute_signal(
            df["Close"], df["High"], df["Low"], df["Volume"]
        )

        if sig == 0:
            continue

        entry_price = float(df["Close"].iloc[-1])
        qty = calc_qty(entry_price, atr_val, num_open)
        side = "BUY" if sig == 1 else "SELL"
        print(f"  Signal {sig:+d} for {sym} (ATR={atr_val:.2f}, qty={qty})")
        place_order(dhan, sym, qty, side)
        num_open += 1

    for sym in list(existing.keys()):
        if sym not in top_symbols:
            df = universe_data.get(sym)
            if df is not None:
                sig, _ = compute_signal(
                    df["Close"], df["High"], df["Low"], df["Volume"]
                )
                net = existing[sym]
                if (net > 0 and sig == -1) or (net < 0 and sig == 1):
                    side = "SELL" if net > 0 else "BUY"
                    print(f"  Exit held position {sym}")
                    place_order(dhan, sym, abs(net), side)

    print(f"  [{STRATEGY_TAG}] Run complete.\n")


main()
