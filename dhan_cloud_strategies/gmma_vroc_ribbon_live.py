"""
GMMA-VROC-RIBBON-WF Live — Dhan Cloud Beta
=============================================
Strategy #53 — Guppy Multiple Moving Average + Volume Rate of Change ribbon rotation
Schedule: RECURRING DAILY at 10:20, 11:20, 12:20, 13:20, 14:20, 15:15 IST
Dependencies: yfinance, pandas, numpy, dhanhq
Env Variables: DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN
"""

import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENTRY_START, ENTRY_CUTOFF, SQUARE_OFF = (9, 30), (14, 30), (15, 15)

STRATEGY_ID = "GMMA-VROC-RIBBON-WF"
MAX_CONCURRENT = 5
INIT_CAPITAL = 500_000
RISK_PER_TRADE = 0.01
TOTAL_FEE_PCT = 0.0012

PARAMS = {
    "gmma_expansion_lookback": 5,
    "gmma_expansion_mult": 1.5,
    "gmma_separation_pct": 0.005,
    "vroc_period": 10,
    "vroc_threshold": 50,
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

# ─── Dhan SDK compat ───────────────────────────────────────────────────────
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


# ─── Time helpers ──────────────────────────────────────────────────────────
def now_ist():
    return dt.datetime.now(tz=IST)

def is_square_off(now):
    return (now.hour, now.minute) >= SQUARE_OFF

def is_entry_window(now):
    t = (now.hour, now.minute)
    return ENTRY_START <= t <= ENTRY_CUTOFF


# ─── Indicator functions ───────────────────────────────────────────────────
def sma(series, period):
    return series.rolling(period, min_periods=period).mean()

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def atr(high, low, close, period=14):
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()

def adx(high, low, close, period=14):
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    atr_val = atr(high, low, close, period)
    plus_di = 100 * ema(plus_dm, period) / atr_val
    minus_di = 100 * ema(minus_dm, period) / atr_val
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return ema(dx, period)

def rsi(close, period=14):
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def gmma_ribbons(close):
    """Compute GMMA short (3,5,8,10,12,15) and long (30,35,40,45,50,60) ribbon EMAs."""
    short_emas = pd.DataFrame({f"s{p}": ema(close, p) for p in [3, 5, 8, 10, 12, 15]})
    long_emas = pd.DataFrame({f"l{p}": ema(close, p) for p in [30, 35, 40, 45, 50, 60]})
    return short_emas, long_emas

def vroc(volume, period=10):
    """Volume Rate of Change, smoothed with SMA(3)."""
    raw = (volume - volume.shift(period)) / volume.shift(period).replace(0, np.nan) * 100
    return sma(raw, 3)


# ─── Signal engine ─────────────────────────────────────────────────────────
def compute_signal(df, params=PARAMS):
    min_bars = max(60, params["vroc_period"] + 10, params["gmma_expansion_lookback"] + 5) + 20
    if df is None or len(df) < min_bars:
        return 0

    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    short_emas, long_emas = gmma_ribbons(c)
    vroc_val = vroc(v, params["vroc_period"])
    adx_val = adx(h, l, c, 14)

    idx = -2  # shifted +1 to avoid look-ahead

    short_width = short_emas.iloc[idx].max() - short_emas.iloc[idx].min()
    short_min = short_emas.iloc[idx].min()
    short_max = short_emas.iloc[idx].max()
    long_min = long_emas.iloc[idx].min()
    long_max = long_emas.iloc[idx].max()

    lb = params["gmma_expansion_lookback"]
    hist_idx = idx - lb
    if abs(hist_idx) >= len(short_emas):
        return 0
    hist_short_width = short_emas.iloc[hist_idx].max() - short_emas.iloc[hist_idx].min()

    latest_vroc = vroc_val.iloc[idx]
    latest_adx = adx_val.iloc[idx]
    close_price = c.iloc[idx]

    if any(np.isnan(x) for x in [short_width, latest_vroc, latest_adx, close_price]):
        return 0
    if latest_adx < params["adx_threshold"]:
        return 0
    if latest_vroc < params["vroc_threshold"]:
        return 0
    if short_width <= hist_short_width * params["gmma_expansion_mult"]:
        return 0

    sep_thresh = params["gmma_separation_pct"] * close_price
    if short_min > long_max and (short_min - long_max) > sep_thresh:
        return 1
    if short_max < long_min and (long_min - short_max) > sep_thresh:
        return -1
    return 0


# ─── Universe screening ───────────────────────────────────────────────────
def screen_universe(data_dict, max_positions=MAX_CONCURRENT):
    scores = {}
    for sym, df in data_dict.items():
        if df is None or len(df) < 30:
            continue
        c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
        mom = (c.iloc[-1] - c.iloc[-4]) / c.iloc[-4] if len(c) >= 4 else 0
        atr_val = atr(h, l, c, 14)
        norm_atr = (atr_val.iloc[-1] / c.iloc[-1]) if c.iloc[-1] > 0 else 0
        vol_sma = sma(v, 20).iloc[-1]
        vol_surge = v.iloc[-1] / vol_sma if vol_sma > 0 else 0
        rsi_val = rsi(c, 14).iloc[-1]
        rsi_dist = abs(rsi_val - 50) / 50 if not np.isnan(rsi_val) else 0
        adx_val = adx(h, l, c, 14).iloc[-1]
        adx_score = adx_val / 100 if not np.isnan(adx_val) else 0
        composite = (0.30 * abs(mom) + 0.25 * norm_atr + 0.20 * min(vol_surge, 5) / 5
                     + 0.15 * rsi_dist + 0.10 * adx_score)
        scores[sym] = composite
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:max_positions]


# ─── Position management ──────────────────────────────────────────────────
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
    risk_amount = capital * RISK_PER_TRADE
    max_position = capital / max(num_positions, 1)
    sl_distance = max(1.5 * atr_value, entry_price * 0.003)
    qty_by_risk = risk_amount / sl_distance
    qty_by_capital = max_position / entry_price
    return max(int(min(qty_by_risk, qty_by_capital)), 1)


def _place_order(dhan, sec_id, exchange, txn, qty, tag):
    try:
        resp = dhan.place_order(
            transaction_type=txn, exchange_segment=exchange,
            product_type=dhan.INTRA, order_type=dhan.MARKET,
            security_id=sec_id, quantity=qty, disclosed_quantity=0,
            price=0, trigger_price=0, after_market_order=False,
            amo_time="OPEN", bo_profit_value=0, bo_stop_loss_Value=0,
            drv_expiry_date=None, drv_options_type=None,
            drv_strike_price=None, tag=tag)
        oid = resp.get("data", {}).get("orderId", resp.get("orderId", "?"))
        print(f"  -> order {oid}")
    except Exception as e:
        print(f"  -> order error: {e}")


def execute_entry(dhan, symbol, signal, df, num_open):
    sec_id, exchange = SYMBOL_MAP.get(symbol, (None, None))
    if not sec_id:
        print(f"  {symbol}: no security ID mapping, skipping")
        return
    price = float(df["Close"].iloc[-1])
    atr_val = float(atr(df["High"], df["Low"], df["Close"], 14).iloc[-1])
    qty = position_size(INIT_CAPITAL, price, atr_val, max(num_open + 1, MAX_CONCURRENT))
    txn = dhan.BUY if signal == 1 else dhan.SELL
    tag_label = "LONG" if signal == 1 else "SHORT"
    print(f"  {symbol}: {tag_label} signal, qty={qty}, price~{price:.2f}, ATR={atr_val:.2f}")
    _place_order(dhan, sec_id, exchange, txn, qty, f"GV_{tag_label[:1]}")


def close_position(dhan, symbol, qty):
    sec_id, exchange = SYMBOL_MAP.get(symbol, (None, None))
    if not sec_id:
        return
    txn = dhan.SELL if qty > 0 else dhan.BUY
    abs_qty = abs(qty)
    print(f"  Closing {symbol}: qty={abs_qty}, side={'SELL' if qty > 0 else 'BUY'}")
    _place_order(dhan, sec_id, exchange, txn, abs_qty, "GV_X")


def close_all_positions(dhan):
    print("15:15 IST square-off: closing all positions")
    positions = get_current_positions(dhan)
    for sym, qty in positions.items():
        close_position(dhan, sym, qty)
    if not positions:
        print("  No open positions to close.")


def check_exit(dhan, symbol, df, qty):
    if df is None or len(df) < 20:
        return
    signal = compute_signal(df, PARAMS)
    if (qty > 0 and signal == -1) or (qty < 0 and signal == 1):
        print(f"  {symbol}: opposite signal, closing position")
        close_position(dhan, symbol, qty)


# ─── Data fetching ─────────────────────────────────────────────────────────
def fetch_universe_data(symbols, period="60d", interval="1h"):
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if len(df) > 50:
                data[sym] = df
        except Exception:
            pass
    return data


# ─── Main ──────────────────────────────────────────────────────────────────
def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Dhan Cloud Env Variables")

    dhan = make_client(client_id, access_token)
    now = now_ist()
    print(f"\n[{STRATEGY_ID}] Run at {now.strftime('%Y-%m-%d %H:%M:%S')} IST")

    if now.weekday() >= 5:
        print("Weekend — no trading.")
        return

    if is_square_off(now):
        close_all_positions(dhan)
        return

    if not is_entry_window(now):
        print(f"Outside entry window ({ENTRY_START}-{ENTRY_CUTOFF}). Checking exits only.")
        existing = get_current_positions(dhan)
        if existing:
            data = fetch_universe_data(list(existing.keys()))
            for sym, qty in existing.items():
                check_exit(dhan, sym, data.get(sym), qty)
        return

    print("Fetching universe data...")
    data = fetch_universe_data(UNIVERSE)
    print(f"  Got data for {len(data)} symbols")

    print("Screening universe...")
    ranked = screen_universe(data)
    top_symbols = [s for s, _ in ranked]
    print(f"  Top {len(top_symbols)}: {', '.join(s.replace('.NS','') for s in top_symbols)}")

    existing = get_current_positions(dhan)
    num_open = len(existing)
    print(f"  Open positions: {num_open}")

    for sym in top_symbols:
        if sym in existing:
            check_exit(dhan, sym, data.get(sym), existing[sym])
            continue
        if num_open >= MAX_CONCURRENT:
            print(f"  Max concurrent ({MAX_CONCURRENT}) reached, skipping new entries")
            break
        signal = compute_signal(data.get(sym), PARAMS)
        if signal != 0:
            execute_entry(dhan, sym, signal, data[sym], num_open)
            num_open += 1
        else:
            print(f"  {sym}: no signal")

    for sym, qty in existing.items():
        if sym not in top_symbols:
            check_exit(dhan, sym, data.get(sym), qty)

    print(f"[{STRATEGY_ID}] Run complete.")


if __name__ == "__main__":
    main()
