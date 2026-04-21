"""UO + Klinger Volume Oscillator Hourly Rotator Live | UO-KVO-CYCLE-WF | AC
Schedule: 10:20,11:20,12:20,13:20,14:20,15:15 IST | Deps: yfinance,pandas,numpy,dhanhq
Env: DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN"""

import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

PARAMS = dict(
    uo_short=7, uo_medium=14, uo_long=28,
    uo_oversold=30, kvo_short_ema=34, kvo_signal=13,
)

MAX_CONCURRENT = 5
RISK_PER_TRADE = 0.01
ATR_TRAIL_MULT = 1.5
ATR_TARGET_MULT = 2.5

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

# ── Dhan Client ────────────────────────────────────────────
try:
    from dhanhq import DhanContext, dhanhq
    _V2 = True
except ImportError:
    from dhanhq import dhanhq
    DhanContext = None
    _V2 = False

def make_client(cid, token):
    if _V2 and DhanContext:
        try:
            return dhanhq(DhanContext(cid, token))
        except TypeError:
            return dhanhq(DhanContext(client_id=cid, access_token=token))
    return dhanhq(cid, token)


# ── Inline Indicators ─────────────────────────────────────
def _ema(s, p):
    return s.ewm(span=p, adjust=False).mean()

def _sma(s, p):
    return s.rolling(p, min_periods=p).mean()

def _atr(h, l, c, p=14):
    tr = pd.concat(
        [h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(p, min_periods=p).mean()

def _rsi(c, p=14):
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
    lo = (-d).clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
    return 100 - 100 / (1 + g / lo.replace(0, 1e-10))

def _adx(h, l, c, p=14):
    plus_dm = h.diff().clip(lower=0)
    minus_dm = (-l.diff()).clip(lower=0)
    mask = plus_dm > minus_dm
    plus_dm = plus_dm.where(mask, 0.0)
    minus_dm = minus_dm.where(~mask, 0.0)
    tr = pd.concat(
        [h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1
    ).max(axis=1)
    atr_s = tr.ewm(alpha=1 / p, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / p, adjust=False).mean() / atr_s.replace(0, 1e-10)
    mdi = 100 * minus_dm.ewm(alpha=1 / p, adjust=False).mean() / atr_s.replace(0, 1e-10)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, 1e-10)
    return dx.ewm(alpha=1 / p, adjust=False).mean().fillna(0)

def _ultimate_oscillator(high, low, close, p1=7, p2=14, p3=28):
    pc = close.shift(1)
    bp = (close - pd.concat([low, pc], axis=1).min(axis=1)).fillna(0)
    tr = (pd.concat([high, pc], axis=1).max(axis=1) - pd.concat([low, pc], axis=1).min(axis=1)).replace(0, 1e-10).fillna(1e-10)
    def _avg(n): return bp.rolling(n, min_periods=n).sum() / tr.rolling(n, min_periods=n).sum().replace(0, 1e-10)
    return 100.0 * (4 * _avg(p1) + 2 * _avg(p2) + _avg(p3)) / 7.0

def _kvo(high, low, close, volume, short_ema=34, long_ema=55, sig_p=13):
    hlc = high + low + close
    trend = np.sign(hlc - hlc.shift(1)).fillna(0).replace(0, 1)
    dm = (high - low).replace(0, 1e-10)
    dm_a, tr_a = dm.values, trend.values
    cm_a = np.empty(len(close)); cm_a[0] = dm_a[0]
    for i in range(1, len(cm_a)):
        cm_a[i] = (cm_a[i-1] + dm_a[i]) if tr_a[i] == tr_a[i-1] else (dm_a[i-1] + dm_a[i])
    cm = pd.Series(cm_a, index=close.index).replace(0, 1e-10)
    vf = (volume * (2.0 * dm / cm - 1.0).abs() * trend * 100.0).replace([np.inf, -np.inf], 0).fillna(0)
    kvo = _ema(vf, short_ema) - _ema(vf, long_ema)
    return kvo, _ema(kvo, sig_p)


# ── Signal ─────────────────────────────────────────────────
def get_signal(c, h, l, v):
    p1 = PARAMS["uo_short"]
    p2 = PARAMS["uo_medium"]
    p3 = PARAMS["uo_long"]
    uo_os = PARAMS["uo_oversold"]
    ks = PARAMS["kvo_short_ema"]
    ksg = PARAMS["kvo_signal"]
    min_bars = p3 + 10

    if len(c) < min_bars:
        return 0

    uo_v = _ultimate_oscillator(h, l, c, p1, p2, p3)
    kvo_v, kvo_sig = _kvo(h, l, c, v, ks, 55, ksg)
    adx_v = _adx(h, l, c, 14)

    uo_ob = 100 - uo_os
    prev_uo = uo_v.iloc[-2]
    prev2_uo = uo_v.iloc[-3]
    prev_kvo_diff = kvo_v.iloc[-2] - kvo_sig.iloc[-2]
    prev_adx = adx_v.iloc[-2]

    if prev_adx <= 20:
        return 0

    cross_up_uo = prev_uo > uo_os and prev2_uo <= uo_os
    cross_dn_uo = prev_uo < uo_ob and prev2_uo >= uo_ob

    if cross_up_uo and prev_kvo_diff > 0:
        return 1
    if cross_dn_uo and prev_kvo_diff < 0:
        return -1

    return 0

def check_uo_kvo_exit(c, h, l, v, direction):
    p1 = PARAMS["uo_short"]
    p2 = PARAMS["uo_medium"]
    p3 = PARAMS["uo_long"]
    ks = PARAMS["kvo_short_ema"]
    ksg = PARAMS["kvo_signal"]

    uo_v = _ultimate_oscillator(h, l, c, p1, p2, p3)
    kvo_v, kvo_sig = _kvo(h, l, c, v, ks, 55, ksg)

    prev_uo = uo_v.iloc[-2]
    prev_kvo_diff = kvo_v.iloc[-2] - kvo_sig.iloc[-2]
    prev2_kvo_diff = kvo_v.iloc[-3] - kvo_sig.iloc[-3]

    kvo_cross_dn = prev_kvo_diff < 0 and prev2_kvo_diff >= 0
    kvo_cross_up = prev_kvo_diff > 0 and prev2_kvo_diff <= 0

    if direction == 1:
        if kvo_cross_dn or prev_uo > 50:
            return True
    else:
        if kvo_cross_up or prev_uo < 50:
            return True

    return False


# ── Screening ──────────────────────────────────────────────
def screen_universe(data_dict):
    factors = {}
    for sym, df in data_dict.items():
        c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
        if len(c) < 21:
            continue
        factors[sym] = {
            "mom": (c.iloc[-1] - c.iloc[-4]) / max(c.iloc[-4], 0.01),
            "vol": _atr(h, l, c, 14).iloc[-1] / max(c.iloc[-1], 0.01),
            "vsurge": v.iloc[-1] / max(v.rolling(20).mean().iloc[-1], 1),
            "rsi_d": abs(_rsi(c, 14).iloc[-1] - 50),
            "adx": _adx(h, l, c, 14).iloc[-1],
        }

    if not factors:
        return []

    syms = list(factors.keys())
    n = len(syms)

    def rank_values(key):
        vals = [(s, factors[s][key]) for s in syms]
        vals.sort(key=lambda x: x[1], reverse=True)
        return {s: (i + 1) / n for i, (s, _) in enumerate(vals)}

    ranks = {k: rank_values(k) for k in ["mom", "vol", "vsurge", "rsi_d", "adx"]}
    composite = {}
    for s in syms:
        composite[s] = (
            0.30 * ranks["mom"][s] + 0.25 * ranks["vol"][s]
            + 0.20 * ranks["vsurge"][s] + 0.15 * ranks["rsi_d"][s]
            + 0.10 * ranks["adx"][s]
        )

    return sorted(composite.items(), key=lambda x: x[1], reverse=True)[:MAX_CONCURRENT]


# ── Position Management ───────────────────────────────────
def get_positions(dhan):
    pos = dhan.get_positions()
    result = {}
    for p in pos.get("data") or []:
        net = int(p.get("netQty", 0))
        if net == 0:
            continue
        sec_id = str(p.get("securityId", ""))
        avg = float(p.get("averagePrice", 0))
        for sym, (sid, _) in SYMBOL_MAP.items():
            if sid == sec_id:
                result[sym] = (net, avg)
                break
    return result

def position_size(capital, price, atr_val, n_pos):
    risk = RISK_PER_TRADE * capital
    max_pos = capital / max(n_pos, 1)
    sl_dist = max(ATR_TRAIL_MULT * atr_val, price * 0.003)
    qty_risk = risk / max(sl_dist, 0.01)
    qty_cap = max_pos / max(price, 0.01)
    return max(1, int(min(qty_risk, qty_cap)))

def place_order(dhan, sym, direction, qty):
    if sym not in SYMBOL_MAP:
        print(f"  SKIP {sym}: not in SYMBOL_MAP")
        return None
    sec_id, exchange = SYMBOL_MAP[sym]
    txn = dhan.BUY if direction == 1 else dhan.SELL
    try:
        order = dhan.place_order(
            security_id=sec_id, exchange_segment=exchange,
            transaction_type=txn, quantity=qty,
            order_type=dhan.MARKET, product_type=dhan.INTRA, price=0,
        )
        oid = order.get("data", {}).get("orderId", order.get("orderId", "N/A"))
        print(f"  ORDER {'BUY' if direction == 1 else 'SELL'} {qty} "
              f"{sym.replace('.NS', '')} -> {oid}")
        return order
    except Exception as e:
        print(f"  ORDER FAILED {sym}: {e}")
        return None

def close_position(dhan, sym, qty):
    direction = -1 if qty > 0 else 1
    place_order(dhan, sym, direction, abs(qty))

def close_all(dhan):
    positions = get_positions(dhan)
    for sym, (qty, _) in positions.items():
        close_position(dhan, sym, qty)
    print(f"  Closed {len(positions)} positions")


# ── Exit Logic ─────────────────────────────────────────────
def check_exit(dhan, sym, df, qty, avg_price):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    current = c.iloc[-1]
    atr_v = _atr(h, l, c, 14).iloc[-1]
    direction = 1 if qty > 0 else -1

    sl_dist = ATR_TRAIL_MULT * atr_v
    if direction == 1:
        peak = h.iloc[-10:].max()
        if current < peak - sl_dist:
            close_position(dhan, sym, qty)
            print(f"  EXIT {sym.replace('.NS','')}: trailing stop "
                  f"(peak={peak:.1f} stop={peak - sl_dist:.1f} now={current:.1f})")
            return True
    else:
        trough = l.iloc[-10:].min()
        if current > trough + sl_dist:
            close_position(dhan, sym, qty)
            print(f"  EXIT {sym.replace('.NS','')}: trailing stop")
            return True

    tp_dist = ATR_TARGET_MULT * atr_v
    hit_tp = (direction == 1 and current >= avg_price + tp_dist) or \
             (direction == -1 and current <= avg_price - tp_dist)
    if hit_tp:
        close_position(dhan, sym, qty)
        print(f"  EXIT {sym.replace('.NS','')}: profit target")
        return True
    if check_uo_kvo_exit(c, h, l, v, direction):
        close_position(dhan, sym, qty)
        print(f"  EXIT {sym.replace('.NS','')}: UO/KVO reversal")
        return True
    return False

# ── Main ───────────────────────────────────────────────────
def main():
    cid = globals().get("DHAN_CLIENT_ID", "")
    token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not cid or not token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN")

    dhan = make_client(cid, token)
    now = dt.datetime.now(tz=IST)
    print(f"UO+KVO Rotator | {now.strftime('%Y-%m-%d %H:%M IST')}")

    if now.hour >= 15 and now.minute >= 15:
        print("Square-off time")
        close_all(dhan)
        return

    if now.hour < 9 or (now.hour == 9 and now.minute < 30):
        print("Market not open yet")
        return

    after_cutoff = now.hour >= 14 and now.minute >= 30

    print("Fetching universe data...")
    syms = list(SYMBOL_MAP.keys())
    raw = yf.download(syms, period="60d", interval="1h",
                      group_by="ticker", progress=False)
    data_dict = {}
    for sym in syms:
        try:
            df = raw[sym][["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(df) > 50:
                data_dict[sym] = df
        except (KeyError, TypeError):
            continue
    print(f"  Data for {len(data_dict)}/{len(syms)} symbols")

    top = screen_universe(data_dict)
    top_syms = [s for s, _ in top]
    print(f"Top {MAX_CONCURRENT}: {', '.join(s.replace('.NS','') for s in top_syms)}")

    positions = get_positions(dhan)
    print(f"Open positions: {len(positions)}")

    funds = dhan.get_fund_limits()
    available = 500_000
    try:
        fund_data = funds.get("data", {})
        if isinstance(fund_data, dict):
            available = float(fund_data.get("availabelBalance",
                            fund_data.get("availableBalance", 500_000)))
        elif isinstance(fund_data, list) and fund_data:
            available = float(fund_data[0].get("availabelBalance", 500_000))
    except (ValueError, TypeError, IndexError):
        pass

    for sym, (qty, avg) in list(positions.items()):
        if sym in data_dict:
            check_exit(dhan, sym, data_dict[sym], qty, avg)

    positions = get_positions(dhan)

    if not after_cutoff:
        for sym in top_syms:
            if sym in positions or len(positions) >= MAX_CONCURRENT:
                continue
            if sym not in data_dict:
                continue

            df = data_dict[sym]
            sig = get_signal(df["Close"], df["High"], df["Low"], df["Volume"])
            if sig == 0:
                continue

            atr_v = _atr(df["High"], df["Low"], df["Close"], 14).iloc[-1]
            qty = position_size(available, df["Close"].iloc[-1], atr_v, MAX_CONCURRENT)
            place_order(dhan, sym, sig, qty)
            positions[sym] = (qty * sig, df["Close"].iloc[-1])
            print(f"  ENTRY {sym.replace('.NS','')}: "
                  f"{'LONG' if sig == 1 else 'SHORT'} x{qty} @ {df['Close'].iloc[-1]:.2f}")

    print(f"Done. {len(positions)} positions open.")


if __name__ == "__main__":
    main()
