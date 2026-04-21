import datetime as dt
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

STRATEGY_ID = "HOURLY-ROTATOR"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ENTRY_START, ENTRY_CUTOFF, SQUARE_OFF = (9, 30), (14, 30), (15, 15)
CAPITAL, MAX_CONCURRENT, TRADE_TOP_N = 500_000.0, 5, 3
RISK_PER_TRADE_PCT, MAX_POSITION_PCT, MIN_SL_PCT = 0.01, 0.20, 0.003
PROBATION_MODE, PROBATION_FACTOR, CORR_THRESHOLD = True, 0.10, 0.70
PARAMS = {"ema_fast": 9, "ema_mid": 21, "ema_slow": 55, "atr_sl_mult": 1.5, "atr_tp_mult": 2.5, "adx_threshold": 20}
NIFTY_SYMBOL = "^NSEI"
SYMBOL_MAP = {
    "RELIANCE.NS": ("2885", "NSE_EQ"), "TCS.NS": ("11536", "NSE_EQ"), "HDFCBANK.NS": ("1333", "NSE_EQ"),
    "INFY.NS": ("1594", "NSE_EQ"), "ICICIBANK.NS": ("4963", "NSE_EQ"), "HINDUNILVR.NS": ("1394", "NSE_EQ"),
    "SBIN.NS": ("3045", "NSE_EQ"), "BHARTIARTL.NS": ("10604", "NSE_EQ"), "ITC.NS": ("1660", "NSE_EQ"),
    "KOTAKBANK.NS": ("1922", "NSE_EQ"), "LT.NS": ("11483", "NSE_EQ"), "AXISBANK.NS": ("5900", "NSE_EQ"),
    "BAJFINANCE.NS": ("317", "NSE_EQ"), "MARUTI.NS": ("10999", "NSE_EQ"), "SUNPHARMA.NS": ("3351", "NSE_EQ"),
    "TATAMOTORS.NS": ("3456", "NSE_EQ"), "WIPRO.NS": ("3787", "NSE_EQ"), "HCLTECH.NS": ("7229", "NSE_EQ"),
    "ADANIENT.NS": ("25", "NSE_EQ"), "TITAN.NS": ("3506", "NSE_EQ"), "ULTRACEMCO.NS": ("11532", "NSE_EQ"),
    "NESTLEIND.NS": ("17963", "NSE_EQ"), "TECHM.NS": ("13538", "NSE_EQ"), "POWERGRID.NS": ("14977", "NSE_EQ"),
    "NTPC.NS": ("11630", "NSE_EQ"), "COALINDIA.NS": ("20374", "NSE_EQ"), "ONGC.NS": ("2475", "NSE_EQ"),
    "JSWSTEEL.NS": ("11723", "NSE_EQ"), "TATASTEEL.NS": ("3499", "NSE_EQ"), "HINDALCO.NS": ("1363", "NSE_EQ"),
}


def now_ist():
    return dt.datetime.now(tz=IST)


def log(msg):
    print(f"[{STRATEGY_ID}] {now_ist():%Y-%m-%d %H:%M:%S} {msg}")

def make_client(client_id, access_token):
    if _V2 and DhanContext:
        try:
            return dhanhq(DhanContext(client_id, access_token))
        except TypeError:
            return dhanhq(DhanContext(client_id=client_id, access_token=access_token))
    return dhanhq(client_id, access_token)

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def sma(s, n):
    return s.rolling(n).mean()

def rsi(s, n=14):
    d = s.diff(); g = d.clip(lower=0.0); l = (-d).clip(lower=0.0)
    ag = g.ewm(alpha=1.0 / n, adjust=False).mean(); al = l.ewm(alpha=1.0 / n, adjust=False).mean()
    return (100.0 - 100.0 / (1.0 + ag / al.replace(0.0, np.nan))).fillna(50.0)

def macd_hist(s):
    m = ema(s, 12) - ema(s, 26)
    return m - ema(m, 9)

def atr(h, l, c_, n=14):
    p = c_.shift(1)
    tr = pd.concat([(h - l), (h - p).abs(), (l - p).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()

def adx(h, l, c_, n=14):
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    t = atr(h, l, c_, n)
    pdi = 100.0 * pdm.ewm(alpha=1.0 / n, adjust=False).mean() / t.replace(0.0, np.nan)
    mdi = 100.0 * mdm.ewm(alpha=1.0 / n, adjust=False).mean() / t.replace(0.0, np.nan)
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False).mean().fillna(0.0)

def kama(s, er_period=10, fast_sc=2, slow_sc=30):
    d = s.diff(er_period).abs(); v = s.diff().abs().rolling(er_period).sum().replace(0.0, np.nan)
    er = (d / v).fillna(0.0); f = 2.0 / (fast_sc + 1.0); sl = 2.0 / (slow_sc + 1.0)
    sc = (er * (f - sl) + sl) ** 2; out = pd.Series(index=s.index, dtype=float); out.iloc[0] = s.iloc[0]
    for i in range(1, len(s)):
        out.iloc[i] = out.iloc[i - 1] + sc.iloc[i] * (s.iloc[i] - out.iloc[i - 1])
    return out

def vwap(df):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0; vol = df["Volume"].replace(0.0, np.nan).fillna(1.0)
    return (tp * vol).cumsum() / vol.cumsum()

def detect_regime(nifty_df):
    if nifty_df is None or len(nifty_df) < 60:
        return "RANGING", 0.5
    c_, h, l = nifty_df["Close"], nifty_df["High"], nifty_df["Low"]
    e21, e55, dx, a = ema(c_, 21), ema(c_, 55), adx(h, l, c_, 14), atr(h, l, c_, 14)
    natr, natr_avg = a / c_.replace(0.0, np.nan), (a / c_.replace(0.0, np.nan)).rolling(20).mean()
    if float(natr.iloc[-1]) > 2.0 * float(natr_avg.iloc[-1]):
        return "VOLATILE", 0.25
    if float(dx.iloc[-1]) < 20:
        return "RANGING", 0.5
    if float(e21.iloc[-1]) > float(e55.iloc[-1]) and float(dx.iloc[-1]) > 25:
        return "TRENDING_UP", 1.0
    if float(e21.iloc[-1]) < float(e55.iloc[-1]) and float(dx.iloc[-1]) > 25:
        return "TRENDING_DOWN", 1.0
    return "RANGING", 0.5

def volume_confirmation(v, v20):
    if len(v) < 20:
        return 1.0, False
    ratio = float(v.iloc[-1] / v20.replace(0.0, np.nan).iloc[-1])
    if ratio < 0.8:
        return 0.0, False
    if ratio <= 1.2:
        return 1.0, False
    if ratio <= 2.0:
        return 1.5, False
    return 1.0, True

def opening_range_bias(df, or_bars=2):
    if len(df) < or_bars + 3:
        return 0
    dates = df.index.tz_convert("Asia/Kolkata").date; today = dates[-1]; idx = np.where(dates == today)[0]
    if len(idx) <= or_bars:
        return 0
    day = df.iloc[idx]; or_high = float(day["High"].iloc[:or_bars].max()); or_low = float(day["Low"].iloc[:or_bars].min())
    close = float(day["Close"].iloc[-1]); vol = float(day["Volume"].iloc[-1]); vref = float(day["Volume"].rolling(20).mean().iloc[-1]) if len(day) >= 20 else vol
    vol_ok = vref > 0 and vol / vref > 1.0
    if close > or_high and vol_ok:
        return 1
    if close < or_low and vol_ok:
        return -1
    return 0

def multi_tf_filter(df):
    close_h = df["Close"]; r = rsi(close_h, 14); close_d = close_h.resample("1D").last().dropna()
    if len(close_d) < 55:
        return False, False
    daily_up = bool(ema(close_d, 21).iloc[-1] > ema(close_d, 55).iloc[-1])
    return daily_up and bool(r.iloc[-2] < 40 and r.iloc[-1] > 45), (not daily_up) and bool(r.iloc[-2] > 60 and r.iloc[-1] < 55)

def compute_signal(df, regime):
    c_, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    ef, emid, es = ema(c_, int(PARAMS["ema_fast"])), ema(c_, int(PARAMS["ema_mid"])), ema(c_, int(PARAMS["ema_slow"]))
    amaf, amas, r, mh, a, dx, vw = kama(c_, 10, 2, 20), kama(c_, 10, 2, 40), rsi(c_, 14), macd_hist(c_), atr(h, l, c_, 14), adx(h, l, c_, 14), vwap(df)
    bb_mid = sma(c_, 20); bb_std = c_.rolling(20).std(ddof=0); bb_u, bb_l = bb_mid + 2.0 * bb_std, bb_mid - 2.0 * bb_std
    v20 = sma(v, 20); vol_factor, tighten = volume_confirmation(v, v20)
    if vol_factor == 0.0:
        return 0, float(a.iloc[-1]), float(c_.iloc[-1]), vol_factor, tighten
    long_tf, short_tf = multi_tf_filter(df)
    orb = opening_range_bias(df, 2)
    ema_long, ema_short = (ef > emid) & (emid > es), (ef < emid) & (emid < es)
    ama_long, ama_short = amaf > amas, amaf < amas
    hist_up, hist_dn = (mh > 0) & (mh > mh.shift(1)), (mh < 0) & (mh < mh.shift(1))
    long_count = (ema_long & ama_long).astype(int) + ((r > 55) & (r < 80)).astype(int) + hist_up.astype(int) + (c_ > vw).astype(int) + (dx > float(PARAMS["adx_threshold"])).astype(int)
    short_count = (ema_short & ama_short).astype(int) + ((r < 45) & (r > 20)).astype(int) + hist_dn.astype(int) + (c_ < vw).astype(int) + (dx > float(PARAMS["adx_threshold"])).astype(int)
    trend_long, trend_short = long_count >= 3, short_count >= 3
    mr_long, mr_short = (r < 30) & (c_ <= bb_l), (r > 70) & (c_ >= bb_u)
    long_setup = (mr_long if regime == "RANGING" else (trend_long & long_tf)).shift(1).fillna(False)
    short_setup = (mr_short if regime == "RANGING" else (trend_short & short_tf)).shift(1).fillna(False)
    if regime == "TRENDING_DOWN":
        long_setup &= long_count.shift(1).fillna(0) >= 4
    if regime == "TRENDING_UP":
        short_setup &= short_count.shift(1).fillna(0) >= 4
    if orb > 0:
        short_setup.iloc[-1] = False
    elif orb < 0:
        long_setup.iloc[-1] = False
    direction = 1 if bool(long_setup.iloc[-1]) else (-1 if bool(short_setup.iloc[-1]) else 0)
    return direction, float(a.shift(1).iloc[-1]), float(c_.iloc[-1]), vol_factor, tighten

def screener_score(df):
    c_, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    a, r, dx, v20 = atr(h, l, c_, 14), rsi(c_, 14), adx(h, l, c_, 14), sma(v, 20)
    mom = float((c_.iloc[-1] - c_.iloc[-4]) / c_.iloc[-4]) if len(c_) >= 4 else 0.0
    natr = float(a.iloc[-1] / c_.iloc[-1]) if c_.iloc[-1] > 0 else 0.0
    vratio = float(v.iloc[-1] / v20.replace(0.0, np.nan).iloc[-1]) if len(v) >= 20 else 0.0
    return 0.30 * abs(mom) + 0.25 * natr + 0.20 * min(vratio, 5.0) / 5.0 + 0.15 * float(abs(r.iloc[-1] - 50.0) / 50.0) + 0.10 * float(min(max(dx.iloc[-1], 0.0), 60.0) / 60.0)

def position_size(entry, atr_value, size_factor):
    if entry <= 0 or atr_value <= 0 or size_factor <= 0:
        return 0
    risk = CAPITAL * RISK_PER_TRADE_PCT; max_pos = min(CAPITAL / MAX_CONCURRENT, CAPITAL * MAX_POSITION_PCT)
    sl = max(1.5 * atr_value, entry * MIN_SL_PCT); qty = min(risk / sl, max_pos / entry)
    if PROBATION_MODE:
        qty *= PROBATION_FACTOR
    return int(max(qty * size_factor, 0.0))

def _normalize_df(df):
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out[["Open", "High", "Low", "Close", "Volume"]].dropna()
    out.index = out.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if out.index.tz is None else out.index.tz_convert("Asia/Kolkata")
    return out.sort_index()

def fetch_universe_data(symbols, period="60d", interval="1h"):
    out = {}
    try:
        raw = yf.download(symbols, period=period, interval=interval, auto_adjust=True, progress=False, group_by="ticker")
    except Exception as exc:
        log(f"bulk yfinance fetch failed: {exc}")
        raw = pd.DataFrame()
    for sym in symbols:
        df = pd.DataFrame()
        if not raw.empty and isinstance(raw.columns, pd.MultiIndex):
            base = sym.replace(".NS", "")
            if sym in raw.columns.get_level_values(0):
                df = raw[sym]
            elif base in raw.columns.get_level_values(0):
                df = raw[base]
        if df.empty:
            for attempt in range(2):
                try:
                    df = yf.download(sym, period=period, interval=interval, auto_adjust=True, progress=False)
                    break
                except Exception as exc:
                    log(f"{sym} fetch error attempt {attempt + 1}: {exc}")
        try:
            ndf = _normalize_df(df)
        except Exception:
            continue
        if len(ndf) >= 80:
            out[sym] = ndf
    return out

def get_current_positions(dhan):
    out = {}
    try:
        resp = dhan.get_positions()
    except Exception as exc:
        log(f"positions fetch failed: {exc}")
        return out
    rows = resp.get("data", []) if isinstance(resp, dict) else resp if isinstance(resp, list) else []
    sec_to_sym = {sid: sym for sym, (sid, _) in SYMBOL_MAP.items()}
    for p in rows:
        net_qty = int(p.get("netQty", p.get("net_qty", 0)) or 0)
        if net_qty == 0:
            continue
        entry_raw = p.get("positionDate") or p.get("createdAt") or p.get("createTime") or p.get("entryTime") or p.get("exchangeTime")
        entry_ts = pd.to_datetime(entry_raw, utc=True, errors="coerce")
        if pd.isna(entry_ts):
            entry_ts = None
        elif entry_ts.tz is None:
            entry_ts = entry_ts.tz_localize("UTC").tz_convert("Asia/Kolkata")
        else:
            entry_ts = entry_ts.tz_convert("Asia/Kolkata")
        sec_id = str(p.get("securityId", p.get("security_id", ""))); sym = sec_to_sym.get(sec_id)
        if not sym:
            continue
        avg = float(p.get("costPrice", p.get("buyAvg", p.get("sellAvg", 0))) or 0.0)
        out[sym] = {"net_qty": float(net_qty), "avg_price": avg, "security_id": sec_id, "entry_ts": entry_ts}
    return out

def corr_too_high(candidate, open_symbols, universe_data):
    if not open_symbols or candidate not in universe_data:
        return False
    c_new = universe_data[candidate]["Close"].pct_change().dropna().tail(60)
    for sym in open_symbols:
        if sym not in universe_data:
            continue
        c_old = universe_data[sym]["Close"].pct_change().dropna().tail(60); common = c_new.index.intersection(c_old.index)
        if len(common) < 20:
            continue
        if abs(float(c_new.reindex(common).corr(c_old.reindex(common)))) > CORR_THRESHOLD:
            return True
    return False

def check_portfolio_correlation(open_symbols, universe_data, score_map, threshold=CORR_THRESHOLD):
    to_close = set()
    if len(open_symbols) < 2:
        return []
    for i in range(len(open_symbols)):
        for j in range(i + 1, len(open_symbols)):
            s1, s2 = open_symbols[i], open_symbols[j]
            if s1 not in universe_data or s2 not in universe_data:
                continue
            r1 = universe_data[s1]["Close"].pct_change().dropna().tail(60)
            r2 = universe_data[s2]["Close"].pct_change().dropna().tail(60)
            common = r1.index.intersection(r2.index)
            if len(common) < 20:
                continue
            corr = float(r1.reindex(common).corr(r2.reindex(common)))
            if abs(corr) <= threshold:
                continue
            weaker = s1 if float(score_map.get(s1, 0.0)) <= float(score_map.get(s2, 0.0)) else s2
            to_close.add(weaker)
    return sorted(to_close)

def place_market_order(dhan, symbol, side, qty):
    sec_id, _ = SYMBOL_MAP[symbol]
    ex = "NSE_EQ"
    ord_type = "MARKET"
    prod = "INTRA"
    try:
        resp = dhan.place_order(security_id=sec_id, exchange_segment=ex, transaction_type=side, quantity=int(qty), order_type=ord_type, product_type=prod, price=0)
        log(f"{symbol} order response: {resp}")
    except Exception as exc:
        log(f"{symbol} order failed: {exc}")

def is_square_off_time(ts):
    return (ts.hour, ts.minute) >= SQUARE_OFF

def main():
    client_id = str(globals().get("DHAN_CLIENT_ID", "")).strip()
    access_token = str(globals().get("DHAN_ACCESS_TOKEN", "")).strip()
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN")
    dhan = make_client(client_id, access_token); now = now_ist()
    if is_square_off_time(now):
        for sym, pos in get_current_positions(dhan).items():
            side = "SELL" if pos["net_qty"] > 0 else "BUY"
            place_market_order(dhan, sym, side, int(abs(pos["net_qty"])))
        log("15:15 square-off run completed")
        return

    universe_data = fetch_universe_data(list(SYMBOL_MAP.keys()), period="60d", interval="1h")
    if len(universe_data) < 5:
        log("insufficient symbol data from yfinance, skipping run")
        return
    nifty_data = fetch_universe_data([NIFTY_SYMBOL], period="60d", interval="1h").get(NIFTY_SYMBOL)
    regime, regime_factor = detect_regime(nifty_data)

    ranked = []
    for sym, df in universe_data.items():
        try:
            ranked.append((sym, screener_score(df)))
        except Exception as exc:
            log(f"{sym} screener failed: {exc}")
    ranked.sort(key=lambda x: x[1], reverse=True)
    top = ranked[:TRADE_TOP_N]
    rotation_history = {now.strftime("%Y-%m-%d %H:%M"): [s for s, _ in top]}
    log(f"[ROTATOR] {now:%H:%M} regime={regime} top picks={rotation_history[now.strftime('%Y-%m-%d %H:%M')]}")

    positions = get_current_positions(dhan); open_symbols = list(positions.keys())
    score_map = dict(ranked)
    corr_exits = check_portfolio_correlation(open_symbols, universe_data, score_map)
    for sym in corr_exits:
        pos = positions.get(sym)
        if not pos:
            continue
        side = "SELL" if pos["net_qty"] > 0 else "BUY"
        log(f"{sym} correlation > {CORR_THRESHOLD:.2f}; closing weaker overlapping position")
        place_market_order(dhan, sym, side, int(abs(pos["net_qty"])))
        positions.pop(sym, None)

    open_symbols = list(positions.keys())
    for sym, pos in positions.items():
        df = universe_data.get(sym)
        if df is None or len(df) < 80:
            continue
        sig, atr_v, close_v, _, tighten = compute_signal(df, regime)
        side = 1 if pos["net_qty"] > 0 else -1
        sl_mult = float(PARAMS["atr_sl_mult"]) * (0.8 if tighten else 1.0)
        trail = max(sl_mult * atr_v, pos["avg_price"] * MIN_SL_PCT)
        tp = max(float(PARAMS["atr_tp_mult"]) * atr_v, pos["avg_price"] * MIN_SL_PCT)
        entry_ts = pos.get("entry_ts")
        since_entry = df[df.index >= entry_ts] if entry_ts is not None else df.tail(5)
        if since_entry.empty:
            since_entry = df.tail(5)
        hh = float(since_entry["Close"].max())
        ll = float(since_entry["Close"].min())
        max_hold = bool(entry_ts is not None and (now - entry_ts).total_seconds() >= 4 * 3600)
        hit = (close_v <= (hh - trail) or close_v >= pos["avg_price"] + tp or sig == -1 or max_hold) if side == 1 else (close_v >= (ll + trail) or close_v <= pos["avg_price"] - tp or sig == 1 or max_hold)
        if hit:
            order_side = "SELL" if side == 1 else "BUY"
            place_market_order(dhan, sym, order_side, int(abs(pos["net_qty"])))

    if not (ENTRY_START <= (now.hour, now.minute) <= ENTRY_CUTOFF):
        log("entry window closed")
        return

    for sym, _ in top:
        if sym in positions:
            continue
        if corr_too_high(sym, open_symbols, universe_data):
            log(f"{sym} skipped due to high correlation")
            continue
        df = universe_data.get(sym)
        if df is None or len(df) < 80:
            continue
        sig, atr_v, close_v, vol_factor, _ = compute_signal(df, regime)
        if sig == 0:
            continue
        qty = position_size(close_v, atr_v, regime_factor * vol_factor)
        if qty <= 0:
            continue
        side = "BUY" if sig == 1 else "SELL"
        log(f"{sym} {'LONG' if sig == 1 else 'SHORT'} qty={qty} close~{close_v:.2f} atr={atr_v:.2f}")
        place_market_order(dhan, sym, side, qty)

if __name__ == "__main__":
    main()
