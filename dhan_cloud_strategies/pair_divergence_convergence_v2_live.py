from __future__ import annotations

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

STRATEGY_ID = "PAIR-DIVERGENCE-CONVERGENCE-V2-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (9, 45)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 450

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0062
MAX_POSITION_PCT = 0.11
MAX_ACTIVE_PAIRS = 4

ENTRY_Z = 1.30
REVERSAL_DELTA = 0.01
EXIT_Z = 0.22
STOP_Z = 2.40
MIN_CORR = 0.22
CORR_LOOKBACK = 56
Z_LOOKBACK = 96
BETA_LOOKBACK = 72
HALF_LIFE_LOOKBACK = 64
HALF_LIFE_MIN = 2
HALF_LIFE_MAX = 120
SPREAD_VOL_CAP = 0.060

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

PAIRS: List[Tuple[str, str]] = [
    ("RELIANCE.NS", "ONGC.NS"),
    ("TCS.NS", "INFY.NS"),
    ("HDFCBANK.NS", "ICICIBANK.NS"),
    ("HINDUNILVR.NS", "ITC.NS"),
    ("SBIN.NS", "AXISBANK.NS"),
    ("BHARTIARTL.NS", "TECHM.NS"),
    ("KOTAKBANK.NS", "BAJFINANCE.NS"),
    ("LT.NS", "ULTRACEMCO.NS"),
    ("MARUTI.NS", "TATAMOTORS.NS"),
    ("SUNPHARMA.NS", "NESTLEIND.NS"),
    ("WIPRO.NS", "HCLTECH.NS"),
    ("ADANIENT.NS", "TITAN.NS"),
    ("POWERGRID.NS", "NTPC.NS"),
    ("COALINDIA.NS", "TATASTEEL.NS"),
    ("JSWSTEEL.NS", "HINDALCO.NS"),
]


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


def parse_entry_time(raw: Any) -> Optional[dt.datetime]:
    if raw in (None, ""):
        return None
    try:
        ts = pd.to_datetime(raw)
    except Exception:
        return None
    if ts.tzinfo is None:
        try:
            ts = ts.tz_localize("Asia/Kolkata")
        except Exception:
            return None
    else:
        ts = ts.tz_convert("Asia/Kolkata")
    return ts.to_pydatetime()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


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


def fetch_universe_data(symbols: List[str], period: str = "90d", interval: str = "15m") -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    try:
        raw = yf.download(
            symbols,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=True,
        )
    except Exception as exc:
        log(f"bulk fetch failed: {exc}")
        raw = pd.DataFrame()

    for sym in symbols:
        df = pd.DataFrame()
        if not raw.empty and isinstance(raw.columns, pd.MultiIndex):
            base = sym.replace(".NS", "")
            top = raw.columns.get_level_values(0)
            if sym in top:
                df = raw[sym]
            elif base in top:
                df = raw[base]

        if df.empty:
            try:
                df = yf.download(sym, period=period, interval=interval, auto_adjust=True, progress=False)
            except Exception:
                df = pd.DataFrame()

        try:
            ndf = normalize_ohlcv(df)
        except Exception:
            continue

        if len(ndf) >= 320:
            out[sym] = ndf

    return out


def fetch_nifty(period: str = "90d", interval: str = "15m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def regime_multiplier(nifty_df: pd.DataFrame) -> float:
    if nifty_df is None or len(nifty_df) < 240:
        return 0.62

    c_n = nifty_df["Close"]
    e21 = ema(c_n, 21)
    e89 = ema(c_n, 89)
    trend_ratio = (e21 - e89).abs() / c_n.replace(0.0, np.nan)

    rv = c_n.pct_change().rolling(24).std(ddof=0)
    rv_med = rv.rolling(220).median().fillna(rv.median())
    rv_q90 = rv.rolling(220).quantile(0.90).fillna(rv.quantile(0.90))

    i = -2
    trend_now = float(trend_ratio.iloc[i]) if np.isfinite(trend_ratio.iloc[i]) else 0.0
    rv_now = float(rv.iloc[i]) if np.isfinite(rv.iloc[i]) else 0.0
    rv_med_now = float(rv_med.iloc[i]) if np.isfinite(rv_med.iloc[i]) else rv_now
    rv_q90_now = float(rv_q90.iloc[i]) if np.isfinite(rv_q90.iloc[i]) else rv_now

    if trend_now < 0.0032 and rv_now <= rv_med_now * 1.20:
        return 1.00
    if rv_now >= rv_q90_now or trend_now > 0.009:
        return 0.44
    return 0.74


def rolling_beta(ra: pd.Series, rb: pd.Series, lookback: int) -> pd.Series:
    beta = ra.rolling(lookback).cov(rb) / rb.rolling(lookback).var().replace(0.0, np.nan)
    return beta.clip(-2.5, 2.5).fillna(1.0)


def spread_half_life(spread: pd.Series, lookback: int) -> pd.Series:
    lag = spread.shift(1)
    delta = spread - lag
    beta = lag.rolling(lookback).cov(delta) / lag.rolling(lookback).var().replace(0.0, np.nan)
    hl = (-np.log(2.0) / beta).replace([np.inf, -np.inf], np.nan)
    hl = hl.where(beta < 0.0)
    return hl.clip(lower=1.0, upper=200.0)


def pair_reversion_quality(half_life: pd.Series, hl_min: float, hl_max: float) -> pd.Series:
    center = (hl_min + hl_max) / 2.0
    half_width = max((hl_max - hl_min) / 2.0, 1e-6)
    dist = (half_life - center).abs() / half_width
    return (1.2 - dist).clip(lower=0.0, upper=1.2).fillna(0.0)


def pair_signal(sym_a: str, sym_b: str, data: Dict[str, pd.DataFrame], regime: float) -> Optional[Dict[str, Any]]:
    if sym_a not in data or sym_b not in data:
        return None

    a = data[sym_a]
    b = data[sym_b]
    idx = a.index.intersection(b.index)
    min_req = max(CORR_LOOKBACK, Z_LOOKBACK, BETA_LOOKBACK, HALF_LIFE_LOOKBACK) + 8
    if len(idx) < min_req:
        return None

    pa = a.reindex(idx)["Close"].replace(0.0, np.nan)
    pb = b.reindex(idx)["Close"].replace(0.0, np.nan)

    la = np.log(pa)
    lb = np.log(pb)
    ra = la.diff()
    rb = lb.diff()

    beta = rolling_beta(ra, rb, BETA_LOOKBACK)
    spread = la - (beta * lb)

    spread_mu = spread.rolling(Z_LOOKBACK).mean()
    spread_sd = spread.rolling(Z_LOOKBACK).std(ddof=0).replace(0.0, np.nan)
    z = ((spread - spread_mu) / spread_sd).replace([np.inf, -np.inf], np.nan)

    corr = ra.rolling(CORR_LOOKBACK).corr(rb).replace([np.inf, -np.inf], np.nan)
    z_delta = z.diff()
    spread_vol = spread.diff().rolling(24).std(ddof=0).replace(0.0, np.nan).clip(lower=0.0009, upper=0.06)

    half_life = spread_half_life(spread, HALF_LIFE_LOOKBACK)
    mr_quality = pair_reversion_quality(half_life, HALF_LIFE_MIN, HALF_LIFE_MAX)

    corr_stability = (1.0 - corr.rolling(24).std(ddof=0).fillna(0.0) / 0.22).clip(lower=0.0, upper=1.5)
    vol_a = a.reindex(idx)["Volume"].rolling(34).median()
    vol_b = b.reindex(idx)["Volume"].rolling(34).median()
    liq_base = np.sqrt((vol_a.fillna(0.0) * vol_b.fillna(0.0)).replace(0.0, np.nan))
    liq_score = (liq_base / liq_base.rolling(160).median()).clip(0.45, 1.7).fillna(1.0)

    i = -2  # +1 bar behavior: only use previous completed bar

    if len(z) < 4:
        return None
    if not np.isfinite(z.iloc[i]) or not np.isfinite(corr.iloc[i]):
        return None

    zi = float(z.iloc[i])
    ci = float(corr.iloc[i])
    dz = float(z_delta.iloc[i]) if np.isfinite(z_delta.iloc[i]) else 0.0
    svi = float(spread_vol.iloc[i]) if np.isfinite(spread_vol.iloc[i]) else 0.05
    mqi = float(mr_quality.iloc[i]) if np.isfinite(mr_quality.iloc[i]) else 0.0
    csi = float(corr_stability.iloc[i]) if np.isfinite(corr_stability.iloc[i]) else 0.0
    liqi = float(liq_score.iloc[i]) if np.isfinite(liq_score.iloc[i]) else 1.0

    can_trade = ci >= MIN_CORR and mqi > 0.0 and svi <= SPREAD_VOL_CAP and regime >= 0.44

    entry = "NONE"
    if can_trade:
        if zi <= -ENTRY_Z and dz >= REVERSAL_DELTA:
            entry = "LONG_SPREAD"
        elif zi >= ENTRY_Z and dz <= -REVERSAL_DELTA:
            entry = "SHORT_SPREAD"

    divergence = min(max(abs(zi) / max(ENTRY_Z, 1e-6), 0.0), 3.0)
    quality = divergence * min(max(ci, 0.0), 1.0) * csi * mqi * liqi * regime

    pair_vol = max(svi, 0.0015)
    confidence = min(max(quality / 2.0, 0.25), 1.50)
    risk_rupees = CAPITAL * RISK_PER_TRADE * confidence
    pair_notional = min((risk_rupees / pair_vol), CAPITAL * MAX_POSITION_PCT)

    px_a = float(pa.iloc[i])
    px_b = float(pb.iloc[i])
    if px_a <= 0 or px_b <= 0:
        return None

    liq_cap = (float(vol_a.iloc[i]) * px_a + float(vol_b.iloc[i]) * px_b) * 0.00012
    if not np.isfinite(liq_cap):
        liq_cap = CAPITAL * MAX_POSITION_PCT
    liq_cap = float(min(max(liq_cap, 80_000.0), CAPITAL * 0.25))
    pair_notional = min(pair_notional, liq_cap)

    qty_a = int(max(0, np.floor((pair_notional / 2.0) / px_a)))
    qty_b = int(max(0, np.floor((pair_notional / 2.0) / px_b)))

    return {
        "pair": (sym_a, sym_b),
        "entry": entry,
        "z": zi,
        "corr": ci,
        "score": quality,
        "qty_a": qty_a,
        "qty_b": qty_b,
        "mean_exit_long": zi >= -EXIT_Z,
        "mean_exit_short": zi <= EXIT_Z,
        "stop_long": zi <= -STOP_Z,
        "stop_short": zi >= STOP_Z,
        "corr_break": ci < (MIN_CORR * 0.65),
        "quality_break": mqi < 0.01,
        "signal_time": idx[i],
    }


def in_entry_window(ts: dt.datetime) -> bool:
    h = ts.hour
    m = ts.minute
    start_ok = (h > ENTRY_START[0]) or (h == ENTRY_START[0] and m >= ENTRY_START[1])
    end_ok = (h < ENTRY_CUTOFF[0]) or (h == ENTRY_CUTOFF[0] and m <= ENTRY_CUTOFF[1])
    return start_ok and end_ok


def is_square_off_time(ts: dt.datetime) -> bool:
    return (ts.hour > SQUARE_OFF[0]) or (ts.hour == SQUARE_OFF[0] and ts.minute >= SQUARE_OFF[1])


def place_market_order(dhan, security_id: str, exchange_segment: str, side: str, qty: int) -> bool:
    if qty <= 0:
        return False
    try:
        dhan.place_order(
            security_id=str(security_id),
            exchange_segment=str(exchange_segment),
            transaction_type=str(side),
            quantity=int(qty),
            order_type="MARKET",
            product_type="INTRA",
            price=0,
            validity="DAY",
        )
        return True
    except TypeError:
        try:
            dhan.place_order(
                securityId=str(security_id),
                exchangeSegment=str(exchange_segment),
                transactionType=str(side),
                quantity=int(qty),
                orderType="MARKET",
                productType="INTRA",
                price=0,
                validity="DAY",
            )
            return True
        except Exception as exc:
            log(f"order rejected {security_id} {side} qty={qty}: {exc}")
            return False
    except Exception as exc:
        log(f"order failed {security_id} {side} qty={qty}: {exc}")
        return False


def get_positions(dhan) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    try:
        resp = dhan.get_positions()
    except Exception as exc:
        log(f"positions fetch failed: {exc}")
        return out

    payload = resp
    if isinstance(resp, dict):
        payload = c(resp, "data", "positions", default=[])
    if not isinstance(payload, list):
        return out

    for row in payload:
        if not isinstance(row, dict):
            continue

        sec_id = str(c(row, "securityId", "security_id", "securityID", default="")).strip()
        if sec_id == "":
            continue

        sym = SECURITY_TO_SYMBOL.get(sec_id, "")
        if sym == "":
            continue

        qty_raw = c(row, "netQty", "net_qty", "quantity", "qty", "netQuantity", default=0)
        avg_raw = c(row, "costPrice", "avgPrice", "avg_price", "average_price", default=0.0)
        entry_raw = c(row, "createTime", "createdAt", "entryTime", "exchangeTime", default="")

        try:
            qty = float(qty_raw)
        except Exception:
            qty = 0.0

        try:
            avg = float(avg_raw)
        except Exception:
            avg = 0.0

        if qty == 0.0:
            continue

        out[sym] = {
            "qty": qty,
            "avg_price": avg,
            "security_id": sec_id,
            "exchange_segment": SYMBOL_MAP[sym][1],
            "entry_time": parse_entry_time(entry_raw),
        }

    return out


def side_from_qty(qty: float) -> str:
    if qty > 0:
        return "LONG"
    if qty < 0:
        return "SHORT"
    return "FLAT"


def close_symbol_position(dhan, sym: str, pos: Dict[str, Any]) -> None:
    qty = float(pos.get("qty", 0.0))
    if qty == 0.0:
        return

    sec_id, exch = SYMBOL_MAP[sym]
    side = "SELL" if qty > 0 else "BUY"
    ok = place_market_order(dhan, sec_id, exch, side, int(abs(qty)))
    if ok:
        log(f"exit {sym}: {side} {int(abs(qty))}")


def manage_pair_exits(dhan, positions: Dict[str, Dict[str, Any]], signal: Dict[str, Any], now_ts: dt.datetime) -> None:
    sym_a, sym_b = signal["pair"]
    pos_a = positions.get(sym_a)
    pos_b = positions.get(sym_b)

    if pos_a is None and pos_b is None:
        return

    side_a = side_from_qty(float(pos_a.get("qty", 0.0))) if pos_a else "FLAT"
    side_b = side_from_qty(float(pos_b.get("qty", 0.0))) if pos_b else "FLAT"

    is_long_spread = side_a == "LONG" and side_b == "SHORT"
    is_short_spread = side_a == "SHORT" and side_b == "LONG"

    hold_timeout = False
    if pos_a is not None:
        et = pos_a.get("entry_time")
        if isinstance(et, dt.datetime):
            hold_timeout = hold_timeout or ((now_ts - et).total_seconds() / 60.0 >= MAX_HOLD_MINUTES)
    if pos_b is not None:
        et = pos_b.get("entry_time")
        if isinstance(et, dt.datetime):
            hold_timeout = hold_timeout or ((now_ts - et).total_seconds() / 60.0 >= MAX_HOLD_MINUTES)

    should_exit = bool(signal["corr_break"]) or bool(signal["quality_break"]) or hold_timeout

    if is_long_spread:
        should_exit = should_exit or bool(signal["mean_exit_long"]) or bool(signal["stop_long"])
    if is_short_spread:
        should_exit = should_exit or bool(signal["mean_exit_short"]) or bool(signal["stop_short"])

    if not should_exit:
        return

    if pos_a:
        close_symbol_position(dhan, sym_a, pos_a)
    if pos_b:
        close_symbol_position(dhan, sym_b, pos_b)


def open_pair_trade(dhan, signal: Dict[str, Any], positions: Dict[str, Dict[str, Any]]) -> bool:
    sym_a, sym_b = signal["pair"]
    if sym_a in positions or sym_b in positions:
        return False

    qa = int(signal["qty_a"])
    qb = int(signal["qty_b"])
    if qa <= 0 or qb <= 0:
        return False

    sec_a, exch_a = SYMBOL_MAP[sym_a]
    sec_b, exch_b = SYMBOL_MAP[sym_b]
    side = str(signal["entry"])

    if side == "LONG_SPREAD":
        ok1 = place_market_order(dhan, sec_a, exch_a, "BUY", qa)
        ok2 = place_market_order(dhan, sec_b, exch_b, "SELL", qb)
    elif side == "SHORT_SPREAD":
        ok1 = place_market_order(dhan, sec_a, exch_a, "SELL", qa)
        ok2 = place_market_order(dhan, sec_b, exch_b, "BUY", qb)
    else:
        return False

    if ok1 and ok2:
        log(
            f"entry {sym_a}/{sym_b}: {side} qa={qa} qb={qb} "
            f"z={signal['z']:.2f} corr={signal['corr']:.2f} bar={signal['signal_time']}"
        )
        return True

    log(f"partial/failed entry for pair {sym_a}/{sym_b}; check broker logs")
    return False


def main() -> None:
    if dhanhq is None:
        log("dhanhq package unavailable in runtime")
        return

    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        log("Missing DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN")
        return

    dhan = make_client(client_id, access_token)

    symbols = list(SYMBOL_MAP.keys())
    data = fetch_universe_data(symbols)
    if len(data) < 24:
        log(f"insufficient universe fetch: {len(data)} symbols")
        return

    regime = regime_multiplier(fetch_nifty())
    log(f"regime_multiplier={regime:.2f} symbols={len(data)}")

    pair_signals: List[Dict[str, Any]] = []
    for a, b in PAIRS:
        sig = pair_signal(a, b, data, regime)
        if sig is not None:
            pair_signals.append(sig)

    if not pair_signals:
        log("no pair signals available")
        return

    ts = now_ist()
    positions = get_positions(dhan)

    if is_square_off_time(ts):
        log("square-off window reached; closing all open positions")
        for sym, pos in positions.items():
            close_symbol_position(dhan, sym, pos)
        return

    for sig in pair_signals:
        manage_pair_exits(dhan, positions, sig, ts)

    if not in_entry_window(ts):
        log("outside entry window")
        return

    positions = get_positions(dhan)
    open_pairs = 0
    for a, b in PAIRS:
        if a in positions or b in positions:
            open_pairs += 1

    slots = max(0, MAX_ACTIVE_PAIRS - open_pairs)
    if slots <= 0:
        log(f"no pair slots left: open_pairs={open_pairs}")
        return

    candidates = [s for s in pair_signals if s["entry"] in ("LONG_SPREAD", "SHORT_SPREAD")]
    candidates.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)

    opened = 0
    for sig in candidates:
        if opened >= slots:
            break
        if open_pair_trade(dhan, sig, positions):
            opened += 1
            positions = get_positions(dhan)

    if opened == 0:
        log("no new entries placed")


if __name__ == "__main__":
    main()
