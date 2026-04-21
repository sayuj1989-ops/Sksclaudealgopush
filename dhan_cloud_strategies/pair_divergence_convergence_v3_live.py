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

STRATEGY_ID = "PAIR-DIVERGENCE-CONVERGENCE-V3-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

ENTRY_START = (9, 45)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 420

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0058
MAX_POSITION_PCT = 0.10
MAX_ACTIVE_PAIRS = 4
PAIR_FORMATION_BARS = 320
MAX_CANDIDATE_PAIRS = 18

ENTRY_Z = 0.70
EXIT_BAND = 0.12
STOP_Z = 2.70
MIN_CORR = 0.25
CORR_LOOKBACK = 48
Z_LOOKBACK = 48
BETA_LOOKBACK = 48
SPREAD_VOL_CAP = 0.18
RSI_FLOOR = 45.0
RSI_CEILING = 56.0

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


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    avg_up = up.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_down = down.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_up / avg_down.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


def robust_zscore(spread: pd.Series, lookback: int) -> pd.Series:
    med = spread.rolling(lookback).median()
    mad = (spread - med).abs().rolling(lookback).median().replace(0.0, np.nan)
    return ((spread - med) / (1.4826 * mad)).replace([np.inf, -np.inf], np.nan)


def build_dynamic_pairs(close_df: pd.DataFrame, lookback: int, max_pairs: int, min_corr: float) -> List[Tuple[str, str]]:
    if len(close_df) < lookback + 10:
        return []

    recent = close_df.tail(lookback).replace(0.0, np.nan)
    lr = np.log(recent).diff().dropna(how="all")
    corr_mat = lr.corr(min_periods=max(lookback // 3, 30))
    vol = lr.std(ddof=0).replace(0.0, np.nan)

    symbols = [c for c in close_df.columns if c in corr_mat.columns]
    scores: List[Tuple[float, Tuple[str, str]]] = []
    for i, a in enumerate(symbols):
        for b in symbols[i + 1 :]:
            corr_val = corr_mat.at[a, b] if a in corr_mat.index and b in corr_mat.columns else np.nan
            if not np.isfinite(corr_val) or corr_val < min_corr:
                continue

            va = float(vol.get(a, np.nan))
            vb = float(vol.get(b, np.nan))
            if not np.isfinite(va) or not np.isfinite(vb) or va <= 0.0 or vb <= 0.0:
                continue

            vol_ratio = min(va, vb) / max(va, vb)
            scores.append((float(corr_val) * (0.65 + 0.35 * vol_ratio), (a, b)))

    scores.sort(key=lambda x: x[0], reverse=True)

    pairs: List[Tuple[str, str]] = []
    used: Dict[str, int] = {}
    for _, pair in scores:
        a, b = pair
        if used.get(a, 0) >= 3 or used.get(b, 0) >= 3:
            continue
        pairs.append(pair)
        used[a] = used.get(a, 0) + 1
        used[b] = used.get(b, 0) + 1
        if len(pairs) >= max_pairs:
            break

    return pairs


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

        if len(ndf) >= 240:
            out[sym] = ndf

    return out


def fetch_nifty(period: str = "90d", interval: str = "15m") -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def regime_multiplier(nifty_df: pd.DataFrame) -> float:
    if nifty_df is None or len(nifty_df) < 180:
        return 0.58

    close = nifty_df["Close"]
    e21 = ema(close, 21)
    e55 = ema(close, 55)
    trend_intensity = (e21 - e55).abs() / close.replace(0.0, np.nan)

    rv = close.pct_change().rolling(24).std(ddof=0)
    rv_med = rv.rolling(220).median().fillna(rv.median())
    rv_q90 = rv.rolling(220).quantile(0.90).fillna(rv.quantile(0.90))

    i = -2
    t_now = float(trend_intensity.iloc[i]) if np.isfinite(trend_intensity.iloc[i]) else 0.0
    rv_now = float(rv.iloc[i]) if np.isfinite(rv.iloc[i]) else 0.0
    rv_med_now = float(rv_med.iloc[i]) if np.isfinite(rv_med.iloc[i]) else rv_now
    rv_q90_now = float(rv_q90.iloc[i]) if np.isfinite(rv_q90.iloc[i]) else rv_now

    if t_now <= 0.0065 and rv_now <= rv_med_now * 1.25:
        return 1.00
    if rv_now > rv_q90_now or t_now > 0.012:
        return 0.40
    return 0.72


def rolling_beta(ra: pd.Series, rb: pd.Series, lookback: int) -> pd.Series:
    beta = ra.rolling(lookback).cov(rb) / rb.rolling(lookback).var().replace(0.0, np.nan)
    return beta.clip(-2.5, 2.5).fillna(1.0)


def pair_signal(sym_a: str, sym_b: str, data: Dict[str, pd.DataFrame], regime: float) -> Optional[Dict[str, Any]]:
    if sym_a not in data or sym_b not in data:
        return None

    a = data[sym_a]
    b = data[sym_b]
    idx = a.index.intersection(b.index)
    min_req = max(CORR_LOOKBACK, Z_LOOKBACK, BETA_LOOKBACK, 110)
    if len(idx) < min_req:
        return None

    pa = a.reindex(idx)["Close"].replace(0.0, np.nan)
    pb = b.reindex(idx)["Close"].replace(0.0, np.nan)
    if pa.isna().all() or pb.isna().all():
        return None

    la = np.log(pa)
    lb = np.log(pb)
    ra = la.diff()
    rb = lb.diff()

    beta = rolling_beta(ra, rb, BETA_LOOKBACK)
    spread = la - (beta * lb)
    z = robust_zscore(spread, Z_LOOKBACK)
    z_mom = z.diff(2)

    corr = ra.rolling(CORR_LOOKBACK).corr(rb).replace([np.inf, -np.inf], np.nan)
    spread_vol = spread.diff().rolling(24).std(ddof=0).replace(0.0, np.nan).clip(lower=0.0009, upper=1.0)
    spread_rsi = rsi(spread, 14)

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
    zm = float(z_mom.iloc[i]) if np.isfinite(z_mom.iloc[i]) else 0.0
    svi = float(spread_vol.iloc[i]) if np.isfinite(spread_vol.iloc[i]) else 1.0
    rsi_i = float(spread_rsi.iloc[i]) if np.isfinite(spread_rsi.iloc[i]) else 50.0
    csi = float(corr_stability.iloc[i]) if np.isfinite(corr_stability.iloc[i]) else 0.0
    liqi = float(liq_score.iloc[i]) if np.isfinite(liq_score.iloc[i]) else 1.0
    beta_i = float(abs(beta.iloc[i])) if np.isfinite(beta.iloc[i]) else 1.0
    beta_i = float(min(max(beta_i, 0.4), 2.0))

    can_trade = ci >= MIN_CORR and svi <= SPREAD_VOL_CAP and regime >= 0.40

    entry = "NONE"
    if can_trade:
        if zi <= -ENTRY_Z and zm >= -0.20:
            entry = "LONG_SPREAD"
        elif zi >= ENTRY_Z and zm <= 0.20:
            entry = "SHORT_SPREAD"

    divergence = min(max(abs(zi) / max(ENTRY_Z, 1e-6), 0.0), 3.0)
    corr_score = min(max(abs(ci), 0.0), 1.0)
    meanrev_bias = min(max(1.0 - abs(rsi_i - 50.0) / 50.0, 0.20), 1.20)
    vol_relief = min(max(SPREAD_VOL_CAP / max(svi, 1e-6), 0.40), 1.70)
    quality = divergence * corr_score * csi * meanrev_bias * vol_relief * liqi * regime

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

    notional_a = pair_notional / (1.0 + beta_i)
    notional_b = pair_notional - notional_a

    qty_a = int(max(0, np.floor(notional_a / px_a)))
    qty_b = int(max(0, np.floor(notional_b / px_b)))

    return {
        "pair": (sym_a, sym_b),
        "entry": entry,
        "z": zi,
        "corr": ci,
        "score": quality,
        "qty_a": qty_a,
        "qty_b": qty_b,
        "mean_exit_long": zi >= -EXIT_BAND,
        "mean_exit_short": zi <= EXIT_BAND,
        "stop_long": zi <= -STOP_Z,
        "stop_short": zi >= STOP_Z,
        "corr_break": ci < (MIN_CORR * 0.78),
        "momentum_break": abs(zm) > 0.65,
        "oscillator_break": (rsi_i < (RSI_FLOOR - 7.0)) or (rsi_i > (RSI_CEILING + 7.0)),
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

    should_exit = (
        bool(signal["corr_break"])
        or bool(signal["momentum_break"])
        or bool(signal["oscillator_break"])
        or hold_timeout
    )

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


def active_pair_count(positions: Dict[str, Dict[str, Any]]) -> int:
    active_symbols = [sym for sym, pos in positions.items() if abs(float(pos.get("qty", 0.0))) > 0.0]
    return int(np.ceil(len(active_symbols) / 2.0))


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

    idx: Optional[pd.DatetimeIndex] = None
    for df in data.values():
        idx = df.index if idx is None else idx.intersection(df.index)
    if idx is None or len(idx) < 200:
        log("insufficient aligned index for pair discovery")
        return

    close_df = pd.DataFrame({sym: data[sym].reindex(idx).ffill()["Close"] for sym in sorted(data.keys())}, index=idx)
    pair_pool = build_dynamic_pairs(close_df, PAIR_FORMATION_BARS, MAX_CANDIDATE_PAIRS, MIN_CORR * 0.86)
    if not pair_pool:
        pair_pool = build_dynamic_pairs(close_df, 180, MAX_CANDIDATE_PAIRS, 0.18)
    if not pair_pool:
        log("no eligible dynamic pairs")
        return

    pair_signals: List[Dict[str, Any]] = []
    for a, b in pair_pool:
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
    slots = max(0, MAX_ACTIVE_PAIRS - active_pair_count(positions))
    if slots <= 0:
        log("no pair slots left")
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
