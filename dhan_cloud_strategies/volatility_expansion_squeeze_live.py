from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Tuple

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

STRATEGY_ID = "VOL-EXP-SQZ-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
INTERVAL = "30m"
PERIOD = "90d"
ENTRY_START = (9, 45)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.006
MAX_POSITION_PCT = 0.20
TOP_N_BASE = 3
MAX_OPEN_POS = 5

COMPRESSION_Q = 0.22
RELEASE_MIN = 0.15
VOLUME_MIN = 1.10
SL_ATR = 1.65
TP_ATR = 2.40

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
NIFTY_SYMBOL = "^NSEI"


def now_ist() -> dt.datetime:
    return dt.datetime.now(tz=IST)


def log(msg: str) -> None:
    print(f"[{STRATEGY_ID}] {now_ist():%Y-%m-%d %H:%M:%S} {msg}")


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def make_client(client_id: str, access_token: str):
    if HAS_V2 and DhanContext is not None:
        try:
            return dhanhq(DhanContext(client_id, access_token))
        except TypeError:
            return dhanhq(DhanContext(client_id=client_id, access_token=access_token))
    return dhanhq(client_id, access_token)


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=max(3, period // 4)).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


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


def fetch_universe_data(symbols: List[str], period: str = PERIOD, interval: str = INTERVAL) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    data: Dict[str, pd.DataFrame] = {}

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
        log(f"bulk fetch error: {exc}")
        raw = pd.DataFrame()

    for sym in symbols:
        frame = pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            base = sym.replace(".NS", "")
            top = raw.columns.get_level_values(0)
            if sym in top:
                frame = raw[sym]
            elif base in top:
                frame = raw[base]

        if frame.empty:
            try:
                frame = yf.download(sym, period=period, interval=interval, auto_adjust=True, progress=False)
            except Exception:
                frame = pd.DataFrame()

        try:
            ndf = normalize_ohlcv(frame)
        except Exception:
            continue

        if len(ndf) >= 160:
            data[sym] = ndf

    try:
        nifty_raw = yf.download(NIFTY_SYMBOL, period=period, interval=interval, auto_adjust=True, progress=False)
        nifty_df = normalize_ohlcv(nifty_raw)
    except Exception as exc:
        raise RuntimeError(f"nifty_fetch_failed: {exc}")

    if len(data) < 24 or nifty_df.empty:
        raise RuntimeError(f"insufficient_data symbols={len(data)}")

    return data, nifty_df


def common_index(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = nifty_df.index
    for df in data.values():
        idx = idx.intersection(df.index)
    return idx.sort_values()


def regime_and_top_n(nifty_df: pd.DataFrame, idx: pd.DatetimeIndex, ts: pd.Timestamp) -> Tuple[float, int]:
    n = nifty_df.reindex(idx).ffill().dropna()
    c = n["Close"]
    e34 = ema(c, 34)
    e144 = ema(c, 144)

    rv = c.pct_change().rolling(28).std().fillna(0.0)
    rv_q80 = rv.rolling(180).quantile(0.80).fillna(rv.quantile(0.80))
    rv_q92 = rv.rolling(180).quantile(0.92).fillna(rv.quantile(0.92))

    risk_on = bool((e34.loc[ts] > e144.loc[ts]) and (rv.loc[ts] <= rv_q80.loc[ts] * 1.10))
    stressed = bool(rv.loc[ts] >= rv_q92.loc[ts])

    if stressed:
        return 0.55, max(1, TOP_N_BASE - 1)
    if risk_on:
        return 1.15, TOP_N_BASE + 1
    return 0.85, TOP_N_BASE


def in_entry_window(ts: dt.datetime) -> bool:
    hhmm = (ts.hour, ts.minute)
    return ENTRY_START <= hhmm <= ENTRY_CUTOFF


def is_square_off_time(ts: dt.datetime) -> bool:
    return (ts.hour, ts.minute) >= SQUARE_OFF


def cget(obj: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in obj:
            return obj[key]
    return None


def get_open_positions(dhan: Any) -> Dict[str, Dict[str, float]]:
    payload: Any = None

    try:
        payload = dhan.get_positions()
    except Exception:
        try:
            payload = dhan.positions()
        except Exception:
            payload = None

    records: List[Dict[str, Any]] = []
    if isinstance(payload, dict):
        for key in ["data", "results", "positions"]:
            value = payload.get(key)
            if isinstance(value, list):
                records = value
                break
    elif isinstance(payload, list):
        records = payload

    out: Dict[str, Dict[str, float]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue

        sec_id = str(cget(rec, "securityId", "security_id", "securityid") or "")
        symbol = SECURITY_TO_SYMBOL.get(sec_id)
        if symbol is None:
            continue

        net_qty = to_float(cget(rec, "netQty", "net_qty", "netQuantity", "quantity"), 0.0)
        if abs(net_qty) < 1e-9:
            continue

        avg_price = to_float(cget(rec, "avgPrice", "avg_price", "buyAvg", "sellAvg", "costPrice"), 0.0)
        out[symbol] = {
            "qty": net_qty,
            "avg_price": avg_price,
        }

    return out


def place_market_order(dhan: Any, symbol: str, side: str, qty: int, dry_run: bool) -> None:
    if qty <= 0:
        return

    security_id, exchange_segment = SYMBOL_MAP[symbol]
    payload = {
        "security_id": security_id,
        "exchange_segment": exchange_segment,
        "transaction_type": side,
        "quantity": int(qty),
        "order_type": "MARKET",
        "product_type": "INTRA",
    }

    if dry_run:
        log(f"DRY_RUN order {side} {symbol} qty={qty}")
        return

    try:
        dhan.place_order(**payload)
    except TypeError:
        alt_payload = {
            "security_id": security_id,
            "exchange_segment": exchange_segment,
            "transaction_type": side,
            "qty": int(qty),
            "order_type": "MARKET",
            "product_type": "INTRA",
        }
        dhan.place_order(**alt_payload)


def build_candidates(
    data: Dict[str, pd.DataFrame],
    idx: pd.DatetimeIndex,
    decision_ts: pd.Timestamp,
    regime_mult: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for sym, df in data.items():
        w = df.reindex(idx).ffill().dropna()
        if len(w) < 80 or decision_ts not in w.index:
            continue

        c = w["Close"]
        h = w["High"]
        l = w["Low"]
        v = w["Volume"]

        e21 = ema(c, 21)
        e55 = ema(c, 55)
        e144 = ema(c, 144)
        atr_v = atr(h, l, c, 14)

        bb_mid = sma(c, 20)
        bb_std = c.rolling(20, min_periods=10).std().fillna(0.0)
        bb_up = bb_mid + 2.0 * bb_std
        bb_dn = bb_mid - 2.0 * bb_std
        bb_width = ((bb_up - bb_dn) / bb_mid.replace(0.0, np.nan)).fillna(0.0).clip(lower=0.0)

        kc_mid = ema(c, 20)
        kc_up = kc_mid + 1.5 * atr_v
        kc_dn = kc_mid - 1.5 * atr_v
        kc_width = ((kc_up - kc_dn) / kc_mid.replace(0.0, np.nan)).fillna(0.0).clip(lower=1e-8)

        compression = (bb_width / kc_width).clip(0.0, 5.0)
        comp_min = compression.rolling(120, min_periods=20).min()
        comp_max = compression.rolling(120, min_periods=20).max()
        comp_span = (comp_max - comp_min).replace(0.0, np.nan)
        compression_pct = ((compression - comp_min) / comp_span).fillna(0.5)

        width_delta = (bb_width - bb_width.rolling(5, min_periods=2).mean())
        width_delta = width_delta / bb_width.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
        width_delta = width_delta.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        vol_ratio = (v / v.rolling(20, min_periods=5).mean().replace(0.0, np.nan)).fillna(1.0)
        mom = c.pct_change(4).fillna(0.0)
        breakout_up = c > h.shift(1).rolling(20, min_periods=5).max()
        breakout_dn = c < l.shift(1).rolling(20, min_periods=5).min()

        released = (compression_pct.shift(1) <= COMPRESSION_Q) & (compression_pct > COMPRESSION_Q)
        released &= width_delta > RELEASE_MIN

        long_ok = bool(
            released.loc[decision_ts]
            and breakout_up.loc[decision_ts]
            and (e21.loc[decision_ts] > e55.loc[decision_ts] > e144.loc[decision_ts])
            and (vol_ratio.loc[decision_ts] >= VOLUME_MIN)
            and (mom.loc[decision_ts] > 0.0)
        )
        short_ok = bool(
            released.loc[decision_ts]
            and breakout_dn.loc[decision_ts]
            and (e21.loc[decision_ts] < e55.loc[decision_ts] < e144.loc[decision_ts])
            and (vol_ratio.loc[decision_ts] >= VOLUME_MIN)
            and (mom.loc[decision_ts] < 0.0)
        )

        score_base = float(max(width_delta.loc[decision_ts], 0.0) * min(vol_ratio.loc[decision_ts], 3.0))
        long_alpha = float(max((e55.loc[decision_ts] - e144.loc[decision_ts]) / max(c.loc[decision_ts], 1e-6), 0.0))
        short_alpha = float(max((e144.loc[decision_ts] - e55.loc[decision_ts]) / max(c.loc[decision_ts], 1e-6), 0.0))

        long_score = score_base * (1.0 + long_alpha * 90.0)
        short_score = score_base * (1.0 + short_alpha * 90.0)

        atr_pct = float(max(atr_v.loc[decision_ts] / max(c.loc[decision_ts], 1e-6), 0.0032))
        conv = float(np.clip(score_base, 0.25, 1.8))
        size_frac = float(np.clip((RISK_PER_TRADE * conv * regime_mult) / atr_pct, 0.0, MAX_POSITION_PCT))

        row = {
            "symbol": sym,
            "price": float(c.loc[decision_ts]),
            "ema21": float(e21.loc[decision_ts]),
            "atr": float(atr_v.loc[decision_ts]),
            "size_frac": size_frac,
            "long_ok": long_ok,
            "short_ok": short_ok,
            "long_score": long_score,
            "short_score": short_score,
        }
        rows.append(row)

    return rows


def main() -> None:
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    dry_run = parse_bool(globals().get("DRY_RUN", False))

    if dhanhq is None:
        raise RuntimeError("dhanhq package unavailable in this runtime")
    if not client_id or not access_token:
        raise RuntimeError("Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN")

    dhan = make_client(client_id, access_token)
    symbols = list(SYMBOL_MAP.keys())

    log("Fetching universe data")
    data, nifty_df = fetch_universe_data(symbols)
    idx = common_index(data, nifty_df)
    if len(idx) < 80:
        raise RuntimeError("insufficient_common_index")

    decision_ts = idx[-2]
    now = now_ist()
    regime_mult, top_n = regime_and_top_n(nifty_df, idx, decision_ts)

    log(f"Decision bar={decision_ts} regime_mult={regime_mult:.2f} top_n={top_n}")

    positions = get_open_positions(dhan)

    if is_square_off_time(now):
        log("square_off_time reached; closing open positions")
        for symbol, pos in positions.items():
            qty = int(abs(pos["qty"]))
            side = "SELL" if pos["qty"] > 0 else "BUY"
            place_market_order(dhan, symbol, side, qty, dry_run)
        return

    candidates = build_candidates(data, idx, decision_ts, regime_mult)

    for sym, pos in positions.items():
        if sym not in data:
            continue

        px = data[sym].reindex(idx).ffill().loc[decision_ts, "Close"]
        e21 = ema(data[sym].reindex(idx).ffill()["Close"], 21).loc[decision_ts]
        atv = atr(
            data[sym].reindex(idx).ffill()["High"],
            data[sym].reindex(idx).ffill()["Low"],
            data[sym].reindex(idx).ffill()["Close"],
            14,
        ).loc[decision_ts]

        avg_price = pos["avg_price"] if pos["avg_price"] > 0 else float(px)
        qty = int(abs(pos["qty"]))

        if pos["qty"] > 0:
            stop_hit = float(px) <= avg_price - SL_ATR * float(atv)
            tgt_hit = float(px) >= avg_price + TP_ATR * float(atv)
            trend_break = float(px) < float(e21)
            if stop_hit or tgt_hit or trend_break:
                place_market_order(dhan, sym, "SELL", qty, dry_run)
        else:
            stop_hit = float(px) >= avg_price + SL_ATR * float(atv)
            tgt_hit = float(px) <= avg_price - TP_ATR * float(atv)
            trend_break = float(px) > float(e21)
            if stop_hit or tgt_hit or trend_break:
                place_market_order(dhan, sym, "BUY", qty, dry_run)

    if not in_entry_window(now):
        log("outside entry window; entries skipped")
        return

    open_symbols = set(positions.keys())
    remaining = max(0, min(MAX_OPEN_POS, top_n) - len(open_symbols))
    if remaining <= 0:
        log("max open positions reached; entries skipped")
        return

    long_rows = [r for r in candidates if r["long_ok"]]
    short_rows = [r for r in candidates if r["short_ok"]]

    long_rows.sort(key=lambda x: x["long_score"], reverse=True)
    short_rows.sort(key=lambda x: x["short_score"], reverse=True)

    picks: List[Tuple[str, str, float, float]] = []
    li = 0
    si = 0
    while len(picks) < remaining and (li < len(long_rows) or si < len(short_rows)):
        long_score = long_rows[li]["long_score"] if li < len(long_rows) else -1.0
        short_score = short_rows[si]["short_score"] if si < len(short_rows) else -1.0

        if long_score >= short_score and li < len(long_rows):
            row = long_rows[li]
            li += 1
            if row["symbol"] in open_symbols:
                continue
            picks.append((row["symbol"], "BUY", row["price"], row["size_frac"]))
            open_symbols.add(row["symbol"])
        elif si < len(short_rows):
            row = short_rows[si]
            si += 1
            if row["symbol"] in open_symbols:
                continue
            picks.append((row["symbol"], "SELL", row["price"], row["size_frac"]))
            open_symbols.add(row["symbol"])
        else:
            break

    for symbol, side, price, size_frac in picks:
        notional = CAPITAL * size_frac
        qty = int(max(1, np.floor(notional / max(price, 1e-6))))
        place_market_order(dhan, symbol, side, qty, dry_run)

    log(f"cycle complete; entries_submitted={len(picks)}")


if __name__ == "__main__":
    main()
