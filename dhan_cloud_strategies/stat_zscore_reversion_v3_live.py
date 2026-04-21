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

STRATEGY_ID = "STAT-ZSCORE-REVERT-V3-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

INTERVAL = "15m"
PERIOD = "75d"
ENTRY_START = (9, 35)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF = (15, 15)
MAX_HOLD_MINUTES = 195

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0060
MAX_POSITION_PCT = 0.24

Z_WINDOW = 40
Z_ENTRY = 1.85
Z_EXIT = 0.30
VWAP_DEV_ENTRY = 1.00
RSI_FAST_LOW = 19
RSI_FAST_HIGH = 81
ADX_CAP = 21
EDGE_MIN = 0.95
SL_ATR = 1.30
TP_ATR = 1.75
TRAIL_ATR = 1.05
COOLDOWN_BARS = 6

SYMBOL_MAP: Dict[str, Tuple[str, str]] = {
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


def in_entry_window(ts: dt.datetime) -> bool:
    h, m = ts.hour, ts.minute
    start_ok = (h > ENTRY_START[0]) or (h == ENTRY_START[0] and m >= ENTRY_START[1])
    end_ok = (h < ENTRY_CUTOFF[0]) or (h == ENTRY_CUTOFF[0] and m <= ENTRY_CUTOFF[1])
    return start_ok and end_ok


def is_square_off_time(ts: dt.datetime) -> bool:
    h, m = ts.hour, ts.minute
    return (h > SQUARE_OFF[0]) or (h == SQUARE_OFF[0] and m >= SQUARE_OFF[1])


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


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    tr = pd.concat(
        [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr_s = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)

    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)) * 100.0
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(20.0)


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0)).abs()
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    date_key = df.index.tz_convert("Asia/Kolkata").date
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    num = (typical * df["Volume"]).groupby(date_key).cumsum()
    den = df["Volume"].groupby(date_key).cumsum().replace(0.0, np.nan)
    return (num / den).ffill()


def robust_zscore(series: pd.Series, window: int = Z_WINDOW) -> pd.Series:
    med = series.rolling(window, min_periods=max(10, window // 3)).median()
    mad = (series - med).abs().rolling(window, min_periods=max(10, window // 3)).median()
    sigma = (mad * 1.4826).replace(0.0, np.nan)
    out = (series - med) / sigma
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def fetch_universe_data(symbols: List[str], period: str = PERIOD, interval: str = INTERVAL) -> Dict[str, pd.DataFrame]:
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
        frame = pd.DataFrame()
        if not raw.empty and isinstance(raw.columns, pd.MultiIndex):
            top = raw.columns.get_level_values(0)
            base = sym.replace(".NS", "")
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
            norm = normalize_ohlcv(frame)
        except Exception:
            continue

        if len(norm) >= 220:
            out[sym] = norm

    return out


def fetch_nifty(period: str = PERIOD, interval: str = INTERVAL) -> pd.DataFrame:
    try:
        df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=True, progress=False)
        return normalize_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def market_regime_ok(nifty_df: pd.DataFrame) -> Tuple[bool, float]:
    if len(nifty_df) < 80:
        return False, 0.50

    c = nifty_df["Close"]
    h = nifty_df["High"]
    l = nifty_df["Low"]
    i = -2

    adx_n = adx(h, l, c, 14).iloc[i]
    trend_abs = abs((c.iloc[i] / ema(c, 55).iloc[i]) - 1.0)
    rv = c.pct_change().rolling(26).std().iloc[i]
    rv_med = c.pct_change().rolling(26).std().rolling(180).median().iloc[i]

    rv_med_safe = rv_med if np.isfinite(rv_med) and rv_med > 0 else max(1e-6, float(c.pct_change().std()))
    mr_ok = bool((adx_n <= ADX_CAP + 2.0) and (trend_abs <= 0.018) and (rv <= rv_med_safe * 1.55))

    risk_mult = 0.58
    if mr_ok:
        risk_mult = 1.0
    if adx_n < ADX_CAP - 3.0:
        risk_mult = max(risk_mult, 1.12)
    if rv > rv_med_safe * 1.75:
        risk_mult = min(risk_mult, 0.42)

    return mr_ok, risk_mult


def evaluate_symbol(sym: str, df: pd.DataFrame, mr_ok: bool, risk_mult: float) -> Optional[Dict[str, Any]]:
    if len(df) < 120:
        return None

    cpx = df["Close"]
    hpx = df["High"]
    lpx = df["Low"]
    vol = df["Volume"]

    i = -2
    ret1 = cpx.pct_change()
    z_ret = robust_zscore(ret1, Z_WINDOW)
    atr_s = atr(hpx, lpx, cpx, 14)
    vw = session_vwap(df)
    vwap_dev = ((cpx - vw) / atr_s.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    rsi3 = rsi(cpx, 3)
    rsi14 = rsi(cpx, 14)
    adx14 = adx(hpx, lpx, cpx, 14)

    vol_ratio = (vol / ema(vol, 32).replace(0.0, np.nan)).clip(lower=0.2, upper=4.0).fillna(1.0)
    mean_pull = (ema(cpx, 8) / ema(cpx, 34) - 1.0).fillna(0.0)

    zv = float(z_ret.iloc[i])
    vdev = float(vwap_dev.iloc[i])
    r3 = float(rsi3.iloc[i])
    r14 = float(rsi14.iloc[i])
    adxv = float(adx14.iloc[i])
    volr = float(vol_ratio.iloc[i])
    pull = float(mean_pull.iloc[i])

    long_cond = bool(
        mr_ok
        and (zv <= -Z_ENTRY)
        and (vdev <= -VWAP_DEV_ENTRY)
        and (r3 <= RSI_FAST_LOW)
        and (adxv <= ADX_CAP)
        and (volr >= 0.85)
        and (pull <= 0.015)
    )
    short_cond = bool(
        mr_ok
        and (zv >= Z_ENTRY)
        and (vdev >= VWAP_DEV_ENTRY)
        and (r3 >= RSI_FAST_HIGH)
        and (adxv <= ADX_CAP)
        and (volr >= 0.85)
        and (pull >= -0.015)
    )

    long_score = float(
        (max(0.0, -zv) * 0.48)
        + (max(0.0, -vdev) * 0.33)
        + (max(0.0, (50.0 - r3) / 50.0) * 0.12)
        + (max(0.0, volr - 0.8) * 0.07)
    )
    short_score = float(
        (max(0.0, zv) * 0.48)
        + (max(0.0, vdev) * 0.33)
        + (max(0.0, (r3 - 50.0) / 50.0) * 0.12)
        + (max(0.0, volr - 0.8) * 0.07)
    )

    side = ""
    score = 0.0
    if long_cond and long_score >= short_score and long_score >= EDGE_MIN:
        side = "BUY"
        score = long_score
    elif short_cond and short_score > long_score and short_score >= EDGE_MIN:
        side = "SELL"
        score = short_score

    if not side:
        return None

    price = float(cpx.iloc[i])
    atr_val = float(atr_s.iloc[i])
    if not np.isfinite(price) or not np.isfinite(atr_val) or price <= 0 or atr_val <= 0:
        return None

    conviction = float(np.clip(score, 0.65, 2.0))
    risk_rupees = CAPITAL * RISK_PER_TRADE * risk_mult * conviction
    stop_rupees = max(atr_val * SL_ATR, price * 0.0035)
    qty_risk = risk_rupees / stop_rupees
    qty_cap = (CAPITAL * MAX_POSITION_PCT) / price
    qty = int(np.floor(max(0.0, min(qty_risk, qty_cap))))

    if qty < 1:
        return None

    return {
        "symbol": sym,
        "side": side,
        "score": score,
        "qty": qty,
        "price": price,
        "atr": atr_val,
        "z": zv,
        "vdev": vdev,
        "rsi14": r14,
    }


def pick_candidate(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    mr_ok, risk_mult = market_regime_ok(nifty_df)
    best: Optional[Dict[str, Any]] = None

    for sym, df in data.items():
        cand = evaluate_symbol(sym, df, mr_ok, risk_mult)
        if cand is None:
            continue
        if best is None or float(cand["score"]) > float(best["score"]):
            best = cand

    return best


def get_positions(client: Any) -> List[Dict[str, Any]]:
    try:
        resp = client.get_positions()
    except Exception as exc:
        log(f"get_positions failed: {exc}")
        return []

    rows: List[Dict[str, Any]] = []
    if isinstance(resp, list):
        rows = [r for r in resp if isinstance(r, dict)]
    elif isinstance(resp, dict):
        if isinstance(resp.get("data"), list):
            rows = [r for r in resp["data"] if isinstance(r, dict)]
        elif isinstance(resp.get("positions"), list):
            rows = [r for r in resp["positions"] if isinstance(r, dict)]

    out: List[Dict[str, Any]] = []
    for row in rows:
        qty = float(c(row, "netQty", "net_qty", "quantity", "qty", default=0) or 0)
        if abs(qty) < 1:
            continue

        security_id = str(c(row, "securityId", "security_id", default=""))
        symbol = SECURITY_TO_SYMBOL.get(security_id)
        if not symbol:
            continue

        entry_px = float(c(row, "avgPrice", "avg_price", "costPrice", "buyAvg", "sellAvg", default=0) or 0)
        ltp = float(c(row, "lastTradedPrice", "ltp", "last_price", default=0) or 0)
        entry_ts = parse_entry_time(c(row, "lastUpdatedTime", "updatedAt", "entryTime", "createTime", default=None))

        out.append(
            {
                "symbol": symbol,
                "security_id": security_id,
                "qty": int(qty),
                "side": "LONG" if qty > 0 else "SHORT",
                "entry_price": entry_px,
                "ltp": ltp,
                "entry_time": entry_ts,
            }
        )

    return out


def place_market_order(client: Any, security_id: str, side: str, qty: int) -> bool:
    if qty <= 0:
        return False

    payload = {
        "security_id": str(security_id),
        "exchange_segment": "NSE_EQ",
        "transaction_type": side,
        "quantity": int(qty),
        "order_type": "MARKET",
        "product_type": "INTRA",
        "validity": "DAY",
    }

    try:
        client.place_order(**payload)
        log(f"Order placed: {side} {qty} sec_id={security_id}")
        return True
    except TypeError:
        try:
            payload.pop("validity", None)
            client.place_order(**payload)
            log(f"Order placed (legacy payload): {side} {qty} sec_id={security_id}")
            return True
        except Exception as exc:
            log(f"place_order legacy failed: {exc}")
            return False
    except Exception as exc:
        log(f"place_order failed: {exc}")
        return False


def close_position(client: Any, pos: Dict[str, Any]) -> bool:
    qty = abs(int(pos["qty"]))
    side = "SELL" if pos["side"] == "LONG" else "BUY"
    return place_market_order(client, str(pos["security_id"]), side, qty)


def should_exit_position(df: pd.DataFrame, pos: Dict[str, Any], opposite_candidate: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
    if len(df) < 120:
        return False, "insufficient_bars"

    cpx = df["Close"]
    hpx = df["High"]
    lpx = df["Low"]
    i = -2

    ret1 = cpx.pct_change()
    z_ret = robust_zscore(ret1, Z_WINDOW)
    atr_s = atr(hpx, lpx, cpx, 14)
    vw = session_vwap(df)
    rsi14 = rsi(cpx, 14)
    adx14 = adx(hpx, lpx, cpx, 14)

    price = float(cpx.iloc[i])
    atr_val = float(atr_s.iloc[i])
    z_now = float(z_ret.iloc[i])
    rsi_now = float(rsi14.iloc[i])
    adx_now = float(adx14.iloc[i])
    vwap_now = float(vw.iloc[i])

    entry_px = float(pos.get("entry_price", 0) or 0)
    if entry_px <= 0:
        entry_px = price

    side = str(pos.get("side", "LONG"))

    if side == "LONG":
        stat_exit = (z_now >= -Z_EXIT) or (price >= vwap_now) or (rsi_now >= 57) or (adx_now > ADX_CAP + 7)
        stop_px = entry_px - (SL_ATR * atr_val)
        target_px = entry_px + (TP_ATR * atr_val)

        entry_ts = pos.get("entry_time")
        if isinstance(entry_ts, dt.datetime):
            recent = cpx[cpx.index >= pd.Timestamp(entry_ts)]
            hi = float(recent.max()) if len(recent) else price
        else:
            hi = float(cpx.iloc[max(0, len(cpx) - 24):].max())
        trail_px = hi - (TRAIL_ATR * atr_val)

        risk_exit = (price <= stop_px) or (price >= target_px) or (price <= trail_px)
    else:
        stat_exit = (z_now <= Z_EXIT) or (price <= vwap_now) or (rsi_now <= 43) or (adx_now > ADX_CAP + 7)
        stop_px = entry_px + (SL_ATR * atr_val)
        target_px = entry_px - (TP_ATR * atr_val)

        entry_ts = pos.get("entry_time")
        if isinstance(entry_ts, dt.datetime):
            recent = cpx[cpx.index >= pd.Timestamp(entry_ts)]
            lo = float(recent.min()) if len(recent) else price
        else:
            lo = float(cpx.iloc[max(0, len(cpx) - 24):].min())
        trail_px = lo + (TRAIL_ATR * atr_val)

        risk_exit = (price >= stop_px) or (price <= target_px) or (price >= trail_px)

    time_exit = False
    entry_time = pos.get("entry_time")
    if isinstance(entry_time, dt.datetime):
        age_min = (now_ist() - entry_time).total_seconds() / 60.0
        time_exit = age_min >= MAX_HOLD_MINUTES

    rotate_exit = False
    if opposite_candidate is not None:
        same_symbol = opposite_candidate.get("symbol") == pos.get("symbol")
        desired_side = "LONG" if opposite_candidate.get("side") == "BUY" else "SHORT"
        rotate_exit = (not same_symbol) or (desired_side != side)

    if risk_exit:
        return True, "risk_exit"
    if stat_exit:
        return True, "signal_exit"
    if time_exit:
        return True, "time_exit"
    if rotate_exit:
        return True, "rotation_exit"

    return False, "hold"


def main() -> None:
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")

    if not client_id or not access_token:
        log("Missing DHAN credentials in globals; aborting.")
        return

    if dhanhq is None:
        log("dhanhq package unavailable in runtime.")
        return

    now = now_ist()
    try:
        client = make_client(client_id, access_token)
    except Exception as exc:
        log(f"Client init failed: {exc}")
        return

    data = fetch_universe_data(list(SYMBOL_MAP.keys()))
    nifty_df = fetch_nifty()
    if len(data) < 24 or nifty_df.empty:
        log(f"Insufficient data fetched: symbols={len(data)} nifty_empty={nifty_df.empty}")
        return

    candidate = pick_candidate(data, nifty_df)
    if candidate:
        log(
            "candidate "
            f"{candidate['symbol']} side={candidate['side']} score={candidate['score']:.2f} qty={candidate['qty']} "
            f"z={candidate['z']:.2f} vdev={candidate['vdev']:.2f}"
        )
    else:
        log("No entry candidate this cycle.")

    positions = get_positions(client)
    if positions:
        log(f"Open positions detected: {len(positions)}")
    else:
        log("No open positions.")

    if is_square_off_time(now):
        for pos in positions:
            close_position(client, pos)
        log("Square-off complete.")
        return

    for pos in positions:
        sym = str(pos["symbol"])
        df = data.get(sym)
        if df is None or len(df) < 120:
            continue

        should_exit, reason = should_exit_position(df, pos, candidate)
        if should_exit:
            ok = close_position(client, pos)
            log(f"Exit {sym} reason={reason} success={ok}")

    positions_after = get_positions(client)
    if positions_after:
        log("Existing position remains; skip new entries to keep single-symbol concentration.")
        return

    if not in_entry_window(now):
        log("Outside entry window; no new entries.")
        return

    if candidate is None:
        return

    sec_id = SYMBOL_MAP[candidate["symbol"]][0]
    placed = place_market_order(client, sec_id, candidate["side"], int(candidate["qty"]))
    if placed:
        log(f"Entry sent for {candidate['symbol']} qty={candidate['qty']} side={candidate['side']}")


if __name__ == "__main__":
    main()
