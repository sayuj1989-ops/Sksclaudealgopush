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

STRATEGY_ID = "INTRA-SEASON-MOMO-V3-LIVE"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
INTERVAL = "15m"
PERIOD = "90d"
ENTRY_START = (9, 35)
ENTRY_CUTOFF = (14, 50)
SQUARE_OFF = (15, 15)

CAPITAL = 500_000.0
RISK_PER_TRADE = 0.0052
MAX_POSITION_PCT = 0.17
TOP_N_BASE = 3

SEASON_Z_MIN = 0.20
SLOT_BIAS_MIN = 0.00000
IMPULSE_MIN = 0.0004
VOLUME_MIN = 0.90
SL_ATR = 1.30
TRAIL_ATR = 1.40
RANK_BUFFER = 1.0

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


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def make_client(client_id: str, access_token: str):
    if HAS_V2 and DhanContext is not None:
        try:
            return dhanhq(DhanContext(client_id, access_token))
        except TypeError:
            return dhanhq(DhanContext(client_id=client_id, access_token=access_token))
    return dhanhq(client_id, access_token)


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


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

        if len(ndf) >= 260:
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


def market_regime(
    nifty_df: pd.DataFrame,
    close_df: pd.DataFrame,
    ema55_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
) -> pd.Series:
    n = nifty_df.reindex(idx).ffill().dropna()
    c = n["Close"]
    v = n["Volume"].replace(0.0, np.nan).ffill().fillna(1.0)

    e34 = ema(c, 34)
    e89 = ema(c, 89)
    trend_gap = ((e34 - e89) / c.replace(0.0, np.nan)).fillna(0.0)

    ret1 = c.pct_change().fillna(0.0)
    rv = ret1.rolling(26).std(ddof=0).fillna(0.0)
    rv_q85 = rv.rolling(180).quantile(0.85).fillna(rv.quantile(0.85))
    rv_q55 = rv.rolling(180).quantile(0.55).fillna(rv.quantile(0.55))

    vol_pulse = (v / v.rolling(35).median().replace(0.0, np.nan)).clip(lower=0.3, upper=3.5).fillna(1.0)
    breadth = (close_df > ema55_df).mean(axis=1).fillna(0.0)

    risk_on = (trend_gap > 0.004) & (rv < rv_q55 * 1.10) & (vol_pulse > 0.90) & (breadth > 0.52)
    risk_off = (trend_gap < -0.0025) | (rv > rv_q85 * 1.12) | (breadth < 0.35)
    compression = (rv < rv_q55 * 0.92) & (vol_pulse < 1.05)

    mult = pd.Series(0.62, index=idx)
    mult.loc[risk_on] = 1.10
    mult.loc[compression] = 0.82
    mult.loc[risk_off] = 0.40

    return mult.shift(1).fillna(0.62)


def entry_window_mask(idx: pd.DatetimeIndex) -> pd.Series:
    h = idx.hour
    m = idx.minute
    start_ok = (h > ENTRY_START[0]) | ((h == ENTRY_START[0]) & (m >= ENTRY_START[1]))
    end_ok = (h < ENTRY_CUTOFF[0]) | ((h == ENTRY_CUTOFF[0]) & (m <= ENTRY_CUTOFF[1]))
    return pd.Series(start_ok & end_ok, index=idx)


def is_square_off_time(ts: dt.datetime) -> bool:
    return (ts.hour > SQUARE_OFF[0]) or (ts.hour == SQUARE_OFF[0] and ts.minute >= SQUARE_OFF[1])


def intraday_vwap(
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    idx: pd.DatetimeIndex,
) -> pd.DataFrame:
    typical = (high_df + low_df + close_df) / 3.0
    day_key = pd.Series(idx.date, index=idx)
    pv = typical * vol_df
    cum_pv = pv.groupby(day_key).cumsum()
    cum_vol = vol_df.groupby(day_key).cumsum().replace(0.0, np.nan)
    return cum_pv / cum_vol


def rolling_slot_features(ret1: pd.DataFrame, idx: pd.DatetimeIndex) -> Tuple[pd.DataFrame, pd.DataFrame]:
    slot_key = pd.Series(idx.strftime("%H:%M"), index=idx)

    slot_mu_df = pd.DataFrame(index=idx, columns=ret1.columns, dtype=float)
    season_z_df = pd.DataFrame(index=idx, columns=ret1.columns, dtype=float)

    for sym in ret1.columns:
        s = ret1[sym].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        grouped = s.groupby(slot_key)
        slot_mu = grouped.transform(lambda g: g.shift(1).rolling(24, min_periods=8).mean())
        slot_sd = grouped.transform(lambda g: g.shift(1).rolling(24, min_periods=8).std(ddof=0))
        slot_mu_df[sym] = slot_mu.fillna(0.0)
        season_z_df[sym] = (slot_mu / slot_sd.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return slot_mu_df, season_z_df


def rotate_top_n(raw_long: pd.DataFrame, score_df: pd.DataFrame, top_n_series: pd.Series) -> pd.DataFrame:
    selected = pd.DataFrame(False, index=raw_long.index, columns=raw_long.columns)

    for ts in raw_long.index:
        row = score_df.loc[ts].where(raw_long.loc[ts], np.nan).dropna()
        if row.empty:
            continue
        n = int(np.clip(top_n_series.loc[ts], 1, 7))
        q_floor = float(row.quantile(0.35))
        filtered = row[row >= q_floor]
        if filtered.empty:
            continue
        selected.loc[ts, filtered.nlargest(n).index] = True

    return selected


def build_latest_plan(data: Dict[str, pd.DataFrame], nifty_df: pd.DataFrame) -> Tuple[pd.Timestamp, List[str], Dict[str, int], Dict[str, bool], Dict[str, float]]:
    idx = common_index(data, nifty_df)
    if len(idx) < 260:
        raise RuntimeError("insufficient_common_history")

    symbols = sorted(data.keys())

    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    high_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    low_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    vol_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)

    ema21_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    ema55_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    ema144_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    atr14_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    vol_ratio_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)

    for sym in symbols:
        frame = data[sym].reindex(idx).ffill()
        close_df[sym] = frame["Close"]
        high_df[sym] = frame["High"]
        low_df[sym] = frame["Low"]
        vol_df[sym] = frame["Volume"]
        ema21_df[sym] = ema(frame["Close"], 21)
        ema55_df[sym] = ema(frame["Close"], 55)
        ema144_df[sym] = ema(frame["Close"], 144)
        atr14_df[sym] = atr(frame["High"], frame["Low"], frame["Close"], 14)
        vol_ratio_df[sym] = frame["Volume"] / frame["Volume"].rolling(28).median().replace(0.0, np.nan)

    ret1 = close_df.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ret3 = close_df.pct_change(3).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ret12 = close_df.pct_change(12).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    slot_mu_df, season_z = rolling_slot_features(ret1, idx)
    impulse = (ret3 - (ret12 / 4.0)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    vwap_df = intraday_vwap(high_df, low_df, close_df, vol_df, idx)
    vwap_gap = ((close_df - vwap_df) / atr14_df.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    nifty_close = nifty_df.reindex(idx)["Close"].ffill()
    rel12 = ret12.sub(nifty_close.pct_change(12), axis=0).fillna(0.0)
    trend_strength = ((ema21_df - ema144_df) / close_df.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    regime_mult = market_regime(nifty_df, close_df, ema55_df, idx)

    breadth = (close_df > ema55_df).mean(axis=1).fillna(0.0)
    breadth_mult = pd.Series(0.78, index=idx)
    breadth_mult.loc[breadth > 0.62] = 1.10
    breadth_mult.loc[breadth < 0.40] = 0.58

    abs_impulse = impulse.abs()
    dispersion = abs_impulse.quantile(0.80, axis=1).sub(abs_impulse.quantile(0.20, axis=1), fill_value=0.0).fillna(0.0)
    dispersion_base = dispersion.rolling(120).median().replace(0.0, np.nan)
    dispersion_mult = (dispersion / dispersion_base).clip(lower=0.70, upper=1.28).fillna(1.0)

    combined_regime = (regime_mult * breadth_mult * dispersion_mult).clip(lower=0.30, upper=1.34)

    top_n_series = pd.Series(TOP_N_BASE, index=idx)
    top_n_series.loc[combined_regime > 1.08] = 5
    top_n_series.loc[combined_regime < 0.62] = 2
    top_n_series.loc[combined_regime < 0.46] = 1

    trend_ok = (close_df > ema21_df) & (ema21_df > ema55_df)
    season_ok = (season_z > SEASON_Z_MIN) | (slot_mu_df > SLOT_BIAS_MIN)
    impulse_ok = impulse > IMPULSE_MIN
    volume_ok = vol_ratio_df > VOLUME_MIN
    vwap_ok = (close_df > (vwap_df * 0.995)) & (vwap_gap.abs() < 2.6)
    relative_ok = rel12 > -0.030

    regime_flags = np.repeat((combined_regime > 0.35).to_numpy()[:, None], len(symbols), axis=1)
    regime_ok = pd.DataFrame(regime_flags, index=idx, columns=symbols)

    score = (
        (season_z * 42.0)
        + (slot_mu_df * 16000.0)
        + (impulse * 880.0)
        + (rel12 * 430.0)
        + ((vol_ratio_df - 1.0) * 4.2)
        + (trend_strength * 220.0)
        - (vwap_gap.abs() * 1.8)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    raw_long = trend_ok & season_ok & impulse_ok & volume_ok & vwap_ok & relative_ok & regime_ok
    adjusted_score = score.mul(combined_regime, axis=0)
    selected = rotate_top_n(raw_long, adjusted_score, top_n_series)

    rank_threshold = adjusted_score.where(selected).mean(axis=1).fillna(0.0)
    rank_drop = adjusted_score.lt(rank_threshold.sub(RANK_BUFFER), axis=0)

    trend_break = close_df < ema21_df
    vwap_break = close_df < vwap_df
    season_flip = season_z < -0.15
    impulse_break = impulse < (IMPULSE_MIN * 0.10)
    trail_break = close_df < (close_df.rolling(18).max() - atr14_df * TRAIL_ATR)

    sqoff = pd.Series(False, index=idx)
    sqoff.loc[(idx.hour > SQUARE_OFF[0]) | ((idx.hour == SQUARE_OFF[0]) & (idx.minute >= SQUARE_OFF[1]))] = True

    long_exit_raw = (
        (~selected)
        | rank_drop
        | trend_break
        | vwap_break
        | season_flip
        | impulse_break
        | trail_break
        | (combined_regime < 0.34).values[:, None]
        | sqoff.values[:, None]
    )

    if len(idx) < 3:
        raise RuntimeError("not_enough_bars_for_lag")

    decision_ts = idx[-2]
    if not bool(entry_window_mask(idx).loc[decision_ts]):
        return decision_ts, [], {}, {}, {}

    target_symbols = [sym for sym in symbols if bool(selected.loc[decision_ts, sym])]

    atr_pct = (atr14_df / close_df.replace(0.0, np.nan)).clip(lower=0.0015, upper=0.055)
    sl_pct = (atr_pct * SL_ATR).clip(lower=0.0040, upper=0.12)

    rank_pct = adjusted_score.rank(axis=1, pct=True).fillna(0.0).loc[decision_ts]
    season_conviction = (0.65 + season_z.clip(lower=0.0, upper=2.0) * 0.25).clip(lower=0.55, upper=1.25).loc[decision_ts]
    regime_scalar = float(combined_regime.loc[decision_ts])
    base_risk_rupees = CAPITAL * RISK_PER_TRADE * regime_scalar

    target_qty: Dict[str, int] = {}
    exit_flags: Dict[str, bool] = {}
    score_snapshot: Dict[str, float] = {}

    for sym in symbols:
        px = to_float(close_df.loc[decision_ts, sym])
        stop_pct = to_float(sl_pct.loc[decision_ts, sym], 0.02)
        score_snapshot[sym] = to_float(adjusted_score.loc[decision_ts, sym])
        exit_flags[sym] = bool(long_exit_raw.loc[decision_ts, sym])

        if px <= 0.0:
            continue

        conviction = (0.52 + to_float(rank_pct.get(sym, 0.0), 0.0)) * to_float(season_conviction.get(sym, 1.0), 1.0)
        stop_rupees = max(px * stop_pct, px * 0.004)
        qty_risk = (base_risk_rupees * conviction) / stop_rupees
        qty_cap = (CAPITAL * MAX_POSITION_PCT) / px
        qty = int(max(0, np.floor(min(qty_risk, qty_cap))))
        if qty > 0:
            target_qty[sym] = qty

    target_symbols = [sym for sym in target_symbols if target_qty.get(sym, 0) > 0]
    return decision_ts, target_symbols, target_qty, exit_flags, score_snapshot


def cget(obj: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in obj:
            return obj[key]
    return None


def get_open_positions(dhan: Any) -> Dict[str, int]:
    try:
        resp = dhan.get_positions()
    except Exception as exc:
        log(f"positions_fetch_failed: {exc}")
        return {}

    rows: List[Dict[str, Any]] = []
    if isinstance(resp, list):
        rows = resp
    elif isinstance(resp, dict):
        payload = cget(resp, "data", "Data", "positions", "Positions")
        if isinstance(payload, list):
            rows = payload

    out: Dict[str, int] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue

        sec_id = str(cget(row, "securityId", "security_id", "SecurityId", "tradingSymbol", "symbol") or "")
        symbol = SECURITY_TO_SYMBOL.get(sec_id)
        if not symbol and isinstance(sec_id, str) and sec_id.endswith(".NS"):
            symbol = sec_id
        if not symbol:
            continue

        qty = to_float(cget(row, "netQty", "net_qty", "netQuantity", "quantity", "qty"), 0.0)
        if qty == 0:
            buy_qty = to_float(cget(row, "buyQty", "buy_qty"), 0.0)
            sell_qty = to_float(cget(row, "sellQty", "sell_qty"), 0.0)
            qty = buy_qty - sell_qty

        if qty > 0:
            out[symbol] = int(abs(qty))

    return out


def place_market_order(dhan: Any, symbol: str, side: str, qty: int, dry_run: bool) -> None:
    if qty <= 0:
        return

    security_id, exchange_segment = SYMBOL_MAP[symbol]

    if dry_run:
        log(f"[DRY_RUN] {side} {symbol} qty={qty}")
        return

    try:
        dhan.place_order(
            security_id=str(security_id),
            exchange_segment=exchange_segment,
            transaction_type=side,
            quantity=int(qty),
            order_type="MARKET",
            product_type="INTRA",
            price=0,
            trigger_price=0,
            validity="DAY",
        )
        log(f"order_placed side={side} symbol={symbol} qty={qty}")
    except Exception as exc:
        log(f"order_failed side={side} symbol={symbol} qty={qty} error={exc}")


def main() -> None:
    dry_run = parse_bool(globals().get("DRY_RUN", False))

    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")

    if not isinstance(client_id, str):
        client_id = str(client_id)
    if not isinstance(access_token, str):
        access_token = str(access_token)

    if dhanhq is None:
        raise RuntimeError("dhanhq package unavailable in this runtime")
    if not client_id or not access_token:
        raise RuntimeError("Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN")

    symbols = list(SYMBOL_MAP.keys())
    data, nifty_df = fetch_universe_data(symbols, period=PERIOD, interval=INTERVAL)

    decision_ts, targets, target_qty, exit_flags, score_snapshot = build_latest_plan(data, nifty_df)

    log(f"decision_bar={decision_ts} targets={targets}")
    if targets:
        top_text = ", ".join([f"{s}:{score_snapshot.get(s, 0.0):.2f}" for s in targets])
        log(f"target_scores={top_text}")

    dhan = make_client(client_id, access_token)
    open_positions = get_open_positions(dhan)
    log(f"open_positions={open_positions}")

    now = now_ist()
    if is_square_off_time(now):
        log("square_off_time reached; closing open positions")
        for sym, qty in open_positions.items():
            place_market_order(dhan, sym, "SELL", qty, dry_run)
        return

    target_set = set(targets)

    for sym, qty in open_positions.items():
        should_exit = sym not in target_set or bool(exit_flags.get(sym, True))
        if should_exit:
            place_market_order(dhan, sym, "SELL", qty, dry_run)

    for sym in targets:
        if sym in open_positions:
            continue
        qty = int(target_qty.get(sym, 0))
        if qty > 0:
            place_market_order(dhan, sym, "BUY", qty, dry_run)


if __name__ == "__main__":
    main()
