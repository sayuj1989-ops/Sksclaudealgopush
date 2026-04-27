"""
Dhan Cloud Beta Strategy: EQ-04 — NSE Midcap Gap V8 (JUNIORBEES)
─────────────────────────────────────────────────────────────────
Ported from: openalgo/strategies/nse_midcap_gap_v8_strategy.py
Backtest:    Sharpe 3.028 | PF 1.814 | WR 50.9% | DD 0.4% | N=53 (2023-04 to 2026-04)
Status:      v2 probation (60-day live at 10% size — promote if live PF > 1.8)

Signal Logic (frozen from V8 backtest):
  LONG  : EMA(21) crosses above EMA(89)  AND  ADX(14) > 15  AND  RSI(14) > 50
  SHORT : EMA(21) crosses below EMA(89)  AND  ADX(14) > 15  AND  RSI(14) < 42
  EXIT  : Opposite signal  OR  ATR(14)-based SL/TP  OR  15:15 IST square-off
  Signals shifted +1 bar to prevent look-ahead.

Instrument: JUNIORBEES (Nippon Nifty Next 50 Junior BeES ETF)
Exchange:   NSE_EQ  |  Security ID: 10939  |  Product: INTRADAY (MIS)

Deployment:
  1. Paste this entire file into Dhan Cloud Beta → New Strategy → Python
  2. Dependencies tab (ONE package per line, no commas):
         yfinance
         pandas
         numpy
         dhanhq
  3. Env Variables tab:
         DHAN_CLIENT_ID    = <your client id>
         DHAN_ACCESS_TOKEN = <your access token>
  4. Schedule: RECURRING DAILY at each of these IST times (one schedule per time):
         10:20, 11:20, 12:20, 13:20, 14:20, 15:15
     The 15:15 run handles square-off. The others evaluate the latest 1h bar.
     (Dhan Cloud doesn't support hourly cron, so we create 6 daily recurring schedules.)
"""
import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
from dhan_v22 import ensure_success, extract_order_id, place_super_order

# dhanhq 2.x requires DhanContext; 1.x takes client_id/access_token directly.
# Try 2.x first, fall back to 1.x so the same script runs on either version.
try:
    from dhanhq import DhanContext, dhanhq
    _USE_DHAN_CONTEXT = True
except ImportError:
    from dhanhq import dhanhq
    DhanContext = None  # type: ignore
    _USE_DHAN_CONTEXT = False


def _make_dhan_client(client_id: str, access_token: str):
    """Instantiate dhanhq client compatibly across v1.x and v2.x."""
    if _USE_DHAN_CONTEXT and DhanContext is not None:
        try:
            return dhanhq(DhanContext(client_id, access_token))
        except TypeError:
            # v2.x sometimes uses keyword args on DhanContext
            return dhanhq(DhanContext(client_id=client_id, access_token=access_token))
    return dhanhq(client_id, access_token)

# ─── Strategy identity ────────────────────────────────────────────────────────
STRATEGY_ID = "EQ-04-JUNIORBEES-V8"
TICKER_YF   = "JUNIORBEES.NS"      # yfinance symbol
SECURITY_ID = "10939"              # Dhan NSE_EQ security id for JUNIORBEES

# ─── Signal parameters (frozen from V8 backtest — do not tune live) ───────────
EMA_FAST    = 21
EMA_SLOW    = 89
ADX_THRESH  = 15
RSI_BULL    = 50
RSI_BEAR    = 42
RSI_PERIOD  = 14
ADX_PERIOD  = 14
ATR_PERIOD  = 14
SL_MULT     = 1.0
TP_MULT     = 2.5

# ─── Capital & sizing ────────────────────────────────────────────────────────
CAPITAL        = 174_000          # ₹1.74L per strategy (equity sleeve ₹6.96L / 4)
RISK_PCT       = 0.01             # 1% risk per trade
SIZE_PCT       = 0.05             # max 5% of capital per position

# Probation: first 60 live trading days run at 10% size. Flip to False after promotion.
PROBATION_MODE      = True
PROBATION_SIZE_PCT  = 0.10

# ─── Session window (IST) ────────────────────────────────────────────────────
ENTRY_START    = (9, 30)          # skip first 15 min settle
ENTRY_CUTOFF   = (14, 30)         # no new entries after 14:30
SQUARE_OFF     = (15, 15)         # close all positions at 15:15


# ─── Inline indicators (no pandas_ta dependency) ─────────────────────────────
def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_c = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_c).abs(), (low - prev_c).abs()],
        axis=1,
    ).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    tr = _true_range(high, low, close)
    return tr.ewm(alpha=1.0 / length, adjust=False).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm  = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm  = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)

    tr = _true_range(high, low, close)
    atr_val = tr.ewm(alpha=1.0 / length, adjust=False).mean()

    plus_di  = 100.0 * plus_dm.ewm(alpha=1.0 / length, adjust=False).mean()  / atr_val
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / length, adjust=False).mean() / atr_val
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / length, adjust=False).mean().fillna(0.0)


# ─── Signal engine ───────────────────────────────────────────────────────────
def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Attach EMA/ADX/RSI/ATR + long/short entry booleans. Signals shifted +1 bar."""
    c = df["Close"]
    h = df["High"]
    lo = df["Low"]

    df["ema_fast"] = ema(c, EMA_FAST)
    df["ema_slow"] = ema(c, EMA_SLOW)
    df["adx"]      = adx(h, lo, c, length=ADX_PERIOD)
    df["rsi"]      = rsi(c, length=RSI_PERIOD)
    df["atr"]      = atr(h, lo, c, length=ATR_PERIOD)

    ef = df["ema_fast"]
    es = df["ema_slow"]

    bull_cross   = (ef > es) & (ef.shift(1) <= es.shift(1))
    bear_cross   = (ef < es) & (ef.shift(1) >= es.shift(1))
    adx_ok       = df["adx"] > ADX_THRESH
    rsi_long_ok  = df["rsi"] > RSI_BULL
    rsi_short_ok = df["rsi"] < RSI_BEAR

    # Shift +1: signal generated on bar close, executed next bar open (no look-ahead)
    df["long_entry"]  = (bull_cross & adx_ok & rsi_long_ok ).shift(1).fillna(False)
    df["short_entry"] = (bear_cross & adx_ok & rsi_short_ok).shift(1).fillna(False)
    return df


def latest_signal(df: pd.DataFrame) -> int:
    """+1 LONG, -1 SHORT, 0 FLAT for the most recent complete bar."""
    last = df.iloc[-1]
    if bool(last["long_entry"]):
        return 1
    if bool(last["short_entry"]):
        return -1
    return 0


# ─── Sizing & risk ───────────────────────────────────────────────────────────
def atr_sl_tp(entry: float, direction: int, atr_val: float):
    sl_dist = max(atr_val * SL_MULT, entry * 0.002)
    tp_dist = max(atr_val * TP_MULT, entry * 0.002)
    if direction == 1:
        return entry - sl_dist, entry + tp_dist
    return entry + sl_dist, entry - tp_dist


def position_qty(entry: float, atr_val: float) -> int:
    sl_dist = max(atr_val * SL_MULT, entry * 0.002)
    risk_amt = CAPITAL * RISK_PCT
    qty_by_risk = int(risk_amt / sl_dist) if sl_dist > 0 else 0
    qty_by_size = int(CAPITAL * SIZE_PCT / entry) if entry > 0 else 0
    qty = max(1, min(qty_by_risk, qty_by_size))
    if PROBATION_MODE:
        qty = max(1, int(round(qty * PROBATION_SIZE_PCT)))
    return qty


# ─── Time-window helpers ─────────────────────────────────────────────────────
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def now_ist() -> dt.datetime:
    return dt.datetime.now(tz=IST)


def in_entry_window(now: dt.datetime) -> bool:
    t = (now.hour, now.minute)
    return ENTRY_START <= t < ENTRY_CUTOFF


def is_square_off(now: dt.datetime) -> bool:
    return (now.hour, now.minute) >= SQUARE_OFF


# ─── Position state from Dhan positions API ──────────────────────────────────
def current_position(dhan) -> int:
    """Returns +1 long, -1 short, 0 flat based on live Dhan positions for SECURITY_ID."""
    try:
        positions = dhan.get_positions()
        data = positions.get("data") or []
        for p in data:
            if str(p.get("securityId", "")) == SECURITY_ID:
                net = int(p.get("netQty", 0))
                if net > 0:
                    return 1
                if net < 0:
                    return -1
                return 0
    except Exception as exc:
        print(f"[{STRATEGY_ID}] get_positions error: {exc}")
    return 0


def current_net_qty(dhan) -> int:
    try:
        positions = dhan.get_positions()
        data = positions.get("data") or []
        for p in data:
            if str(p.get("securityId", "")) == SECURITY_ID:
                return int(p.get("netQty", 0))
    except Exception as exc:
        print(f"[{STRATEGY_ID}] get_positions error: {exc}")
    return 0


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    client_id    = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError(
            "Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in the Env Variables tab"
        )

    dhan = _make_dhan_client(client_id, access_token)
    now = now_ist()
    print(f"[{STRATEGY_ID}] run at {now:%Y-%m-%d %H:%M:%S %Z}  probation={PROBATION_MODE}")

    # ── 1. Square-off window — close any open position and exit ──────────────
    if is_square_off(now):
        net = current_net_qty(dhan)
        if net == 0:
            print(f"[{STRATEGY_ID}] square-off window but flat — nothing to do")
            return
        side = dhan.SELL if net > 0 else dhan.BUY
        qty  = abs(net)
        print(f"[{STRATEGY_ID}] square-off: closing net_qty={net} via {side} {qty}")
        try:
            resp = dhan.place_order(
                security_id     = SECURITY_ID,
                exchange_segment= dhan.NSE,
                transaction_type= side,
                quantity        = qty,
                order_type      = dhan.MARKET,
                product_type    = dhan.INTRA,
                price           = 0,
            )
            print(f"[{STRATEGY_ID}] square-off response: {resp}")
        except Exception as exc:
            print(f"[{STRATEGY_ID}] square-off place_order failed: {exc}")
        return

    # ── 2. Entry window check ────────────────────────────────────────────────
    if not in_entry_window(now):
        print(f"[{STRATEGY_ID}] outside entry window {ENTRY_START}–{ENTRY_CUTOFF} — skip")
        return

    # ── 3. Fetch 1h OHLCV from yfinance ──────────────────────────────────────
    try:
        raw = yf.download(
            TICKER_YF,
            period="60d",
            interval="1h",
            auto_adjust=True,
            progress=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.dropna()
    except Exception as exc:
        print(f"[{STRATEGY_ID}] yfinance fetch failed: {exc}")
        return

    if len(raw) < 100:
        print(f"[{STRATEGY_ID}] insufficient history: {len(raw)} bars (need ≥100)")
        return

    # ── 4. Compute signals ───────────────────────────────────────────────────
    df = compute_signals(raw)
    last = df.iloc[-1]
    close   = float(last["Close"])
    atr_val = float(last["atr"])
    sig     = latest_signal(df)

    print(
        f"[{STRATEGY_ID}] bar ts={last.name} close={close:.2f} "
        f"ef={float(last['ema_fast']):.2f} es={float(last['ema_slow']):.2f} "
        f"adx={float(last['adx']):.1f} rsi={float(last['rsi']):.1f} "
        f"atr={atr_val:.3f} signal={sig:+d}"
    )

    # ── 5. Check existing position ───────────────────────────────────────────
    pos = current_position(dhan)
    if pos != 0 and sig == -pos:
        # Opposite signal — close current position, then allow fresh entry below
        qty = abs(current_net_qty(dhan))
        side = dhan.SELL if pos == 1 else dhan.BUY
        print(f"[{STRATEGY_ID}] opposite signal — closing {pos:+d} qty={qty}")
        try:
            dhan.place_order(
                security_id     = SECURITY_ID,
                exchange_segment= dhan.NSE,
                transaction_type= side,
                quantity        = qty,
                order_type      = dhan.MARKET,
                product_type    = dhan.INTRA,
                price           = 0,
            )
        except Exception as exc:
            print(f"[{STRATEGY_ID}] close-on-flip failed: {exc}")
            return
        pos = 0  # now flat, fall through to entry

    if pos != 0:
        # Still in same-direction position — also check ATR SL/TP vs live close
        net = current_net_qty(dhan)
        direction = 1 if net > 0 else -1
        # Approximate entry price = last traded entry from positions api if available
        # Here we use a soft close-based SL/TP check against current bar close
        sl_dist = max(atr_val * SL_MULT, close * 0.002)
        tp_dist = max(atr_val * TP_MULT, close * 0.002)
        # Note: without durable entry_price state in Dhan Cloud, we rely on square-off
        # window + opposite-signal exit. Consider bracket orders if Dhan Cloud supports.
        print(f"[{STRATEGY_ID}] in {direction:+d} position net={net} — hold")
        return

    # ── 6. Fresh entry ───────────────────────────────────────────────────────
    if sig == 0:
        print(f"[{STRATEGY_ID}] no signal — flat")
        return

    direction = sig
    sl, tp = atr_sl_tp(close, direction, atr_val)
    qty = position_qty(close, atr_val)

    if qty < 1:
        print(f"[{STRATEGY_ID}] computed qty<1 — skipping entry")
        return

    side = dhan.BUY if direction == 1 else dhan.SELL
    print(
        f"[{STRATEGY_ID}] ENTRY {'LONG' if direction == 1 else 'SHORT'} "
        f"qty={qty} entry≈{close:.2f} sl={sl:.2f} tp={tp:.2f}"
    )
    try:
        resp = ensure_success(place_super_order(
            client_id,
            access_token,
            security_id=SECURITY_ID,
            exchange_segment=dhan.NSE,
            transaction_type=side,
            quantity=qty,
            order_type="MARKET",
            product_type=dhan.INTRA,
            price=0,
            target_price=tp,
            stop_loss_price=sl,
            trailing_jump=0,
            correlation_id=f"eq04_{now:%H%M%S}",
        ))
        print(f"[{STRATEGY_ID}] super order response: {resp} id={extract_order_id(resp)}")
    except Exception as exc:
        print(f"[{STRATEGY_ID}] place_order failed: {exc}")


if __name__ == "__main__":
    main()
