# Strategy: MCX_GOLDM_MTF_v5 (Multi-Timeframe VWAP + Supertrend)
# Exchange: MCX | Symbol: GOLDM (Gold Mini, 100g lot)
# Logic:
#   Direction  — 15-min Supertrend(7,2): LONG only when bullish, SHORT only bearish
#   Entry      — 5-min price crosses VWAP (long: cross above; short: cross below)
#   Gate 1     — ADX(14) >= 25 (trending regime only)
#   Gate 2     — EMA50 alignment (price > EMA50 for longs, < EMA50 for shorts)
#   Stop/Target — 2.0×ATR14 stop, 3.0×ATR14 target (RRR 1.5:1)
# Timeframe: 5-min bars (data), 15-min bars (direction)
# Session: COMEX overlap 17:30–22:30 IST
# Status: PAPER_TRADE=True by default — run 30 live sessions before enabling live
# Backtest result (60d GC=F Feb–Apr 2026):
#   PF=1.369, Sharpe=2.249, MaxDD=9.64%, WR=43.75%, N=16
#   W1 walk-forward (Feb bull regime): PF=5.87, WR=80% — edge confirmed in trend
#   DOES NOT MEET ALL GATES YET — paper trade first, add Hurst filter for v6
# Gates needed: PF>=2.0, Sharpe>=2.0, DD<=10%, WR>=45%, N>=50
# Schedule (Dhan Cloud Beta, every 5 min during COMEX session):
#   */5 12-17 * * 1-5   (UTC; 17:30–23:00 IST)
#   30 17 * * 1-5       (mandatory square-off at 23:00 IST)
# Dependencies: yfinance, pandas, numpy, dhanhq
# NOTE: Update SECURITY_ID at each MCX monthly rollover

import json
import os
import numpy as np
import yfinance as yf
import pandas as pd
from datetime import datetime, time
from dhanhq import dhanhq
from dhan_v22 import ensure_success, extract_order_id, make_dhan_client, place_super_order

# ── Instrument & account ───────────────────────────────────────────────────
SECURITY_ID   = "114"           # GOLDM CURRENT-MONTH — UPDATE AT ROLLOVER
EXCHANGE      = "MCX_COMM"
PRODUCT       = "INTRA"
YF_SYMBOL     = "GC=F"
LOT_SIZE      = 100             # grams per lot
CAPITAL       = 1_914_472       # ~₹19L — adjust to actual balance
RISK_PCT      = 0.005           # 0.5% capital risk per trade

# ── Strategy parameters ────────────────────────────────────────────────────
ST_PERIOD     = 7
ST_MULTIPLIER = 2.0
ATR_PERIOD    = 14
EMA_SLOW      = 50
ADX_PERIOD    = 14
ADX_THRESH    = 25.0
SL_ATR_MULT   = 2.0
TP_ATR_MULT   = 3.0            # RRR = 1.5:1

# ── Session windows (IST) ──────────────────────────────────────────────────
ENTRY_START   = time(17, 30)
ENTRY_END     = time(22, 0)
SQUARE_OFF    = time(22, 30)

# ── Safety: paper trade by default ────────────────────────────────────────
# Set env var GOLDM_LIVE=1 on Dhan Cloud Beta ONLY after 30 paper sessions
# with PF > 1.5 and N > 30 confirmed in logs.
PAPER_TRADE   = os.environ.get("GOLDM_LIVE", "0") != "1"


# ── Indicators ─────────────────────────────────────────────────────────────

def wilder_smooth(series: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(series), np.nan)
    if len(series) < n:
        return out
    out[n - 1] = series[:n].mean()
    for i in range(n, len(series)):
        out[i] = (out[i - 1] * (n - 1) + series[i]) / n
    return out


def calc_atr(df: pd.DataFrame, n: int) -> np.ndarray:
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    tr = np.maximum(hi[1:] - lo[1:],
         np.maximum(np.abs(hi[1:] - cl[:-1]), np.abs(lo[1:] - cl[:-1])))
    tr = np.insert(tr, 0, hi[0] - lo[0])
    return wilder_smooth(tr, n)


def calc_supertrend(df: pd.DataFrame, period: int, mult: float) -> np.ndarray:
    """Returns direction array: +1 = bullish, -1 = bearish."""
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    n = len(cl)
    atr = calc_atr(df, period)
    hl2 = (hi + lo) / 2.0

    ub = np.full(n, np.nan)
    lb = np.full(n, np.nan)
    direction = np.ones(n, dtype=int)

    for i in range(period, n):
        bu = hl2[i] + mult * atr[i]
        bl = hl2[i] - mult * atr[i]
        if i == period:
            ub[i], lb[i] = bu, bl
        else:
            ub[i] = bu if bu < ub[i-1] or cl[i-1] > ub[i-1] else ub[i-1]
            lb[i] = bl if bl > lb[i-1] or cl[i-1] < lb[i-1] else lb[i-1]

        if i > period:
            if direction[i-1] == -1 and cl[i] > ub[i]:
                direction[i] = 1
            elif direction[i-1] == 1 and cl[i] < lb[i]:
                direction[i] = -1
            else:
                direction[i] = direction[i-1]
        else:
            direction[i] = 1 if cl[i] >= ub[i] else -1

    return direction


def calc_adx(df: pd.DataFrame, n: int) -> np.ndarray:
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    sz = len(cl)
    plus_dm  = np.zeros(sz)
    minus_dm = np.zeros(sz)
    for i in range(1, sz):
        up   = hi[i] - hi[i-1]
        down = lo[i-1] - lo[i]
        plus_dm[i]  = up   if up > down and up > 0   else 0
        minus_dm[i] = down if down > up and down > 0 else 0

    atr = calc_atr(df, n)
    sm_plus  = wilder_smooth(plus_dm,  n)
    sm_minus = wilder_smooth(minus_dm, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = np.where(atr > 0, 100 * sm_plus  / atr, 0)
        mdi = np.where(atr > 0, 100 * sm_minus / atr, 0)
        dx  = np.where((pdi + mdi) > 0, 100 * np.abs(pdi - mdi) / (pdi + mdi), 0)
    return wilder_smooth(dx, n)


def calc_vwap(df_session: pd.DataFrame) -> np.ndarray:
    """Intraday VWAP reset each session day."""
    tp = (df_session["High"] + df_session["Low"] + df_session["Close"]) / 3
    vol = df_session["Volume"].replace(0, 1)
    dates = df_session.index.date if hasattr(df_session.index, "date") else \
            pd.to_datetime(df_session.index).date
    vwap = np.full(len(df_session), np.nan)
    prev_date = None
    cum_tp_vol = cum_vol = 0.0
    for i, d in enumerate(dates):
        if d != prev_date:
            cum_tp_vol = cum_vol = 0.0
            prev_date = d
        cum_tp_vol += float(tp.iloc[i]) * float(vol.iloc[i])
        cum_vol    += float(vol.iloc[i])
        vwap[i]     = cum_tp_vol / cum_vol if cum_vol > 0 else float(tp.iloc[i])
    return vwap


def calc_ema(series: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(series), np.nan)
    if len(series) < n:
        return out
    out[n-1] = series[:n].mean()
    k = 2.0 / (n + 1)
    for i in range(n, len(series)):
        out[i] = series[i] * k + out[i-1] * (1 - k)
    return out


# ── Signal generation ──────────────────────────────────────────────────────

def generate_signal(df5: pd.DataFrame, df15: pd.DataFrame) -> dict:
    """
    Returns dict with keys:
      signal    : 'BUY' | 'SELL' | None
      price     : latest close
      atr       : latest ATR14 on 5m
      adx       : latest ADX14 on 5m
      direction : Supertrend direction from 15m (+1/-1)
      vwap      : latest VWAP
      ema50     : latest EMA50
    """
    # 15m Supertrend direction (use last bar)
    st15 = calc_supertrend(df15, ST_PERIOD, ST_MULTIPLIER)
    trend_dir = int(st15[-1])   # +1 bull, -1 bear

    # 5m indicators
    close5  = df5["Close"].values
    atr5    = calc_atr(df5, ATR_PERIOD)
    adx5    = calc_adx(df5, ADX_PERIOD)
    ema50_5 = calc_ema(close5, EMA_SLOW)
    vwap5   = calc_vwap(df5)

    price  = float(close5[-1])
    atr_v  = float(atr5[-1])  if not np.isnan(atr5[-1])   else 0.0
    adx_v  = float(adx5[-1])  if not np.isnan(adx5[-1])   else 0.0
    ema_v  = float(ema50_5[-1]) if not np.isnan(ema50_5[-1]) else price
    vwap_v = float(vwap5[-1])  if not np.isnan(vwap5[-1])  else price

    prev_close = float(close5[-2]) if len(close5) >= 2 else price
    prev_vwap  = float(vwap5[-2])  if len(vwap5)  >= 2 else vwap_v

    # Gate checks
    adx_ok   = adx_v >= ADX_THRESH
    vwap_cross_up   = prev_close < prev_vwap and price >= vwap_v
    vwap_cross_down = prev_close > prev_vwap and price <= vwap_v
    ema_long  = price > ema_v
    ema_short = price < ema_v

    signal = None
    if adx_ok and trend_dir == 1 and vwap_cross_up  and ema_long:
        signal = "BUY"
    elif adx_ok and trend_dir == -1 and vwap_cross_down and ema_short:
        signal = "SELL"

    return {
        "signal":    signal,
        "price":     price,
        "atr":       atr_v,
        "adx":       adx_v,
        "direction": trend_dir,
        "vwap":      vwap_v,
        "ema50":     ema_v,
    }


# ── Position helpers ───────────────────────────────────────────────────────

def calc_qty_lots(atr_value: float) -> int:
    risk_rs = CAPITAL * RISK_PCT
    stop_dist = SL_ATR_MULT * atr_value
    if stop_dist <= 0:
        return 1
    return max(1, int(risk_rs / (stop_dist * LOT_SIZE)))


def find_position(dhan) -> dict | None:
    for p in (dhan.get_positions().get("data") or []):
        if p.get("securityId") == SECURITY_ID and int(p.get("netQty", 0)) != 0:
            return p
    return None


def close_position(dhan, pos: dict, reason: str):
    qty  = int(pos["netQty"])
    side = "SELL" if qty > 0 else "BUY"
    r = dhan.place_order(
        security_id=SECURITY_ID, exchange_segment=EXCHANGE,
        transaction_type=side, quantity=abs(qty),
        order_type=dhan.MARKET, product_type=dhan.INTRA, price=0,
    )
    print(f"EXIT [{reason}] {side} {abs(qty)}g GOLDM | {r}")
    return r


def check_sl_tp(pos: dict, price: float, atr: float) -> str | None:
    qty = int(pos["netQty"])
    entry = float(pos["buyAvg"]) if qty > 0 else float(pos["sellAvg"])
    pnl_per_unit = (price - entry) if qty > 0 else (entry - price)
    if pnl_per_unit <= -(SL_ATR_MULT * atr):
        return "SL"
    if pnl_per_unit >=  (TP_ATR_MULT * atr):
        return "TP"
    return None


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    client_id    = globals().get("DHAN_CLIENT_ID", "")    or os.environ.get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "") or os.environ.get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Env Variables tab")

    dhan   = make_dhan_client(client_id, access_token)
    now    = datetime.now()
    now_t  = now.time()
    mode   = "PAPER" if PAPER_TRADE else "LIVE"
    print(f"[{now.strftime('%H:%M:%S')}] MCX_GOLDM_MTF_v5 | {mode} | SecurityID: {SECURITY_ID}")

    # 1. Mandatory square-off
    if now_t >= SQUARE_OFF:
        pos = find_position(dhan)
        if pos:
            if PAPER_TRADE:
                qty  = int(pos["netQty"])
                entry = float(pos["buyAvg"]) if qty > 0 else float(pos["sellAvg"])
                print(f"PAPER SQUARE-OFF: would close {qty}g @ market (entry={entry:.2f})")
            else:
                close_position(dhan, pos, "SQUARE_OFF")
        else:
            print("SQUARE-OFF: no open position")
        return

    # 2. Fetch data
    df5 = yf.download(YF_SYMBOL, period="5d",  interval="5m",  progress=False, auto_adjust=False)
    df15= yf.download(YF_SYMBOL, period="15d", interval="15m", progress=False, auto_adjust=False)
    for df in (df5, df15):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    df5, df15 = df5.dropna(), df15.dropna()

    min_bars = max(ST_PERIOD + ATR_PERIOD + EMA_SLOW + 5, 80)
    if len(df5) < min_bars or len(df15) < 30:
        print(f"Insufficient bars: 5m={len(df5)}, 15m={len(df15)}")
        return

    # 3. Generate signal
    sig = generate_signal(df5, df15)
    trend_str = "BULL" if sig["direction"] == 1 else "BEAR"
    print(f"Price={sig['price']:.1f} | Trend={trend_str} | ADX={sig['adx']:.1f} "
          f"| VWAP={sig['vwap']:.1f} | EMA50={sig['ema50']:.1f} | ATR={sig['atr']:.1f}")

    # 4. Check existing position for SL/TP
    pos = find_position(dhan)
    if pos:
        hit = check_sl_tp(pos, sig["price"], sig["atr"])
        if hit:
            if PAPER_TRADE:
                qty   = int(pos["netQty"])
                entry = float(pos["buyAvg"]) if qty > 0 else float(pos["sellAvg"])
                pnl   = (sig["price"] - entry) * qty
                print(f"PAPER EXIT [{hit}]: {qty}g @ {sig['price']:.2f} (entry={entry:.2f}, PnL≈₹{pnl*LOT_SIZE:.0f})")
            else:
                close_position(dhan, pos, hit)
            return

    # 5. Entry window gate
    if not (ENTRY_START <= now_t <= ENTRY_END):
        print(f"Outside entry window {ENTRY_START}–{ENTRY_END}; no new entries")
        return

    # 6. No signal
    if sig["signal"] is None:
        reason = "ADX<25" if sig["adx"] < ADX_THRESH else "no VWAP cross"
        print(f"No signal ({reason}) | Trend={trend_str}")
        return

    # 7. Already in the correct direction
    if pos:
        qty = int(pos["netQty"])
        existing = "LONG" if qty > 0 else "SHORT"
        if (sig["signal"] == "BUY" and existing == "LONG") or \
           (sig["signal"] == "SELL" and existing == "SHORT"):
            print(f"Already {existing} — holding")
            return
        # Reverse: close then re-enter
        if PAPER_TRADE:
            print(f"PAPER REVERSAL: would close {existing}, open {sig['signal']}")
        else:
            close_position(dhan, pos, "REVERSAL")

    # 8. Size and place entry
    qty_lots  = calc_qty_lots(sig["atr"])
    qty_grams = qty_lots * LOT_SIZE
    sl_abs    = (sig["price"] - SL_ATR_MULT * sig["atr"]) if sig["signal"] == "BUY" \
                else (sig["price"] + SL_ATR_MULT * sig["atr"])
    tp_abs    = (sig["price"] + TP_ATR_MULT * sig["atr"]) if sig["signal"] == "BUY" \
                else (sig["price"] - TP_ATR_MULT * sig["atr"])

    log_entry = json.dumps({
        "strategy": "MCX_GOLDM_MTF_v5", "mode": mode,
        "signal": sig["signal"], "price": round(sig["price"], 2),
        "qty_lots": qty_lots, "qty_grams": qty_grams,
        "sl": round(sl_abs, 2), "tp": round(tp_abs, 2),
        "atr": round(sig["atr"], 2), "adx": round(sig["adx"], 2),
        "vwap": round(sig["vwap"], 2), "ema50": round(sig["ema50"], 2),
        "trend_dir": sig["direction"], "timestamp": now.isoformat(),
    }, indent=2)

    if PAPER_TRADE:
        print(f"PAPER ORDER: {sig['signal']} {qty_lots}lot ({qty_grams}g) "
              f"@ ~{sig['price']:.1f} | SL~{sl_abs:.1f} | TP~{tp_abs:.1f}")
        print(log_entry)
        return

    r = ensure_success(place_super_order(
        client_id,
        access_token,
        security_id=SECURITY_ID,
        exchange_segment=EXCHANGE,
        transaction_type=sig["signal"],
        quantity=qty_grams,
        order_type="MARKET",
        product_type=PRODUCT,
        price=0,
        target_price=tp_abs,
        stop_loss_price=sl_abs,
        trailing_jump=0,
        correlation_id=f"goldm_mtf_{now:%H%M%S}",
    ))
    order_id = extract_order_id(r)
    print(f"ORDER: {sig['signal']} {qty_lots}lot ({qty_grams}g) GOLDM "
          f"@ ~{sig['price']:.1f} | SUPER SL~{sl_abs:.1f} | TP~{tp_abs:.1f} | ID:{order_id}")
    print(log_entry)


if __name__ == "__main__":
    main()
