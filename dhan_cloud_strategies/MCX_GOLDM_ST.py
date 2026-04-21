# Strategy: MCX_GOLDM_ST (Supertrend + US-Session Filter + ATR Stop) — v2 (15-min bars)
# Exchange: MCX | Symbol: GOLDM (Gold Mini, 100g lot)
# Logic: Supertrend(7,2) flip on 15-min bars, traded only during COMEX overlap (17:30-22:30 IST).
#        Hard ATR stop-loss + ATR profit target (RRR=2:1). Vol-regime filter.
#        Faster timeframe resolves the "EOD dominates exits" problem from v1 (1-hour bars).
# Timeframe: 15-minute | INTRA (no overnight exposure)
# Dependencies: yfinance, pandas, numpy, dhanhq
# Schedule (every 15 min during session, via Dhan Cloud Beta recurring run):
#    */15 17-22 * * 1-5    (17:00, 17:15, 17:30, ..., 22:15 IST)
#         30 22 * * 1-5    (mandatory square-off run at 22:30 IST)
# Backtest gates (verify via MCX_GOLDM_backtest.py):
#   Profit Factor >= 2.0 | Max Drawdown <= 10% | Sharpe >= 2.0 | WinRate >= 45% | Trades >= 50
# NOTE: Update SECURITY_ID at each MCX monthly rollover (Gold Mini expires on 5th of month).

import json
import os
import numpy as np
import yfinance as yf
import pandas as pd
from datetime import datetime, time
from dhanhq import dhanhq

# --- Instrument & account ---
SECURITY_ID   = "114"           # GOLDM CURRENT-MONTH — UPDATE AT ROLLOVER (check Dhan master contract)
EXCHANGE      = "MCX_COMM"
PRODUCT       = "INTRA"
YF_SYMBOL     = "GC=F"          # COMEX Gold futures (proxy; ~95% corr with GOLDM pattern)
LOT_SIZE      = 100             # GOLDM = 100 grams/lot
CAPITAL       = 1_914_472       # ~Rs19L (per MEMORY.md); adjust to actual available balance

# --- Strategy parameters (v2: 15-min) ---
ST_PERIOD     = 7               # Supertrend period (shorter for faster bars)
ST_MULTIPLIER = 2.0             # Tighter band on 15-min
ATR_PERIOD    = 14
VOL_LOOKBACK  = 20
VOL_THRESH    = 1.3             # Tighter vol-regime filter (was 1.5)
SL_ATR_MULT   = 1.0             # 1x ATR stop (tighter on 15-min)
TP_ATR_MULT   = 2.0             # RRR = 2:1 preserved
RISK_PCT      = 0.005           # 0.5% of capital per trade

# --- Session windows (IST) ---
ENTRY_START   = time(17, 30)    # COMEX opens ~17:30 IST
ENTRY_END     = time(22, 0)     # last entry cutoff
SQUARE_OFF    = time(22, 30)    # mandatory close


def compute_supertrend_atr(df, period=10, mult=3.0, atr_period=14):
    """Compute Supertrend direction + ATR series. Returns last-bar state."""
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    n = len(cl)
    tr = np.maximum(
        hi[1:] - lo[1:],
        np.maximum(abs(hi[1:] - cl[:-1]), abs(lo[1:] - cl[:-1])),
    )
    # ATR via Wilder smoothing (for stop-loss sizing)
    atr_series = np.empty(len(tr))
    atr_series[0] = tr[:atr_period].mean() if len(tr) >= atr_period else tr[0]
    for i in range(1, len(tr)):
        atr_series[i] = (atr_series[i - 1] * (atr_period - 1) + tr[i]) / atr_period

    # Supertrend ATR (uses ST_PERIOD, separate from stop-loss ATR)
    st_atr = np.empty(len(tr))
    st_atr[0] = tr[:period].mean() if len(tr) >= period else tr[0]
    for i in range(1, len(tr)):
        st_atr[i] = (st_atr[i - 1] * (period - 1) + tr[i]) / period

    ub = np.empty(len(st_atr))
    lb = np.empty(len(st_atr))
    direction = np.ones(len(st_atr), dtype=int)
    for i, a in enumerate(st_atr):
        ci = i + 1
        hl2 = (hi[ci] + lo[ci]) / 2
        bu = hl2 + mult * a
        bl = hl2 - mult * a
        if i == 0:
            ub[i], lb[i] = bu, bl
            direction[i] = -1 if cl[ci] < ub[i] else 1
        else:
            ub[i] = bu if bu < ub[i - 1] or cl[ci - 1] > ub[i - 1] else ub[i - 1]
            lb[i] = bl if bl > lb[i - 1] or cl[ci - 1] < lb[i - 1] else lb[i - 1]
            if direction[i - 1] == -1 and cl[ci] > ub[i]:
                direction[i] = 1
            elif direction[i - 1] == 1 and cl[ci] < lb[i]:
                direction[i] = -1
            else:
                direction[i] = direction[i - 1]

    return {
        "curr_dir": int(direction[-1]),
        "prev_dir": int(direction[-2]),
        "lb": float(lb[-1]),
        "ub": float(ub[-1]),
        "atr_last": float(atr_series[-1]),
        "atr_mean": float(np.mean(atr_series[-VOL_LOOKBACK:])) if len(atr_series) >= VOL_LOOKBACK else float(atr_series[-1]),
    }


def calc_qty_lots(atr_value, price):
    """0.5% capital risk / (stop_distance * lot_size). Floor at 1 lot."""
    risk_rupees = CAPITAL * RISK_PCT
    stop_distance = SL_ATR_MULT * atr_value
    if stop_distance <= 0:
        return 1
    lots = int(risk_rupees / (stop_distance * LOT_SIZE))
    return max(1, lots)


def find_position(dhan):
    """Return current GOLDM position dict (or None)."""
    for pos in (dhan.get_positions().get("data") or []):
        if pos.get("securityId") == SECURITY_ID and int(pos.get("netQty", 0)) != 0:
            return pos
    return None


def close_position(dhan, pos, reason):
    net_qty = int(pos["netQty"])
    txn = "SELL" if net_qty > 0 else "BUY"
    r = dhan.place_order(
        security_id=SECURITY_ID, exchange_segment=EXCHANGE,
        transaction_type=txn, quantity=abs(net_qty),
        order_type=dhan.MARKET, product_type=dhan.INTRA, price=0,
    )
    print(f"EXIT [{reason}] {txn} {abs(net_qty)}g GOLDM | resp={r}")
    return r


def check_sl_tp(pos, price, atr_at_entry):
    """Return 'SL', 'TP', or None. atr_at_entry estimated from current ATR (no state)."""
    net_qty = int(pos["netQty"])
    buy_avg = float(pos.get("buyAvg", 0))
    sell_avg = float(pos.get("sellAvg", 0))
    if net_qty > 0:
        entry = buy_avg
        pnl_per_unit = price - entry
    else:
        entry = sell_avg
        pnl_per_unit = entry - price
    sl_dist = SL_ATR_MULT * atr_at_entry
    tp_dist = TP_ATR_MULT * atr_at_entry
    if pnl_per_unit <= -sl_dist:
        return "SL"
    if pnl_per_unit >= tp_dist:
        return "TP"
    return None


def main():
    client_id = globals().get("DHAN_CLIENT_ID", "") or os.environ.get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "") or os.environ.get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Env Variables tab")

    dhan = dhanhq(client_id, access_token)
    now = datetime.now()
    now_t = now.time()
    print(f"[{now.strftime('%H:%M:%S')}] MCX_GOLDM_ST | SecurityID: {SECURITY_ID}")

    # 1. Mandatory square-off
    if now_t >= SQUARE_OFF:
        pos = find_position(dhan)
        if pos:
            close_position(dhan, pos, "SQUARE_OFF")
        else:
            print("SQUARE-OFF: no open position")
        return

    # 2. Fetch market data (always needed for SL/TP checks)
    df = yf.download(YF_SYMBOL, period="5d", interval="15m", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if len(df) < ST_PERIOD + ATR_PERIOD + 5:
        print(f"Insufficient candles: {len(df)}")
        return

    state = compute_supertrend_atr(df, ST_PERIOD, ST_MULTIPLIER, ATR_PERIOD)
    price = float(df["Close"].iloc[-1])
    trend_str = "BULL" if state["curr_dir"] == 1 else "BEAR"
    print(f"GOLDM | Price: {price:.1f} | Trend: {trend_str} | ATR: {state['atr_last']:.1f} "
          f"| VolRatio: {state['atr_last'] / state['atr_mean']:.2f}")

    # 3. Check existing position for SL/TP
    pos = find_position(dhan)
    if pos:
        hit = check_sl_tp(pos, price, state["atr_last"])
        if hit:
            close_position(dhan, pos, hit)
            return  # don't re-enter same bar

    # 4. Entry window gate
    if not (ENTRY_START <= now_t <= ENTRY_END):
        print(f"Outside entry window {ENTRY_START}-{ENTRY_END}; holding only")
        return

    # 5. Signal generation (only on Supertrend flip)
    signal = None
    if state["prev_dir"] == -1 and state["curr_dir"] == 1:
        signal = "BUY"
    elif state["prev_dir"] == 1 and state["curr_dir"] == -1:
        signal = "SELL"

    if signal is None:
        print(f"No flip. Trend: {trend_str}")
        return

    # 6. Vol-regime filter (skip entries in high-vol regimes)
    vol_ratio = state["atr_last"] / state["atr_mean"] if state["atr_mean"] > 0 else 999
    if vol_ratio > VOL_THRESH:
        print(f"Vol filter: ATR ratio {vol_ratio:.2f} > {VOL_THRESH}; skipping entry")
        return

    # 7. Reverse existing opposite position
    if pos:
        net_qty = int(pos["netQty"])
        existing = "LONG" if net_qty > 0 else "SHORT"
        if (signal == "BUY" and existing == "LONG") or (signal == "SELL" and existing == "SHORT"):
            print(f"Already {existing}; holding")
            return
        close_position(dhan, pos, "REVERSAL")

    # 8. Size and place entry
    qty_lots = calc_qty_lots(state["atr_last"], price)
    qty_grams = qty_lots * LOT_SIZE
    sl_abs = price - (SL_ATR_MULT * state["atr_last"]) if signal == "BUY" else price + (SL_ATR_MULT * state["atr_last"])
    tp_abs = price + (TP_ATR_MULT * state["atr_last"]) if signal == "BUY" else price - (TP_ATR_MULT * state["atr_last"])

    r = dhan.place_order(
        security_id=SECURITY_ID, exchange_segment=EXCHANGE,
        transaction_type=signal, quantity=qty_grams,
        order_type=dhan.MARKET, product_type=dhan.INTRA, price=0,
    )
    order_id = (r.get("data") or {}).get("orderId", "unknown")
    print(f"ORDER: {signal} {qty_lots} lot ({qty_grams}g) GOLDM @ ~{price:.1f} "
          f"| SL ~{sl_abs:.1f} | TP ~{tp_abs:.1f} | ID: {order_id}")
    print(json.dumps({
        "strategy": "MCX_GOLDM_ST", "signal": signal, "price": price,
        "qty_lots": qty_lots, "qty_grams": qty_grams,
        "sl": round(sl_abs, 2), "tp": round(tp_abs, 2),
        "atr": round(state["atr_last"], 2), "vol_ratio": round(vol_ratio, 2),
        "order_id": order_id, "timestamp": now.isoformat(),
    }, indent=2))


if __name__ == "__main__":
    main()
