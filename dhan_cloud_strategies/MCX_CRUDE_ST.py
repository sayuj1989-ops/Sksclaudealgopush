# Strategy: MCX_CRUDE_ST (Supertrend)
# Exchange: MCX | Symbol: CRUDEOIL
# Logic: Supertrend(7,3) — Buy on bullish flip, Sell on bearish flip
# Timeframe: 5-min | NRML
# Dependencies: yfinance, pandas, numpy, openalgo_client
# NOTE: No SECURITY_ID — OpenAlgo resolves MCX symbols by name (no monthly rollover)

import json
import os
import numpy as np
import yfinance as yf
import pandas as pd
from datetime import datetime
from openalgo_client import place_order, get_position, close_position

SYMBOL        = "CRUDEOIL"     # OpenAlgo MCX symbol (no expiry suffix needed)
EXCHANGE      = "MCX"
PRODUCT       = "NRML"
QUANTITY      = 1
YF_SYMBOL     = "CL=F"         # WTI Crude proxy (MCX tracks global)
ST_PERIOD     = 7
ST_MULTIPLIER = 3.0
ENTRY_START   = (9, 5)
SQUARE_OFF    = (23, 20)
PAPER_TRADE   = os.environ.get("PAPER_TRADE", "1") == "1"   # safe default: paper


def compute_supertrend(df, period=7, mult=3.0):
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    tr = np.maximum(hi[1:] - lo[1:],
         np.maximum(abs(hi[1:] - cl[:-1]), abs(lo[1:] - cl[:-1])))

    atr = np.empty(len(tr))
    atr[0] = tr[:period].mean()
    for i in range(1, len(tr)):
        atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period

    ub = np.empty(len(atr)); lb = np.empty(len(atr))
    direction = np.ones(len(atr), dtype=int)

    for i, a in enumerate(atr):
        ci  = i + period
        hl2 = (hi[ci] + lo[ci]) / 2
        bu  = hl2 + mult * a
        bl  = hl2 - mult * a
        if i == 0:
            ub[i], lb[i] = bu, bl
        else:
            ub[i] = bu if bu < ub[i-1] or cl[ci-1] > ub[i-1] else ub[i-1]
            lb[i] = bl if bl > lb[i-1] or cl[ci-1] < lb[i-1] else lb[i-1]
        if i == 0:
            direction[i] = -1 if cl[ci] < ub[i] else 1
        else:
            if direction[i-1] == -1 and cl[ci] > ub[i]:
                direction[i] = 1
            elif direction[i-1] == 1 and cl[ci] < lb[i]:
                direction[i] = -1
            else:
                direction[i] = direction[i-1]

    return int(direction[-1]), int(direction[-2]), float(lb[-1]), float(ub[-1])


def main():
    mode = "PAPER" if PAPER_TRADE else "LIVE"
    now  = datetime.now()
    hm   = (now.hour, now.minute)
    print(f"[{now.strftime('%H:%M:%S')}] MCX_CRUDE_ST [{mode}] | {SYMBOL}")

    # ── Square-off at session end ──────────────────────────────────────────
    if hm >= SQUARE_OFF:
        pos = get_position(SYMBOL, EXCHANGE)
        if pos and int(pos.get("qty", 0)) != 0:
            qty = int(pos["qty"])
            side = "LONG" if qty > 0 else "SHORT"
            if PAPER_TRADE:
                print(f"[PAPER] SQUARE-OFF {side} {abs(qty)} {SYMBOL}")
            else:
                result = close_position(SYMBOL, EXCHANGE, PRODUCT)
                print(f"SQUARE-OFF {side} {abs(qty)} {SYMBOL} | {result}")
        else:
            print("Square-off window: flat, nothing to close.")
        return

    if hm < ENTRY_START:
        print("Pre-market. No action.")
        return

    # ── Fetch data + compute signal ────────────────────────────────────────
    df = yf.download(YF_SYMBOL, period="2d", interval="5m", progress=False)
    df.columns = df.columns.get_level_values(0)
    if len(df) < ST_PERIOD + 2:
        print(f"Not enough candles: {len(df)}")
        return

    try:
        curr_dir, prev_dir, lb, ub = compute_supertrend(df, ST_PERIOD, ST_MULTIPLIER)
    except Exception as e:
        print(f"Supertrend error: {e}")
        return

    price     = float(df["Close"].iloc[-1])
    st_level  = lb if curr_dir == 1 else ub
    trend_str = "BULL" if curr_dir == 1 else "BEAR"
    print(f"CrudeOil | Price: {price:.2f} | ST: {st_level:.2f} | {trend_str} | Candles: {len(df)}")

    signal = None
    if prev_dir == -1 and curr_dir == 1:
        signal = "BUY"
    elif prev_dir == 1 and curr_dir == -1:
        signal = "SELL"

    if signal is None:
        print(f"No flip. Trend: {trend_str}")
        return

    # ── Check existing position ────────────────────────────────────────────
    pos = get_position(SYMBOL, EXCHANGE)
    if pos and int(pos.get("qty", 0)) != 0:
        qty = int(pos["qty"])
        existing = "LONG" if qty > 0 else "SHORT"
        if (signal == "BUY" and existing == "LONG") or (signal == "SELL" and existing == "SHORT"):
            print(f"Already {existing}. No action.")
            return
        # Flip: close existing first
        if PAPER_TRADE:
            print(f"[PAPER] CLOSE {existing} {abs(qty)} {SYMBOL}")
        else:
            r = close_position(SYMBOL, EXCHANGE, PRODUCT)
            print(f"CLOSE {existing}: {r}")

    # ── Execute new signal ─────────────────────────────────────────────────
    log = {
        "strategy": "MCX_CRUDE_ST", "mode": mode, "signal": signal,
        "price": price, "supertrend": round(st_level, 2),
        "trend": trend_str, "timestamp": now.isoformat(),
    }
    if PAPER_TRADE:
        log["order_id"] = "PAPER"
        print(f"[PAPER] {signal} {QUANTITY} {SYMBOL} @ ~{price:.2f}")
    else:
        r = place_order(SYMBOL, EXCHANGE, signal, QUANTITY, PRODUCT, strategy="MCX_CRUDE_ST")
        order_id = r.get("orderid", r.get("data", {}).get("orderId", "unknown")) if isinstance(r.get("data"), dict) else r.get("orderid", "unknown")
        log["order_id"] = order_id
        print(f"ORDER: {signal} {QUANTITY} {SYMBOL} @ ~{price:.2f} | ID: {order_id}")

    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
