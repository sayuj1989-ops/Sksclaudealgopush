# Strategy: VWAP_SBIN
# Exchange: NSE Equity | Symbol: SBIN
# Logic: Buy when price crosses above VWAP, Sell when crosses below
# Timeframe: 5-min bars | Intraday MIS
# Schedule: Every 5 min, 09:20 - 15:20 IST on trading days
# Dependencies: yfinance, pandas, dhanhq

import json
import yfinance as yf
import pandas as pd
from datetime import datetime
from dhanhq import dhanhq

# ── CONFIG ────────────────────────────────────────────────────────────────────
YF_SYMBOL    = "SBIN.NS"
SECURITY_ID  = "11536"
EXCHANGE     = "NSE_EQ"
PRODUCT      = "INTRADAY"
QUANTITY     = 100
VWAP_BUFFER  = 0.0015          # 0.15% buffer to avoid whipsaws
ENTRY_START  = (9, 20)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF   = (15, 15)
# ─────────────────────────────────────────────────────────────────────────────


def compute_vwap(df: pd.DataFrame) -> float:
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    return (typical * df["Volume"]).sum() / df["Volume"].sum()


def main():
    # Credentials injected by Dhan Cloud as globals from Env Variables tab
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Env Variables tab")
    dhan = dhanhq(client_id, access_token)

    now = datetime.now()
    hm  = (now.hour, now.minute)
    print(f"[{now.strftime('%H:%M:%S')}] VWAP_SBIN starting")

    # Square-off window
    if hm >= SQUARE_OFF:
        positions = dhan.get_positions()
        for pos in (positions.get("data") or []):
            if pos.get("tradingSymbol") == "SBIN" and int(pos.get("netQty", 0)) != 0:
                net_qty = int(pos["netQty"])
                txn = "SELL" if net_qty > 0 else "BUY"
                r = dhan.place_order(
                    security_id=SECURITY_ID, exchange_segment=EXCHANGE,
                    transaction_type=txn, quantity=abs(net_qty),
                    order_type=dhan.MARKET, product_type=dhan.INTRA,
                    price=0
                )
                print(f"SQUARE-OFF {txn} {abs(net_qty)} SBIN | {r}")
        print("Square-off done.")
        return

    if not (ENTRY_START <= hm <= ENTRY_CUTOFF):
        print("Outside entry window. No action.")
        return

    # Fetch 5-min data via yfinance
    df = yf.download(YF_SYMBOL, period="1d", interval="5m", progress=False)
    df.columns = df.columns.get_level_values(0)

    if len(df) < 3:
        print(f"Not enough candles: {len(df)}")
        return

    vwap          = compute_vwap(df)
    current_price = float(df["Close"].iloc[-1])
    prev_price    = float(df["Close"].iloc[-2])

    print(f"SBIN | Price: {current_price:.2f} | VWAP: {vwap:.2f} | Candles: {len(df)}")

    buf    = vwap * VWAP_BUFFER
    signal = None
    if prev_price < (vwap - buf) and current_price > (vwap + buf):
        signal = "BUY"
    elif prev_price > (vwap + buf) and current_price < (vwap - buf):
        signal = "SELL"

    if signal is None:
        side = "above" if current_price > vwap else "below"
        print(f"No crossover | price {side} VWAP ({vwap:.2f})")
        return

    # Check existing position
    positions = dhan.get_positions()
    for pos in (positions.get("data") or []):
        if pos.get("tradingSymbol") == "SBIN" and int(pos.get("netQty", 0)) != 0:
            net_qty  = int(pos["netQty"])
            existing = "LONG" if net_qty > 0 else "SHORT"
            if (signal == "BUY" and existing == "LONG") or (signal == "SELL" and existing == "SHORT"):
                print(f"Already {existing}. No new entry.")
                return
            close_txn = "SELL" if net_qty > 0 else "BUY"
            dhan.place_order(
                security_id=SECURITY_ID, exchange_segment=EXCHANGE,
                transaction_type=close_txn, quantity=abs(net_qty),
                order_type=dhan.MARKET, product_type=dhan.INTRA, price=0
            )
            print(f"Closed existing {existing}")

    r = dhan.place_order(
        security_id=SECURITY_ID, exchange_segment=EXCHANGE,
        transaction_type=signal, quantity=QUANTITY,
        order_type=dhan.MARKET, product_type=dhan.INTRA, price=0
    )
    order_id = (r.get("data") or {}).get("orderId", "unknown")
    print(f"ORDER: {signal} {QUANTITY} SBIN @ ~{current_price:.2f} | ID: {order_id}")

    print(json.dumps({
        "strategy": "VWAP_SBIN", "signal": signal,
        "price": current_price, "vwap": round(vwap, 2),
        "qty": QUANTITY, "order_id": order_id,
        "timestamp": now.isoformat(),
    }, indent=2))
