# Strategy: VWAP_RELIANCE
# Exchange: NSE Equity | Symbol: RELIANCE
# Logic: Buy when price crosses above VWAP, Sell when crosses below
# Timeframe: 5-min bars | Intraday MIS
# Dependencies: yfinance, pandas, dhanhq

import json
import yfinance as yf
import pandas as pd
from datetime import datetime
from dhanhq import dhanhq
from dhan_v22 import ensure_success, extract_order_id, make_dhan_client, place_super_order

SECURITY_ID  = "2885"
EXCHANGE     = "NSE_EQ"
PRODUCT      = "INTRADAY"
QUANTITY     = 25
YF_SYMBOL    = "RELIANCE.NS"
VWAP_BUFFER  = 0.0015
SL_PCT       = 0.0060
TP_PCT       = 0.0120
ENTRY_START  = (9, 20)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF   = (15, 15)


def compute_vwap(df):
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    return (typical * df["Volume"]).sum() / df["Volume"].sum()


def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Env Variables tab")
    dhan = make_dhan_client(client_id, access_token)
    now  = datetime.now()
    hm   = (now.hour, now.minute)
    print(f"[{now.strftime('%H:%M:%S')}] VWAP_RELIANCE starting")

    if hm >= SQUARE_OFF:
        positions = dhan.get_positions()
        for pos in (positions.get("data") or []):
            if pos.get("tradingSymbol") == "RELIANCE" and int(pos.get("netQty", 0)) != 0:
                net_qty = int(pos["netQty"])
                txn = "SELL" if net_qty > 0 else "BUY"
                dhan.place_order(security_id=SECURITY_ID, exchange_segment=EXCHANGE,
                    transaction_type=txn, quantity=abs(net_qty),
                    order_type=dhan.MARKET, product_type=dhan.INTRA, price=0)
                print(f"SQUARE-OFF {txn} {abs(net_qty)} RELIANCE")
        return

    if not (ENTRY_START <= hm <= ENTRY_CUTOFF):
        print("Outside entry window.")
        return

    df = yf.download(YF_SYMBOL, period="1d", interval="5m", progress=False)
    df.columns = df.columns.get_level_values(0)
    if len(df) < 3:
        print(f"Not enough candles: {len(df)}")
        return

    vwap          = compute_vwap(df)
    current_price = float(df["Close"].iloc[-1])
    prev_price    = float(df["Close"].iloc[-2])
    print(f"RELIANCE | Price: {current_price:.2f} | VWAP: {vwap:.2f} | Candles: {len(df)}")

    buf    = vwap * VWAP_BUFFER
    signal = None
    if prev_price < (vwap - buf) and current_price > (vwap + buf):
        signal = "BUY"
    elif prev_price > (vwap + buf) and current_price < (vwap - buf):
        signal = "SELL"

    if signal is None:
        print(f"No crossover | {'above' if current_price > vwap else 'below'} VWAP")
        return

    for pos in (dhan.get_positions().get("data") or []):
        if pos.get("tradingSymbol") == "RELIANCE" and int(pos.get("netQty", 0)) != 0:
            net_qty = int(pos["netQty"])
            existing = "LONG" if net_qty > 0 else "SHORT"
            if (signal == "BUY" and existing == "LONG") or (signal == "SELL" and existing == "SHORT"):
                print(f"Already {existing}. No new entry.")
                return
            close_txn = "SELL" if net_qty > 0 else "BUY"
            dhan.place_order(security_id=SECURITY_ID, exchange_segment=EXCHANGE,
                transaction_type=close_txn, quantity=abs(net_qty),
                order_type=dhan.MARKET, product_type=dhan.INTRA, price=0)

    sl_price = current_price * (1 - SL_PCT) if signal == "BUY" else current_price * (1 + SL_PCT)
    tp_price = current_price * (1 + TP_PCT) if signal == "BUY" else current_price * (1 - TP_PCT)
    r = ensure_success(place_super_order(client_id, access_token,
        security_id=SECURITY_ID, exchange_segment=EXCHANGE,
        transaction_type=signal, quantity=QUANTITY,
        order_type="MARKET", product_type=PRODUCT, price=0,
        target_price=tp_price, stop_loss_price=sl_price, trailing_jump=0,
        correlation_id=f"vwap_reliance_{now:%H%M%S}"))
    order_id = extract_order_id(r)
    print(f"SUPER ORDER: {signal} {QUANTITY} RELIANCE @ ~{current_price:.2f} "
        f"| SL~{sl_price:.2f} TP~{tp_price:.2f} | ID: {order_id}")
    print(json.dumps({"strategy": "VWAP_RELIANCE", "signal": signal, "price": current_price,
        "vwap": round(vwap, 2), "qty": QUANTITY, "order_id": order_id,
        "sl": round(sl_price, 2), "tp": round(tp_price, 2),
        "timestamp": now.isoformat()}, indent=2))
