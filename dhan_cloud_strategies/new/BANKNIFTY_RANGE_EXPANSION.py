import os
# Strategy: BANKNIFTY_RANGE_EXPANSION
# Exchange: NSE Equity | Symbol: BANKBEES (Bank Nifty ETF)
# Logic:
#   On 15-min bars, detect range expansion vs 20-bar baseline ATR.
#   Expansion ratio = current_bar_range / atr20.
#   If ratio >= 1.5 AND current bar closes in upper 25% of its range → BUY
#   If ratio >= 1.5 AND current bar closes in lower 25% of its range → SELL
#   Stop = entry ± 1.0 ATR;  target = entry ± 1.5 ATR  (RRR 1.5:1)
# Timeframe: 15-min bars | Intraday MIS
# Schedule: Every 5 min, 09:35 - 14:30 IST entry (to align with 15-min bar closes
#           at :35, :50, :05, :20, :35... we use the most recently closed 15m bar).
#           Hard square-off 15:15 IST.
# Why this strategy:
#   The 12 existing strategies use 5-min bars. This 15-min frame catches
#   institutional momentum that's invisible at 5-min noise level. Bank Nifty
#   is the most volatile NSE index, so range-expansion signals on it tend to
#   sustain into 1-2 hour moves — well-suited to a 15-min decision cadence.
#   Diversification value: different INSTRUMENT (BankNifty vs Nifty proxy),
#   different TIMEFRAME (15-min vs 5-min), different LOGIC (volatility breakout
#   vs trend / cross / mean-reversion). Three independent axes.
# Backtest gates required:
#   PF ≥ 2.0, Sharpe ≥ 2.0, MaxDD ≤ 10%, WR ≥ 45%, N ≥ 50 trades
# Dependencies: yfinance, pandas, numpy, dhanhq

import json
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from dhanhq import dhanhq

# ── Instrument & account ───────────────────────────────────────────────────
SECURITY_ID   = "10666"          # BANKBEES on NSE_EQ — verify via Dhan instrument master
EXCHANGE      = "NSE_EQ"
PRODUCT       = "INTRADAY"
YF_SYMBOL     = "BANKBEES.NS"
CAPITAL       = 2_088_108
RISK_PCT      = 0.005

# ── Strategy parameters ────────────────────────────────────────────────────
BAR_INTERVAL    = "15m"          # 15-min bars
ATR_PERIOD      = 20             # 20 bars = 5 hours of context
EXPANSION_MULT  = 1.5            # current bar range >= 1.5 * ATR20
CLOSE_QUARTILE  = 0.75           # close in upper/lower 25% of bar range
SL_ATR_MULT     = 1.0
TP_ATR_MULT     = 1.5            # RRR 1.5:1
LOOKBACK_DAYS   = 30             # ~30d × ~25 15-min bars/day = ~750 bars

# ── Session windows (IST) ──────────────────────────────────────────────────
ENTRY_START   = (9, 35)          # after first 15-min bar of session closes
ENTRY_CUTOFF  = (14, 30)
SQUARE_OFF    = (15, 15)


def is_session(now: datetime) -> bool:
    hm = (now.hour, now.minute)
    return ENTRY_START <= hm < ENTRY_CUTOFF


def is_square_off(now: datetime) -> bool:
    hm = (now.hour, now.minute)
    return hm >= SQUARE_OFF


def fetch_bars() -> pd.DataFrame:
    df = yf.download(
        YF_SYMBOL, period=f"{LOOKBACK_DAYS}d", interval=BAR_INTERVAL,
        progress=False, auto_adjust=False, threads=False,
    )
    if df.empty:
        raise RuntimeError(f"yfinance returned empty for {YF_SYMBOL}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def compute_atr(df: pd.DataFrame, period: int = 20) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
                   axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def compute_signal(df: pd.DataFrame) -> tuple[str, dict]:
    """Returns (signal, telemetry).
    signal ∈ {"BUY","SELL","HOLD"}.
    Telemetry has price, atr, expansion ratio, close position in bar.
    """
    if len(df) < ATR_PERIOD + 2:
        return "HOLD", {"reason": "insufficient_data"}

    atr = compute_atr(df, ATR_PERIOD)
    last = df.iloc[-1]
    bar_range = float(last["High"] - last["Low"])
    a = float(atr.iloc[-2])  # ATR up to one bar ago — don't include current in baseline

    ratio = bar_range / a if a > 0 else 0.0
    rng = float(last["High"] - last["Low"])
    if rng <= 0:
        return "HOLD", {"reason": "zero_range"}
    close_pct = (float(last["Close"]) - float(last["Low"])) / rng

    telem = {
        "price": float(last["Close"]),
        "high": float(last["High"]), "low": float(last["Low"]),
        "atr20": a, "expansion_ratio": ratio, "close_in_bar_pct": close_pct,
    }
    if ratio < EXPANSION_MULT:
        telem["reason"] = f"no_expansion ({ratio:.2f} < {EXPANSION_MULT})"
        return "HOLD", telem

    if close_pct >= CLOSE_QUARTILE:
        return "BUY", telem
    if close_pct <= (1 - CLOSE_QUARTILE):
        return "SELL", telem
    telem["reason"] = f"expansion but indecisive close ({close_pct:.2f})"
    return "HOLD", telem


def position_size(price: float, atr: float) -> int:
    if atr <= 0:
        return 0
    risk_per_share = SL_ATR_MULT * atr
    rupees_at_risk = CAPITAL * RISK_PCT
    qty = int(rupees_at_risk / risk_per_share)
    max_qty = int((CAPITAL * 0.10) / price)
    return max(0, min(qty, max_qty))


def get_open_qty(dhan, security_id: str) -> int:
    try:
        r = dhan.get_positions()
        for pos in (r.get("data") or []):
            if str(pos.get("securityId")) == str(security_id):
                return int(pos.get("netQty", 0))
    except Exception as e:
        print(f"get_positions error: {e}")
    return 0


def place(dhan, txn: str, qty: int, paper: bool) -> dict:
    if paper:
        print(f"[PAPER] would {txn} {qty} {YF_SYMBOL}")
        return {"status": "paper", "data": {"orderId": "PAPER"}}
    return dhan.place_order(
        security_id=SECURITY_ID, exchange_segment=EXCHANGE,
        transaction_type=txn, quantity=qty,
        order_type=dhan.MARKET, product_type=dhan.INTRA, price=0,
    )


def main():
    client_id = os.environ.get("DHAN_CLIENT_ID", "")
    access_token = os.environ.get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in environment")

    paper = os.environ.get("PAPER_TRADE", "1") != "0"
    dhan = dhanhq(client_id, access_token)
    now = datetime.now()
    print(f"[{now.strftime('%H:%M:%S')}] BANKNIFTY_RANGE_EXPANSION | "
          f"{'PAPER' if paper else 'LIVE'} | SecurityID: {SECURITY_ID}")

    if is_square_off(now):
        net = get_open_qty(dhan, SECURITY_ID)
        if net != 0:
            txn = "SELL" if net > 0 else "BUY"
            r = place(dhan, txn, abs(net), paper)
            print(f"SQUARE-OFF {txn} {abs(net)} {YF_SYMBOL} | {r}")
        else:
            print("Square-off, flat")
        return

    df = fetch_bars()
    sig, telem = compute_signal(df)
    print(f"BANKBEES | Price: {telem.get('price', 0):.2f} | "
          f"ATR20(15m): {telem.get('atr20', 0):.3f} | "
          f"expansion: {telem.get('expansion_ratio', 0):.2f}x | "
          f"close_pos: {telem.get('close_in_bar_pct', 0):.2f} | signal: {sig} | bars: {len(df)}")

    if sig == "HOLD":
        print(f"Hold: {telem.get('reason', '')}")
        return

    if not is_session(now):
        print(f"Outside entry window {ENTRY_START}-{ENTRY_CUTOFF}; signal noted but ignored")
        return

    net = get_open_qty(dhan, SECURITY_ID)
    in_long = net > 0
    in_short = net < 0

    if sig == "BUY" and not in_long:
        if in_short:
            place(dhan, "BUY", abs(net), paper)
            print(f"Cover short {abs(net)}")
        qty = position_size(telem["price"], telem["atr20"])
        if qty <= 0:
            print(f"Sizing returned {qty}, skip")
            return
        r = place(dhan, "BUY", qty, paper)
        order_id = (r.get("data") or {}).get("orderId", "unknown")
        print(f"ORDER: BUY {qty} BANKBEES @ ~{telem['price']:.2f} | id={order_id}")
        print(json.dumps({
            "strategy": "BANKNIFTY_RANGE_EXPANSION", "signal": "BUY",
            "telem": telem, "qty": qty, "order_id": order_id, "ts": now.isoformat(),
        }, indent=2, default=str))

    elif sig == "SELL" and not in_short:
        if in_long:
            place(dhan, "SELL", abs(net), paper)
            print(f"Close long {abs(net)}")
        qty = position_size(telem["price"], telem["atr20"])
        if qty <= 0:
            print(f"Sizing returned {qty}, skip")
            return
        r = place(dhan, "SELL", qty, paper)
        order_id = (r.get("data") or {}).get("orderId", "unknown")
        print(f"ORDER: SELL {qty} BANKBEES @ ~{telem['price']:.2f} | id={order_id}")
        print(json.dumps({
            "strategy": "BANKNIFTY_RANGE_EXPANSION", "signal": "SELL",
            "telem": telem, "qty": qty, "order_id": order_id, "ts": now.isoformat(),
        }, indent=2, default=str))
    else:
        print(f"No actionable signal | in_long={in_long} in_short={in_short}")


if __name__ == "__main__":
    main()
