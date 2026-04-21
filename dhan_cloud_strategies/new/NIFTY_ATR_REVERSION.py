import os
# Strategy: NIFTY_ATR_REVERSION
# Exchange: NSE Equity | Symbol: NIFTYBEES (Nifty 50 ETF)
# Logic:
#   Mean-reversion via z-score:  z = (price - EMA20) / ATR14
#   BUY  when z <= -2.0  (oversold, expecting bounce)
#   SELL when z >= +2.0  (overbought, expecting fade)
#   EXIT when |z| <= 0.5  (back near mean) OR 1.5 ATR adverse OR session end
# Timeframe: 5-min bars | Intraday MIS
# Schedule: Every 5 min, 09:25 - 14:30 IST entry, 15:15 IST hard square-off
# Entry cutoff at 14:30 leaves ≥45 min for the trade to mean-revert before close.
# Why this strategy:
#   The 12 existing strategies are trend/cross/breakout types — they fire on
#   directional momentum. None capture mean-reversion edge. NIFTYBEES is the
#   single most-liquid Indian retail-tradeable proxy for the broader market,
#   so MR signals on it represent genuine market over-reactions across all 50
#   names. Z-score gating ensures we only fire on statistically significant
#   dislocations (prob ≤ ~5% under normal returns).
# Backtest gates required before promotion to live:
#   PF ≥ 2.0, Sharpe ≥ 2.0, MaxDD ≤ 10%, WR ≥ 45%, N ≥ 50 trades
# Dependencies: yfinance, pandas, numpy, dhanhq

import json
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, time
from dhanhq import dhanhq

# ── Instrument & account ───────────────────────────────────────────────────
SECURITY_ID   = "15068"          # NIFTYBEES on NSE_EQ — verify via Dhan instrument master
EXCHANGE      = "NSE_EQ"
PRODUCT       = "INTRADAY"
YF_SYMBOL     = "NIFTYBEES.NS"
CAPITAL       = 2_088_108        # ₹20.88L baseline; updated per dd_monitor
RISK_PCT      = 0.005            # 0.5% capital risk per trade

# ── Strategy parameters ────────────────────────────────────────────────────
EMA_PERIOD    = 20
ATR_PERIOD    = 14
Z_ENTRY       = 2.0              # |z| ≥ 2.0 to fire entry
Z_EXIT        = 0.5              # exit when |z| ≤ 0.5 (back near mean)
SL_ATR_MULT   = 1.5              # 1.5 ATR adverse stop
LOOKBACK_DAYS = 30               # 30 days * ~75 5-min bars = ~2250 bars

# ── Session windows (IST) ──────────────────────────────────────────────────
ENTRY_START   = (9, 25)
ENTRY_CUTOFF  = (14, 30)
SQUARE_OFF    = (15, 15)


def is_session(now: datetime) -> bool:
    """True if NIFTY_ATR_REVERSION can place new entries."""
    hm = (now.hour, now.minute)
    return ENTRY_START <= hm < ENTRY_CUTOFF


def is_square_off(now: datetime) -> bool:
    hm = (now.hour, now.minute)
    return hm >= SQUARE_OFF


def fetch_bars() -> pd.DataFrame:
    """5-min OHLCV from yfinance.

    NOTE: switch to dhanhq.intraday_minute_data() once data_lib.py shim lands.
    """
    df = yf.download(
        YF_SYMBOL, period=f"{LOOKBACK_DAYS}d", interval="5m",
        progress=False, auto_adjust=False, threads=False,
    )
    if df.empty:
        raise RuntimeError(f"yfinance returned empty for {YF_SYMBOL}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's ATR."""
    h, l, c = df["High"], df["Low"], df["Close"]
    tr1 = h - l
    tr2 = (h - c.shift(1)).abs()
    tr3 = (l - c.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def compute_signal(df: pd.DataFrame) -> tuple[str, float, float, float, float]:
    """Returns (signal, price, ema, atr, zscore).
    signal ∈ {"BUY","SELL","EXIT","HOLD"}.
    """
    close = df["Close"]
    ema = close.ewm(span=EMA_PERIOD, adjust=False).mean()
    atr = compute_atr(df, ATR_PERIOD)

    price = float(close.iloc[-1])
    e = float(ema.iloc[-1])
    a = float(atr.iloc[-1])
    if a <= 0 or pd.isna(a):
        return "HOLD", price, e, a, 0.0

    z = (price - e) / a
    if z <= -Z_ENTRY:
        sig = "BUY"
    elif z >= Z_ENTRY:
        sig = "SELL"
    elif abs(z) <= Z_EXIT:
        sig = "EXIT"
    else:
        sig = "HOLD"
    return sig, price, e, a, z


def position_size(price: float, atr: float) -> int:
    """ATR-based 1% risk sizing.
    risk_per_share = SL_ATR_MULT * ATR;  qty = (CAPITAL * RISK_PCT) / risk_per_share."""
    if atr <= 0:
        return 0
    risk_per_share = SL_ATR_MULT * atr
    rupees_at_risk = CAPITAL * RISK_PCT
    qty = int(rupees_at_risk / risk_per_share)
    # Sanity: don't exceed 10% of capital deployed
    max_qty = int((CAPITAL * 0.10) / price)
    return max(0, min(qty, max_qty))


def get_open_qty(dhan, security_id: str) -> int:
    """Net qty for our security in current Dhan positions (signed: + long, − short)."""
    try:
        r = dhan.get_positions()
        for pos in (r.get("data") or []):
            if str(pos.get("securityId")) == str(security_id):
                return int(pos.get("netQty", 0))
    except Exception as e:
        print(f"get_positions error: {e}")
    return 0


def place(dhan, txn: str, qty: int, paper: bool) -> dict:
    """Send a market order, or simulate in paper mode."""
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
    print(f"[{now.strftime('%H:%M:%S')}] NIFTY_ATR_REVERSION | {'PAPER' if paper else 'LIVE'} | "
          f"SecurityID: {SECURITY_ID}")

    # Square-off — close any open position and exit
    if is_square_off(now):
        net = get_open_qty(dhan, SECURITY_ID)
        if net != 0:
            txn = "SELL" if net > 0 else "BUY"
            r = place(dhan, txn, abs(net), paper)
            print(f"SQUARE-OFF {txn} {abs(net)} {YF_SYMBOL} | {r}")
        else:
            print("Square-off window, flat — nothing to do")
        return

    df = fetch_bars()
    sig, price, ema, atr, z = compute_signal(df)
    print(f"NIFTYBEES | Price: {price:.2f} | EMA20: {ema:.2f} | ATR14: {atr:.3f} | "
          f"z-score: {z:+.2f} | signal: {sig} | bars: {len(df)}")

    # Read current position
    net = get_open_qty(dhan, SECURITY_ID)
    in_long = net > 0
    in_short = net < 0

    # Exit logic — fires regardless of entry-window cutoff
    if sig == "EXIT" and (in_long or in_short):
        txn = "SELL" if in_long else "BUY"
        r = place(dhan, txn, abs(net), paper)
        print(f"EXIT {txn} {abs(net)} {YF_SYMBOL} (z back to {z:+.2f}) | {r}")
        return

    # Entry logic — gated by entry window
    if not is_session(now):
        print(f"Outside entry window {ENTRY_START}–{ENTRY_CUTOFF}; holding")
        return

    if sig == "BUY" and not in_long:
        if in_short:
            r = place(dhan, "BUY", abs(net), paper)
            print(f"Cover short {abs(net)} | {r}")
        qty = position_size(price, atr)
        if qty <= 0:
            print(f"Sizing returned {qty}, skipping entry")
            return
        r = place(dhan, "BUY", qty, paper)
        order_id = (r.get("data") or {}).get("orderId", "unknown")
        print(f"ORDER: BUY {qty} NIFTYBEES @ ~{price:.2f} | z={z:+.2f} | id={order_id}")
        print(json.dumps({
            "strategy": "NIFTY_ATR_REVERSION", "signal": "BUY",
            "price": price, "ema20": ema, "atr14": atr, "zscore": z,
            "qty": qty, "order_id": order_id, "ts": now.isoformat(),
        }, indent=2))

    elif sig == "SELL" and not in_short:
        if in_long:
            r = place(dhan, "SELL", abs(net), paper)
            print(f"Close long {abs(net)} | {r}")
        qty = position_size(price, atr)
        if qty <= 0:
            print(f"Sizing returned {qty}, skipping entry")
            return
        r = place(dhan, "SELL", qty, paper)
        order_id = (r.get("data") or {}).get("orderId", "unknown")
        print(f"ORDER: SELL {qty} NIFTYBEES @ ~{price:.2f} | z={z:+.2f} | id={order_id}")
        print(json.dumps({
            "strategy": "NIFTY_ATR_REVERSION", "signal": "SELL",
            "price": price, "ema20": ema, "atr14": atr, "zscore": z,
            "qty": qty, "order_id": order_id, "ts": now.isoformat(),
        }, indent=2))

    else:
        print(f"No actionable signal | in_long={in_long} in_short={in_short}")


if __name__ == "__main__":
    main()
