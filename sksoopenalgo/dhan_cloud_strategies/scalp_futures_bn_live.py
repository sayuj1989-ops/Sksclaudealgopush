"""
SCALP-FUTURES-BN live — BankNifty + Nifty futures, 1-min OR+momentum scalping.
Runs every 1 min via systemd timer on EC2 magenta (13.206.130.193).
PAPER_TRADE=1 default. Flip via HMAC approval after 30 paper sessions.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from dhanhq import dhanhq

from indian_markets_lib import atr, rsi

# ── CONFIG ────────────────────────────────────────────────────────────────────
INSTRUMENTS = [
    # (yf_symbol, exchange_segment, product_type, lot_size, name)
    ("^NSEBANK", "NSE_FNO", "MARGIN", 15, "BANKNIFTY"),
    ("^NSEI",    "NSE_FNO", "MARGIN", 25, "NIFTY"),
]
FUTURES_SECURITY_IDS: dict[str, str] = {}   # populated by _load_futures_ids()

CAPITAL        = 2_088_107.0
RISK_PER_TRADE = 0.006
MAX_LOTS       = 2

OR_BARS      = 15
VOL_MULT     = 1.5
RSI_PERIOD   = 7
RSI_LONG_MIN = 55.0
ATR_PERIOD   = 7
SL_ATR       = 1.5

ENTRY_START  = (9, 20)
ENTRY_CUTOFF = (15, 0)
SQUARE_OFF   = (15, 10)

PAPER_TRADE = os.environ.get("PAPER_TRADE", "1") == "1"
LOG_PATH    = Path(__file__).parent.parent / "logs" / "scalp_futures_bn.log"
TRADE_LOG   = Path(__file__).parent.parent / "logs" / "scalp_trades.jsonl"
# ─────────────────────────────────────────────────────────────────────────────


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def _log_trade(event: dict) -> None:
    TRADE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(TRADE_LOG, "a") as f:
        f.write(json.dumps(event) + "\n")


def _get_dhan() -> dhanhq:
    cid = globals().get("DHAN_CLIENT_ID") or os.environ.get("DHAN_CLIENT_ID", "")
    tok = globals().get("DHAN_ACCESS_TOKEN") or os.environ.get("DHAN_ACCESS_TOKEN", "")
    if not cid or not tok:
        raise RuntimeError("DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN not set")
    return dhanhq(cid, tok)


def _load_futures_ids(dhan: dhanhq) -> dict[str, str]:
    """Fetch Dhan instrument master CSV; return nearest-expiry security_id per symbol."""
    try:
        import requests
        df = pd.read_csv(
            "https://images.dhan.co/api-data/api-scrip-master.csv", low_memory=False
        )
        today, result = date.today(), {}
        for key, prefix in [("BANKNIFTY", "BANKNIFTY"), ("NIFTY", "NIFTY")]:
            sub = df[
                df["SEM_TRADING_SYMBOL"].str.startswith(prefix, na=False) &
                df["SEM_SEGMENT"].str.contains("FNO", na=False) &
                df["SEM_INSTRUMENT_NAME"].str.contains("FUT", na=False)
            ].copy()
            if sub.empty:
                _log(f"WARNING: no futures rows for {prefix}"); continue
            sub["expiry_date"] = pd.to_datetime(
                sub["SEM_EXPIRY_DATE"], errors="coerce"
            ).dt.date
            sub = sub[sub["expiry_date"] >= today].sort_values("expiry_date")
            if not sub.empty:
                row = sub.iloc[0]
                result[key] = str(int(row["SEM_SMST_SECURITY_ID"]))
                _log(f"  {key}: {row['SEM_TRADING_SYMBOL']} "
                     f"expiry={row['expiry_date']} sec_id={result[key]}")
        return result
    except Exception as e:
        _log(f"WARNING: instrument master failed ({e})"); return {}


def _fetch_bars(yf_symbol: str) -> pd.DataFrame | None:
    try:
        df = yf.download(yf_symbol, period="1d", interval="1m",
                         progress=False, auto_adjust=True)
        if df is None or len(df) < OR_BARS + 5:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")
        return df
    except Exception as e:
        _log(f"  bars fetch failed: {e}"); return None


def _compute_or(df: pd.DataFrame) -> tuple[float, float]:
    today_df = df[df.index.date == date.today()]
    if len(today_df) < OR_BARS:
        return float("nan"), float("nan")
    s = today_df.iloc[:OR_BARS]
    return float(s["High"].max()), float(s["Low"].min())


def _compute_signal(df: pd.DataFrame, or_high: float, or_low: float) -> str:
    if np.isnan(or_high):
        return "FLAT"
    close  = df["Close"].values
    volume = df["Volume"].values.astype(float)
    atr_v  = atr(df, ATR_PERIOD)
    rsi_v  = rsi(close, RSI_PERIOD)
    vol_sma = pd.Series(volume).rolling(20, min_periods=1).mean().values
    c, v, r, vs = close[-1], volume[-1], rsi_v[-1], vol_sma[-1]
    if c > or_high and v > VOL_MULT * vs and r > RSI_LONG_MIN:
        return "LONG"
    if c < or_low  and v > VOL_MULT * vs and r < (100 - RSI_LONG_MIN):
        return "SHORT"
    return "FLAT"


def _get_qty(dhan: dhanhq, sec_id: str) -> int:
    try:
        for pos in (dhan.get_positions().get("data") or []):
            if str(pos.get("securityId")) == sec_id:
                return int(pos.get("netQty", 0))
    except Exception as e:
        _log(f"  positions error: {e}")
    return 0


def _calc_lots(df: pd.DataFrame) -> int:
    atr_last = float(atr(df, ATR_PERIOD)[-1])
    return max(1, min(MAX_LOTS,
        int(RISK_PER_TRADE * CAPITAL / (SL_ATR * atr_last + 1e-9))))


def _place(dhan: dhanhq, sec_id: str, exchange: str, product: str,
           txn: str, qty: int, name: str) -> None:
    if PAPER_TRADE:
        _log(f"  PAPER {txn} {qty} {name}")
        _log_trade({"ts": datetime.now().isoformat(), "symbol": name,
                    "action": f"PAPER_{txn}", "qty": qty, "price": 0, "pnl": 0})
        return
    try:
        r = dhan.place_order(
            security_id=sec_id, exchange_segment=exchange,
            transaction_type=txn, quantity=qty,
            order_type=dhan.MARKET, product_type=product, price=0,
        )
        _log(f"  LIVE {txn} {qty} {name} | {r}")
        _log_trade({"ts": datetime.now().isoformat(), "symbol": name,
                    "action": txn, "qty": qty, "price": 0, "pnl": 0})
    except Exception as e:
        _log(f"  ORDER FAILED {txn} {name}: {e}")


def process_instrument(dhan: dhanhq, yf_sym: str, exchange: str,
                       product: str, lot_size: int, name: str) -> None:
    sec_id = FUTURES_SECURITY_IDS.get(name, "")
    if not sec_id:
        _log(f"  SKIP {name}: security_id not loaded"); return

    hm = (datetime.now().hour, datetime.now().minute)

    if hm >= SQUARE_OFF:
        qty = _get_qty(dhan, sec_id)
        if qty != 0:
            _place(dhan, sec_id, exchange, product,
                   "SELL" if qty > 0 else "BUY", abs(qty), name)
        return

    if not (ENTRY_START <= hm < ENTRY_CUTOFF):
        return

    df = _fetch_bars(yf_sym)
    if df is None:
        _log(f"  [{name}] no bars"); return

    or_high, or_low = _compute_or(df)
    signal  = _compute_signal(df, or_high, or_low)
    cur_qty = _get_qty(dhan, sec_id)
    lots    = _calc_lots(df)
    qty     = lots * lot_size
    _log(f"  [{name}] signal={signal} pos={cur_qty} OR=({or_high:.0f}/{or_low:.0f})")

    if signal == "LONG" and cur_qty <= 0:
        if cur_qty < 0:
            _place(dhan, sec_id, exchange, product, "BUY", abs(cur_qty), name)
        _place(dhan, sec_id, exchange, product, "BUY", qty, name)
    elif signal == "SHORT" and cur_qty >= 0:
        if cur_qty > 0:
            _place(dhan, sec_id, exchange, product, "SELL", cur_qty, name)
        _place(dhan, sec_id, exchange, product, "SELL", qty, name)


def main():
    _log(f"{'='*50}\nSCALP-FUTURES-BN | PAPER={PAPER_TRADE}\n{'='*50}")
    dhan = _get_dhan()
    global FUTURES_SECURITY_IDS
    FUTURES_SECURITY_IDS = _load_futures_ids(dhan)
    for yf_sym, exchange, product, lot_size, name in INSTRUMENTS:
        try:
            process_instrument(dhan, yf_sym, exchange, product, lot_size, name)
        except Exception as e:
            _log(f"  ERROR {name}: {e}")


if __name__ == "__main__":
    main()
