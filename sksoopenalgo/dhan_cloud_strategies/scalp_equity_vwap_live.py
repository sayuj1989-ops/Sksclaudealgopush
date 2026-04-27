"""
SCALP-EQUITY-VWAP live — Top-10 NSE equities, 5-min VWAP band fade + volume delta follow.
Runs every 5 min via systemd timer on EC2 magenta (13.206.130.193).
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
from dhan_v22 import ensure_success, extract_order_id, make_dhan_client, place_super_order

try:
    from dotenv import load_dotenv
    load_dotenv(Path.home() / ".dhan.env")
except ImportError:
    pass

from indian_markets_lib import atr, vwap

# ── CONFIG ────────────────────────────────────────────────────────────────────
UNIVERSE = [
    # (yf_symbol, dhan_name)
    ("RELIANCE.NS",  "RELIANCE"),
    ("TCS.NS",       "TCS"),
    ("HDFCBANK.NS",  "HDFCBANK"),
    ("INFY.NS",      "INFY"),
    ("ICICIBANK.NS", "ICICIBANK"),
    ("SBIN.NS",      "SBIN"),
    ("BHARTIARTL.NS","BHARTIARTL"),
    ("ITC.NS",       "ITC"),
    ("KOTAKBANK.NS", "KOTAKBANK"),
    ("AXISBANK.NS",  "AXISBANK"),
]

# Hardcoded NSE_EQ security IDs (from Dhan instrument master, verified 2026-04-21)
# Remaining fetched at startup via _load_equity_ids() to keep this fresh.
KNOWN_SECURITY_IDS: dict[str, str] = {
    "SBIN": "11536",
}
EQUITY_SECURITY_IDS: dict[str, str] = {}  # populated by _load_equity_ids()

CAPITAL        = 2_088_107.0
RISK_PER_TRADE = 0.006
MAX_POSITIONS  = 3

BAND_SIGMA    = 1.5
DELTA_WINDOW  = 5
DELTA_LOW     = 0.35
DELTA_HIGH    = 0.55
VOL_WINDOW    = 20
ATR_PERIOD    = 14
SL_ATR        = 0.5
TP_ATR        = 1.5          # follow trades only
VWAP_REVERT_SIGMA = 0.1      # fade TP: close returns within 0.1σ of VWAP

ENTRY_START  = (9, 30)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF   = (15, 5)

PAPER_TRADE = os.environ.get("PAPER_TRADE", "1") == "1"
LOG_PATH    = Path(__file__).parent.parent / "logs" / "scalp_equity_vwap.log"
TRADE_LOG   = Path(__file__).parent.parent / "logs" / "scalp_trades.jsonl"
STATE_FILE  = Path(__file__).parent.parent / "logs" / "scalp_equity_vwap_state.json"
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
    cid = os.environ.get("DHAN_CLIENT_ID", "")
    tok = os.environ.get("DHAN_ACCESS_TOKEN", "")
    if not cid or not tok:
        raise RuntimeError("DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN not set — check ~/.dhan.env")
    return make_dhan_client(cid, tok)


def _load_equity_ids(dhan: dhanhq) -> dict[str, str]:
    """Fetch Dhan instrument master; return NSE_EQ security_id per name."""
    result = dict(KNOWN_SECURITY_IDS)
    names_needed = {name for _, name in UNIVERSE if name not in result}
    if not names_needed:
        return result
    try:
        import requests
        df = pd.read_csv(
            "https://images.dhan.co/api-data/api-scrip-master.csv", low_memory=False
        )
        eq = df[
            df["SEM_SEGMENT"].str.contains("NSE_EQ", na=False) &
            df["SEM_INSTRUMENT_NAME"].str.contains("EQUITY", na=False)
        ].copy()
        for name in names_needed:
            row = eq[eq["SEM_TRADING_SYMBOL"] == name]
            if row.empty:
                _log(f"WARNING: no EQ row for {name}"); continue
            sec_id = str(int(row.iloc[0]["SEM_SMST_SECURITY_ID"]))
            result[name] = sec_id
            _log(f"  {name}: sec_id={sec_id}")
    except Exception as e:
        _log(f"WARNING: instrument master failed ({e})")
    return result


def _fetch_bars(yf_symbol: str) -> pd.DataFrame | None:
    try:
        df = yf.download(yf_symbol, period="5d", interval="5m",
                         progress=False, auto_adjust=True)
        if df is None or len(df) < 30:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")
        return df
    except Exception as e:
        _log(f"  bars fetch failed: {e}"); return None


def _compute_vwap_band(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vwap_arr = vwap(df)
    deviation = df["Close"].values.ravel() - vwap_arr
    sigma = pd.Series(deviation).rolling(VOL_WINDOW, min_periods=1).std().values.ravel()
    sigma = np.where(sigma == 0, 1e-9, sigma)
    upper = vwap_arr + BAND_SIGMA * sigma
    lower = vwap_arr - BAND_SIGMA * sigma
    return vwap_arr, upper, lower, sigma


def _compute_delta(df: pd.DataFrame) -> float:
    close = df["Close"].values.ravel()
    open_ = df["Open"].values.ravel()
    volume = df["Volume"].values.ravel().astype(float)
    n = min(DELTA_WINDOW, len(df))
    up_vol = np.where(close[-n:] > open_[-n:], volume[-n:], 0.0).sum()
    total_vol = volume[-n:].sum()
    return float(up_vol / max(total_vol, 1.0))


def _compute_signal(df: pd.DataFrame) -> str:
    """Returns FADE_LONG, FOLLOW_LONG, FADE_SHORT, FOLLOW_SHORT, or FLAT."""
    vwap_arr, upper, lower, _ = _compute_vwap_band(df)
    delta = _compute_delta(df)
    close = df["Close"].values.ravel()
    c = close[-1]
    v_now = vwap_arr[-1]
    v_prev = vwap_arr[-2] if len(vwap_arr) > 1 else v_now
    c_prev = close[-2] if len(close) > 1 else c

    if c <= lower[-1] and delta < DELTA_LOW:
        return "FADE_LONG"
    if c >= upper[-1] and delta > (1 - DELTA_LOW):
        return "FADE_SHORT"
    if c > v_now and c_prev <= v_prev and delta > DELTA_HIGH:
        return "FOLLOW_LONG"
    if c < v_now and c_prev >= v_prev and delta < (1 - DELTA_HIGH):
        return "FOLLOW_SHORT"
    return "FLAT"


def _count_open_positions(state: dict, today: str) -> int:
    count = 0
    for sym_state in state.values():
        if sym_state.get("date") == today and sym_state.get("entry_price") is not None:
            count += 1
    return count


def _calc_shares(df: pd.DataFrame) -> int:
    atr_last = float(atr(df, ATR_PERIOD)[-1])
    return max(1, int(RISK_PER_TRADE * CAPITAL / (SL_ATR * atr_last + 1e-9)))


def _entry_sl_tp(df: pd.DataFrame, txn: str, entry: float, mode: str) -> tuple[float, float]:
    atr_last = float(atr(df, ATR_PERIOD)[-1])
    vwap_now, _, _, sigma_now = _compute_vwap_band(df)
    vwap_last = float(vwap_now[-1])
    sigma_last = float(sigma_now[-1])
    min_dist = max(0.01, entry * 0.002)

    if txn == "BUY":
        stop = max(0.01, entry - max(SL_ATR * atr_last, min_dist))
        target = (
            vwap_last - VWAP_REVERT_SIGMA * sigma_last
            if mode == "fade"
            else entry + TP_ATR * atr_last
        )
        if target <= entry or target <= stop:
            target = entry + max(TP_ATR * atr_last, min_dist)
    else:
        stop = entry + max(SL_ATR * atr_last, min_dist)
        target = (
            vwap_last + VWAP_REVERT_SIGMA * sigma_last
            if mode == "fade"
            else entry - TP_ATR * atr_last
        )
        if target >= entry or target >= stop:
            target = max(0.01, entry - max(TP_ATR * atr_last, min_dist))
    return round(stop, 2), round(target, 2)


def _load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    except Exception:
        return {}


def _save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))


def _place(dhan: dhanhq, sec_id: str, txn: str, qty: int,
           name: str, price: float = 0.0, pnl: float = 0.0,
           stop_loss_price: float | None = None,
           target_price: float | None = None) -> None:
    if PAPER_TRADE:
        bracket = ""
        if stop_loss_price is not None and target_price is not None:
            bracket = f" SL={stop_loss_price:.2f} TP={target_price:.2f}"
        _log(f"  PAPER {txn} {qty} {name}{bracket}")
        _log_trade({"ts": datetime.now().isoformat(), "symbol": name,
                    "action": f"PAPER_{txn}", "qty": qty, "price": price, "pnl": pnl})
        return
    try:
        if stop_loss_price is not None and target_price is not None:
            r = ensure_success(place_super_order(
                os.environ["DHAN_CLIENT_ID"],
                os.environ["DHAN_ACCESS_TOKEN"],
                security_id=sec_id,
                exchange_segment="NSE_EQ",
                transaction_type=txn,
                quantity=qty,
                order_type="MARKET",
                product_type="INTRADAY",
                price=0,
                target_price=target_price,
                stop_loss_price=stop_loss_price,
                trailing_jump=0,
                correlation_id=f"scalp_eq_{name}_{datetime.now():%H%M%S}",
            ))
            _log(f"  LIVE SUPER {txn} {qty} {name} id={extract_order_id(r)} | {r}")
        else:
            r = dhan.place_order(
                security_id=sec_id, exchange_segment="NSE_EQ",
                transaction_type=txn, quantity=qty,
                order_type=dhan.MARKET, product_type="INTRADAY", price=0,
            )
            _log(f"  LIVE {txn} {qty} {name} | {r}")
        _log_trade({"ts": datetime.now().isoformat(), "symbol": name,
                    "action": txn, "qty": qty, "price": price, "pnl": pnl})
    except Exception as e:
        _log(f"  ORDER FAILED {txn} {name}: {e}")


def _get_qty(dhan: dhanhq, sec_id: str) -> int:
    try:
        for pos in (dhan.get_positions().get("data") or []):
            if str(pos.get("securityId")) == sec_id:
                return int(pos.get("netQty", 0))
    except Exception as e:
        _log(f"  positions error: {e}")
    return 0


def process_instrument(dhan: dhanhq, yf_sym: str, name: str,
                       state: dict, today: str) -> None:
    sec_id = EQUITY_SECURITY_IDS.get(name, "")
    if not sec_id:
        _log(f"  SKIP {name}: security_id not loaded"); return

    hm = (datetime.now().hour, datetime.now().minute)
    sym_state = state.setdefault(name, {})

    if sym_state.get("date") != today:
        state[name] = {"date": today, "traded_long": False, "traded_short": False}
        sym_state = state[name]

    df = _fetch_bars(yf_sym)

    # Square-off at SQUARE_OFF regardless of signal
    if hm >= SQUARE_OFF:
        cur_qty = _get_qty(dhan, sec_id)
        if cur_qty != 0:
            close_price = float(df["Close"].values.ravel()[-1]) if df is not None else 0.0
            entry_price = sym_state.get("entry_price", close_price)
            pnl = (close_price - entry_price) * cur_qty
            _place(dhan, sec_id,
                   "SELL" if cur_qty > 0 else "BUY", abs(cur_qty), name,
                   price=close_price, pnl=pnl)
            sym_state.pop("entry_price", None)
            sym_state.pop("entry_mode", None)
        return

    if not (ENTRY_START <= hm < ENTRY_CUTOFF):
        return
    if df is None:
        _log(f"  [{name}] no bars"); return

    cur_close = float(df["Close"].values.ravel()[-1])
    cur_qty   = _get_qty(dhan, sec_id)

    # SL / TP exit check for open positions
    if cur_qty != 0 and "entry_price" in sym_state:
        entry      = sym_state["entry_price"]
        mode       = sym_state.get("entry_mode", "follow")
        atr_last   = float(atr(df, ATR_PERIOD)[-1])
        vwap_now, _, _, sigma_now = _compute_vwap_band(df)
        vwap_last  = float(vwap_now[-1])
        sigma_last = float(sigma_now[-1])

        if cur_qty > 0:  # long position
            sl_price = entry - SL_ATR * atr_last
            if mode == "fade":
                tp_price = vwap_last - VWAP_REVERT_SIGMA * sigma_last
                hit_tp   = cur_close >= tp_price
            else:
                tp_price = entry + TP_ATR * atr_last
                hit_tp   = cur_close >= tp_price
            if cur_close <= sl_price or hit_tp:
                reason = "SL" if cur_close <= sl_price else "TP"
                pnl = (cur_close - entry) * cur_qty
                _log(f"  [{name}] {reason} exit long @ {cur_close:.2f} pnl={pnl:.0f}")
                _place(dhan, sec_id, "SELL", abs(cur_qty), name,
                       price=cur_close, pnl=pnl)
                sym_state.pop("entry_price", None)
                sym_state.pop("entry_mode", None)
                return
        else:  # short position
            sl_price = entry + SL_ATR * atr_last
            if mode == "fade":
                tp_price = vwap_last + VWAP_REVERT_SIGMA * sigma_last
                hit_tp   = cur_close <= tp_price
            else:
                tp_price = entry - TP_ATR * atr_last
                hit_tp   = cur_close <= tp_price
            if cur_close >= sl_price or hit_tp:
                reason = "SL" if cur_close >= sl_price else "TP"
                pnl = (entry - cur_close) * abs(cur_qty)
                _log(f"  [{name}] {reason} exit short @ {cur_close:.2f} pnl={pnl:.0f}")
                _place(dhan, sec_id, "BUY", abs(cur_qty), name,
                       price=cur_close, pnl=pnl)
                sym_state.pop("entry_price", None)
                sym_state.pop("entry_mode", None)
                return

    signal = _compute_signal(df)
    shares = _calc_shares(df)
    open_count = _count_open_positions(state, today)
    _log(f"  [{name}] signal={signal} pos={cur_qty} open={open_count}")

    if signal in ("FADE_LONG", "FOLLOW_LONG") and cur_qty <= 0:
        if sym_state.get("traded_long"):
            return
        if open_count >= MAX_POSITIONS:
            _log(f"  [{name}] SKIP: max positions reached"); return
        if cur_qty < 0:
            _place(dhan, sec_id, "BUY", abs(cur_qty), name, price=cur_close)
        mode = "fade" if signal == "FADE_LONG" else "follow"
        stop_price, target_price = _entry_sl_tp(df, "BUY", cur_close, mode)
        _place(dhan, sec_id, "BUY", shares, name, price=cur_close,
               stop_loss_price=stop_price, target_price=target_price)
        sym_state["traded_long"] = True
        sym_state["entry_price"] = cur_close
        sym_state["entry_mode"]  = mode

    elif signal in ("FADE_SHORT", "FOLLOW_SHORT") and cur_qty >= 0:
        if sym_state.get("traded_short"):
            return
        if open_count >= MAX_POSITIONS:
            _log(f"  [{name}] SKIP: max positions reached"); return
        if cur_qty > 0:
            _place(dhan, sec_id, "SELL", cur_qty, name, price=cur_close)
        mode = "fade" if signal == "FADE_SHORT" else "follow"
        stop_price, target_price = _entry_sl_tp(df, "SELL", cur_close, mode)
        _place(dhan, sec_id, "SELL", shares, name, price=cur_close,
               stop_loss_price=stop_price, target_price=target_price)
        sym_state["traded_short"] = True
        sym_state["entry_price"]  = cur_close
        sym_state["entry_mode"]   = mode


def main():
    _log(f"{'='*50}\nSCALP-EQUITY-VWAP | PAPER={PAPER_TRADE}\n{'='*50}")
    dhan = _get_dhan()
    global EQUITY_SECURITY_IDS
    EQUITY_SECURITY_IDS = _load_equity_ids(dhan)

    today = str(date.today())
    state = _load_state()

    for yf_sym, name in UNIVERSE:
        try:
            process_instrument(dhan, yf_sym, name, state, today)
        except Exception as e:
            _log(f"  ERROR {name}: {e}")

    _save_state(state)
    _log("run complete")


if __name__ == "__main__":
    main()
