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
from dhan_v22 import ensure_success, extract_order_id, make_dhan_client, place_super_order

try:
    from dotenv import load_dotenv
    load_dotenv(Path.home() / ".dhan.env")
except ImportError:
    pass  # python-dotenv optional; credentials must be in env directly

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

OR_BARS       = 15           # 15 × 1-min = 15-min opening range (spec §2.1)
VOL_MULT      = 1.5
RSI_PERIOD    = 7
RSI_LONG_MIN  = 55.0
RSI_SHORT_MAX = 45.0         # explicit constant; not derived from RSI_LONG_MIN
ATR_PERIOD    = 7
SL_ATR        = 1.5
TP_ATR        = 2.5

ENTRY_START  = (9, 20)
ENTRY_CUTOFF = (15, 0)
SQUARE_OFF   = (15, 10)

PAPER_TRADE = os.environ.get("PAPER_TRADE", "1") == "1"
LOG_PATH    = Path(__file__).parent.parent / "logs" / "scalp_futures_bn.log"
TRADE_LOG   = Path(__file__).parent.parent / "logs" / "scalp_trades.jsonl"
STATE_FILE  = Path(__file__).parent.parent / "logs" / "scalp_futures_bn_state.json"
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
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")
        # Index tickers (^NSEBANK, ^NSEI) report zero volume — synthesise from returns
        if df["Volume"].values.ravel().max() == 0:
            ret_abs = df["Close"].pct_change().abs().fillna(0)
            df["Volume"] = (1_000_000 * (1 + ret_abs * 50)).astype(int).values.ravel()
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
    if c < or_low  and v > VOL_MULT * vs and r < RSI_SHORT_MAX:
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


def _calc_lots(df: pd.DataFrame, lot_size: int) -> int:
    atr_last = float(atr(df, ATR_PERIOD)[-1])
    return max(1, min(MAX_LOTS,
        int(RISK_PER_TRADE * CAPITAL / (SL_ATR * atr_last * lot_size + 1e-9))))


def _load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    except Exception:
        return {}


def _save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))


def _entry_sl_tp(df: pd.DataFrame, txn: str, entry: float) -> tuple[float, float]:
    atr_last = float(atr(df, ATR_PERIOD)[-1])
    min_dist = max(0.01, entry * 0.002)
    if txn == "BUY":
        stop = max(0.01, entry - max(SL_ATR * atr_last, min_dist))
        target = entry + max(TP_ATR * atr_last, min_dist)
    else:
        stop = entry + max(SL_ATR * atr_last, min_dist)
        target = max(0.01, entry - max(TP_ATR * atr_last, min_dist))
    return round(stop, 2), round(target, 2)


def _place(dhan: dhanhq, sec_id: str, exchange: str, product: str,
           txn: str, qty: int, name: str, price: float = 0.0, pnl: float = 0.0,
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
                exchange_segment=exchange,
                transaction_type=txn,
                quantity=qty,
                order_type="MARKET",
                product_type=product,
                price=0,
                target_price=target_price,
                stop_loss_price=stop_loss_price,
                trailing_jump=0,
                correlation_id=f"scalp_fo_{name}_{datetime.now():%H%M%S}",
            ))
            _log(f"  LIVE SUPER {txn} {qty} {name} id={extract_order_id(r)} | {r}")
        else:
            r = dhan.place_order(
                security_id=sec_id, exchange_segment=exchange,
                transaction_type=txn, quantity=qty,
                order_type=dhan.MARKET, product_type=product, price=0,
            )
            _log(f"  LIVE {txn} {qty} {name} | {r}")
        _log_trade({"ts": datetime.now().isoformat(), "symbol": name,
                    "action": txn, "qty": qty, "price": price, "pnl": pnl})
    except Exception as e:
        _log(f"  ORDER FAILED {txn} {name}: {e}")


def process_instrument(dhan: dhanhq, yf_sym: str, exchange: str,
                       product: str, lot_size: int, name: str) -> None:
    sec_id = FUTURES_SECURITY_IDS.get(name, "")
    if not sec_id:
        _log(f"  SKIP {name}: security_id not loaded"); return

    hm    = (datetime.now().hour, datetime.now().minute)
    today = str(date.today())
    state = _load_state()
    sym_state = state.setdefault(name, {})

    # Purge stale date state
    if sym_state.get("date") != today:
        state[name] = {"date": today, "traded_long": False, "traded_short": False}
        sym_state = state[name]
        _save_state(state)

    df = _fetch_bars(yf_sym)

    # Time-stop: square-off all positions at SQUARE_OFF regardless
    if hm >= SQUARE_OFF:
        cur_qty = _get_qty(dhan, sec_id)
        if cur_qty != 0:
            close_price = float(df["Close"].values.ravel()[-1]) if df is not None else 0.0
            entry_price = sym_state.get("entry_price", close_price)
            pnl = (close_price - entry_price) * cur_qty
            _place(dhan, sec_id, exchange, product,
                   "SELL" if cur_qty > 0 else "BUY", abs(cur_qty), name,
                   price=close_price, pnl=pnl)
            sym_state.pop("entry_price", None)
            _save_state(state)
        return

    if not (ENTRY_START <= hm < ENTRY_CUTOFF):
        return

    if df is None:
        _log(f"  [{name}] no bars"); return

    cur_close = float(df["Close"].values.ravel()[-1])
    cur_qty   = _get_qty(dhan, sec_id)

    # SL/TP price-check exit for open positions
    if cur_qty != 0 and "entry_price" in sym_state:
        entry = sym_state["entry_price"]
        atr_last = float(atr(df, ATR_PERIOD)[-1])
        if cur_qty > 0:   # long position
            sl_price = entry - SL_ATR * atr_last
            tp_price = entry + TP_ATR * atr_last
            if cur_close <= sl_price or cur_close >= tp_price:
                reason = "SL" if cur_close <= sl_price else "TP"
                pnl = (cur_close - entry) * cur_qty
                _log(f"  [{name}] {reason} exit long @ {cur_close:.0f} pnl={pnl:.0f}")
                _place(dhan, sec_id, exchange, product, "SELL", abs(cur_qty), name,
                       price=cur_close, pnl=pnl)
                sym_state.pop("entry_price", None)
                _save_state(state)
                return
        else:              # short position
            sl_price = entry + SL_ATR * atr_last
            tp_price = entry - TP_ATR * atr_last
            if cur_close >= sl_price or cur_close <= tp_price:
                reason = "SL" if cur_close >= sl_price else "TP"
                pnl = (entry - cur_close) * abs(cur_qty)
                _log(f"  [{name}] {reason} exit short @ {cur_close:.0f} pnl={pnl:.0f}")
                _place(dhan, sec_id, exchange, product, "BUY", abs(cur_qty), name,
                       price=cur_close, pnl=pnl)
                sym_state.pop("entry_price", None)
                _save_state(state)
                return

    or_high, or_low = _compute_or(df)
    signal  = _compute_signal(df, or_high, or_low)
    lots    = _calc_lots(df, lot_size)
    qty     = lots * lot_size
    _log(f"  [{name}] signal={signal} pos={cur_qty} OR=({or_high:.0f}/{or_low:.0f})")

    if signal == "LONG" and cur_qty <= 0 and not sym_state.get("traded_long"):
        if cur_qty < 0:
            _place(dhan, sec_id, exchange, product, "BUY", abs(cur_qty), name,
                   price=cur_close)
        stop_price, target_price = _entry_sl_tp(df, "BUY", cur_close)
        _place(dhan, sec_id, exchange, product, "BUY", qty, name, price=cur_close,
               stop_loss_price=stop_price, target_price=target_price)
        sym_state["traded_long"] = True
        sym_state["entry_price"] = cur_close
        _save_state(state)
    elif signal == "SHORT" and cur_qty >= 0 and not sym_state.get("traded_short"):
        if cur_qty > 0:
            _place(dhan, sec_id, exchange, product, "SELL", cur_qty, name,
                   price=cur_close)
        stop_price, target_price = _entry_sl_tp(df, "SELL", cur_close)
        _place(dhan, sec_id, exchange, product, "SELL", qty, name, price=cur_close,
               stop_loss_price=stop_price, target_price=target_price)
        sym_state["traded_short"] = True
        sym_state["entry_price"] = cur_close
        _save_state(state)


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
    _log("run complete")


if __name__ == "__main__":
    main()
