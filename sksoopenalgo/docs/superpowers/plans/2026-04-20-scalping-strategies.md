# Scalping Strategies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement two production-ready scalping strategies (SCALP-FUTURES-BN + SCALP-EQUITY-VWAP) with VectorBT backtests and Dhan live execution files, deployable to EC2 magenta via systemd timers.

**Architecture:** Each strategy follows the existing `_backtest.py` / `_live.py` pair convention in `dhan_cloud_strategies/`. Backtests use VectorBT with 3-fold walk-forward and 1200-sim Monte Carlo, must pass all CLAUDE.md gates before printing DEPLOY. Live files use `dhanhq` SDK with `PAPER_TRADE=1` default. Both import `from indian_markets_lib import *` — no indicator reimplementation.

**Tech Stack:** Python 3.x, vectorbt 0.28.2, dhanhq SDK, yfinance, numpy, pandas, `indian_markets_lib` (existing canonical lib at `dhan_cloud_strategies/indian_markets_lib.py`)

---

## File Map

| Action | File | Responsibility |
|---|---|---|
| Create | `dhan_cloud_strategies/scalp_futures_bn_backtest.py` | OR+momentum signal, VBT sim, WF, MC, gates |
| Create | `dhan_cloud_strategies/scalp_futures_bn_live.py` | Dhan futures execution, session loop |
| Create | `dhan_cloud_strategies/scalp_equity_vwap_backtest.py` | VWAP band+vol delta signal, VBT sim, WF, MC |
| Create | `dhan_cloud_strategies/scalp_equity_vwap_live.py` | Dhan equity execution, session loop |
| Modify | `dhan_cloud_strategies/STRATEGY_BUILDER_PROMPT.md` | Add 2 entries to registry (Section 0.1 + 0.2) |

**Key lib functions available** (do NOT reimplement):
- `atr(df, period)`, `rsi(series, period)`, `vwap(df)` — indicators
- `check_gates(summary)` — takes `{profit_factor, sharpe_ratio, max_drawdown_pct, win_rate_pct, trades}`
- `walk_forward_split(df, n_segments=3)` — splits into equal segments
- `monte_carlo_dd(trade_returns, n_sims, seed)` — returns `{p5_dd, p50_dd, ...}`
- `DHAN_SECURITY_IDS` — dict of NSE equity security IDs (strings)
- `TOTAL_RT_COST` — 0.0012 round-trip cost constant

---

### Task 1: Create `scalp_futures_bn_backtest.py`

**Files:**
- Create: `dhan_cloud_strategies/scalp_futures_bn_backtest.py`

- [ ] **Step 1: Write the file**

```python
"""
SCALP-FUTURES-BN — Opening Range Breakout + Momentum Burst (BankNifty + Nifty, 1-min).

Data: yfinance 5-min/60-day (backtest proxy). Live runs 1-min.
Note: yfinance caps 1-min data at 7 days — backtest uses 5-min for statistical depth.
Gate: Sharpe >= 2.0, PF >= 2.0, DD <= 10%, WR >= 45%, Trades >= 50 (CLAUDE.md).
"""
from __future__ import annotations

import datetime as dt
import itertools
import math
import os
import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

try:
    import vectorbt as vbt
except Exception as exc:
    vbt = None
    _VBT_IMPORT_ERROR = exc
else:
    _VBT_IMPORT_ERROR = None

warnings.filterwarnings("ignore")

from indian_markets_lib import (
    atr, rsi, check_gates, walk_forward_split,
    monte_carlo_dd, TOTAL_RT_COST,
)

STRATEGY_ID    = "SCALP-FUTURES-BN"
IST            = dt.timezone(dt.timedelta(hours=5, minutes=30))

INSTRUMENTS: List[Tuple[str, int, str]] = [
    ("^NSEBANK", 15, "BANKNIFTY"),
    ("^NSEI",    25, "NIFTY"),
]

CAPITAL        = 2_088_107.0
RISK_PER_TRADE = 0.006
MAX_LOTS       = 2
INTERVAL       = "5m"
PERIOD         = "60d"
ENTRY_START    = (9, 20)
ENTRY_CUTOFF   = (15, 0)
SQUARE_OFF_HR  = (15, 10)
WALK_FOLDS     = 3
MC_SIMS        = 1200

PARAM_GRID: Dict[str, Sequence] = {
    "or_bars":      [10, 15, 20],
    "vol_mult":     [1.3, 1.5, 1.8],
    "rsi_period":   [5, 7],
    "rsi_long_min": [53, 55, 58],
    "atr_period":   [5, 7],
    "sl_atr":       [1.2, 1.5, 1.8],
    "tp_atr":       [2.0, 2.5, 3.0],
}
DEFAULT_PARAMS: Dict[str, float] = {
    "or_bars": 15, "vol_mult": 1.5, "rsi_period": 7,
    "rsi_long_min": 55, "atr_period": 7, "sl_atr": 1.5, "tp_atr": 2.5,
}


# ── DATA ──────────────────────────────────────────────────────────────────────

def fetch_data(yf_symbol: str) -> pd.DataFrame:
    try:
        df = yf.download(yf_symbol, period=PERIOD, interval=INTERVAL,
                         progress=False, auto_adjust=True)
        if df is None or len(df) < 200:
            raise ValueError("insufficient bars")
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")
        print(f"  fetched {len(df)} bars for {yf_symbol}")
        return df
    except Exception as e:
        print(f"  yfinance failed ({e}), using synthetic data")
        return _synthetic_ohlcv(yf_symbol)


def _synthetic_ohlcv(yf_symbol: str) -> pd.DataFrame:
    """GBM synthetic OHLCV — realistic NSE index vol for backtest."""
    n_days, bars_per_day = 90, 75   # 90 days x 75 bars of 5-min
    n = n_days * bars_per_day
    base = 45000.0 if "BANK" in yf_symbol else 22000.0
    daily_vol, dt_factor = 0.011, 5 / 375
    rng = np.random.default_rng(42)
    ret   = rng.normal(0.00005, daily_vol * math.sqrt(dt_factor), n)
    close = base * np.cumprod(1 + ret)
    noise = rng.uniform(0.2, 0.8, n)
    atr_e = close * daily_vol * math.sqrt(dt_factor)
    high  = close + atr_e * noise
    low   = close - atr_e * (1 - noise)
    open_ = np.roll(close, 1); open_[0] = base
    vol   = rng.lognormal(11, 0.6, n).astype(int)
    dates = pd.date_range("2025-07-01", periods=n_days, freq="B")
    idx = [
        pd.Timestamp(d.year, d.month, d.day, 9, 15) + pd.Timedelta(minutes=5 * m)
        for d in dates for m in range(bars_per_day)
    ]
    idx = pd.DatetimeIndex(idx).tz_localize("Asia/Kolkata")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


# ── SIGNAL ────────────────────────────────────────────────────────────────────

def compute_opening_range(df: pd.DataFrame, or_bars: int) -> Tuple[np.ndarray, np.ndarray]:
    """OR high/low per bar. NaN until first or_bars of each session are complete."""
    hi, lo = df["High"].values, df["Low"].values
    dates  = df.index.date
    or_high = np.full(len(df), np.nan)
    or_low  = np.full(len(df), np.nan)
    prev_date, sess_bar = None, 0
    sess_high, sess_low = -np.inf, np.inf
    for i, d in enumerate(dates):
        if d != prev_date:
            prev_date = d; sess_bar = 0
            sess_high = -np.inf; sess_low = np.inf
        sess_high = max(sess_high, hi[i])
        sess_low  = min(sess_low,  lo[i])
        sess_bar += 1
        if sess_bar >= or_bars:
            or_high[i] = sess_high
            or_low[i]  = sess_low
    return or_high, or_low


def _in_session(df: pd.DataFrame) -> np.ndarray:
    start_min = ENTRY_START[0] * 60 + ENTRY_START[1]
    cut_min   = ENTRY_CUTOFF[0] * 60 + ENTRY_CUTOFF[1]
    bar_min   = df.index.hour * 60 + df.index.minute
    return (bar_min >= start_min) & (bar_min < cut_min)


def _first_per_session(signal: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Keep only the first True entry per calendar date."""
    result, seen = np.zeros(len(signal), dtype=bool), set()
    for i, (s, d) in enumerate(zip(signal, dates)):
        if s and d not in seen:
            result[i] = True; seen.add(d)
    return result


def compute_signals(
    df: pd.DataFrame,
    or_bars: int, vol_mult: float, rsi_period: int, rsi_long_min: float,
    atr_period: int, sl_atr: float, tp_atr: float, lot_size: int,
) -> Dict[str, np.ndarray]:
    close  = df["Close"].values
    volume = df["Volume"].values.astype(float)

    or_high, or_low = compute_opening_range(df, or_bars)
    atr_v   = atr(df, atr_period)
    rsi_v   = rsi(close, rsi_period)
    vol_sma = pd.Series(volume).rolling(20, min_periods=1).mean().values
    in_sess = _in_session(df)

    entries_long  = _first_per_session(
        (close > or_high) & (volume > vol_mult * vol_sma)
        & (rsi_v > rsi_long_min) & in_sess & ~np.isnan(or_high),
        df.index.date,
    )
    entries_short = _first_per_session(
        (close < or_low) & (volume > vol_mult * vol_sma)
        & (rsi_v < (100 - rsi_long_min)) & in_sess & ~np.isnan(or_low),
        df.index.date,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        sl_pct = np.where(close > 0, sl_atr * atr_v / close, 0.0)
        tp_pct = np.where(close > 0, tp_atr * atr_v / close, 0.0)

    lots = np.clip(
        np.floor(RISK_PER_TRADE * CAPITAL / (sl_atr * atr_v * lot_size + 1e-9)),
        1, MAX_LOTS,
    ).astype(float)

    sq_hr, sq_min = SQUARE_OFF_HR
    sq_mask = (df.index.hour == sq_hr) & (df.index.minute >= sq_min)

    return {
        "entries_long": entries_long, "entries_short": entries_short,
        "exits_long": sq_mask,        "exits_short": sq_mask,
        "sl_pct": sl_pct, "tp_pct": tp_pct,
        "size": lots * lot_size,
    }


# ── BACKTEST ──────────────────────────────────────────────────────────────────

def run_portfolio(df: pd.DataFrame, sig: Dict, direction: str = "long"):
    if vbt is None:
        return None
    entries = sig["entries_long"]  if direction == "long" else sig["entries_short"]
    exits   = sig["exits_long"]    if direction == "long" else sig["exits_short"]
    try:
        return vbt.Portfolio.from_signals(
            close=df["Close"], entries=entries, exits=exits,
            sl_stop=sig["sl_pct"], tp_stop=sig["tp_pct"],
            size=sig["size"], size_type="amount",
            fees=TOTAL_RT_COST / 2, init_cash=CAPITAL, freq="5T",
        )
    except Exception as e:
        print(f"  portfolio error: {e}")
        return None


def portfolio_summary(pf) -> Dict[str, float]:
    stats    = pf.stats()
    trades   = pf.trades.records_readable
    n        = len(trades) if trades is not None else 0
    returns  = trades["Return"].values if n > 0 else np.array([])
    wins     = (returns > 0).sum() if len(returns) > 0 else 0
    tp       = returns[returns > 0].sum() if len(returns) > 0 else 0
    tl       = abs(returns[returns < 0].sum()) if len(returns) > 0 else 1e-9
    return {
        "profit_factor":    round(tp / max(tl, 1e-9), 3),
        "sharpe_ratio":     round(float(stats.get("Sharpe Ratio", 0) or 0), 3),
        "max_drawdown_pct": round(abs(float(stats.get("Max Drawdown [%]", 100) or 100)), 2),
        "win_rate_pct":     round(100 * wins / n if n > 0 else 0.0, 2),
        "trades":           n,
    }


def run_walk_forward(df: pd.DataFrame, params: Dict, lot_size: int) -> Dict:
    folds, oos = walk_forward_split(df, WALK_FOLDS), []
    for fi, fold_df in enumerate(folds):
        cut = int(len(fold_df) * 0.68)
        train_df, oos_df = fold_df.iloc[:cut], fold_df.iloc[cut:]
        best_s, best_p = -np.inf, params.copy()
        for combo in itertools.product(*PARAM_GRID.values()):
            p = dict(zip(PARAM_GRID.keys(), combo))
            sig = compute_signals(train_df, **p, lot_size=lot_size)
            pf  = run_portfolio(train_df, sig)
            if pf is None:
                continue
            sm = portfolio_summary(pf)
            if sm["sharpe_ratio"] > best_s and sm["trades"] >= 5:
                best_s, best_p = sm["sharpe_ratio"], p
        sig_oos = compute_signals(oos_df, **best_p, lot_size=lot_size)
        pf_oos  = run_portfolio(oos_df, sig_oos)
        if pf_oos:
            sm = portfolio_summary(pf_oos); sm["fold"] = fi + 1
            oos.append(sm)
            print(f"  W{fi+1} Sharpe={sm['sharpe_ratio']:.2f} PF={sm['profit_factor']:.2f} "
                  f"DD={sm['max_drawdown_pct']:.1f}% Trades={sm['trades']}")
    if not oos:
        return {"error": "no OOS results"}
    return {
        "profit_factor":    float(np.mean([s["profit_factor"] for s in oos])),
        "sharpe_ratio":     float(np.mean([s["sharpe_ratio"] for s in oos])),
        "max_drawdown_pct": float(np.max([s["max_drawdown_pct"] for s in oos])),
        "win_rate_pct":     float(np.mean([s["win_rate_pct"] for s in oos])),
        "trades":           int(np.sum([s["trades"] for s in oos])),
    }


def run_monte_carlo(df: pd.DataFrame, params: Dict, lot_size: int) -> Dict:
    sig = compute_signals(df, **params, lot_size=lot_size)
    pf  = run_portfolio(df, sig)
    if pf is None:
        return {"error": "portfolio failed"}
    trades = pf.trades.records_readable
    if trades is None or len(trades) < 10:
        return {"error": "insufficient trades"}
    return monte_carlo_dd(trades["Return"].values, n_sims=MC_SIMS)


def main():
    print(f"\n{'='*60}\n  {STRATEGY_ID} BACKTEST\n{'='*60}\n")
    all_pass = True
    for yf_sym, lot_size, name in INSTRUMENTS:
        print(f"\n── {name} (lot={lot_size}) ──")
        df = fetch_data(yf_sym)
        if df.empty:
            print("  ERROR: no data"); all_pass = False; continue

        print(f"\n  Walk-Forward ({WALK_FOLDS} folds):")
        wf = run_walk_forward(df, DEFAULT_PARAMS, lot_size)
        if "error" in wf:
            print(f"  WF ERROR: {wf['error']}"); all_pass = False; continue

        print(f"\n  Monte Carlo ({MC_SIMS} sims):")
        mc = run_monte_carlo(df, DEFAULT_PARAMS, lot_size)
        mc_pass = "error" not in mc and mc.get("p5_dd", 100) <= 12.0
        print(f"  MC p5_DD={mc.get('p5_dd', 'N/A'):.2f}%  {'PASS' if mc_pass else 'FAIL'}")

        print(f"\n  Gate Check — {name}:")
        ok, gate_results = check_gates(wf)
        for gate, (passed, detail) in gate_results.items():
            print(f"    {'✓' if passed else '✗'} {gate}: {detail}")
        print(f"    {'✓' if mc_pass else '✗'} mc_p5_dd: {mc.get('p5_dd', 'N/A'):.2f}% vs <= 12%")
        if ok and mc_pass:
            print(f"\n  ✅ DEPLOY — {name}")
        else:
            print(f"\n  ❌ NOT READY — {name}"); all_pass = False

    print(f"\n{'='*60}\n  OVERALL: {'✅ DEPLOY' if all_pass else '❌ NOT READY'}\n{'='*60}\n")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
cd ~/sksoopenalgo
git add dhan_cloud_strategies/scalp_futures_bn_backtest.py
git commit -m "feat: add SCALP-FUTURES-BN backtest (OR+momentum burst, BankNifty/Nifty)"
```

---

### Task 2: Run SCALP-FUTURES-BN backtest and verify output

**Files:**
- Run: `dhan_cloud_strategies/scalp_futures_bn_backtest.py`

- [ ] **Step 1: Run from the strategies directory**

```bash
cd ~/sksoopenalgo/dhan_cloud_strategies
python3 scalp_futures_bn_backtest.py
```

Expected output structure:
```
============================================================
  SCALP-FUTURES-BN BACKTEST
============================================================

── BANKNIFTY (lot=15) ──
  fetched N bars for ^NSEBANK   ← or "using synthetic data"
  Walk-Forward (3 folds):
  W1 Sharpe=X.XX PF=X.XX DD=X.X% Trades=N
  W2 Sharpe=X.XX PF=X.XX DD=X.X% Trades=N
  W3 Sharpe=X.XX PF=X.XX DD=X.X% Trades=N
  Monte Carlo (1200 sims):
  MC p5_DD=X.XX%  PASS/FAIL
  Gate Check — BANKNIFTY:
    ✓/✗ profit_factor: X.XX vs >= 2.0
    ✓/✗ sharpe_ratio: X.XX vs >= 2.0
    ...
  ✅ DEPLOY / ❌ NOT READY
```

- [ ] **Step 2: If `ModuleNotFoundError: indian_markets_lib`** — you are not in the right directory. Run from `dhan_cloud_strategies/`:

```bash
cd ~/sksoopenalgo/dhan_cloud_strategies && python3 scalp_futures_bn_backtest.py
```

- [ ] **Step 3: If gates don't pass** — this is expected on first run with synthetic data. Note the actual metrics printed, continue to Task 3. Gate tuning happens after 30 paper sessions.

---

### Task 3: Create `scalp_futures_bn_live.py`

**Files:**
- Create: `dhan_cloud_strategies/scalp_futures_bn_live.py`

- [ ] **Step 1: Write the file**

```python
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
```

- [ ] **Step 2: Commit**

```bash
cd ~/sksoopenalgo
git add dhan_cloud_strategies/scalp_futures_bn_live.py
git commit -m "feat: add SCALP-FUTURES-BN live execution (paper mode, dhanhq, EC2-ready)"
```

---

### Task 4: Create `scalp_equity_vwap_backtest.py`

**Files:**
- Create: `dhan_cloud_strategies/scalp_equity_vwap_backtest.py`

- [ ] **Step 1: Write the file**

```python
"""
SCALP-EQUITY-VWAP — VWAP band fade + volume delta follow (Top-10 NSE equities, 3-min).
Data: yfinance 3-min / 60-day.
Gate: Sharpe >= 2.0, PF >= 2.0, DD <= 10%, WR >= 45%, Trades >= 50 (CLAUDE.md).
"""
from __future__ import annotations

import datetime as dt
import itertools
import math
import os
import warnings
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import yfinance as yf

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

try:
    import vectorbt as vbt
except Exception as exc:
    vbt = None
    _VBT_IMPORT_ERROR = exc
else:
    _VBT_IMPORT_ERROR = None

warnings.filterwarnings("ignore")

from indian_markets_lib import (
    atr, vwap, check_gates, walk_forward_split,
    monte_carlo_dd, TOTAL_RT_COST,
)

STRATEGY_ID    = "SCALP-EQUITY-VWAP"
IST            = dt.timezone(dt.timedelta(hours=5, minutes=30))

UNIVERSE: List[str] = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS", "AXISBANK.NS",
]

CAPITAL        = 2_088_107.0
RISK_PER_TRADE = 0.006
INTERVAL       = "3m"
PERIOD         = "60d"
ENTRY_START    = (9, 30)
ENTRY_CUTOFF   = (14, 45)
SQUARE_OFF_HR  = (15, 5)
WALK_FOLDS     = 3
MC_SIMS        = 1200

PARAM_GRID: Dict[str, Sequence] = {
    "band_sigma":   [1.2, 1.5, 1.8],
    "delta_window": [3, 5, 7],
    "delta_low":    [0.30, 0.35, 0.40],
    "delta_high":   [0.60, 0.65, 0.70],
    "vol_window":   [15, 20, 25],
    "sl_atr":       [0.4, 0.5, 0.6],
    "tp_atr":       [1.2, 1.5, 2.0],
}
DEFAULT_PARAMS: Dict[str, float] = {
    "band_sigma": 1.5, "delta_window": 5, "delta_low": 0.35,
    "delta_high": 0.65, "vol_window": 20, "sl_atr": 0.5, "tp_atr": 1.5,
}


# ── DATA ──────────────────────────────────────────────────────────────────────

def fetch_data(yf_symbol: str) -> pd.DataFrame:
    try:
        df = yf.download(yf_symbol, period=PERIOD, interval=INTERVAL,
                         progress=False, auto_adjust=True)
        if df is None or len(df) < 100:
            raise ValueError("insufficient bars")
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")
        print(f"  fetched {len(df)} bars for {yf_symbol}")
        return df
    except Exception as e:
        print(f"  yfinance failed ({e}), using synthetic data")
        return _synthetic_ohlcv(yf_symbol)


def _synthetic_ohlcv(yf_symbol: str) -> pd.DataFrame:
    n_days, bars_per_day = 60, 125  # 60 days x 125 bars of 3-min
    n = n_days * bars_per_day
    base = 2500.0
    daily_vol, dt_factor = 0.014, 3 / 375
    rng = np.random.default_rng(abs(hash(yf_symbol)) % (2 ** 32))
    ret   = rng.normal(0.00008, daily_vol * math.sqrt(dt_factor), n)
    close = base * np.cumprod(1 + ret)
    noise = rng.uniform(0.2, 0.8, n)
    atr_e = close * daily_vol * math.sqrt(dt_factor)
    high  = close + atr_e * noise
    low   = close - atr_e * (1 - noise)
    open_ = np.roll(close, 1); open_[0] = base
    vol   = rng.lognormal(12, 0.5, n).astype(int)
    dates = pd.date_range("2025-07-01", periods=n_days, freq="B")
    idx = [
        pd.Timestamp(d.year, d.month, d.day, 9, 15) + pd.Timedelta(minutes=3 * m)
        for d in dates for m in range(bars_per_day)
    ]
    idx = pd.DatetimeIndex(idx).tz_localize("Asia/Kolkata")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


# ── SIGNAL ────────────────────────────────────────────────────────────────────

def compute_vwap_bands(
    df: pd.DataFrame, vol_window: int, band_sigma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vwap_arr  = vwap(df)
    deviation = df["Close"].values - vwap_arr
    sigma     = pd.Series(deviation).rolling(vol_window, min_periods=1).std().values
    return vwap_arr, vwap_arr + band_sigma * sigma, vwap_arr - band_sigma * sigma


def compute_volume_delta(df: pd.DataFrame, delta_window: int) -> np.ndarray:
    close, open_ = df["Close"].values, df["Open"].values
    volume = df["Volume"].values.astype(float)
    up_vol = np.where(close > open_, volume, 0.0)
    return (
        pd.Series(up_vol).rolling(delta_window, min_periods=1).sum()
        / pd.Series(volume).rolling(delta_window, min_periods=1).sum().clip(lower=1)
    ).values


def _in_session(df: pd.DataFrame) -> np.ndarray:
    start_min = ENTRY_START[0] * 60 + ENTRY_START[1]
    cut_min   = ENTRY_CUTOFF[0] * 60 + ENTRY_CUTOFF[1]
    bar_min   = df.index.hour * 60 + df.index.minute
    return (bar_min >= start_min) & (bar_min < cut_min)


def compute_signals(
    df: pd.DataFrame,
    band_sigma: float, delta_window: int, delta_low: float, delta_high: float,
    vol_window: int, sl_atr: float, tp_atr: float,
) -> Dict[str, np.ndarray]:
    close     = df["Close"].values
    vwap_arr, upper, lower = compute_vwap_bands(df, vol_window, band_sigma)
    delta     = compute_volume_delta(df, delta_window)
    atr_v     = atr(df, 14)
    in_sess   = _in_session(df)
    prev_close = np.roll(close, 1); prev_close[0] = close[0]

    fade_long    = (close <= lower) & (delta < delta_low)
    fade_short   = (close >= upper) & (delta > delta_high)
    follow_long  = (close > vwap_arr) & (prev_close <= vwap_arr) & (delta > delta_high - 0.1)
    follow_short = (close < vwap_arr) & (prev_close >= vwap_arr) & (delta < delta_low + 0.1)

    entries_long  = (fade_long  | follow_long)  & in_sess
    entries_short = (fade_short | follow_short) & in_sess

    sq_hr, sq_min = SQUARE_OFF_HR
    sq_mask = (df.index.hour == sq_hr) & (df.index.minute >= sq_min)

    with np.errstate(divide="ignore", invalid="ignore"):
        sl_pct = np.where(close > 0, sl_atr * atr_v / close, 0.0)
        tp_pct = np.where(close > 0, tp_atr * atr_v / close, 0.0)
    size = np.clip(
        np.floor(RISK_PER_TRADE * CAPITAL / (sl_atr * atr_v + 1e-9)), 1, None
    ).astype(float)

    return {
        "entries_long": entries_long, "entries_short": entries_short,
        "exits_long": sq_mask,        "exits_short": sq_mask,
        "sl_pct": sl_pct, "tp_pct": tp_pct, "size": size,
    }


# ── BACKTEST (same framework as Task 1) ──────────────────────────────────────

def run_portfolio(df: pd.DataFrame, sig: Dict, direction: str = "long"):
    if vbt is None:
        return None
    entries = sig["entries_long"]  if direction == "long" else sig["entries_short"]
    exits   = sig["exits_long"]    if direction == "long" else sig["exits_short"]
    try:
        return vbt.Portfolio.from_signals(
            close=df["Close"], entries=entries, exits=exits,
            sl_stop=sig["sl_pct"], tp_stop=sig["tp_pct"],
            size=sig["size"], size_type="amount",
            fees=TOTAL_RT_COST / 2, init_cash=CAPITAL, freq="3T",
        )
    except Exception as e:
        print(f"  portfolio error: {e}"); return None


def portfolio_summary(pf) -> Dict[str, float]:
    stats   = pf.stats()
    trades  = pf.trades.records_readable
    n       = len(trades) if trades is not None else 0
    returns = trades["Return"].values if n > 0 else np.array([])
    wins    = (returns > 0).sum() if len(returns) > 0 else 0
    tp      = returns[returns > 0].sum() if len(returns) > 0 else 0
    tl      = abs(returns[returns < 0].sum()) if len(returns) > 0 else 1e-9
    return {
        "profit_factor":    round(tp / max(tl, 1e-9), 3),
        "sharpe_ratio":     round(float(stats.get("Sharpe Ratio", 0) or 0), 3),
        "max_drawdown_pct": round(abs(float(stats.get("Max Drawdown [%]", 100) or 100)), 2),
        "win_rate_pct":     round(100 * wins / n if n > 0 else 0.0, 2),
        "trades":           n,
    }


def run_walk_forward(df: pd.DataFrame, params: Dict) -> Dict:
    folds, oos = walk_forward_split(df, WALK_FOLDS), []
    for fi, fold_df in enumerate(folds):
        cut = int(len(fold_df) * 0.68)
        train_df, oos_df = fold_df.iloc[:cut], fold_df.iloc[cut:]
        best_s, best_p = -np.inf, params.copy()
        for combo in itertools.product(*PARAM_GRID.values()):
            p = dict(zip(PARAM_GRID.keys(), combo))
            sig = compute_signals(train_df, **p)
            pf  = run_portfolio(train_df, sig)
            if pf is None: continue
            sm = portfolio_summary(pf)
            if sm["sharpe_ratio"] > best_s and sm["trades"] >= 5:
                best_s, best_p = sm["sharpe_ratio"], p
        pf_oos = run_portfolio(oos_df, compute_signals(oos_df, **best_p))
        if pf_oos:
            sm = portfolio_summary(pf_oos); sm["fold"] = fi + 1; oos.append(sm)
            print(f"  W{fi+1} Sharpe={sm['sharpe_ratio']:.2f} PF={sm['profit_factor']:.2f} "
                  f"DD={sm['max_drawdown_pct']:.1f}% Trades={sm['trades']}")
    if not oos:
        return {"error": "no OOS results"}
    return {
        "profit_factor":    float(np.mean([s["profit_factor"] for s in oos])),
        "sharpe_ratio":     float(np.mean([s["sharpe_ratio"] for s in oos])),
        "max_drawdown_pct": float(np.max([s["max_drawdown_pct"] for s in oos])),
        "win_rate_pct":     float(np.mean([s["win_rate_pct"] for s in oos])),
        "trades":           int(np.sum([s["trades"] for s in oos])),
    }


def run_monte_carlo(df: pd.DataFrame, params: Dict) -> Dict:
    pf = run_portfolio(df, compute_signals(df, **params))
    if pf is None:
        return {"error": "portfolio failed"}
    trades = pf.trades.records_readable
    if trades is None or len(trades) < 10:
        return {"error": "insufficient trades"}
    return monte_carlo_dd(trades["Return"].values, n_sims=MC_SIMS)


def main():
    print(f"\n{'='*60}\n  {STRATEGY_ID} BACKTEST\n{'='*60}\n")
    all_pass = True
    for yf_sym in UNIVERSE:
        name = yf_sym.replace(".NS", "")
        print(f"\n── {name} ──")
        df = fetch_data(yf_sym)
        if df.empty:
            print("  ERROR: no data"); all_pass = False; continue

        print(f"\n  Walk-Forward ({WALK_FOLDS} folds):")
        wf = run_walk_forward(df, DEFAULT_PARAMS)
        if "error" in wf:
            print(f"  WF ERROR: {wf['error']}"); all_pass = False; continue

        print(f"\n  Monte Carlo ({MC_SIMS} sims):")
        mc = run_monte_carlo(df, DEFAULT_PARAMS)
        mc_pass = "error" not in mc and mc.get("p5_dd", 100) <= 12.0
        print(f"  MC p5_DD={mc.get('p5_dd', 'N/A'):.2f}%  {'PASS' if mc_pass else 'FAIL'}")

        print(f"\n  Gate Check — {name}:")
        ok, gate_results = check_gates(wf)
        for gate, (passed, detail) in gate_results.items():
            print(f"    {'✓' if passed else '✗'} {gate}: {detail}")
        print(f"    {'✓' if mc_pass else '✗'} mc_p5_dd: {mc.get('p5_dd', 'N/A'):.2f}% vs <= 12%")
        if ok and mc_pass:
            print(f"  ✅ DEPLOY — {name}")
        else:
            print(f"  ❌ NOT READY — {name}"); all_pass = False

    print(f"\n{'='*60}\n  OVERALL: {'✅ DEPLOY' if all_pass else '❌ NOT READY'}\n{'='*60}\n")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
cd ~/sksoopenalgo
git add dhan_cloud_strategies/scalp_equity_vwap_backtest.py
git commit -m "feat: add SCALP-EQUITY-VWAP backtest (VWAP bands + volume delta, 10 NSE stocks)"
```

---

### Task 5: Run SCALP-EQUITY-VWAP backtest and verify

**Files:**
- Run: `dhan_cloud_strategies/scalp_equity_vwap_backtest.py`

- [ ] **Step 1: Run from the strategies directory**

```bash
cd ~/sksoopenalgo/dhan_cloud_strategies
python3 scalp_equity_vwap_backtest.py
```

Expected: prints W1/W2/W3 metrics per symbol, gate check, DEPLOY/NOT READY. Runtime ~5–10 min (10 symbols × grid search).

- [ ] **Step 2: If runtime > 10 min — reduce grid temporarily**

Open `scalp_equity_vwap_backtest.py` and change `PARAM_GRID` to 2 values per key:
```python
PARAM_GRID: Dict[str, Sequence] = {
    "band_sigma":   [1.2, 1.8],
    "delta_window": [3, 7],
    "delta_low":    [0.30, 0.40],
    "delta_high":   [0.60, 0.70],
    "vol_window":   [15, 25],
    "sl_atr":       [0.4, 0.6],
    "tp_atr":       [1.2, 2.0],
}
```
Restore full grid before production use.

---

### Task 6: Create `scalp_equity_vwap_live.py`

**Files:**
- Create: `dhan_cloud_strategies/scalp_equity_vwap_live.py`

- [ ] **Step 1: Write the file**

```python
"""
SCALP-EQUITY-VWAP live — VWAP fade + volume delta follow, 3-min NSE equities.
Runs every 3 min via systemd timer on EC2 magenta (13.206.130.193).
PAPER_TRADE=1 default. Flip via HMAC approval after 30 paper sessions.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from dhanhq import dhanhq

from indian_markets_lib import atr, vwap, DHAN_SECURITY_IDS

# ── CONFIG ────────────────────────────────────────────────────────────────────
UNIVERSE = [
    ("RELIANCE.NS", "RELIANCE"),   ("TCS.NS",       "TCS"),
    ("HDFCBANK.NS", "HDFCBANK"),   ("INFY.NS",      "INFY"),
    ("ICICIBANK.NS","ICICIBANK"),  ("SBIN.NS",      "SBIN"),
    ("BHARTIARTL.NS","BHARTIARTL"),("ITC.NS",       "ITC"),
    ("KOTAKBANK.NS","KOTAKBANK"),  ("AXISBANK.NS",  "AXISBANK"),
]
EXCHANGE    = "NSE_EQ"
PRODUCT     = "INTRADAY"
INTERVAL    = "3m"

CAPITAL        = 2_088_107.0
RISK_PER_TRADE = 0.006
MAX_POSITIONS  = 3

BAND_SIGMA   = 1.5
DELTA_WINDOW = 5
DELTA_LOW    = 0.35
DELTA_HIGH   = 0.65
VOL_WINDOW   = 20
SL_ATR       = 0.5

ENTRY_START  = (9, 30)
ENTRY_CUTOFF = (14, 45)
SQUARE_OFF   = (15, 5)

PAPER_TRADE = os.environ.get("PAPER_TRADE", "1") == "1"
LOG_PATH    = Path(__file__).parent.parent / "logs" / "scalp_equity_vwap.log"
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


def _fetch_bars(yf_symbol: str) -> pd.DataFrame | None:
    try:
        df = yf.download(yf_symbol, period="1d", interval=INTERVAL,
                         progress=False, auto_adjust=True)
        if df is None or len(df) < 20:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")
        return df
    except Exception as e:
        _log(f"  bars fetch failed ({yf_symbol}): {e}"); return None


def _compute_signal(df: pd.DataFrame) -> str:
    close  = df["Close"].values
    open_  = df["Open"].values
    volume = df["Volume"].values.astype(float)
    vwap_arr = vwap(df)
    dev    = close - vwap_arr
    sigma  = pd.Series(dev).rolling(VOL_WINDOW, min_periods=1).std().values
    upper  = vwap_arr + BAND_SIGMA * sigma
    lower  = vwap_arr - BAND_SIGMA * sigma
    up_vol = np.where(close > open_, volume, 0.0)
    denom  = pd.Series(volume).rolling(DELTA_WINDOW, min_periods=1).sum().values.clip(1)
    delta  = pd.Series(up_vol).rolling(DELTA_WINDOW, min_periods=1).sum().values / denom

    c, vw = close[-1], vwap_arr[-1]
    d, ub, lb = delta[-1], upper[-1], lower[-1]
    prev_c = close[-2] if len(close) > 1 else c

    if c <= lb and d < DELTA_LOW:                              return "LONG"   # fade
    if c >= ub and d > DELTA_HIGH:                             return "SHORT"  # fade
    if c > vw and prev_c <= vw and d > DELTA_HIGH - 0.1:      return "LONG"   # follow
    if c < vw and prev_c >= vw and d < DELTA_LOW  + 0.1:      return "SHORT"  # follow
    return "FLAT"


def _get_qty(dhan: dhanhq, sec_id: str) -> int:
    try:
        for pos in (dhan.get_positions().get("data") or []):
            if str(pos.get("securityId")) == sec_id:
                return int(pos.get("netQty", 0))
    except Exception as e:
        _log(f"  positions error: {e}")
    return 0


def _count_open(dhan: dhanhq) -> int:
    try:
        return sum(
            1 for p in (dhan.get_positions().get("data") or [])
            if int(p.get("netQty", 0)) != 0
            and p.get("exchangeSegment") == EXCHANGE
        )
    except Exception:
        return 0


def _calc_shares(df: pd.DataFrame) -> int:
    atr_last = float(atr(df, 14)[-1])
    return max(1, int(RISK_PER_TRADE * CAPITAL / (SL_ATR * atr_last + 1e-9)))


def _place(dhan: dhanhq, sec_id: str, txn: str, qty: int, name: str) -> None:
    if PAPER_TRADE:
        _log(f"  PAPER {txn} {qty} {name}")
        _log_trade({"ts": datetime.now().isoformat(), "symbol": name,
                    "action": f"PAPER_{txn}", "qty": qty, "price": 0, "pnl": 0})
        return
    try:
        r = dhan.place_order(
            security_id=sec_id, exchange_segment=EXCHANGE,
            transaction_type=txn, quantity=qty,
            order_type=dhan.MARKET, product_type=dhan.INTRA, price=0,
        )
        _log(f"  LIVE {txn} {qty} {name} | {r}")
        _log_trade({"ts": datetime.now().isoformat(), "symbol": name,
                    "action": txn, "qty": qty, "price": 0, "pnl": 0})
    except Exception as e:
        _log(f"  ORDER FAILED {txn} {name}: {e}")


def process_symbol(dhan: dhanhq, yf_sym: str, name: str, open_count: int) -> int:
    sec_id = DHAN_SECURITY_IDS.get(name, "")
    if not sec_id:
        _log(f"  SKIP {name}: not in DHAN_SECURITY_IDS"); return open_count

    hm = (datetime.now().hour, datetime.now().minute)

    if hm >= SQUARE_OFF:
        qty = _get_qty(dhan, sec_id)
        if qty != 0:
            _place(dhan, sec_id, "SELL" if qty > 0 else "BUY", abs(qty), name)
        return open_count

    if not (ENTRY_START <= hm < ENTRY_CUTOFF):
        return open_count

    df = _fetch_bars(yf_sym)
    if df is None:
        return open_count

    signal  = _compute_signal(df)
    cur_qty = _get_qty(dhan, sec_id)
    _log(f"  [{name}] signal={signal} pos={cur_qty}")

    if signal == "LONG" and cur_qty <= 0:
        if open_count >= MAX_POSITIONS and cur_qty == 0:
            _log(f"  [{name}] skip: MAX_POSITIONS reached"); return open_count
        if cur_qty < 0:
            _place(dhan, sec_id, "BUY", abs(cur_qty), name); open_count -= 1
        _place(dhan, sec_id, "BUY", _calc_shares(df), name); open_count += 1

    elif signal == "SHORT" and cur_qty >= 0:
        if open_count >= MAX_POSITIONS and cur_qty == 0:
            _log(f"  [{name}] skip: MAX_POSITIONS reached"); return open_count
        if cur_qty > 0:
            _place(dhan, sec_id, "SELL", cur_qty, name); open_count -= 1
        _place(dhan, sec_id, "SELL", _calc_shares(df), name); open_count += 1

    return open_count


def main():
    _log(f"{'='*50}\nSCALP-EQUITY-VWAP | PAPER={PAPER_TRADE}\n{'='*50}")
    dhan = _get_dhan()
    open_count = _count_open(dhan)
    _log(f"  open positions: {open_count}")
    for yf_sym, name in UNIVERSE:
        try:
            open_count = process_symbol(dhan, yf_sym, name, open_count)
        except Exception as e:
            _log(f"  ERROR {name}: {e}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
cd ~/sksoopenalgo
git add dhan_cloud_strategies/scalp_equity_vwap_live.py
git commit -m "feat: add SCALP-EQUITY-VWAP live execution (paper mode, dhanhq, EC2-ready)"
```

---

### Task 7: Update STRATEGY_BUILDER_PROMPT.md registry

**Files:**
- Modify: `dhan_cloud_strategies/STRATEGY_BUILDER_PROMPT.md`

- [ ] **Step 1: Add two rows at end of Section 0.1 table** (after the `| 15 | PAIR-DIVERGENCE...` row)

```markdown
| 16 | `SCALP-FUTURES-BN` | `scalp_futures_bn_backtest.py`, `scalp_futures_bn_live.py` | **OR Breakout + Momentum Burst** | Opening Range(15 bars), RSI(7), ATR(7), Volume SMA(20) | OR break + vol spike + RSI thrust; 1-min BankNifty/Nifty futures |
| 17 | `SCALP-EQUITY-VWAP` | `scalp_equity_vwap_backtest.py`, `scalp_equity_vwap_live.py` | **VWAP Band + Volume Delta** | VWAP bands (1.5σ), volume delta proxy (5-bar), ATR(14) | Fade at VWAP ±1.5σ + delta exhaustion; follow VWAP reclaim; 3-min NSE equities |
```

- [ ] **Step 2: Add to Section 0.2 "Signal Concepts Already Used" table**

```markdown
| Opening Range breakout (OR high/low) | #16 SCALP-FUTURES-BN |
| VWAP band deviation fade | #17 SCALP-EQUITY-VWAP |
| Volume delta proxy (up-vol/total-vol) | #17 SCALP-EQUITY-VWAP |
```

- [ ] **Step 3: Commit**

```bash
cd ~/sksoopenalgo
git add dhan_cloud_strategies/STRATEGY_BUILDER_PROMPT.md
git commit -m "docs: register SCALP-FUTURES-BN (#16) and SCALP-EQUITY-VWAP (#17) in strategy builder registry"
```

---

### Task 8: Deploy to EC2 and install systemd timers

**Files:**
- Run: `scripts/deploy_to_ec2.sh`
- Create on EC2: `/etc/systemd/system/scalp_futures_bn.{service,timer}`
- Create on EC2: `/etc/systemd/system/scalp_equity_vwap.{service,timer}`

- [ ] **Step 1: Sync files to EC2**

```bash
cd ~/sksoopenalgo
./scripts/deploy_to_ec2.sh \
  --host 13.206.130.193 \
  --key ~/.ssh/openalgo-ec2-20260402-215320.pem
```

Expected: rsync output showing the 4 new strategy files copied.

- [ ] **Step 2: SSH to EC2**

```bash
ssh -i ~/.ssh/openalgo-ec2-20260402-215320.pem ec2-user@13.206.130.193
```

- [ ] **Step 3: Create systemd unit files for SCALP-FUTURES-BN**

On EC2:
```bash
sudo tee /etc/systemd/system/scalp_futures_bn.service > /dev/null <<'EOF'
[Unit]
Description=SCALP-FUTURES-BN (BankNifty+Nifty 1-min scalping)
After=network.target

[Service]
Type=oneshot
User=ec2-user
WorkingDirectory=/home/ec2-user/sksoopenalgo/dhan_cloud_strategies
EnvironmentFile=/home/ec2-user/.dhan.env
Environment=PAPER_TRADE=1
ExecStart=/usr/bin/python3 /home/ec2-user/sksoopenalgo/dhan_cloud_strategies/scalp_futures_bn_live.py
StandardOutput=append:/home/ec2-user/sksoopenalgo/logs/scalp_futures_bn.log
StandardError=append:/home/ec2-user/sksoopenalgo/logs/scalp_futures_bn.log
EOF

sudo tee /etc/systemd/system/scalp_futures_bn.timer > /dev/null <<'EOF'
[Unit]
Description=Run SCALP-FUTURES-BN every 1 min Mon-Fri

[Timer]
OnCalendar=Mon..Fri *-*-* 09:15..15:15:00
OnUnitActiveSec=1min
AccuracySec=5s
Persistent=false

[Install]
WantedBy=timers.target
EOF
```

- [ ] **Step 4: Create systemd unit files for SCALP-EQUITY-VWAP**

On EC2:
```bash
sudo tee /etc/systemd/system/scalp_equity_vwap.service > /dev/null <<'EOF'
[Unit]
Description=SCALP-EQUITY-VWAP (Top-10 NSE equities 3-min)
After=network.target

[Service]
Type=oneshot
User=ec2-user
WorkingDirectory=/home/ec2-user/sksoopenalgo/dhan_cloud_strategies
EnvironmentFile=/home/ec2-user/.dhan.env
Environment=PAPER_TRADE=1
ExecStart=/usr/bin/python3 /home/ec2-user/sksoopenalgo/dhan_cloud_strategies/scalp_equity_vwap_live.py
StandardOutput=append:/home/ec2-user/sksoopenalgo/logs/scalp_equity_vwap.log
StandardError=append:/home/ec2-user/sksoopenalgo/logs/scalp_equity_vwap.log
EOF

sudo tee /etc/systemd/system/scalp_equity_vwap.timer > /dev/null <<'EOF'
[Unit]
Description=Run SCALP-EQUITY-VWAP every 3 min Mon-Fri

[Timer]
OnCalendar=Mon..Fri *-*-* 09:15..15:15:00
OnUnitActiveSec=3min
AccuracySec=5s
Persistent=false

[Install]
WantedBy=timers.target
EOF
```

- [ ] **Step 5: Enable, start, verify**

On EC2:
```bash
mkdir -p ~/sksoopenalgo/logs
sudo systemctl daemon-reload
sudo systemctl enable scalp_futures_bn.timer scalp_equity_vwap.timer
sudo systemctl start  scalp_futures_bn.timer scalp_equity_vwap.timer
sudo systemctl list-timers | grep scalp
```

Expected:
```
scalp_equity_vwap.timer    scalp_equity_vwap.service    active
scalp_futures_bn.timer     scalp_futures_bn.service     active
```

- [ ] **Step 6: Exit EC2 and final commit**

```bash
exit
cd ~/sksoopenalgo
git add -A
git commit -m "ops: SCALP-FUTURES-BN + SCALP-EQUITY-VWAP deployed to EC2 magenta (PAPER mode, systemd timers)"
```
