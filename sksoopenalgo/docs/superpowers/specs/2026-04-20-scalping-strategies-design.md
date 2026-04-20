# Scalping Strategies Design
**Date**: 2026-04-20  
**Status**: Approved  
**Author**: Dr Sayuj Krishnan + Claude  

---

## 1. Overview

Two new intraday scalping strategies added to the sksoopenalgo Dhan Cloud Beta stack:

| ID | File Pair | Instrument | Timeframe | Signal Family |
|---|---|---|---|---|
| `SCALP-FUTURES-BN` | `scalp_futures_bn_backtest.py` + `scalp_futures_bn_live.py` | BANKNIFTY + NIFTY (futures) | 1-min | Opening Range breakout + Momentum burst |
| `SCALP-EQUITY-VWAP` | `scalp_equity_vwap_backtest.py` + `scalp_equity_vwap_live.py` | Top-10 NSE large-cap equities | 3-min | VWAP bands + Volume delta proxy |

Both strategies follow the existing `_backtest.py` / `_live.py` pair convention and deploy to Dhan Cloud Beta via `dhanhq` SDK.

---

## 2. Strategy Logic

### 2.1 SCALP-FUTURES-BN

**Instruments**: BANKNIFTY (lot = 15), NIFTY50 (lot = 25)  
**Data**: yfinance `^NSEBANK` and `^NSEI`, 1-min bars  
**Session**: Entry 09:20–15:00 IST, hard square-off 15:10 IST  

**Opening Range**  
- First 15 bars (09:15–09:29) define `OR_HIGH` and `OR_LOW`
- No entries until OR is fully formed (bar index ≥ 15)

**Entry Signals**  
| Direction | Condition |
|---|---|
| Long | Close > OR_HIGH AND volume > 1.5× 20-bar vol SMA AND RSI(7) > 55 |
| Short | Close < OR_LOW AND volume > 1.5× 20-bar vol SMA AND RSI(7) < 45 |

- Only one direction per session per instrument (first signal locks direction)
- No re-entry after stop-out until next session

**Exit**  
- Stop loss: 1.5× ATR(7) from entry price  
- Take profit: 2.5× ATR(7) from entry price (≥ 2:1 R:R enforced)  
- Time stop: hard square-off at 15:10 regardless

**Position Sizing**  
```
lots = floor(RISK_PER_TRADE × capital / (1.5 × ATR(7) × lot_size))
lots = max(1, min(lots, 2))   # floor 1, cap 2
```
`RISK_PER_TRADE = 0.006` (matches existing stack convention).

---

### 2.2 SCALP-EQUITY-VWAP

**Universe**: RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK, SBIN, BHARTIARTL, ITC, KOTAKBANK, AXISBANK  
**Data**: yfinance `.NS` suffix, 3-min bars  
**Session**: Entry 09:30–14:45 IST, hard square-off 15:05 IST  

**VWAP Bands**  
- Anchored-to-open VWAP: `cumsum(typical_price × volume) / cumsum(volume)` reset each session
- Band: VWAP ± 1.5σ where σ = rolling 20-bar std of (close − VWAP)

**Volume Delta Proxy**  
- `up_vol` = sum of volume on bars where close > open, over last 5 bars
- `delta = up_vol / total_vol_5bars` (0 = all selling, 1 = all buying)

**Entry Signals**  
| Mode | Direction | Condition |
|---|---|---|
| Fade | Long | Close ≤ VWAP − 1.5σ AND delta < 0.35 (selling exhaustion) |
| Fade | Short | Close ≥ VWAP + 1.5σ AND delta > 0.65 (buying exhaustion) |
| Follow | Long | Close crosses above VWAP (prev close < VWAP) AND delta > 0.55 |
| Follow | Short | Close crosses below VWAP (prev close > VWAP) AND delta < 0.45 |

- Max 1 open position per symbol at any time
- Max 3 simultaneous open positions across the universe

**Exit**  
- Stop loss: 0.5× ATR(14) from entry  
- Take profit (fade): VWAP reversion (price returns to within 0.1σ of VWAP)  
- Take profit (follow): 1.5× ATR(14) from entry  
- Time stop: hard square-off at 15:05

**Position Sizing**  
```
shares = floor(RISK_PER_TRADE × capital / (sl_atr × ATR(14)))
shares = max(1, shares)
```
`RISK_PER_TRADE = 0.006`, `capital = 2_088_107` (₹20.88L as of 2026-04-15).

---

## 3. Backtest Framework

Both backtests follow the `atr_channel_trend_backtest.py` pattern exactly.

**Engine**: VectorBT 0.28.2 (`NUMBA_DISABLE_JIT=1`)  
**Data period**: 90 days via yfinance (synthetic fallback if fetch fails)  

**Walk-Forward Validation**  
- 3 folds, 68% train / 32% OOS
- Param grid search on train fold → best Sharpe params applied to OOS
- Final metrics reported on OOS only

**Monte Carlo**  
- 1200 bootstrap simulations on OOS trade sequence
- Report 5th-percentile Sharpe and drawdown

**Fee Model**  
- 0.12% round-trip (0.05% slip per side + 0.02% brokerage round-trip)
- Matches `indian_markets_lib` cost constants

**Quality Gates** (all must pass to print `DEPLOY` — matches CLAUDE.md):  

| Gate | Threshold |
|---|---|
| OOS Sharpe | ≥ 2.0 |
| Win rate | ≥ 45% |
| Profit factor | ≥ 2.0 |
| Max drawdown | ≤ 10% |
| Min OOS trades | ≥ 50 |
| Walk-forward W1/W2/W3 Sharpe | each ≥ 1.5 |
| Monte Carlo p5 drawdown | ≤ 12% |
| Max drawdown per session | ≤ 10% of capital (system constraint) |

**Param Grids**  

*SCALP-FUTURES-BN*:
```python
PARAM_GRID = {
    "or_bars":        [10, 15, 20],
    "vol_mult":       [1.3, 1.5, 1.8],
    "rsi_period":     [5, 7],
    "rsi_long_min":   [53, 55, 58],
    "atr_period":     [5, 7],
    "sl_atr":         [1.2, 1.5, 1.8],
    "tp_atr":         [2.0, 2.5, 3.0],
}
```

*SCALP-EQUITY-VWAP*:
```python
PARAM_GRID = {
    "band_sigma":     [1.2, 1.5, 1.8],
    "delta_window":   [3, 5, 7],
    "delta_low":      [0.30, 0.35, 0.40],
    "delta_high":     [0.60, 0.65, 0.70],
    "vol_window":     [15, 20, 25],
    "sl_atr":         [0.4, 0.5, 0.6],
    "tp_atr":         [1.2, 1.5, 2.0],
}
```

---

## 4. Live Deployment

**Execution host**: EC2 `magenta` (i-0dc184f6e0d61e1cc, t3.micro, ap-south-1, Elastic IP 13.206.130.193)  
**Broker**: Dhan Order API via `dhanhq` SDK, SEBI-whitelisted static IP  
**Credentials**: `~/.dhan.env` on EC2 (mode 600), manually renewed daily  
**Paper trade gate**: `PAPER_TRADE = os.environ.get("PAPER_TRADE", "1") == "1"` (default: paper)  
**Promotion path**: 30 paper sessions → agent `request_approval` → HMAC token → `promote_to_live` (see CLAUDE.md §Promoting to live)

**Futures Security IDs (SCALP-FUTURES-BN)**  
- BANKNIFTY index: security_id = 25 (IDX_I) — for LTP/positions reference
- NIFTY index: security_id = 13 (IDX_I)
- Futures leg: fetch nearest-expiry security_id from Dhan instrument master CSV at startup; cache for session; refresh daily (MCX-style rollover pattern)

**Equities (SCALP-EQUITY-VWAP)**  
- Static `SECURITY_ID` dict per symbol (NSE_EQ, INTRADAY product type)
- SBIN = 11536 already known; remaining 9 fetched from instrument master once and hardcoded

**FastScalper Integration**  
- Live strategies write JSON trade events to `~/sksoopenalgo/logs/scalp_trades.jsonl`
- FastScalper (installed at `/Applications/fastscalper.app`) reads this file for real-time dashboard
- Log format: `{"ts": ..., "symbol": ..., "action": ..., "price": ..., "qty": ..., "pnl": ...}`

**Schedule** (EC2 systemd timers, IST timezone):  
| Strategy | Timer | Schedule |
|---|---|---|
| `scalp_futures_bn_live.py` | `scalp_futures_bn.timer` | Every 1 min, 09:15–15:15, Mon–Fri |
| `scalp_equity_vwap_live.py` | `scalp_equity_vwap.timer` | Every 3 min, 09:15–15:15, Mon–Fri |

Deploy to EC2: `./scripts/deploy_to_ec2.sh --host 13.206.130.193 --key ~/.ssh/openalgo-ec2-20260402-215320.pem`

---

## 5. Shared Library Usage

Both files import `from indian_markets_lib import *` and use:
- `atr(df, period)` — Wilder ATR
- `rsi(df, period)` — for futures momentum filter
- `true_range(df)` — underlying TR
- `classify_regime(df)` — optional: skip trades in NOISE regime

No indicator reimplementation allowed.

---

## 6. File Checklist

- [ ] `dhan_cloud_strategies/scalp_futures_bn_backtest.py`
- [ ] `dhan_cloud_strategies/scalp_futures_bn_live.py`
- [ ] `dhan_cloud_strategies/scalp_equity_vwap_backtest.py`
- [ ] `dhan_cloud_strategies/scalp_equity_vwap_live.py`
- [ ] Update `STRATEGY_BUILDER_PROMPT.md` registry (Section 0)
