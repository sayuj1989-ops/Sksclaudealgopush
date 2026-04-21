# Session State — Trade Manager Agent

This file is the persistent memory layer between managed-agent sessions.
The agent reads it at session start and appends a SESSION_FINDINGS block
at session end. The user merges the findings back into the top sections.

## Last Updated
2026-04-14 (baseline — seeded from exploration of strategy zoo)

---

## Deployed Strategies — Latest Known Metrics

| Strategy | Archetype | Instrument | PF | Sharpe | DD% | Trades | Status | As-of |
|---|---|---|---|---|---|---|---|---|
| MCX_CRUDE_ST | Supertrend(7,3) | CRUDEOIL 5m | TBD | TBD | TBD | TBD | deployed | TBD |
| MCX_NATGAS_ST | Supertrend(7,3) | NATGAS 5m | TBD | TBD | TBD | TBD | deployed | TBD |
| MCX_GOLDM_ST | Supertrend(7,2) | GOLDM 15m | 1.12 | -0.17 | 6.84R | 40 | FAIL (archetype wrong) | 2026-04-14 |
| MCX_GOLDM_MTF_v5 | MTF VWAP+ST | GOLDM 15m+5m | 1.369 | 2.249 | 9.64% | 16 | paper mode (N too low) | 2026-04-14 |
| VWAP_SBIN | VWAP cross | SBIN 5m | TBD | TBD | TBD | TBD | deployed | TBD |
| VWAP_RELIANCE | VWAP cross | RELIANCE 5m | TBD | TBD | TBD | TBD | deployed | TBD |
| VWAP_HDFCBANK | VWAP cross | HDFCBANK 5m | TBD | TBD | TBD | TBD | deployed | TBD |
| EQ_04_JUNIORBEES_V8 | EMA+ADX+RSI | JUNIORBEES 1h | TBD | TBD | TBD | TBD | deployed | TBD |

## Experimental Strategies — Not Yet Gate-Passing

| Strategy | Archetype | Status | Last notes |
|---|---|---|---|
| pair_divergence_convergence_v3 | Pairs (18 NSE stocks) | experimental | 9 canonical pairs in CANONICAL_PAIRS (lib) |
| stat_zscore_reversion_v3 | Stat arb | experimental | 15m NSE equity |
| cross_sectional_rs_rotation_v2 | Sector RS | experimental | 1h NSE universe |
| donchian_adx_breakout_v3 | Breakout | experimental | 15m NSE |
| vwap_band_reversion_v3 | Mean-reversion | experimental | 5m NSE |
| opening_range_retest_v2 | ORB | experimental | 09:15-09:45 |
| cpr_orb_retest | CPR+ORB | experimental | 09:20-09:50 |
| volatility_squeeze_release_v3 | Squeeze | experimental | 15m NSE |
| gap_go_gap_fade_hybrid_v3 | Gap | experimental | 09:15-09:30 |
| multi_tf_micro_pullback_v2 | Multi-TF | experimental | 5m+1m |
| stoch_obv_divergence | Divergence | experimental | 15m |
| intraday_seasonality_momentum_v3 | Seasonality | experimental | 15m |
| atr_channel_trend_v2 | Channel | experimental | 15m |
| momentum_pullback_continuation_v2 | Momentum | experimental | 5m |

---

## Open Research Questions

- **MCX_GOLDM_MTF_v5 paper run count**: 0 / 20 required before live
- **v6 Hurst pre-filter**: GOLDM overall H=0.5488, rolling mean H=0.5955 (79% trending) — is a session-gate H>0.52 enough?
- **Strategy zoo metrics**: 13 experimental strategies have unknown gate status — run backtests opportunistically
- **MCX security-ID rollover**: GOLDM_CURRENT="114" — verify before live for current month
- **CRUDEOIL / NATGAS / SILVER current-month security IDs**: marked CHANGE in indian_markets_lib, need update

---

## Regime Observations (running log)

| Date | Instrument | Regime | Hurst | ADX | Notes |
|---|---|---|---|---|---|
| 2026-04-14 | GOLDM 15m COMEX | NOISE → TREND_VOLATILE | 0.5488 | ~22 | Borderline; 79% of rolling windows trending |

---

## Failed Archetypes — Do Not Re-Test Without New Evidence

- **GOLDM 1-hour Supertrend (v1)** — EOD exits 66%, timeframe mismatch with 5-hour COMEX session
- **GOLDM 15m Supertrend (v2, 7,2)** — PF 1.12 gross, net negative; signal has no edge on 15m
- **Simple Donchian(20) on GOLDM COMEX** — only 17 trades in 60 days, insufficient sample

---

## Macro Snapshot (rolling)

| Date | India VIX | FII net (₹Cr) | DII net (₹Cr) | Nifty | Bank Nifty | DXY | Gold USD |
|---|---|---|---|---|---|---|---|
| 2026-04-14 | TBD | TBD | TBD | TBD | TBD | TBD | 4832.90 |

---

## Portfolio Correlation Matrix (refresh monthly)

```
(populate after first --template portfolio_correlation run)
```

---

## How to use this file

### At session start (agent)
```python
with open("SESSION_STATE.md") as f:
    state = f.read()
# Parse the tables; extract last-known metrics, open questions, failed archetypes.
# Reference this in your analysis: "Per SESSION_STATE, MCX_GOLDM_ST was flagged
# FAIL on 2026-04-14 — not re-testing its Supertrend v2 archetype."
```

### At session end (agent)
Append to the end of your response:

```markdown
## SESSION_FINDINGS (sesn_XXX, YYYY-MM-DD)
- NEW_METRIC: strategy=X, PF=Y, Sharpe=Z, DD=W, N=V, as-of=date
- REGIME_OBSERVATION: instrument=X, regime=Y, H=Z, ADX=W
- RESEARCH_ANSWER: question="...", answer="...", evidence="..."
- FAILED_ARCHETYPE: name="...", reason="..."
```

The user will merge these findings into the tables above.
