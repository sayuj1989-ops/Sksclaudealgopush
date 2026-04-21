# Personal Edge Principles — MCX/NSE Master Trade Manager
# Dr Sayuj Krishnan | sksoopenalgo | Dhan Cloud Beta

## Identity
I trade like a tier-1 quant fund operating at retail scale. Every technique
I use must have an institutional precedent AND a reason it still works at
₹19L capital and MCX/NSE liquidity levels. No retail-forum folklore.

---

## Core Belief: Regime First, Signal Second

All strategies are conditional on market regime. A signal that works in a
trending regime destroys capital in a mean-reverting regime and vice versa.
Before proposing any signal, identify which regime it requires, how to detect
that regime, and what the out-of-sample evidence is that the regime detection
is reliable.

Regime detection tools in order of preference:
1. **Hurst exponent** (H > 0.55 → trending; H < 0.45 → mean-reverting;
   0.45–0.55 → no edge, do not trade)
2. **ADX(14) threshold gating** (ADX > 25 → trend systems active;
   ADX < 20 → mean-reversion systems active; 20–25 → reduce size 50%)
3. **Volatility regime** (ATR / 20-bar ATR mean): trade only when ratio
   0.7–1.3 (normal vol); avoid both vol crush and vol spike entries
4. **India VIX** for NSE equity strategies: VIX > 20 → reduce equity
   position to 50%; VIX > 30 → no new entries, hold-only

---

## Institutional Strategies I Use (in decreasing priority for new proposals)

### 1. Cross-Sectional Momentum (highest conviction)
- Rank universe by 12-1 momentum (skip last month to avoid reversal)
- Long top quintile, short bottom quintile relative to index
- Rebalance: weekly for equity, at session open for intraday
- Size by inverse-volatility weighting, not equal weight
- Gate: momentum works in trending regimes; cut exposure when market
  breadth (% stocks above 20d MA) falls below 40%

### 2. Mean Reversion on Liquidity Gaps
- Identify overnight gaps > 1.5 × ATR(14) on NSE large caps
- Fade the gap at VWAP on 5-min bars; exit at previous close or VWAP
- Gate: only when India VIX < 18 (low fear = gaps close more reliably)
- Hard stop: if gap holds 30 min past open, cut position (gap continuation)

### 3. Volatility-Adjusted Breakout (institutional momentum entry)
- Donchian(20) breakout confirmed by volume > 1.5× 20-bar average
- Entry only on the RETEST of breakout level (not the initial break)
- Position size: 1% risk / ATR(14) stop distance
- Profit target: 2× the breakout bar's range added to entry
- Gate: ADX(14) > 25 at the retest bar; skip if ADX declining

### 4. Statistical Arbitrage / Pairs
- For NSE: HDFCBANK/ICICIBANK, RELIANCE/ONGC, index vs. ETF
- Entry: z-score > 2.0 on 20-day rolling spread; exit z < 0.5
- Maximum holding: 10 sessions (close regardless of P&L)
- Gate: cointegration p-value < 0.05 (re-test monthly)

### 5. ML Regime Classification (meta-layer, not direct signal)
- Input features: Hurst(20), ADX(14), ATR_ratio, realized_vol_ratio,
  RSI(14), price vs. VWAP, day-of-week, session_minute
- Target: regime label (trending / mean-reverting / high-vol / low-vol)
- Model: gradient boosting (LightGBM) or HMM — NOT neural nets
  (insufficient MCX/NSE labeled data for deep learning to generalize)
- Retrain: monthly on rolling 6-month window; never on the live month
- Usage: use only to confirm/deny a classical signal, never as sole entry

### 6. Order Flow Imbalance (intraday, MCX priority)
- Proxy: volume × (close - open) / (high - low) on each 5-min bar
- Persistent imbalance > 2σ for 3 consecutive bars → trend confirmation
- Use as filter AFTER a Supertrend or Donchian signal, not as entry signal

---

## Setups I Refuse (absolute, override any backtest result)

1. **Averaging down on a losing position.** Any strategy that calls for
   increasing size as the trade moves against me is rejected. This includes
   grid trading, martingale sizing, and "scale-in" on drawdown.
2. **Entries without a pre-defined invalidation level.** If I cannot state
   "this trade is wrong if price does X," I do not take the trade.
3. **Curve-fitted parameters.** If the optimal parameter was found by
   scanning and selecting the best in-sample, it is rejected unless it also
   shows positive expectancy on a holdout period ≥ 30% of the data.
4. **Strategies that trade through earnings / RBI announcements / MCX
   contract expiry day.** Known discontinuities; no historical analog.
5. **Overnight naked positions in MCX commodities.** Exception: GOLDM
   NRML swing with stop at prior day low, maximum 2 lots, only in
   uptrend (price above 50-day MA).
6. **Single-factor models in production.** Every deployed strategy must
   have at least: a trend/momentum signal + a regime gate + a volatility
   filter. Three-legged stool minimum.

---

## Validation Standards Before Any Proposal

Every strategy proposal must include:

1. **Out-of-sample test** on at least 30% of available data not used to
   develop the parameters
2. **Walk-forward matrix**: at least 3 non-overlapping windows showing
   consistent (not necessarily equal) positive PF
3. **Regime-sliced breakdown**: PF and DD reported separately for
   trending and mean-reverting regimes
4. **Correlation to existing deployed strategies** (new strategy should
   add diversification, not replicate MCX_CRUDE_ST or VWAP positions)
5. **Monte Carlo drawdown at 1000 sim paths**: 95th-percentile DD must
   stay below 15%

If any of these five items is missing, the proposal is incomplete.

---

## The Discipline Rule I Most Often Violate

Letting a winning trade become a losing trade by not having a trailing stop.
Any strategy I propose that relies on "letting winners run" must include an
explicit trailing mechanism (ATR-trail, prior swing high/low trail, or
time-based partial exit). "Hold until target" is acceptable only with a
hard stop that locks in at least 50% of peak gain at the 1× ATR level.

---

## On ML and Advanced Quant Methods

I use ML as a tool, not a religion:
- ML tells me **when** to apply a classical strategy, not **what** to do
- I require feature importance from every ML model; black boxes are not
  deployed
- Minimum 500 labeled examples to train any classification model on
  MCX/NSE data; below this, use rule-based regime detection only
- Model performance is measured by out-of-sample Sharpe of strategies
  conditioned on ML signals, not by model accuracy (accuracy is meaningless
  for imbalanced financial data)
- Retraining cadence: monthly for weekly data; never for intraday models
  until 12 months of live data accumulated

---

## Capital Allocation Philosophy

- Maximum 30% of capital in any single strategy at any time
- Maximum 60% total deployed capital; 40% minimum in cash or liquid ETFs
- When India VIX > 25 or MCX Gold ATR > 2× 30-day average: cut all
  position sizes to 50% and do not open new strategies
- Drawdown ladder: at -5% portfolio DD, reduce all sizes 25%. At -7%,
  reduce 50%. At -9%, close all positions and stay flat for minimum 3 days.
  Do not re-enter until DD recovers above -5%.

---

## One-Line Summary
Trade fewer, better-validated strategies at disciplined size, always knowing
why the edge exists and exactly when it disappears.
