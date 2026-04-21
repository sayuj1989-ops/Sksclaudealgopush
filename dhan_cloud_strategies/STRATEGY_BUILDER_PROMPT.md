# Build Next Hourly Symbol-Rotation Strategy for Dhan Cloud Beta

> **Usage:** This prompt is fed to an AI coding assistant on a recurring schedule.
> Each run generates ONE new strategy with a DIFFERENT signal family.
>
> **Key principle:** Section 0 contains a registry of every strategy already
> built. The AI MUST pick an unused signal family, verify uniqueness, then
> generate the backtest + live files. After generation it updates this file.

---

## SECTION 0: EXISTING STRATEGY REGISTRY (READ FIRST -- MANDATORY)

Before writing ANY code, review ALL strategies that ALREADY EXIST in
`dhan_cloud_strategies/`. You MUST NOT duplicate any signal family.

### 0.1 Complete Strategy Inventory

| # | Strategy ID | Files | Signal Family | Primary Indicators | Entry Logic |
|---|-------------|-------|--------------|-------------------|-------------|
| 1 | `HOURLY-ROTATOR` | `hourly_rotator_backtest.py`, `hourly_rotator_live.py` | **EMA Confluence + KAMA** | EMA(9/21/55), Kaufman AMA, RSI, MACD histogram, VWAP, ADX | 3-of-5 confluence with adaptive MA overlay, regime switching |
| 2 | `DONCHIAN-ADX-WF` | `donchian_adx_backtest.py`, `donchian_adx_live.py` | **Channel Breakout** | Donchian(20-28), ADX(14), ATR trailing stop | Price breaks above/below Donchian channel with ADX filter |
| 3 | `CPR-ORB-RETEST-WF` | `cpr_orb_retest_backtest.py`, `cpr_orb_retest_live.py` | **Pivot + Opening Range** | Daily CPR, Opening Range (first N bars), VWAP, ADX | OR breakout + retest confirmation with CPR bias |
| 4 | `ATR-CHANNEL-TREND-WF` | `atr_channel_trend_backtest.py`, `atr_channel_trend_live.py` | **ATR Channel Trend** | ATR-based price channels, trend slope | Trend-following via ATR envelope breakout |
| 5 | `SQUEEZE-EXPANSION-WF` | `squeeze_release_backtest.py`, `squeeze_release_live.py` | **Volatility Squeeze-Release** | BB + Keltner squeeze detection, momentum | Squeeze compression -> expansion breakout |
| 6 | `VOL-EXP-SQZ-WF` | `volatility_expansion_squeeze_backtest.py`, `volatility_expansion_squeeze_live.py` | **Volatility Expansion Squeeze v2** | BB/KC squeeze, vol expansion ratio | Enhanced squeeze with vol expansion confirmation |
| 7 | `GAP-HYBRID-WF` | `gap_go_gap_fade_hybrid_backtest.py`, `gap_go_gap_fade_hybrid_live.py` | **Gap-and-Go / Gap-Fade** | Opening gap %, gap fill ratio, volume | Gap classification -> continuation or fade |
| 8 | `GAP-HYBRID-V2-AUCTION-IMBALANCE-WF` | `gap_go_gap_fade_hybrid_v2_backtest.py`, `gap_go_gap_fade_hybrid_v2_live.py` | **Auction Imbalance Gap v2** | Gap regime, auction imbalance, vol profile | Gap + auction imbalance confirmation |
| 9 | `MOMO-PULLBACK-WF` | `momentum_pullback_backtest.py`, `momentum_pullback_live.py` | **Momentum Pullback** | Momentum rank, pullback depth, RSI | Strong momentum + shallow pullback entry |
| 10 | `MOMO-PULLBACK-CONTINUATION-V2-WF` | `momentum_pullback_continuation_v2_backtest.py`, `momentum_pullback_continuation_v2_live.py` | **Momentum Pullback Continuation v2** | Enhanced momentum score, pullback quality | Multi-factor continuation with improved filtering |
| 11 | `XS-RS-ROT-WF` | `cross_sectional_rs_rotation_backtest.py`, `cross_sectional_rs_rotation_live.py` | **Cross-Sectional Relative Strength** | RS rank vs universe, sector rotation | Relative strength rotation across universe |
| 12 | `DONCHIAN-ADX-BREAKOUT-V2-WF` | `donchian_adx_breakout_v2_backtest.py`, `donchian_adx_breakout_v2_live.py` | **Donchian ADX Breakout v2** | Enhanced Donchian + multi-factor ADX | Improved channel breakout with trend quality |
| 13 | `VWAP-BAND-MR-V2-WF` | `vwap_band_reversion_backtest.py`, `vwap_band_reversion_live.py` | **VWAP Band Mean-Reversion** | VWAP bands, mean-reversion from extremes | Fade moves to VWAP +/- N*std band |
| 14 | `MTF-MICRO-PULLBACK-V2-WF` | `multi_tf_micro_pullback_v2_backtest.py`, `multi_tf_micro_pullback_v2_live.py` | **Multi-TF Micro-Pullback** | Daily trend + hourly micro-pullback | Higher TF bias + lower TF timing on pullback |
| 15 | `PAIR-DIVERGENCE-CONVERGENCE-V2-WF` | `pair_divergence_convergence_v2_backtest.py`, `pair_divergence_convergence_v2_live.py` | **Pair Divergence/Convergence** | Spread z-score, cointegration, half-life | Statistical pairs trading on correlated stocks |
| 16 | `SCALP-FUTURES-BN` | `scalp_futures_bn_backtest.py`, `scalp_futures_bn_live.py` | **Opening Range + Momentum Burst (Futures)** | OR high/low (15-min), RSI(7), ATR(7), volume SMA | OR breakout + volume surge + RSI confirmation on BankNifty/Nifty futures |
| 17 | `SCALP-EQUITY-VWAP` | `scalp_equity_vwap_backtest.py`, `scalp_equity_vwap_live.py` | **VWAP Band Fade + Volume Delta Follow** | Anchored VWAP ± band_sigma×σ, up_vol/total_vol delta, ATR(14) | Fade extremes (close ≤ lower band + bearish delta) OR follow VWAP cross + bullish delta |

### 0.2 Signal Concepts Already Used (DO NOT use as PRIMARY trigger)

These concepts are already the CORE entry trigger in one or more strategies.
You may use them as **secondary FILTERS**, but NOT as the primary signal:

| Concept | Used As Primary In |
|---------|-------------------|
| EMA/MA crossover (any period combo) | #1 HOURLY-ROTATOR |
| MACD / MACD histogram | #1 HOURLY-ROTATOR |
| Donchian / price channel breakout | #2, #12 DONCHIAN variants |
| CPR / Central Pivot Range | #3 CPR-ORB-RETEST |
| Opening Range breakout | #3 CPR-ORB-RETEST, #16 SCALP-FUTURES-BN |
| ATR channel / envelope | #4 ATR-CHANNEL-TREND |
| BB + KC squeeze detection | #5, #6 SQUEEZE variants |
| Gap classification (go/fade) | #7, #8 GAP-HYBRID variants |
| Momentum rank + pullback | #9, #10 MOMO-PULLBACK variants |
| Cross-sectional relative strength | #11 XS-RS-ROT |
| VWAP band mean-reversion | #13 VWAP-BAND-MR |
| Multi-TF trend + micro-pullback | #14 MTF-MICRO-PULLBACK |
| Pair spread / cointegration | #15 PAIR-DIVERGENCE |
| Kaufman AMA | #1 HOURLY-ROTATOR |
| Volume delta (up_vol/total_vol ratio over rolling window) | #17 SCALP-EQUITY-VWAP |

These are always OK as **filters** (not primary trigger):
ADX, ATR (for stops/sizing), RSI (overbought/oversold filter), volume SMA, VWAP (as filter).

### 0.3 Pre-Flight Duplication Check

Before generating code, you MUST:

1. **Scan the registry** (Section 0.1) -- all 17 entries
2. **State** which signal family you are implementing
3. **Confirm** it does NOT match any row in the registry
4. **List** the PRIMARY indicator(s) that drive entry decisions
5. **Confirm** those primary indicators are NOT in the "Already Used" table (Section 0.2)
6. **Name** the output files -- must not collide with any existing file
7. **Assign** a unique STRATEGY_ID not matching any existing ID

If you cannot satisfy all checks, pick the next available family from the menu.

---

## SECTION 1: STRATEGY ARCHITECTURE

### 1.1 Universe & Symbol Rotation

Build a **dynamic universe screener** that runs at the START of each hourly invocation.

```
Universe pool (30 stocks):
  RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK, HINDUNILVR, SBIN, BHARTIARTL,
  ITC, KOTAKBANK, LT, AXISBANK, BAJFINANCE, MARUTI, SUNPHARMA,
  TATAMOTORS, WIPRO, HCLTECH, ADANIENT, TITAN, ULTRACEMCO,
  NESTLEIND, TECHM, POWERGRID, NTPC, COALINDIA, ONGC, JSWSTEEL,
  TATASTEEL, HINDALCO

Each hourly run -> screen all 30 -> rank by composite score -> trade top 3-5
```

**Composite screening score** (computed fresh each hour):

| Factor | Weight | Calculation | Why |
|--------|--------|-------------|-----|
| Hourly momentum | 30% | `(close - close_3bars_ago) / close_3bars_ago` | Captures short-term trend strength |
| Intraday volatility | 25% | `ATR(14) / close` (normalized ATR) | Higher vol = wider profit targets |
| Volume surge | 20% | `volume_current_bar / SMA(volume, 20)` | Confirms institutional activity |
| RSI distance from 50 | 15% | `abs(RSI(14) - 50)` | Stronger directional conviction |
| ADX strength | 10% | `ADX(14)` raw value | Trending vs ranging filter |

**Rotation rules:**
- Select top 3 stocks by composite score each hour
- Do NOT re-enter a stock already in an open position (prevents doubling)
- If a stock drops out of top 5, its existing position is HELD until exit signal (don't churn)
- Track rotation history in a dict for logging: `{hour: [symbols_selected]}`

### 1.2 Signal Family Menu (PICK ONE UNUSED FAMILY)

Select exactly ONE family from the list below. Only **AVAILABLE** families may be used.

| # | Family Name | Status | Primary Indicator(s) | Entry Logic Summary |
|---|-------------|--------|---------------------|---------------------|
| A | EMA Confluence + KAMA | **TAKEN** (#1) | EMA triple + KAMA + RSI + MACD | 3-of-5 confluence |
| B | Channel Breakout (Donchian) | **TAKEN** (#2, #12) | Donchian channels | Price breaks channel bounds |
| C | Pivot + Opening Range | **TAKEN** (#3) | CPR + OR levels | OR breakout with retest |
| D | ATR Channel Trend | **TAKEN** (#4) | ATR envelope | Trend via ATR channel breakout |
| E | Volatility Squeeze | **TAKEN** (#5, #6) | BB + KC squeeze | Squeeze -> expansion breakout |
| F | Gap Classification | **TAKEN** (#7, #8) | Opening gap + auction | Gap-go / gap-fade hybrid |
| G | Momentum Pullback | **TAKEN** (#9, #10) | Momentum rank + pullback | Strong momo + shallow pullback |
| H | Cross-Sectional RS | **TAKEN** (#11) | Relative strength rank | Rotation by RS rank |
| I | VWAP Band Reversion | **TAKEN** (#13) | VWAP +/- std bands | Mean-reversion from VWAP extremes |
| J | Multi-TF Micro-Pullback | **TAKEN** (#14) | Daily trend + hourly timing | Higher TF bias + lower TF entry |
| K | Pair Divergence | **TAKEN** (#15) | Spread z-score | Statistical pairs |
| L | **Stochastic + OBV Divergence** | **AVAILABLE** | Stochastic(14,3,3) + On-Balance Volume | Price-OBV divergence confirmed by stochastic cross |
| M | **Heikin-Ashi Trend + MFI** | **AVAILABLE** | Heikin-Ashi candle state + Money Flow Index | HA trend flip confirmed by MFI threshold |
| N | **Linear Regression Channel** | **AVAILABLE** | LinReg(20) slope + channel deviation + R-squared | Mean-reversion from channel extremes, trend from slope sign |
| O | **Ichimoku Cloud Breakout** | **AVAILABLE** | Tenkan/Kijun cross + Kumo (cloud) position | Cloud breakout with TK cross confirmation |
| P | **Elder Triple Screen** | **AVAILABLE** | Daily EMA trend + Hourly Force Index + breakout trigger | Multi-TF: higher TF sets bias, Force Index times entry |
| Q | **Kaufman AMA + Williams Fractal** | **AVAILABLE** | Kaufman Adaptive MA slope + fractal level breakout | AMA direction + fractal breakout confirmation |
| R | **Chaikin Money Flow + Accumulation/Distribution** | **AVAILABLE** | CMF(20) + A/D line divergence | Money flow regime + accumulation/distribution divergence vs price |
| S | **Aroon Oscillator + Parabolic SAR** | **AVAILABLE** | Aroon(25) crossover + PSAR flip | Trend birth via Aroon + trend-following via SAR |
| T | **Rate of Change (ROC) + Commodity Channel Index (CCI)** | **AVAILABLE** | ROC(12) zero-cross + CCI(20) threshold | Momentum ignition (ROC flip) confirmed by CCI extreme |
| U | **Coppock Curve + Trix Confirmation** | **AVAILABLE** | Coppock(14,11,10) zero-cross + TRIX(15) direction | Long-cycle momentum turn confirmed by triple-smoothed EMA |
| V | **Connors RSI + Streak Counter** | **AVAILABLE** | ConnorsRSI(3,2,100) + consecutive up/down days | Short-term mean-reversion based on streak exhaustion |
| W | **Keltner Channel Breakout + Volume Price Trend** | **AVAILABLE** | KC(20, 2.0*ATR) breakout + VPT divergence | Channel breakout confirmed by volume-price trend agreement |
| X | **Ehlers Fisher Transform + Instantaneous Trendline** | **AVAILABLE** | Fisher Transform reversal + ITL crossover | Cycle-based reversal signal confirmed by smoothed trendline |
| Y | **Percentage Price Oscillator + Mass Index** | **AVAILABLE** | PPO signal cross + Mass Index reversal bulge | Momentum flip (PPO cross) timed by volatility reversal (Mass Index) |
| Z | **DeMark Sequential (TD9) + Exhaustion Bars** | **AVAILABLE** | TD Sequential count (9/13) + candle exhaustion pattern | Counter-trend entry at sequential completion + exhaustion |

**Selection rules:**
1. Pick the FIRST available family (L, M, N, ...) unless the user specifies one
2. If the user says "pick the best," choose based on orthogonality to existing strategies
3. After generation, update this table by marking the chosen family as TAKEN

### 1.3 Signal Engine Template

Once you've selected a family, implement entry/exit using this structure.
The specific conditions come from your chosen family -- do NOT reuse any
primary signal from the "Already Used" table in Section 0.2.

**LONG entry (require 2-3 confirmations from your chosen family):**
1. [Primary indicator condition -- from your selected family]
2. [Secondary confirmation -- from your selected family]
3. ADX(14) > 20 (shared trending filter -- OK to reuse as filter)

**SHORT entry (mirror of long):**
1. [Primary indicator condition -- opposite]
2. [Secondary confirmation -- opposite]
3. ADX(14) > 20

**EXIT conditions (ANY one triggers):**
1. ATR-based trailing stop: trail = 1.5x ATR(14) from highest close since entry
2. Profit target: 2.5x ATR(14) from entry price
3. Opposite signal generated
4. Time-based: 15:15 IST square-off (mandatory for MIS/intraday)
5. Maximum holding period: 4 hourly bars (if no SL/TP hit)

**Signal shift:** ALL signals must be shifted +1 bar (`.shift(1)`) to prevent look-ahead bias.

### 1.4 Position Sizing (Risk-Parity + Volatility-Adjusted)

```python
def position_size(capital, entry_price, atr_value, num_positions):
    """
    risk_per_trade = 1% of capital
    max_position = capital / num_positions (equal allocation across concurrent positions)
    sl_distance = max(1.5 * atr_value, entry_price * 0.003)  # at least 30 bps
    qty_by_risk = risk_per_trade / sl_distance
    qty_by_capital = max_position / entry_price
    final_qty = min(qty_by_risk, qty_by_capital)
    """
```

**Capital allocation:**
- Total capital: configurable (default INR 500,000)
- Max concurrent positions: 5
- Per-position max: 20% of capital
- Risk per trade: 1% of capital

### 1.5 Regime Detection

Add a **market regime filter** using NIFTY50 as proxy:

```python
def detect_regime(nifty_df):
    """
    TRENDING_UP:   EMA(21) > EMA(55) AND ADX > 25  -> full size, favor longs
    TRENDING_DOWN: EMA(21) < EMA(55) AND ADX > 25  -> full size, favor shorts
    RANGING:       ADX < 20                          -> half size, mean-reversion mode
    VOLATILE:      ATR/close > 2x 20-day avg         -> quarter size, widen stops
    """
```

---

## SECTION 2: VECTORBT BACKTEST (backtest file)

### 2.1 Data Fetching

```python
import yfinance as yf
import vectorbt as vbt
import pandas as pd
import numpy as np

UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS", "TITAN.NS",
    "ULTRACEMCO.NS", "NESTLEIND.NS", "TECHM.NS", "POWERGRID.NS", "NTPC.NS",
    "COALINDIA.NS", "ONGC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "HINDALCO.NS",
]
```

### 2.2 Backtest Harness

**A. Walk-Forward Validation:**
```python
def walk_forward_backtest(data, strategy_fn, n_folds=5, train_ratio=0.7):
    """
    Split data into n_folds. For each fold:
      1. Train on train_ratio of the fold (optimize parameters)
      2. Test on remaining (1 - train_ratio) with FROZEN parameters
      3. Collect out-of-sample metrics only
    Strategy must pass on EVERY fold, not just average.
    """
```

**B. Monte Carlo Bootstrap:**
```python
def monte_carlo_validation(trades_df, n_simulations=1000):
    """
    Resample trade sequences with replacement 1000x.
    Report: PF 5th/50th/95th, Max DD 5th/50th/95th, Probability of ruin.
    Strategy passes only if:
      - PF 5th percentile > 1.5
      - DD 95th percentile < 10%
      - Probability of ruin < 1%
    """
```

**C. Realistic Fee Model:**
```python
FEES = {
    "brokerage_pct": 0.0003,
    "brokerage_flat": 20,
    "stt_sell_pct": 0.00025,
    "exchange_txn_pct": 0.0000345,
    "sebi_turnover_pct": 0.000001,
    "gst_pct": 0.18,
    "stamp_duty_buy_pct": 0.00003,
    "slippage_pct": 0.0002,
}
```

### 2.3 VectorBT Portfolio Construction

```python
portfolio = vbt.Portfolio.from_signals(
    close=symbol_data["Close"],
    entries=entries,
    exits=exits,
    init_cash=500_000,
    fees=fees_pct,
    slippage=0.0002,
    freq="1h",
    direction="both",
)
```

### 2.4 Metrics to Report

```
Primary: Profit Factor, Total Return %, Max Drawdown %, Sharpe Ratio
Secondary: Sortino, Calmar, Win Rate, Avg Win/Loss, Max consec losses,
           Recovery factor, Expectancy, Total trades, Avg holding hours
Per-symbol: PF, WR, total P&L per symbol traded
Risk: VaR 95%/99%, CVaR, Ulcer Index, Tail ratio
```

### 2.5 Optimization (Parameter Tuning)

- Max 6 tunable parameters (MUST be specific to your chosen signal family)
- Optimization target: maximize Calmar Ratio (return/drawdown)
- Anti-overfitting: walk-forward only, MC bootstrap 95% CI must be profitable,
  min 100 OOS trades, extend grid if best params hit boundary

---

## SECTION 3: LIVE TRADING FILE (Dhan Cloud Beta compatible)

### 3.1 Dhan Cloud Constraints

```
Dependencies tab (ONE per line):
  yfinance
  pandas
  numpy
  dhanhq

Env Variables: DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN

Schedule: RECURRING DAILY at 10:20, 11:20, 12:20, 13:20, 14:20, 15:15 IST

Credentials:
  client_id    = globals().get("DHAN_CLIENT_ID", "")
  access_token = globals().get("DHAN_ACCESS_TOKEN", "")
```

### 3.2 dhanhq SDK Compatibility

```python
try:
    from dhanhq import DhanContext, dhanhq
    _V2 = True
except ImportError:
    from dhanhq import dhanhq
    DhanContext = None
    _V2 = False

def make_client(client_id, access_token):
    if _V2 and DhanContext:
        try:
            return dhanhq(DhanContext(client_id, access_token))
        except TypeError:
            return dhanhq(DhanContext(client_id=client_id, access_token=access_token))
    return dhanhq(client_id, access_token)
```

### 3.3 Security ID Mapping

```python
SYMBOL_MAP = {
    "RELIANCE.NS": ("2885", "NSE_EQ"), "TCS.NS": ("11536", "NSE_EQ"),
    "HDFCBANK.NS": ("1333", "NSE_EQ"), "INFY.NS": ("1594", "NSE_EQ"),
    "ICICIBANK.NS": ("4963", "NSE_EQ"), "HINDUNILVR.NS": ("1394", "NSE_EQ"),
    "SBIN.NS": ("3045", "NSE_EQ"), "BHARTIARTL.NS": ("10604", "NSE_EQ"),
    "ITC.NS": ("1660", "NSE_EQ"), "KOTAKBANK.NS": ("1922", "NSE_EQ"),
    "LT.NS": ("11483", "NSE_EQ"), "AXISBANK.NS": ("5900", "NSE_EQ"),
    "BAJFINANCE.NS": ("317", "NSE_EQ"), "MARUTI.NS": ("10999", "NSE_EQ"),
    "SUNPHARMA.NS": ("3351", "NSE_EQ"), "TATAMOTORS.NS": ("3456", "NSE_EQ"),
    "WIPRO.NS": ("3787", "NSE_EQ"), "HCLTECH.NS": ("7229", "NSE_EQ"),
    "ADANIENT.NS": ("25", "NSE_EQ"), "TITAN.NS": ("3506", "NSE_EQ"),
    "ULTRACEMCO.NS": ("11532", "NSE_EQ"), "NESTLEIND.NS": ("17963", "NSE_EQ"),
    "TECHM.NS": ("13538", "NSE_EQ"), "POWERGRID.NS": ("14977", "NSE_EQ"),
    "NTPC.NS": ("11630", "NSE_EQ"), "COALINDIA.NS": ("20374", "NSE_EQ"),
    "ONGC.NS": ("2475", "NSE_EQ"), "JSWSTEEL.NS": ("11723", "NSE_EQ"),
    "TATASTEEL.NS": ("3499", "NSE_EQ"), "HINDALCO.NS": ("1363", "NSE_EQ"),
}
```

### 3.4 Live Strategy Pattern

```python
def main():
    client_id = globals().get("DHAN_CLIENT_ID", "")
    access_token = globals().get("DHAN_ACCESS_TOKEN", "")
    if not client_id or not access_token:
        raise RuntimeError("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN")
    
    dhan = make_client(client_id, access_token)
    now = now_ist()
    
    if is_square_off(now):
        close_all_positions(dhan)
        return
    
    universe_data = fetch_universe_data(UNIVERSE, period="60d", interval="1h")
    ranked = screen_universe(universe_data)
    top_symbols = ranked[:MAX_CONCURRENT]
    
    existing = get_current_positions(dhan)
    
    for symbol, score in top_symbols:
        if symbol in existing:
            check_exit(dhan, symbol, universe_data[symbol], existing[symbol])
            continue
        signal = compute_signal(universe_data[symbol])
        if signal != 0:
            execute_entry(dhan, symbol, signal, universe_data[symbol])
    
    for symbol in existing:
        if symbol not in [s for s, _ in top_symbols]:
            check_exit(dhan, symbol, universe_data.get(symbol), existing[symbol])
```

### 3.5 Position Tracking (No Persistent State)

```python
def get_current_positions(dhan):
    """Returns {symbol: net_qty} from Dhan positions API."""
    positions = dhan.get_positions()
    result = {}
    for p in (positions.get("data") or []):
        net = int(p.get("netQty", 0))
        if net != 0:
            sec_id = str(p.get("securityId", ""))
            for sym, (sid, _) in SYMBOL_MAP.items():
                if sid == sec_id:
                    result[sym] = net
                    break
    return result
```

---

## SECTION 4: SIGNAL FAMILY IMPLEMENTATION GUIDES

Below are implementation sketches for each AVAILABLE family. Implement the
one you selected in Section 1.2 -- fully inline, no external TA libraries.

### Family L: Stochastic + OBV Divergence

```python
def stochastic(high, low, close, k_period=14, d_period=3, smooth=3):
    """
    %K = (close - lowest_low(k)) / (highest_high(k) - lowest_low(k)) * 100
    %D = SMA(%K, d_period)
    Slow %K = SMA(raw %K, smooth)
    """

def obv(close, volume):
    """On-Balance Volume: cumsum of volume * sign(close.diff())"""
    return (volume * np.sign(close.diff())).fillna(0).cumsum()

def obv_divergence_signal(close, high, low, volume):
    """
    BULLISH divergence: price makes lower low, OBV makes higher low
    BEARISH divergence: price makes higher high, OBV makes lower high
    
    LONG:  bullish_divergence AND stoch_%K crosses above %D from below 20
    SHORT: bearish_divergence AND stoch_%K crosses below %D from above 80
    
    Tunable params: stoch_k, stoch_d, divergence_lookback, obv_smooth
    """
```

### Family M: Heikin-Ashi Trend + MFI

```python
def heikin_ashi(open_, high, low, close):
    """
    HA_Close = (O+H+L+C)/4
    HA_Open  = (prev_HA_Open + prev_HA_Close)/2
    HA_High  = max(H, HA_Open, HA_Close)
    HA_Low   = min(L, HA_Open, HA_Close)
    """

def mfi(high, low, close, volume, period=14):
    """
    Money Flow Index (volume-weighted RSI)
    Typical price = (H+L+C)/3
    Money flow = typical_price * volume
    MFI = 100 - 100/(1 + positive_flow/negative_flow)
    """

def ha_mfi_signal(open_, high, low, close, volume):
    """
    HA trend: 3+ consecutive same-color HA candles = trend established
    
    LONG:  3+ green HA candles AND MFI > 50 AND MFI rising
    SHORT: 3+ red HA candles AND MFI < 50 AND MFI falling
    EXIT:  HA color flip OR MFI crosses 50 opposite direction
    
    Tunable params: ha_streak_min, mfi_period, mfi_threshold, trend_bars
    """
```

### Family N: Linear Regression Channel

```python
def linreg_channel(close, period=20, num_std=2.0):
    """
    Fit OLS line to last `period` closes.
    Channel = regression line +/- num_std * standard_error
    Slope sign = trend direction
    R-squared = trend strength (>0.5 = strong trend)
    """

def linreg_signal(close, high, low, volume):
    """
    LONG:  slope > 0 AND r_sq > 0.5 AND close near lower channel (mean-reversion)
           OR slope > 0 AND close breaks above upper channel (momentum)
    SHORT: slope < 0 AND r_sq > 0.5 AND close near upper channel
           OR slope < 0 AND close breaks below lower channel
    
    Tunable params: linreg_period, channel_std, r_sq_threshold, slope_min
    """
```

### Family O: Ichimoku Cloud Breakout

```python
def ichimoku(high, low, close, tenkan=9, kijun=26, senkou_b=52):
    """
    Tenkan-sen  = (highest_high(tenkan) + lowest_low(tenkan)) / 2
    Kijun-sen   = (highest_high(kijun) + lowest_low(kijun)) / 2
    Senkou A    = (tenkan + kijun) / 2, shifted forward kijun periods
    Senkou B    = (highest_high(senkou_b) + lowest_low(senkou_b)) / 2, shifted forward
    Chikou span = close shifted back kijun periods
    """

def ichimoku_signal(high, low, close, volume):
    """
    LONG:  Tenkan > Kijun (TK cross bullish)
           AND close > Kumo (above cloud)
           AND Chikou > close[kijun periods ago]
    SHORT: Tenkan < Kijun AND close < Kumo AND Chikou < historical close
    
    Tunable params: tenkan_period, kijun_period, senkou_b_period, cloud_buffer_pct
    """
```

### Family P: Elder Triple Screen

```python
def force_index(close, volume, period=13):
    """Force Index = EMA(close.diff() * volume, period)"""

def elder_triple_screen(daily_close, hourly_high, hourly_low, hourly_close, hourly_volume):
    """
    Screen 1 (daily): EMA(21) slope sets BIAS (only trade in daily direction)
    Screen 2 (hourly): Force Index(13) dips negative in uptrend = buy zone
                        Force Index(13) spikes positive in downtrend = sell zone
    Screen 3 (hourly): Trailing buy-stop above recent high (long) or
                        trailing sell-stop below recent low (short)
    
    LONG:  daily_ema rising AND hourly_force_index < 0 AND price breaks above 2-bar high
    SHORT: daily_ema falling AND hourly_force_index > 0 AND price breaks below 2-bar low
    
    Tunable params: daily_ema_period, force_period, breakout_bars, trend_slope_min
    """
```

### Family Q: Kaufman AMA + Williams Fractal

```python
def kaufman_ama(close, er_period=10, fast_sc=2, slow_sc=30):
    """
    Efficiency Ratio = abs(direction) / volatility
    SC = (ER * (fast_const - slow_const) + slow_const) ** 2
    AMA = prev_AMA + SC * (close - prev_AMA)
    """

def williams_fractals(high, low, period=5):
    """
    Fractal high: bar where high is highest in (period) bars on each side
    Fractal low:  bar where low is lowest in (period) bars on each side
    """

def ama_fractal_signal(close, high, low, volume):
    """
    LONG:  AMA slope positive AND close breaks above most recent fractal high
    SHORT: AMA slope negative AND close breaks below most recent fractal low
    
    Tunable params: er_period, fast_sc, slow_sc, fractal_period, slope_threshold
    """
```

### Family R: Chaikin Money Flow + A/D Divergence

```python
def chaikin_money_flow(high, low, close, volume, period=20):
    """
    CLV = ((close - low) - (high - close)) / (high - low)
    CMF = SUM(CLV * volume, period) / SUM(volume, period)
    Positive CMF = buying pressure, negative = selling pressure
    """

def ad_line(high, low, close, volume):
    """Accumulation/Distribution = cumsum(CLV * volume)"""

def cmf_ad_signal(high, low, close, volume):
    """
    LONG:  CMF > +0.05 AND A/D line making higher highs while price flat/dipping
           (accumulation divergence = smart money buying)
    SHORT: CMF < -0.05 AND A/D line making lower lows while price flat/rising
           (distribution divergence = smart money selling)
    
    Tunable params: cmf_period, cmf_threshold, divergence_lookback, ad_smooth
    """
```

### Family S: Aroon Oscillator + Parabolic SAR

```python
def aroon(high, low, period=25):
    """
    Aroon Up   = 100 * (period - bars_since_highest) / period
    Aroon Down = 100 * (period - bars_since_lowest) / period
    Oscillator = Aroon Up - Aroon Down
    """

def parabolic_sar(high, low, close, af_start=0.02, af_step=0.02, af_max=0.20):
    """Standard Parabolic SAR with acceleration factor"""

def aroon_sar_signal(high, low, close, volume):
    """
    LONG:  Aroon oscillator crosses above +50 (new uptrend born)
           AND PSAR flips below price (trend confirmation)
    SHORT: Aroon oscillator crosses below -50
           AND PSAR flips above price
    EXIT:  PSAR flip opposite OR Aroon oscillator crosses zero
    
    Tunable params: aroon_period, sar_af_start, sar_af_step, sar_af_max, osc_threshold
    """
```

### Family T: ROC + CCI

```python
def roc(close, period=12):
    """Rate of Change = (close - close_n) / close_n * 100"""

def cci(high, low, close, period=20):
    """
    CCI = (typical_price - SMA(typical_price)) / (0.015 * mean_deviation)
    typical_price = (H+L+C)/3
    """

def roc_cci_signal(high, low, close, volume):
    """
    LONG:  ROC crosses above zero (momentum ignition) AND CCI > +100 (strong move)
    SHORT: ROC crosses below zero AND CCI < -100
    EXIT:  CCI returns to [-50, +50] zone (momentum exhaustion)
    
    Tunable params: roc_period, cci_period, cci_entry_threshold, cci_exit_zone
    """
```

### Family U: Coppock Curve + TRIX

```python
def coppock_curve(close, wma_period=10, roc_long=14, roc_short=11):
    """
    Coppock = WMA(ROC(roc_long) + ROC(roc_short), wma_period)
    Originally monthly; adapted to hourly bars with scaled periods.
    """

def trix(close, period=15):
    """Triple-smoothed EMA: EMA(EMA(EMA(close))). Signal = TRIX.diff()"""

def coppock_trix_signal(close, high, low, volume):
    """
    LONG:  Coppock crosses above zero (major momentum turn) AND TRIX > 0
    SHORT: Coppock crosses below zero AND TRIX < 0
    
    Tunable params: wma_period, roc_long, roc_short, trix_period
    """
```

### Family V: Connors RSI + Streak Counter

```python
def connors_rsi(close, rsi_period=3, streak_period=2, pct_rank_period=100):
    """
    ConnorsRSI = (RSI(close, rsi_period) + RSI(streak, streak_period) + PercentRank(pct_change, pct_rank_period)) / 3
    streak = consecutive up/down day count
    """

def connors_signal(close, high, low, volume):
    """
    LONG:  ConnorsRSI < 15 (extreme oversold on short-term basis)
           AND close > SMA(200) [only buy dips in uptrend]
    SHORT: ConnorsRSI > 85 (extreme overbought)
           AND close < SMA(200)
    EXIT:  ConnorsRSI crosses 50 (mean-reversion target reached)
    
    Tunable params: rsi_period, streak_period, rank_period, entry_threshold, sma_trend
    """
```

### Family W: Keltner Breakout + Volume Price Trend

```python
def keltner_channel(close, high, low, ema_period=20, atr_mult=2.0, atr_period=14):
    """KC middle = EMA, upper/lower = EMA +/- mult * ATR"""

def volume_price_trend(close, volume):
    """VPT = cumsum(volume * pct_change(close))"""

def kc_vpt_signal(close, high, low, volume):
    """
    LONG:  Close breaks above upper KC AND VPT making new highs (volume confirms)
    SHORT: Close breaks below lower KC AND VPT making new lows
    EXIT:  Price re-enters KC midline OR VPT diverges from price
    
    Tunable params: kc_ema_period, kc_atr_mult, vpt_divergence_lookback
    """
```

### Family X: Ehlers Fisher Transform + Instantaneous Trendline

```python
def fisher_transform(high, low, period=10):
    """
    value = 0.5 * ln((1+x)/(1-x)) where x = smoothed normalized price
    Reversal when Fisher crosses its 1-bar lag
    """

def instantaneous_trendline(close):
    """
    Ehlers ITL: 2-pole Butterworth filter on price
    Provides ultra-smooth trendline that adapts to cycle length
    """

def fisher_itl_signal(close, high, low, volume):
    """
    LONG:  Fisher transform crosses above its lag from negative territory
           AND close > ITL (above trendline)
    SHORT: Fisher crosses below lag from positive territory AND close < ITL
    
    Tunable params: fisher_period, itl_alpha, reversal_threshold
    """
```

### Family Y: PPO + Mass Index

```python
def ppo(close, fast=12, slow=26, signal=9):
    """Percentage Price Oscillator = (EMA_fast - EMA_slow) / EMA_slow * 100"""

def mass_index(high, low, period=25, ema_period=9):
    """
    Mass Index = SUM(EMA(H-L, ema_period) / EMA(EMA(H-L), ema_period), period)
    'Reversal bulge' when MI > 27 then drops below 26.5
    """

def ppo_mass_signal(close, high, low, volume):
    """
    LONG:  PPO crosses above signal line AND Mass Index reversal bulge detected
           (volatility compression -> expansion with positive momentum)
    SHORT: PPO crosses below signal AND Mass Index reversal bulge
    
    Tunable params: ppo_fast, ppo_slow, ppo_signal, mass_period, mass_ema
    """
```

### Family Z: DeMark Sequential + Exhaustion

```python
def td_sequential(close, setup_count=9, countdown_count=13):
    """
    Setup: 9 consecutive closes lower/higher than close 4 bars earlier
    Countdown: 13 bars where close < low 2 bars earlier (buy) or > high 2 bars earlier (sell)
    """

def demark_signal(close, high, low, volume):
    """
    LONG:  Buy setup completes (9-count bearish exhaustion) at support zone
    SHORT: Sell setup completes (9-count bullish exhaustion) at resistance zone
    EXIT:  Countdown completes (13-count) OR new setup in opposite direction
    
    Tunable params: setup_count, use_countdown, perfection_filter, risk_level_bars
    """
```

---

## SECTION 5: OUTPUT REQUIREMENTS

### 5.1 File Naming Convention

Files MUST be named after the selected signal family:

| Family | Backtest File | Live File |
|--------|--------------|-----------|
| L (Stoch+OBV) | `stoch_obv_divergence_backtest.py` | `stoch_obv_divergence_live.py` |
| M (HA+MFI) | `ha_mfi_trend_backtest.py` | `ha_mfi_trend_live.py` |
| N (LinReg) | `linreg_channel_backtest.py` | `linreg_channel_live.py` |
| O (Ichimoku) | `ichimoku_cloud_backtest.py` | `ichimoku_cloud_live.py` |
| P (Elder) | `elder_triple_screen_backtest.py` | `elder_triple_screen_live.py` |
| Q (AMA+Fractal) | `ama_fractal_backtest.py` | `ama_fractal_live.py` |
| R (CMF+AD) | `cmf_ad_divergence_backtest.py` | `cmf_ad_divergence_live.py` |
| S (Aroon+SAR) | `aroon_sar_backtest.py` | `aroon_sar_live.py` |
| T (ROC+CCI) | `roc_cci_ignition_backtest.py` | `roc_cci_ignition_live.py` |
| U (Coppock+TRIX) | `coppock_trix_backtest.py` | `coppock_trix_live.py` |
| V (ConnorsRSI) | `connors_rsi_backtest.py` | `connors_rsi_live.py` |
| W (KC+VPT) | `keltner_vpt_backtest.py` | `keltner_vpt_live.py` |
| X (Fisher+ITL) | `fisher_itl_backtest.py` | `fisher_itl_live.py` |
| Y (PPO+Mass) | `ppo_mass_backtest.py` | `ppo_mass_live.py` |
| Z (DeMark) | `demark_sequential_backtest.py` | `demark_sequential_live.py` |

Do NOT reuse any existing file name from Section 0.1.

### 5.2 File 1: `{family}_backtest.py`

Complete, runnable file that:
- Fetches 2 years of hourly data from yfinance for all 30 symbols
- Implements the signal engine for your CHOSEN family (not any taken family)
- Implements screener/rotation logic (Section 1.1)
- Runs walk-forward with 4-5 folds
- Runs Monte Carlo with 1000+ resamples
- Includes full Indian equity fee model
- Prints all metrics (Section 2.4)
- Runs parameter optimization (max 6 params, all from your chosen family)
- Per-symbol performance breakdown

### 5.3 File 2: `{family}_live.py`

Dhan Cloud Beta compatible file that:
- Uses `globals().get()` for credentials
- Handles dhanhq v1.x/v2.x
- Implements the SAME signal engine as backtest
- Hourly screening and rotation
- Market orders via dhanhq
- Square-off at 15:15 IST
- No doubling, proper exits
- FROZEN parameters from backtest

### 5.4 Validation Gates

| Gate | Threshold |
|------|-----------|
| Profit Factor (each WF fold) | > 1.5 |
| Max Drawdown (each WF fold) | < 10% |
| Total trades (OOS combined) | >= 80 |
| Sharpe Ratio (OOS average) | > 1.2 |
| Win Rate | > 42% |
| Avg Win / Avg Loss | > 1.3 |
| Max consecutive losses | < 8 |
| MC Bootstrap PF 5th percentile | > 1.2 |
| MC Bootstrap DD 95th percentile | < 15% |
| Parameter count | <= 6 |
| **Signal family != any TAKEN family** | **MUST PASS** |

### 5.5 Anti-Duplication Gate (MANDATORY)

Before outputting code, verify:

1. **Primary indicator check**: Entry trigger uses indicators NOT in
   Section 0.2 "Already Used" table.

2. **Signal correlation estimate**: If new strategy would likely take
   the same positions as an existing one >60% of the time, it fails.
   Explain why signals are orthogonal.

3. **File name uniqueness**: Must not collide with any existing file.

4. **Strategy ID uniqueness**: Must not match any ID in Section 0.1.

Print this verification block at the TOP of your response before any code:

```
DUPLICATION PRE-FLIGHT:
  Selected family: [letter] - [name]
  Primary indicators: [list]
  Overlaps TAKEN families: NO
  Expected signal correlation with existing: [estimate]%
  File names: [backtest].py, [live].py (unique: YES)
  Strategy ID: [ID] (unique: YES)
  PROCEED: YES
```

---

## SECTION 6: CONSTRAINTS & ANTI-PATTERNS

**DO:**
- Use vectorbt `Portfolio.from_signals()` for backtesting
- Use walk-forward + Monte Carlo for validation
- Include ALL Indian market fees
- Shift signals +1 bar for look-ahead prevention
- Handle both dhanhq v1 and v2
- Use `globals().get()` for Dhan Cloud credentials
- Keep live file under 400 lines
- Use inline indicator functions (no external TA libraries)
- Pick a signal family that is DIFFERENT from all 17 existing strategies

**DO NOT:**
- Use `pandas_ta`, `ta-lib`, or `tulipy` (not on Dhan Cloud)
- Optimize on in-sample data
- Use more than 6 tunable parameters
- Skip the fee model
- Use `vectorbt` in the live file
- Store state to filesystem in the live file
- Reuse ANY primary signal concept from the "Already Used" table
- Name files matching any existing file in Section 0.1

---

## SECTION 7: IST / SESSION CONSTANTS

```python
import datetime as dt
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

def now_ist():
    return dt.datetime.now(tz=IST)

ENTRY_START  = (9, 30)
ENTRY_CUTOFF = (14, 30)
SQUARE_OFF   = (15, 15)
```

---

## SECTION 8: AFTER GENERATION -- UPDATE THE REGISTRY

After successfully generating the new strategy, you MUST update THIS FILE:

1. **Section 0.1**: Add a new row to the strategy inventory table:
   ```
   | 16 | `NEW-ID` | `{family}_backtest.py`, `{family}_live.py` | **Family Name** | [primary indicators] | [entry logic] |
   ```

2. **Section 0.2**: Add the new primary signal concept to the "Already Used" table.

3. **Section 1.2**: Mark the chosen family letter as **TAKEN** with the new strategy number.

This ensures the NEXT scheduled run picks a different family automatically.

---

## FINAL INSTRUCTION

Generate BOTH files completely. Every function fully implemented (no `pass`
or `...` placeholders). Backtest file immediately runnable with
`pip install vectorbt yfinance pandas numpy`. Live file directly pasteable
into Dhan Cloud Beta.

**Before writing code**, print the DUPLICATION PRE-FLIGHT block from Section 5.5.
If any check fails, pick the next available family instead.

Prioritize: **correctness > uniqueness > completeness > elegance**.
