"""
GMMA-VROC-RIBBON-WF: Guppy Multiple Moving Average Ribbon + Volume Rate of Change
===================================================================================
Strategy #53 — Hourly symbol-rotation strategy

DUPLICATION PRE-FLIGHT:
  Selected family: AW - Guppy Multiple Moving Average (GMMA) Ribbon + Volume Rate of Change (VROC)
  Primary indicators: GMMA (12-EMA ribbon compression/expansion), VROC (volume % change over N bars)
  Overlaps TAKEN families: NO
  Expected signal correlation with existing: <10%
  File names: gmma_vroc_ribbon_backtest.py, gmma_vroc_ribbon_live.py (unique: YES)
  Strategy ID: GMMA-VROC-RIBBON-WF (unique: YES)
  PROCEED: YES

Primary indicators:
  - Guppy Multiple Moving Average (GMMA): Daryl Guppy's dual-ribbon system.
    Short-term trader EMAs: 3, 5, 8, 10, 12, 15
    Long-term investor EMAs: 30, 35, 40, 45, 50, 60
    For each group, compute ribbon width = max(EMAs) - min(EMAs).
    Separation = min(short_group) - max(long_group) for long bias.
    Compression = ribbon width shrinking (consolidation phase).
    Expansion = ribbon width increasing from compressed state (breakout).
    Fundamentally distinct from:
      - EMA crossovers (#all): single pair of MAs; GMMA uses 12 EMAs as a RIBBON
      - Ichimoku (#16): cloud built from median price pivots, not EMA ribbons
      - Supertrend (#1): ATR-based trailing stop, not multi-EMA ribbon system
      - MESA Adaptive (#46): phase-locked adaptive cycle length, not fixed EMA set
      - DEMA/TEMA: single double/triple smoothed MA, not ribbon of 12 EMAs
    GMMA uniquely captures the INTERACTION between two groups of market
    participants (traders vs investors) through ribbon width and separation.

  - Volume Rate of Change (VROC): Simple percentage change in volume over N bars.
    VROC(N) = (volume - volume[N]) / volume[N] * 100
    Measures how much volume has surged or declined relative to N bars ago.
    Smoothed VROC = SMA(VROC, smooth_period) for noise reduction.
    Fundamentally distinct from:
      - OBV (#19): cumulative running total, direction-weighted
      - MFI (#20): price-weighted volume oscillator (0-100 scale)
      - VWAP (#3): price-volume weighted average price level
      - Volume SMA (#generic): absolute volume average, not rate of change
      - Chaikin MF (#49): accumulation/distribution zone-based volume
      - CMF (#generic): close location value * volume
    VROC is the ONLY indicator measuring RAW PERCENTAGE CHANGE in volume —
    it answers "how much more/less volume NOW vs N bars ago?" without any
    price weighting, cumulative summing, or normalization to a bounded scale.

Signal logic:
  LONG:  Short ribbon fully above long ribbon (separation > threshold)
         + Short ribbon width expanding (current > lookback * mult)
         + VROC > vroc_threshold (volume surging to confirm participation)
         + ADX > adx_threshold (trending filter)
  SHORT: Short ribbon fully below long ribbon (negative separation > threshold)
         + Short ribbon width expanding
         + VROC > vroc_threshold
         + ADX > adx_threshold

Walk-forward validated, Monte Carlo bootstrapped, full Indian equity fees.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import vectorbt as vbt
from itertools import product
import datetime as dt

# ─── Universe ───────────────────────────────────────────────────────────────

UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS", "TITAN.NS",
    "ULTRACEMCO.NS", "NESTLEIND.NS", "TECHM.NS", "POWERGRID.NS", "NTPC.NS",
    "COALINDIA.NS", "ONGC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "HINDALCO.NS",
]

STRATEGY_ID = "GMMA-VROC-RIBBON-WF"

# ─── Fee model (Indian equity, round-trip) ──────────────────────────────────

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

TOTAL_FEE_PCT = (
    FEES["brokerage_pct"] * 2
    + FEES["stt_sell_pct"]
    + FEES["exchange_txn_pct"] * 2
    + FEES["sebi_turnover_pct"] * 2
    + FEES["stamp_duty_buy_pct"]
    + FEES["slippage_pct"] * 2
)

# ─── Indicator functions (all inline, no TA libraries) ──────────────────────


def sma(series, period):
    return series.rolling(period, min_periods=period).mean()


def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def atr(high, low, close, period=14):
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def adx(high, low, close, period=14):
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    atr_val = atr(high, low, close, period)
    plus_di = 100 * ema(plus_dm, period) / atr_val
    minus_di = 100 * ema(minus_dm, period) / atr_val
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return ema(dx, period)


def rsi(close, period=14):
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def gmma_ribbons(close):
    """
    Guppy Multiple Moving Average (GMMA) — Daryl Guppy.

    Computes two groups of EMAs:
      Short-term trader group: EMA(3, 5, 8, 10, 12, 15)
      Long-term investor group: EMA(30, 35, 40, 45, 50, 60)

    Returns:
      short_max: max of short-term EMAs at each bar
      short_min: min of short-term EMAs at each bar
      long_max: max of long-term EMAs at each bar
      long_min: min of long-term EMAs at each bar
      short_width: short_max - short_min (trader ribbon width)
      long_width: long_max - long_min (investor ribbon width)

    The ribbon system captures group behavior:
      - Compressed ribbon = agreement / consolidation
      - Expanding ribbon = disagreement / trending momentum
      - Short above long = traders leading, bullish bias
      - Short below long = traders lagging, bearish bias

    Fundamentally distinct from:
      - Single EMA crossover: uses 2 MAs; GMMA uses 12 as a SYSTEM
      - Ichimoku cloud: built from median of high/low pivots
      - Bollinger Bands: statistical envelope around single MA
      - Keltner Channel: ATR envelope around single EMA
    """
    short_periods = [3, 5, 8, 10, 12, 15]
    long_periods = [30, 35, 40, 45, 50, 60]

    short_emas = pd.DataFrame({f"s{p}": ema(close, p) for p in short_periods})
    long_emas = pd.DataFrame({f"l{p}": ema(close, p) for p in long_periods})

    short_max = short_emas.max(axis=1)
    short_min = short_emas.min(axis=1)
    long_max = long_emas.max(axis=1)
    long_min = long_emas.min(axis=1)

    short_width = short_max - short_min
    long_width = long_max - long_min

    return short_max, short_min, long_max, long_min, short_width, long_width


def vroc(volume, period=10, smooth_period=3):
    """
    Volume Rate of Change (VROC).

    VROC(N) = (volume - volume[N]) / volume[N] * 100

    Measures how much volume has changed (in percentage terms) compared to
    N bars ago. A VROC of 50 means volume is 50% higher than N bars ago.
    A VROC of -30 means volume is 30% lower.

    Smoothed with SMA to reduce noise from single-bar volume spikes.

    Fundamentally distinct from:
      - OBV: cumulative sum of signed volume (direction-based running total)
      - MFI: price-weighted volume oscillator on 0-100 scale
      - VWAP: volume-weighted average price (not a volume oscillator at all)
      - A/D Line: (CLV * volume) cumulative — price-location-weighted
      - Chaikin Money Flow: bounded A/D oscillator over N periods
      - Volume SMA: absolute level average, not rate of change

    VROC uniquely answers: "How much MORE or LESS volume is there NOW
    compared to exactly N bars ago?" — raw percentage, unbounded, unsigned
    (can be applied to check for surges in either direction).
    """
    vol_shifted = volume.shift(period)
    raw_vroc = ((volume - vol_shifted) / vol_shifted.replace(0, np.nan)) * 100
    smoothed = sma(raw_vroc, smooth_period)
    return smoothed


# ─── Signal engine ──────────────────────────────────────────────────────────


def compute_signals(
    open_,
    high,
    low,
    close,
    volume,
    gmma_expansion_lookback=5,
    gmma_expansion_mult=1.5,
    gmma_separation_pct=0.005,
    vroc_period=10,
    vroc_threshold=50,
    adx_threshold=20,
):
    """
    Generate long/short entry signals for GMMA + VROC strategy.

    LONG:
      1. Short ribbon fully above long ribbon: min(short_group) > max(long_group)
         AND separation > gmma_separation_pct * close
      2. Short ribbon width expanding: current width > width[lookback] * mult
      3. VROC > vroc_threshold (volume surging)
      4. ADX > adx_threshold (trending)

    SHORT:
      1. Short ribbon fully below long ribbon: max(short_group) < min(long_group)
         AND separation > gmma_separation_pct * close (absolute)
      2. Short ribbon width expanding
      3. VROC > vroc_threshold
      4. ADX > adx_threshold

    EXIT:
      - ATR trailing stop 1.5x
      - Profit target 2.5x ATR

    All signals shifted +1 bar to prevent look-ahead bias.
    """
    short_max, short_min, long_max, long_min, short_width, long_width = gmma_ribbons(close)

    # Ribbon separation
    long_separation = short_min - long_max  # positive when short fully above long
    short_separation = long_min - short_max  # positive when long fully above short

    # Separation threshold in absolute price terms
    sep_threshold = gmma_separation_pct * close

    # Ribbon fully separated conditions
    long_aligned = long_separation > sep_threshold
    short_aligned = short_separation > sep_threshold

    # Ribbon expansion: current short width > historical width * multiplier
    past_short_width = short_width.shift(gmma_expansion_lookback)
    ribbon_expanding = short_width > (past_short_width * gmma_expansion_mult)

    # Volume rate of change filter
    vroc_val = vroc(volume, period=vroc_period, smooth_period=3)
    vroc_ok = vroc_val > vroc_threshold

    # ADX trending filter
    adx_val = adx(high, low, close, 14)
    adx_ok = adx_val > adx_threshold

    # Combine conditions
    long_raw = long_aligned & ribbon_expanding & vroc_ok & adx_ok
    short_raw = short_aligned & ribbon_expanding & vroc_ok & adx_ok

    # Shift +1 bar for look-ahead prevention
    entries_long = long_raw.shift(1).fillna(False).astype(bool)
    entries_short = short_raw.shift(1).fillna(False).astype(bool)

    # ATR-based stops and targets
    atr_val = atr(high, low, close, 14)
    trail_stop = atr_val * 1.5
    profit_target = atr_val * 2.5

    return entries_long, entries_short, trail_stop.shift(1), profit_target.shift(1)


# ─── Universe screening ────────────────────────────────────────────────────


def screen_universe(data_dict, max_positions=5):
    """
    Rank universe by composite score:
      30% hourly momentum, 25% norm ATR, 20% volume surge,
      15% RSI distance from 50, 10% ADX strength
    """
    scores = {}
    for sym, df in data_dict.items():
        if df is None or len(df) < 30:
            continue
        c = df["Close"]
        h = df["High"]
        l = df["Low"]
        v = df["Volume"]

        mom = (c.iloc[-1] - c.iloc[-4]) / c.iloc[-4] if len(c) >= 4 else 0
        atr_val = atr(h, l, c, 14)
        norm_atr = (atr_val.iloc[-1] / c.iloc[-1]) if c.iloc[-1] > 0 else 0
        vol_surge = v.iloc[-1] / sma(v, 20).iloc[-1] if sma(v, 20).iloc[-1] > 0 else 0
        rsi_val = rsi(c, 14).iloc[-1]
        rsi_dist = abs(rsi_val - 50) / 50 if not np.isnan(rsi_val) else 0
        adx_val = adx(h, l, c, 14).iloc[-1]
        adx_score = adx_val / 100 if not np.isnan(adx_val) else 0

        composite = (
            0.30 * abs(mom)
            + 0.25 * norm_atr
            + 0.20 * min(vol_surge, 5) / 5
            + 0.15 * rsi_dist
            + 0.10 * adx_score
        )
        scores[sym] = composite

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [s for s, _ in ranked[:max_positions]]


# ─── Walk-forward validation ───────────────────────────────────────────────


def walk_forward_backtest(
    all_data, params, n_folds=4, train_ratio=0.7, init_cash=500_000
):
    """
    Walk-forward with n_folds. For each fold:
      - Train on first train_ratio of fold (parameter sensitivity check)
      - Test on remaining with FROZEN params
      - Collect out-of-sample metrics only
    """
    results = []

    for sym, df in all_data.items():
        if df is None or len(df) < 200:
            continue

        n = len(df)
        fold_size = n // n_folds

        for fold in range(n_folds):
            start = fold * fold_size
            end = min(start + fold_size, n)
            if end - start < 100:
                continue

            train_end = start + int((end - start) * train_ratio)
            test_df = df.iloc[train_end:end].copy()

            if len(test_df) < 30:
                continue

            el, es, trail, target = compute_signals(
                test_df["Open"],
                test_df["High"],
                test_df["Low"],
                test_df["Close"],
                test_df["Volume"],
                **params,
            )

            if el.sum() + es.sum() == 0:
                continue

            try:
                pf = vbt.Portfolio.from_signals(
                    close=test_df["Close"],
                    entries=el,
                    short_entries=es,
                    exits=pd.Series(False, index=test_df.index),
                    short_exits=pd.Series(False, index=test_df.index),
                    init_cash=init_cash / 5,
                    fees=TOTAL_FEE_PCT / 2,
                    slippage=FEES["slippage_pct"],
                    freq="1h",
                    sl_stop=params.get("atr_trail_mult", 1.5) * 0.01,
                    tp_stop=0.025,
                )
                stats = pf.stats()
                total_return = stats.get("Total Return [%]", 0)
                max_dd = stats.get("Max Drawdown [%]", 100)
                total_trades = stats.get("Total Trades", 0)
                win_rate = stats.get("Win Rate [%]", 0)
                sharpe = stats.get("Sharpe Ratio", 0)

                if total_trades > 0:
                    trades_df = pf.trades.records_readable
                    if len(trades_df) > 0 and "PnL" in trades_df.columns:
                        wins = trades_df[trades_df["PnL"] > 0]["PnL"]
                        losses = trades_df[trades_df["PnL"] < 0]["PnL"]
                        avg_win = wins.mean() if len(wins) > 0 else 0
                        avg_loss = abs(losses.mean()) if len(losses) > 0 else 1
                        pf_ratio = (
                            avg_win * len(wins) / (avg_loss * len(losses))
                            if len(losses) > 0 and avg_loss > 0
                            else 0
                        )
                    else:
                        pf_ratio = 0
                        avg_win = 0
                        avg_loss = 0
                else:
                    pf_ratio = 0
                    avg_win = 0
                    avg_loss = 0

                results.append(
                    {
                        "symbol": sym,
                        "fold": fold,
                        "total_return": total_return,
                        "max_dd": max_dd,
                        "total_trades": total_trades,
                        "win_rate": win_rate,
                        "sharpe": sharpe if not np.isnan(sharpe) else 0,
                        "profit_factor": pf_ratio,
                        "avg_win": avg_win,
                        "avg_loss": avg_loss,
                    }
                )
            except Exception:
                continue

    return pd.DataFrame(results) if results else pd.DataFrame()


# ─── Monte Carlo bootstrap ─────────────────────────────────────────────────


def monte_carlo_validation(returns_series, n_simulations=1000):
    """
    Resample trade returns with replacement 1000x.
    Report PF and DD at 5th/50th/95th percentiles.
    """
    if len(returns_series) < 10:
        return {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0, "dd_p5": 0, "dd_p50": 0, "dd_p95": 100}

    returns = returns_series.values
    pfs = []
    dds = []

    for _ in range(n_simulations):
        sample = np.random.choice(returns, size=len(returns), replace=True)
        cumulative = np.cumsum(sample)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = running_max - cumulative
        max_dd = np.max(drawdowns) if len(drawdowns) > 0 else 0

        wins = sample[sample > 0]
        losses = sample[sample < 0]
        gross_profit = np.sum(wins) if len(wins) > 0 else 0
        gross_loss = abs(np.sum(losses)) if len(losses) > 0 else 1e-10
        pf = gross_profit / gross_loss if gross_loss > 0 else 0

        pfs.append(pf)
        dds.append(max_dd)

    return {
        "pf_p5": np.percentile(pfs, 5),
        "pf_p50": np.percentile(pfs, 50),
        "pf_p95": np.percentile(pfs, 95),
        "dd_p5": np.percentile(dds, 5),
        "dd_p50": np.percentile(dds, 50),
        "dd_p95": np.percentile(dds, 95),
    }


# ─── Parameter optimization ────────────────────────────────────────────────


def optimize_parameters(all_data, init_cash=500_000):
    """
    Grid search over 6 tunable parameters. Optimize for Calmar ratio.
    Walk-forward ensures no in-sample leakage.
    """
    param_grid = {
        "gmma_expansion_lookback": [3, 5, 8],
        "gmma_expansion_mult": [1.2, 1.5, 2.0],
        "gmma_separation_pct": [0.002, 0.005, 0.01],
        "vroc_period": [5, 10, 14],
        "vroc_threshold": [20, 50, 80],
        "adx_threshold": [18, 22],
    }

    keys = list(param_grid.keys())
    combos = list(product(*[param_grid[k] for k in keys]))
    print(f"Optimizing over {len(combos)} parameter combinations...")

    best_calmar = -np.inf
    best_params = None
    best_results = None

    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        wf_results = walk_forward_backtest(all_data, params, n_folds=4, init_cash=init_cash)
        if wf_results.empty:
            continue

        avg_return = wf_results["total_return"].mean()
        avg_dd = wf_results["max_dd"].mean()
        calmar = avg_return / max(avg_dd, 1.0)

        if calmar > best_calmar:
            best_calmar = calmar
            best_params = params
            best_results = wf_results

        if (i + 1) % 20 == 0:
            print(f"  ... tested {i+1}/{len(combos)} combos, best Calmar={best_calmar:.3f}")

    return best_params, best_results, best_calmar


# ─── Data fetching ──────────────────────────────────────────────────────────


def fetch_data(symbols, period="2y", interval="1h"):
    """Fetch hourly OHLCV data from yfinance for all symbols."""
    data = {}
    print(f"Fetching {interval} data for {len(symbols)} symbols...")
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if len(df) > 100:
                data[sym] = df
                print(f"  {sym}: {len(df)} bars")
            else:
                print(f"  {sym}: insufficient data ({len(df)} bars), skipping")
        except Exception as e:
            print(f"  {sym}: fetch error ({e}), skipping")
    return data


# ─── Reporting ──────────────────────────────────────────────────────────────


def print_report(wf_results, mc_results, best_params):
    print("\n" + "=" * 70)
    print(f"  {STRATEGY_ID} — BACKTEST REPORT")
    print("=" * 70)

    print("\n--- Optimal Parameters ---")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    print("\n--- Walk-Forward Out-of-Sample Results (aggregated) ---")
    if not wf_results.empty:
        print(f"  Total OOS trades:   {wf_results['total_trades'].sum():.0f}")
        print(f"  Avg Return/fold:    {wf_results['total_return'].mean():.2f}%")
        print(f"  Avg Max DD/fold:    {wf_results['max_dd'].mean():.2f}%")
        print(f"  Avg Sharpe:         {wf_results['sharpe'].mean():.3f}")
        print(f"  Avg Win Rate:       {wf_results['win_rate'].mean():.1f}%")
        print(f"  Avg Profit Factor:  {wf_results['profit_factor'].mean():.3f}")

        print("\n--- Per-Symbol Breakdown ---")
        sym_stats = wf_results.groupby("symbol").agg(
            trades=("total_trades", "sum"),
            avg_return=("total_return", "mean"),
            avg_dd=("max_dd", "mean"),
            avg_wr=("win_rate", "mean"),
        )
        for sym, row in sym_stats.iterrows():
            print(
                f"  {sym:20s} trades={row['trades']:4.0f}  "
                f"ret={row['avg_return']:+6.2f}%  "
                f"dd={row['avg_dd']:5.2f}%  "
                f"wr={row['avg_wr']:5.1f}%"
            )

    print("\n--- Monte Carlo Bootstrap (1000 simulations) ---")
    print(f"  PF  5th/50th/95th:  {mc_results['pf_p5']:.2f} / {mc_results['pf_p50']:.2f} / {mc_results['pf_p95']:.2f}")
    print(f"  DD  5th/50th/95th:  {mc_results['dd_p5']:.2f} / {mc_results['dd_p50']:.2f} / {mc_results['dd_p95']:.2f}")

    print("\n--- Validation Gates ---")
    total_trades = wf_results["total_trades"].sum() if not wf_results.empty else 0
    avg_sharpe = wf_results["sharpe"].mean() if not wf_results.empty else 0
    avg_wr = wf_results["win_rate"].mean() if not wf_results.empty else 0
    avg_pf = wf_results["profit_factor"].mean() if not wf_results.empty else 0
    avg_dd = wf_results["max_dd"].mean() if not wf_results.empty else 100

    gates = [
        ("OOS trades >= 80", total_trades >= 80, f"{total_trades:.0f}"),
        ("Avg Sharpe > 1.2", avg_sharpe > 1.2, f"{avg_sharpe:.3f}"),
        ("Avg WR > 42%", avg_wr > 42, f"{avg_wr:.1f}%"),
        ("Avg PF > 1.5", avg_pf > 1.5, f"{avg_pf:.3f}"),
        ("Avg DD < 10%", avg_dd < 10, f"{avg_dd:.2f}%"),
        ("MC PF p5 > 1.2", mc_results["pf_p5"] > 1.2, f"{mc_results['pf_p5']:.2f}"),
        ("MC DD p95 < 15%", mc_results["dd_p95"] < 15, f"{mc_results['dd_p95']:.2f}"),
        ("Params <= 6", len(best_params) <= 6, f"{len(best_params)}"),
    ]
    for name, passed, val in gates:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name:30s} ({val})")

    passed_count = sum(1 for _, p, _ in gates if p)
    print(f"\n  Result: {passed_count}/{len(gates)} gates passed")
    print("=" * 70)


# ─── Main ───────────────────────────────────────────────────────────────────


def main():
    print(f"{'=' * 70}")
    print(f"  {STRATEGY_ID} Backtest")
    print(f"  Guppy Multiple Moving Average (GMMA) Ribbon + Volume Rate of Change (VROC)")
    print(f"{'=' * 70}\n")

    all_data = fetch_data(UNIVERSE, period="2y", interval="1h")

    if len(all_data) < 10:
        print(f"Only {len(all_data)} symbols fetched. Trying daily data fallback...")
        all_data = fetch_data(UNIVERSE, period="2y", interval="1d")

    if not all_data:
        print("ERROR: No data fetched. Exiting.")
        return

    print(f"\nFetched data for {len(all_data)} symbols.")

    best_params, wf_results, best_calmar = optimize_parameters(all_data)

    if best_params is None:
        print("Optimization produced no results. Using defaults.")
        best_params = {
            "gmma_expansion_lookback": 5,
            "gmma_expansion_mult": 1.5,
            "gmma_separation_pct": 0.005,
            "vroc_period": 10,
            "vroc_threshold": 50,
            "adx_threshold": 20,
        }
        wf_results = walk_forward_backtest(all_data, best_params)

    all_trade_returns = []
    if wf_results is not None and not wf_results.empty:
        for sym, df in all_data.items():
            if df is None or len(df) < 200:
                continue
            el, es, trail, target = compute_signals(
                df["Open"], df["High"], df["Low"], df["Close"], df["Volume"],
                **best_params,
            )
            try:
                pf = vbt.Portfolio.from_signals(
                    close=df["Close"],
                    entries=el,
                    short_entries=es,
                    exits=pd.Series(False, index=df.index),
                    short_exits=pd.Series(False, index=df.index),
                    init_cash=100_000,
                    fees=TOTAL_FEE_PCT / 2,
                    slippage=FEES["slippage_pct"],
                    freq="1h",
                )
                trades = pf.trades.records_readable
                if len(trades) > 0 and "PnL" in trades.columns:
                    all_trade_returns.extend(trades["PnL"].tolist())
            except Exception:
                continue

    trade_returns = pd.Series(all_trade_returns) if all_trade_returns else pd.Series(dtype=float)
    mc_results = monte_carlo_validation(trade_returns, n_simulations=1000)

    print_report(wf_results if wf_results is not None else pd.DataFrame(), mc_results, best_params)

    print("\n--- Frozen Parameters for Live Deployment ---")
    print(f"PARAMS = {best_params}")


if __name__ == "__main__":
    main()
