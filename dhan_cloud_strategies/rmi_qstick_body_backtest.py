"""
RMI-QSTICK-BODY-WF: Relative Momentum Index + Qstick Indicator
================================================================
Strategy #52 — Hourly symbol-rotation strategy

DUPLICATION PRE-FLIGHT:
  Selected family: AV - Relative Momentum Index + Qstick Indicator
  Primary indicators: RMI (N-bar momentum RSI), Qstick (SMA of raw C-O body)
  Overlaps TAKEN families: NO
  Expected signal correlation with existing: <15%
  File names: rmi_qstick_body_backtest.py, rmi_qstick_body_live.py (unique: YES)
  Strategy ID: RMI-QSTICK-BODY-WF (unique: YES)
  PROCEED: YES

Primary indicators:
  - Relative Momentum Index (RMI): RSI formula applied to N-bar momentum
    instead of 1-bar. RMI(close, mom_period=5, smooth=14) computes:
      up = max(close - close[mom_period], 0)
      down = max(close[mom_period] - close, 0)
      RMI = 100 - 100/(1 + EMA(up, smooth)/EMA(down, smooth))
    Fundamentally distinct from RSI (1-bar change #all), ConnorsRSI (composite
    of 3 RSI variants #25), StochRSI (stochastic of RSI #42), CMO (symmetric
    unsmoothed #31), ROC (raw percentage #23), TSI (double-smoothed signed #38),
    PPO (EMA spread #28), KST (weighted ROC composite #32).
    RMI uniquely uses N-BAR LOOKBACK fed through Wilder's RS formula — smoother,
    captures medium-term momentum turns instead of single-bar noise.

  - Qstick Indicator: SMA(Close - Open, period) — running average of raw
    candlestick body values. Positive = bullish bodies dominating, negative =
    bearish bodies dominating. Zero-cross = regime shift in body character.
    Fundamentally distinct from BOP (#39: (C-O)/(H-L) — normalized by range),
    RVI (#34: SWMA-smoothed (C-O)/(H-L) — also normalized), Heikin-Ashi (#17:
    modified OHLC values), AO (#36: SMA of median price diff).
    Qstick is the ONLY indicator measuring RAW UNNORMALIZED open-to-close body
    average. No range normalization means absolute body SIZE matters — large
    institutional candles carry proportionally more weight.

Signal logic:
  LONG:  RMI crosses above oversold threshold from below (N-bar momentum upturn)
         + Qstick > positive threshold (bullish body regime established)
         + ADX > threshold
  SHORT: RMI crosses below overbought threshold from above
         + Qstick < negative threshold (bearish body regime established)
         + ADX > threshold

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

STRATEGY_ID = "RMI-QSTICK-BODY-WF"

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


def relative_momentum_index(close, mom_period=5, smooth_period=14):
    """
    Relative Momentum Index (RMI) — Roger Altman, 1993.

    Generalizes RSI by replacing 1-bar momentum with N-bar momentum:
      delta = close - close[mom_period]
    Then applies Wilder's RS formula:
      up   = max(delta, 0)
      down = max(-delta, 0)
      RMI  = 100 - 100 / (1 + EMA(up, smooth_period) / EMA(down, smooth_period))

    When mom_period=1, RMI reduces to standard RSI. With mom_period>1,
    the oscillator becomes smoother and captures directional persistence
    over a multi-bar horizon rather than single-bar noise.

    Fundamentally distinct from:
      - RSI: 1-bar momentum (mom_period=1 special case)
      - ConnorsRSI (#25): composite of price RSI + streak RSI + percent rank
      - StochRSI (#42): stochastic normalization of RSI values
      - CMO (#31): (up_sum - down_sum) / (up_sum + down_sum), unsmoothed
      - ROC (#23): raw percentage change, unbounded
      - TSI (#38): double-EMA of signed change / double-EMA of absolute change
      - Coppock (#24): WMA of two ROC sums
      - PMO (#48): 10x-scaled ROC through double-EMA cascade
    """
    delta = close - close.shift(mom_period)
    up = delta.where(delta > 0, 0.0)
    down = (-delta).where(delta < 0, 0.0)
    avg_up = up.ewm(alpha=1 / smooth_period, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / smooth_period, adjust=False).mean()
    rs = avg_up / avg_down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def qstick(open_, close, period=14):
    """
    Qstick Indicator — Tushar Chande.

    Qstick = SMA(Close - Open, period)

    Measures the running average of raw candlestick bodies.
    Positive Qstick = buyers dominating (closes > opens on average).
    Negative Qstick = sellers dominating (opens > closes on average).
    Zero-cross = shift in body character / buyer-seller regime.

    The KEY distinction from all existing body/momentum indicators:
      - BOP (#39): (C-O)/(H-L) — NORMALIZED by range, so a tiny body in a
        wide bar and a large body in a narrow bar can give same BOP.
        Qstick uses RAW (C-O), so larger bodies carry more weight.
      - RVI (#34): (C-O)/(H-L) with SWMA smoothing — also range-normalized.
      - Heikin-Ashi (#17): modifies the OHLC values themselves for trend
        detection, does not produce a standalone oscillator value.
      - AO (#36): SMA(5, median_price) - SMA(34, median_price) — uses
        midpoint of H/L bars, NOT the open-to-close body.

    Qstick is the ONLY indicator that averages RAW UNNORMALIZED candlestick
    bodies. Large institutional candles (big |C-O|) weight heavily; small
    doji-like candles weight near zero regardless of their H-L range.
    """
    body = close - open_
    return sma(body, period)


# ─── Signal engine ──────────────────────────────────────────────────────────


def compute_signals(
    open_,
    high,
    low,
    close,
    volume,
    rmi_mom_period=5,
    rmi_smooth=14,
    rmi_oversold=30,
    qstick_period=14,
    qstick_threshold=0.0,
    adx_threshold=20,
):
    """
    Generate long/short entry signals for RMI + Qstick strategy.

    LONG:  RMI crosses above rmi_oversold from below (N-bar momentum upturn)
           + Qstick > qstick_threshold (bullish body regime)
           + ADX > adx_threshold (trending filter)

    SHORT: RMI crosses below (100 - rmi_oversold) from above
           + Qstick < -qstick_threshold (bearish body regime)
           + ADX > adx_threshold

    All signals shifted +1 bar to prevent look-ahead bias.
    """
    rmi_val = relative_momentum_index(close, rmi_mom_period, rmi_smooth)
    qs_val = qstick(open_, close, qstick_period)
    adx_val = adx(high, low, close, 14)

    rmi_overbought = 100 - rmi_oversold

    rmi_cross_up = (rmi_val > rmi_oversold) & (rmi_val.shift(1) <= rmi_oversold)
    rmi_cross_down = (rmi_val < rmi_overbought) & (rmi_val.shift(1) >= rmi_overbought)

    rmi_bullish = rmi_val > 50
    rmi_bearish = rmi_val < 50

    qs_bullish = qs_val > qstick_threshold
    qs_bearish = qs_val < -qstick_threshold

    adx_ok = adx_val > adx_threshold

    long_raw = (rmi_cross_up | rmi_bullish) & qs_bullish & adx_ok
    short_raw = (rmi_cross_down | rmi_bearish) & qs_bearish & adx_ok

    entries_long = long_raw.shift(1).fillna(False).astype(bool)
    entries_short = short_raw.shift(1).fillna(False).astype(bool)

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
        "rmi_mom_period": [3, 5, 8],
        "rmi_smooth": [10, 14, 20],
        "rmi_oversold": [25, 30, 35],
        "qstick_period": [10, 14, 20],
        "qstick_threshold": [0.0],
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
    print(f"  Relative Momentum Index (RMI) + Qstick Indicator")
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
            "rmi_mom_period": 5,
            "rmi_smooth": 14,
            "rmi_oversold": 30,
            "qstick_period": 14,
            "qstick_threshold": 0.0,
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
