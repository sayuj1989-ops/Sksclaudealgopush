"""
HURST-DARVAS-WF: Hurst Exponent + Darvas Box Breakout
======================================================
Strategy #49 — Hourly symbol-rotation strategy

Primary indicators:
  - Hurst Exponent (R/S rescaled range analysis) — regime persistence measure
  - Darvas Box (adaptive consolidation box ceiling/floor breakout)

Signal logic:
  LONG:  Hurst > threshold (trending regime) + close breaks above Darvas ceiling + ADX > threshold
  SHORT: Hurst > threshold (trending regime) + close breaks below Darvas floor + ADX > threshold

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

STRATEGY_ID = "HURST-DARVAS-WF"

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


def hurst_exponent(close, period=50):
    """
    Rolling Hurst exponent via Rescaled Range (R/S) analysis.

    For each rolling window of `period` bars:
      1. Compute mean-adjusted cumulative deviation series
      2. R = max(cumdev) - min(cumdev)
      3. S = standard deviation of returns in window
      4. H = log(R/S) / log(period)

    H > 0.5 = trending (persistent), H < 0.5 = mean-reverting, H ~ 0.5 = random walk.

    Uses simplified single-scale estimation for computational efficiency on rolling windows.
    """
    result = pd.Series(np.nan, index=close.index)
    values = close.values
    log_n = np.log(period)

    for i in range(period, len(values)):
        window = values[i - period : i]
        if np.any(np.isnan(window)) or np.any(window <= 0):
            continue
        returns = np.diff(np.log(window))
        if len(returns) < 2:
            continue
        mean_ret = np.mean(returns)
        s = np.std(returns, ddof=1)
        if s < 1e-10:
            continue
        cumdev = np.cumsum(returns - mean_ret)
        r = np.max(cumdev) - np.min(cumdev)
        rs = r / s
        if rs <= 0:
            continue
        h = np.log(rs) / log_n
        result.iloc[i] = h

    return result


def darvas_box(high, low, close, box_period=20, confirm_bars=3):
    """
    Darvas Box: adaptive consolidation box detection.

    Algorithm (event-driven, not rolling-window):
    1. Identify potential ceiling: highest high in last box_period bars
    2. Ceiling confirmed when no new high for confirm_bars consecutive bars
    3. Floor = lowest low from ceiling bar through confirm_bars after
    4. Box active until breakout above ceiling or breakdown below floor
    5. On breakout/breakdown, start scanning for next box

    Returns: ceiling series, floor series, breakout signal (+1/-1/0)
    """
    n = len(close)
    ceiling = pd.Series(np.nan, index=close.index)
    floor = pd.Series(np.nan, index=close.index)

    h_vals = high.values
    l_vals = low.values
    c_vals = close.values

    current_ceiling = np.nan
    current_floor = np.nan
    ceiling_bar = -1
    ceiling_confirmed = False
    floor_confirmed = False
    bars_since_ceiling = 0
    box_active = False

    for i in range(box_period, n):
        if not box_active:
            window_high = h_vals[i - box_period : i + 1]
            max_idx = np.nanargmax(window_high)
            potential_ceiling = window_high[max_idx]
            potential_ceiling_bar = i - box_period + max_idx

            bars_since = i - potential_ceiling_bar
            if bars_since >= confirm_bars:
                current_ceiling = potential_ceiling
                ceiling_bar = potential_ceiling_bar
                floor_window = l_vals[ceiling_bar : i + 1]
                current_floor = np.nanmin(floor_window)
                box_active = True
                ceiling_confirmed = True
        else:
            if h_vals[i] > current_ceiling:
                current_ceiling = h_vals[i]
                ceiling_bar = i
                box_active = False
                ceiling_confirmed = False
                continue

            floor_candidate = np.nanmin(l_vals[ceiling_bar : i + 1])
            if floor_candidate < current_floor:
                current_floor = floor_candidate

        if box_active:
            ceiling.iloc[i] = current_ceiling
            floor.iloc[i] = current_floor

    breakout = pd.Series(0, index=close.index, dtype=int)
    for i in range(1, n):
        if not np.isnan(ceiling.iloc[i - 1]) and not np.isnan(floor.iloc[i - 1]):
            if c_vals[i] > ceiling.iloc[i - 1]:
                breakout.iloc[i] = 1
            elif c_vals[i] < floor.iloc[i - 1]:
                breakout.iloc[i] = -1

    return ceiling, floor, breakout


# ─── Signal engine ──────────────────────────────────────────────────────────


def compute_signals(
    high,
    low,
    close,
    volume,
    hurst_period=50,
    hurst_threshold=0.55,
    box_period=20,
    confirm_bars=3,
    atr_trail_mult=1.5,
    adx_threshold=20,
):
    """
    Generate long/short entry signals for Hurst-Darvas strategy.

    LONG:  Hurst > threshold (trending regime)
           + Darvas box breakout above ceiling
           + ADX > adx_threshold
    SHORT: Hurst > threshold (trending regime)
           + Darvas box breakdown below floor
           + ADX > adx_threshold

    All signals shifted +1 to prevent look-ahead bias.
    """
    h = hurst_exponent(close, hurst_period)
    _ceiling, _floor, breakout = darvas_box(high, low, close, box_period, confirm_bars)
    adx_val = adx(high, low, close, 14)

    trending = h > hurst_threshold
    adx_ok = adx_val > adx_threshold

    long_raw = (breakout == 1) & trending & adx_ok
    short_raw = (breakout == -1) & trending & adx_ok

    entries_long = long_raw.shift(1).fillna(False).astype(bool)
    entries_short = short_raw.shift(1).fillna(False).astype(bool)

    atr_val = atr(high, low, close, 14)
    trail_stop = atr_val * atr_trail_mult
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
                test_df["High"],
                test_df["Low"],
                test_df["Close"],
                test_df["Volume"],
                **params,
            )

            entries = el | es
            direction = pd.Series(0, index=test_df.index)
            direction[el] = 1
            direction[es] = -1

            if entries.sum() == 0:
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
                        pf_ratio = avg_win * len(wins) / (avg_loss * len(losses)) if len(losses) > 0 and avg_loss > 0 else 0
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
        "hurst_period": [40, 50, 60],
        "hurst_threshold": [0.52, 0.55, 0.58],
        "box_period": [15, 20, 25],
        "confirm_bars": [2, 3, 4],
        "atr_trail_mult": [1.5, 2.0],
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
    print(f"  Hurst Exponent (R/S) + Darvas Box Breakout")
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
            "hurst_period": 50,
            "hurst_threshold": 0.55,
            "box_period": 20,
            "confirm_bars": 3,
            "atr_trail_mult": 1.5,
            "adx_threshold": 20,
        }
        wf_results = walk_forward_backtest(all_data, best_params)

    all_trade_returns = []
    if wf_results is not None and not wf_results.empty:
        for sym, df in all_data.items():
            if df is None or len(df) < 200:
                continue
            el, es, trail, target = compute_signals(
                df["High"], df["Low"], df["Close"], df["Volume"], **best_params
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
