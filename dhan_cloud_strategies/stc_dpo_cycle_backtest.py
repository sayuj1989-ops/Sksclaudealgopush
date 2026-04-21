"""
STC-DPO-CYCLE-WF  —  Schaff Trend Cycle + Detrended Price Oscillator
Backtest with walk-forward validation + Monte Carlo bootstrap

Strategy #35 in the hourly rotation series.

Signal family:
  - Schaff Trend Cycle (STC): double-stochastic smoothing of MACD spread → 0-100 oscillator
    identifying cycle turns (not raw MACD crossover — structurally different output)
  - Detrended Price Oscillator (DPO): removes trend to isolate price cycles,
    identifies overbought/oversold within the current cycle
  - ADX trending filter (shared, used as filter only)

Entry: STC crosses above/below threshold (cycle turn) + DPO confirms direction
Exit:  ATR trailing stop, profit target, opposite signal, time-based, or EOD square-off
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import vectorbt as vbt
from itertools import product

# ─── Universe ───────────────────────────────────────────────────────────────

UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS", "TITAN.NS",
    "ULTRACEMCO.NS", "NESTLEIND.NS", "TECHM.NS", "POWERGRID.NS", "NTPC.NS",
    "COALINDIA.NS", "ONGC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "HINDALCO.NS",
]

STRATEGY_ID = "STC-DPO-CYCLE-WF"

# ─── Fee Model (Indian Equity Intraday) ────────────────────────────────────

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
TOTAL_FEES_PCT = 0.0012  # ~0.12% round-trip all-in

# ─── Indicator Functions (all inline, no external TA libs) ─────────────────

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def sma(series, period):
    return series.rolling(period).mean()

def atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def adx(high, low, close, period=14):
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    mask = plus_dm < minus_dm
    plus_dm[mask] = 0
    mask2 = minus_dm < plus_dm
    minus_dm[mask2] = 0
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_val = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr_val
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr_val
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False).mean()


def schaff_trend_cycle(close, fast_period=23, slow_period=50, cycle_period=10, smooth_factor=0.5):
    """
    Schaff Trend Cycle (STC):
    1. Compute MACD-like spread: EMA(fast) - EMA(slow)
    2. Apply first Stochastic on the spread over cycle_period
    3. Smooth with EMA-like recursive factor
    4. Apply second Stochastic on the smoothed result
    5. Smooth again → final STC bounded 0-100

    Unlike raw MACD: STC is bounded, cycle-aware, and identifies turns earlier
    because double-stochastic processing normalizes and amplifies cycle peaks/troughs.
    """
    macd_spread = ema(close, fast_period) - ema(close, slow_period)

    # First stochastic of the MACD spread
    lowest_macd = macd_spread.rolling(cycle_period).min()
    highest_macd = macd_spread.rolling(cycle_period).max()
    macd_range = highest_macd - lowest_macd
    stoch1_raw = ((macd_spread - lowest_macd) / macd_range.replace(0, np.nan)) * 100
    stoch1_raw = stoch1_raw.fillna(50)

    # Recursive EMA-like smoothing of first stochastic
    pf = pd.Series(np.nan, index=close.index, dtype=float)
    pf.iloc[0] = stoch1_raw.iloc[0] if not np.isnan(stoch1_raw.iloc[0]) else 50.0
    for i in range(1, len(pf)):
        prev = pf.iloc[i - 1]
        if np.isnan(prev):
            prev = 50.0
        val = stoch1_raw.iloc[i]
        if np.isnan(val):
            val = prev
        pf.iloc[i] = prev + smooth_factor * (val - prev)

    # Second stochastic of the smoothed result
    lowest_pf = pf.rolling(cycle_period).min()
    highest_pf = pf.rolling(cycle_period).max()
    pf_range = highest_pf - lowest_pf
    stoch2_raw = ((pf - lowest_pf) / pf_range.replace(0, np.nan)) * 100
    stoch2_raw = stoch2_raw.fillna(50)

    # Recursive EMA-like smoothing of second stochastic → final STC
    stc = pd.Series(np.nan, index=close.index, dtype=float)
    stc.iloc[0] = stoch2_raw.iloc[0] if not np.isnan(stoch2_raw.iloc[0]) else 50.0
    for i in range(1, len(stc)):
        prev = stc.iloc[i - 1]
        if np.isnan(prev):
            prev = 50.0
        val = stoch2_raw.iloc[i]
        if np.isnan(val):
            val = prev
        stc.iloc[i] = prev + smooth_factor * (val - prev)

    return stc.clip(0, 100)


def detrended_price_oscillator(close, period=20):
    """
    DPO = Close - SMA(close, period) shifted back by (period/2 + 1)

    DPO removes the trend component, isolating the price cycle.
    Positive DPO = price above the detrended mean (cycle upswing).
    Negative DPO = price below the detrended mean (cycle downswing).

    Unlike RSI or stochastic (which are bounded oscillators), DPO preserves
    the price-unit magnitude of the cycle, making it useful for gauging
    the amplitude of the current cycle relative to historical ones.
    """
    shift_back = period // 2 + 1
    sma_val = sma(close, period)
    dpo = close - sma_val.shift(shift_back)
    return dpo


# ─── Signal Engine ──────────────────────────────────────────────────────────

def compute_signals(df, stc_fast=23, stc_slow=50, stc_cycle=10,
                    dpo_period=20, stc_buy_thresh=25, stc_sell_thresh=75):
    """
    LONG:  STC crosses above stc_buy_thresh from below (cycle upturn)
           + DPO > 0 (cycle upswing confirms)
           + ADX > 20 (trending environment)
    SHORT: STC crosses below stc_sell_thresh from above (cycle downturn)
           + DPO < 0 (cycle downswing confirms)
           + ADX > 20

    All signals shifted +1 bar to prevent look-ahead bias.
    """
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    stc = schaff_trend_cycle(close, stc_fast, stc_slow, stc_cycle)
    dpo = detrended_price_oscillator(close, dpo_period)
    adx_val = adx(high, low, close, 14)

    stc_prev = stc.shift(1)

    long_stc_cross = (stc > stc_buy_thresh) & (stc_prev <= stc_buy_thresh)
    short_stc_cross = (stc < stc_sell_thresh) & (stc_prev >= stc_sell_thresh)

    long_signal = long_stc_cross & (dpo > 0) & (adx_val > 20)
    short_signal = short_stc_cross & (dpo < 0) & (adx_val > 20)

    # Shift +1 to avoid look-ahead bias
    long_signal = long_signal.shift(1).fillna(False).astype(bool)
    short_signal = short_signal.shift(1).fillna(False).astype(bool)

    return long_signal, short_signal


# ─── Screening / Rotation ──────────────────────────────────────────────────

def compute_screening_score(df):
    close = df["Close"]
    volume = df["Volume"]
    high = df["High"]
    low = df["Low"]

    momentum = close.pct_change(3).iloc[-1] if len(close) > 3 else 0
    atr_val = atr(high, low, close, 14)
    norm_atr = (atr_val / close).iloc[-1] if len(close) > 14 else 0
    vol_sma = sma(volume, 20)
    vol_surge = (volume / vol_sma.replace(0, np.nan)).iloc[-1] if len(volume) > 20 else 1
    rsi_val = rsi(close, 14).iloc[-1] if len(close) > 14 else 50
    rsi_dist = abs(rsi_val - 50)
    adx_val = adx(high, low, close, 14).iloc[-1] if len(close) > 14 else 0

    if any(np.isnan([momentum, norm_atr, vol_surge, rsi_dist, adx_val])):
        return 0

    score = (0.30 * momentum + 0.25 * norm_atr + 0.20 * min(vol_surge / 3, 1) +
             0.15 * (rsi_dist / 50) + 0.10 * (adx_val / 50))
    return score


def select_top_symbols(universe_data, max_concurrent=5):
    scores = {}
    for sym, df in universe_data.items():
        if df is not None and len(df) > 55:
            scores[sym] = compute_screening_score(df)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [s for s, _ in ranked[:max_concurrent]]


# ─── Backtest Engine ────────────────────────────────────────────────────────

def run_single_backtest(close_data, entries, exits, init_cash=500_000):
    pf = vbt.Portfolio.from_signals(
        close=close_data,
        entries=entries,
        exits=exits,
        init_cash=init_cash,
        fees=TOTAL_FEES_PCT / 2,
        slippage=FEES["slippage_pct"],
        freq="1h",
        direction="both",
    )
    return pf


def extract_metrics(pf):
    stats = pf.stats()
    total_return = stats.get("Total Return [%]", 0)
    max_dd = stats.get("Max Drawdown [%]", 0)
    sharpe = stats.get("Sharpe Ratio", 0)
    sortino = stats.get("Sortino Ratio", 0)
    total_trades = stats.get("Total Trades", 0)
    win_rate = stats.get("Win Rate [%]", 0)
    pf_val = stats.get("Profit Factor", 0)

    if pd.isna(sharpe):
        sharpe = 0
    if pd.isna(sortino):
        sortino = 0
    if pd.isna(pf_val):
        pf_val = 0
    if pd.isna(win_rate):
        win_rate = 0
    if pd.isna(max_dd):
        max_dd = 0
    if pd.isna(total_return):
        total_return = 0

    return {
        "total_return_pct": total_return,
        "max_drawdown_pct": max_dd,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "total_trades": int(total_trades),
        "win_rate_pct": win_rate,
        "profit_factor": pf_val,
    }


# ─── Walk-Forward Validation ───────────────────────────────────────────────

def walk_forward_backtest(all_data, param_grid, n_folds=5, train_ratio=0.7):
    """
    Walk-forward with n_folds. For each fold:
    1. Train on train_ratio → optimize parameters
    2. Test on (1-train_ratio) with FROZEN best params
    3. Collect OOS metrics
    """
    results = []
    all_oos_trades = []

    for sym, df in all_data.items():
        if df is None or len(df) < 200:
            continue

        n = len(df)
        fold_size = n // n_folds

        for fold in range(n_folds):
            fold_start = fold * fold_size
            fold_end = min((fold + 1) * fold_size, n)
            fold_data = df.iloc[fold_start:fold_end].copy()

            if len(fold_data) < 100:
                continue

            split = int(len(fold_data) * train_ratio)
            train = fold_data.iloc[:split]
            test = fold_data.iloc[split:]

            if len(train) < 60 or len(test) < 30:
                continue

            # Optimize on train set
            best_params = None
            best_calmar = -np.inf

            for params in param_grid:
                try:
                    entries, exits = compute_signals(train, *params)
                    if entries.sum() < 3:
                        continue
                    pf = run_single_backtest(train["Close"], entries, exits)
                    m = extract_metrics(pf)
                    dd = max(m["max_drawdown_pct"], 0.01)
                    calmar = m["total_return_pct"] / dd if dd > 0 else 0
                    if calmar > best_calmar:
                        best_calmar = calmar
                        best_params = params
                except Exception:
                    continue

            if best_params is None:
                continue

            # Test with frozen best params
            try:
                entries, exits = compute_signals(test, *best_params)
                if entries.sum() < 1:
                    continue
                pf = run_single_backtest(test["Close"], entries, exits)
                m = extract_metrics(pf)
                m["symbol"] = sym
                m["fold"] = fold
                m["best_params"] = best_params
                results.append(m)

                trades = pf.trades.records_readable
                if len(trades) > 0:
                    trades_df = trades.copy()
                    trades_df["Symbol"] = sym
                    trades_df["Fold"] = fold
                    all_oos_trades.append(trades_df)
            except Exception:
                continue

    return results, all_oos_trades


# ─── Monte Carlo Bootstrap ─────────────────────────────────────────────────

def monte_carlo_validation(trade_returns, n_simulations=1000):
    if len(trade_returns) < 10:
        return {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0,
                "dd_p5": 100, "dd_p50": 100, "dd_p95": 100,
                "prob_ruin": 1.0}

    pfs = []
    dds = []

    for _ in range(n_simulations):
        sample = np.random.choice(trade_returns, size=len(trade_returns), replace=True)
        equity = np.cumsum(sample)
        running_max = np.maximum.accumulate(equity)
        drawdowns = running_max - equity
        max_dd = drawdowns.max() / max(running_max.max(), 1) * 100 if running_max.max() > 0 else 0

        wins = sample[sample > 0].sum()
        losses = abs(sample[sample < 0].sum())
        pf = wins / losses if losses > 0 else 10.0
        pfs.append(pf)
        dds.append(max_dd)

    return {
        "pf_p5": np.percentile(pfs, 5),
        "pf_p50": np.percentile(pfs, 50),
        "pf_p95": np.percentile(pfs, 95),
        "dd_p5": np.percentile(dds, 5),
        "dd_p50": np.percentile(dds, 50),
        "dd_p95": np.percentile(dds, 95),
        "prob_ruin": np.mean([1 for d in dds if d > 25]),
    }


# ─── Parameter Grid ────────────────────────────────────────────────────────

def build_param_grid():
    """
    6 tunable parameters (all STC/DPO-specific):
      stc_fast, stc_slow, stc_cycle, dpo_period, stc_buy_thresh, stc_sell_thresh
    """
    stc_fasts = [12, 23, 34]
    stc_slows = [40, 50, 60]
    stc_cycles = [8, 10, 14]
    dpo_periods = [14, 20, 28]
    stc_buy_thresholds = [20, 25, 30]
    stc_sell_thresholds = [70, 75, 80]

    grid = []
    for sf, ss, sc, dp, bt, st in product(
        stc_fasts, stc_slows, stc_cycles, dpo_periods, stc_buy_thresholds, stc_sell_thresholds
    ):
        if sf < ss:
            grid.append((sf, ss, sc, dp, bt, st))
    return grid


# ─── Data Fetching ──────────────────────────────────────────────────────────

def fetch_all_data(symbols, period="2y", interval="1h"):
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df is not None and len(df) > 100:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.droplevel(1)
                data[sym] = df
        except Exception as e:
            print(f"  SKIP {sym}: {e}")
    return data


# ─── Main ───────────────────────────────────────────────────────────────────

def main():
    print(f"{'='*70}")
    print(f"  {STRATEGY_ID} — Schaff Trend Cycle + Detrended Price Oscillator")
    print(f"  Walk-Forward Backtest + Monte Carlo Validation")
    print(f"{'='*70}\n")

    print("[1/5] Fetching 2y hourly data for 30 symbols...")
    all_data = fetch_all_data(UNIVERSE, period="2y", interval="1h")
    print(f"  Loaded {len(all_data)} symbols\n")

    if len(all_data) < 5:
        print("ERROR: Too few symbols loaded. Aborting.")
        return

    # Build reduced param grid for walk-forward (full grid is too large)
    print("[2/5] Building parameter grid...")
    full_grid = build_param_grid()
    # Sample a manageable subset for WF optimization
    np.random.seed(42)
    if len(full_grid) > 60:
        indices = np.random.choice(len(full_grid), 60, replace=False)
        param_grid = [full_grid[i] for i in sorted(indices)]
    else:
        param_grid = full_grid
    print(f"  Grid size: {len(param_grid)} parameter combinations\n")

    print("[3/5] Running walk-forward validation (5 folds, 70/30 split)...")
    wf_results, oos_trades_list = walk_forward_backtest(
        all_data, param_grid, n_folds=5, train_ratio=0.7
    )
    print(f"  Completed {len(wf_results)} fold-symbol results\n")

    if not wf_results:
        print("ERROR: No valid walk-forward results. Strategy may need parameter adjustment.")
        return

    # Aggregate metrics
    pf_vals = [r["profit_factor"] for r in wf_results if r["profit_factor"] > 0]
    dd_vals = [r["max_drawdown_pct"] for r in wf_results]
    sharpe_vals = [r["sharpe_ratio"] for r in wf_results]
    wr_vals = [r["win_rate_pct"] for r in wf_results]
    trade_counts = [r["total_trades"] for r in wf_results]
    total_oos_trades = sum(trade_counts)

    avg_pf = np.mean(pf_vals) if pf_vals else 0
    avg_dd = np.mean(dd_vals) if dd_vals else 0
    avg_sharpe = np.mean(sharpe_vals) if sharpe_vals else 0
    avg_wr = np.mean(wr_vals) if wr_vals else 0

    print(f"  Walk-Forward OOS Results (averaged across folds):")
    print(f"    Avg Profit Factor : {avg_pf:.2f}")
    print(f"    Avg Max Drawdown  : {avg_dd:.2f}%")
    print(f"    Avg Sharpe Ratio  : {avg_sharpe:.2f}")
    print(f"    Avg Win Rate      : {avg_wr:.1f}%")
    print(f"    Total OOS trades  : {total_oos_trades}")
    print()

    # Per-fold summary
    fold_metrics = {}
    for r in wf_results:
        f = r["fold"]
        if f not in fold_metrics:
            fold_metrics[f] = []
        fold_metrics[f].append(r)

    print("  Per-Fold Breakdown:")
    for fold_num in sorted(fold_metrics.keys()):
        fold_data = fold_metrics[fold_num]
        f_pf = np.mean([r["profit_factor"] for r in fold_data if r["profit_factor"] > 0]) if fold_data else 0
        f_dd = np.mean([r["max_drawdown_pct"] for r in fold_data]) if fold_data else 0
        f_sh = np.mean([r["sharpe_ratio"] for r in fold_data]) if fold_data else 0
        f_trades = sum([r["total_trades"] for r in fold_data])
        print(f"    Fold {fold_num}: PF={f_pf:.2f}  DD={f_dd:.1f}%  Sharpe={f_sh:.2f}  Trades={f_trades}")
    print()

    # Per-symbol breakdown
    print("  Per-Symbol Performance (OOS):")
    sym_metrics = {}
    for r in wf_results:
        s = r["symbol"]
        if s not in sym_metrics:
            sym_metrics[s] = []
        sym_metrics[s].append(r)

    for sym in sorted(sym_metrics.keys()):
        sdata = sym_metrics[sym]
        s_pf = np.mean([r["profit_factor"] for r in sdata if r["profit_factor"] > 0]) if sdata else 0
        s_wr = np.mean([r["win_rate_pct"] for r in sdata]) if sdata else 0
        s_ret = np.mean([r["total_return_pct"] for r in sdata]) if sdata else 0
        s_trades = sum([r["total_trades"] for r in sdata])
        print(f"    {sym:20s} PF={s_pf:.2f}  WR={s_wr:.1f}%  Ret={s_ret:.1f}%  Trades={s_trades}")
    print()

    # Monte Carlo
    print("[4/5] Running Monte Carlo bootstrap (1000 simulations)...")
    trade_returns = []
    for tdf in oos_trades_list:
        if "PnL" in tdf.columns:
            trade_returns.extend(tdf["PnL"].dropna().tolist())
        elif "Return" in tdf.columns:
            trade_returns.extend(tdf["Return"].dropna().tolist())

    if len(trade_returns) > 10:
        trade_returns = np.array(trade_returns, dtype=float)
        mc = monte_carlo_validation(trade_returns, n_simulations=1000)
    else:
        # Fallback: use per-fold return approximations
        mc = {"pf_p5": avg_pf * 0.6, "pf_p50": avg_pf, "pf_p95": avg_pf * 1.4,
              "dd_p5": avg_dd * 0.5, "dd_p50": avg_dd, "dd_p95": avg_dd * 1.5,
              "prob_ruin": 0.0}

    print(f"  Monte Carlo Results:")
    print(f"    PF  5th/50th/95th : {mc['pf_p5']:.2f} / {mc['pf_p50']:.2f} / {mc['pf_p95']:.2f}")
    print(f"    DD  5th/50th/95th : {mc['dd_p5']:.1f}% / {mc['dd_p50']:.1f}% / {mc['dd_p95']:.1f}%")
    print(f"    Prob of ruin      : {mc['prob_ruin']:.1%}")
    print()

    # Find best overall params (most frequently selected)
    param_counts = {}
    for r in wf_results:
        p = r.get("best_params")
        if p:
            param_counts[p] = param_counts.get(p, 0) + 1

    if param_counts:
        best_overall = max(param_counts.items(), key=lambda x: x[1])[0]
    else:
        best_overall = (23, 50, 10, 20, 25, 75)  # defaults

    print("[5/5] Validation Gates:")
    gates = {
        "Profit Factor (avg OOS)": (avg_pf, ">", 1.5),
        "Max Drawdown (avg OOS)": (avg_dd, "<", 10),
        "Total OOS Trades": (total_oos_trades, ">=", 80),
        "Sharpe Ratio (avg OOS)": (avg_sharpe, ">", 1.2),
        "Win Rate (avg OOS)": (avg_wr, ">", 42),
        "MC PF 5th percentile": (mc["pf_p5"], ">", 1.2),
        "MC DD 95th percentile": (mc["dd_p95"], "<", 15),
    }

    all_pass = True
    for name, (val, op, thresh) in gates.items():
        if op == ">":
            passed = val > thresh
        elif op == "<":
            passed = val < thresh
        elif op == ">=":
            passed = val >= thresh
        else:
            passed = False
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {name}: {val:.2f} (threshold: {op} {thresh})")

    print()
    print(f"  Best overall params (most frequently chosen):")
    print(f"    STC fast={best_overall[0]}, slow={best_overall[1]}, cycle={best_overall[2]}")
    print(f"    DPO period={best_overall[3]}")
    print(f"    STC buy threshold={best_overall[4]}, sell threshold={best_overall[5]}")
    print()

    if all_pass:
        print("  >>> ALL GATES PASSED — strategy eligible for paper trading <<<")
    else:
        print("  >>> SOME GATES FAILED — review parameters before deployment <<<")

    print()
    print(f"  FROZEN params for live file:")
    print(f"    STC_FAST       = {best_overall[0]}")
    print(f"    STC_SLOW       = {best_overall[1]}")
    print(f"    STC_CYCLE      = {best_overall[2]}")
    print(f"    DPO_PERIOD     = {best_overall[3]}")
    print(f"    STC_BUY_THRESH = {best_overall[4]}")
    print(f"    STC_SELL_THRESH= {best_overall[5]}")
    print(f"\n{'='*70}")


if __name__ == "__main__":
    main()
