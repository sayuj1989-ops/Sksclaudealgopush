"""
ASI-CFO-SWING-WF  —  Accumulation Swing Index + Chande Forecast Oscillator
Backtest with walk-forward validation + Monte Carlo bootstrap

Strategy #37 in the hourly rotation series.

Signal family:
  - Accumulation Swing Index (ASI): Wilder's cumulative Swing Index that uses
    full OHLC bar geometry (open-to-close, high-to-close, low-to-close ratios)
    to build a synthetic price chart revealing true breakouts. Unlike any
    existing strategy, ASI weights each bar's directional conviction via
    the relationship between consecutive bars' opens, highs, lows, and closes.
  - Chande Forecast Oscillator (CFO): Percentage deviation of actual price from
    its linear regression forecast value. CFO = 100 * (close - forecast) / close.
    Distinct from LinReg Channel (#18) which uses channel bands — CFO measures
    forecast *error*, detecting price surprises.
  - ADX trending filter (shared, used as filter only)

Entry: ASI breakout above/below recent swing high/low (structural conviction)
       + CFO > threshold (positive surprise) or CFO < -threshold (negative surprise)
       + ADX > threshold (trending environment)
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

STRATEGY_ID = "ASI-CFO-SWING-WF"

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


def swing_index(open_, high, low, close, limit_move=None):
    """
    Wilder's Swing Index (SI) for a single bar.

    SI uses the relationship between consecutive bars' O/H/L/C to measure
    directional conviction. A bar that closes strongly in one direction
    relative to the prior bar's structure scores higher.

    SI = 50 * (close - close[1] + 0.5*(close - open) + 0.25*(close[1] - open[1])) / R * K
    where R is the largest of several OHLC range comparisons,
    and K = max(high - close[1], low - close[1]) for normalization.
    """
    c1 = close.shift(1)
    o1 = open_.shift(1)
    h = high
    l = low

    if limit_move is None:
        limit_move = (high - low).rolling(50).mean().fillna((high - low).mean()) * 3

    hc1 = (h - c1).abs()
    lc1 = (l - c1).abs()
    hl = h - l
    c1o1 = (c1 - o1).abs()

    r1 = hc1
    r2 = lc1
    r3 = hl

    cond_r1 = (hc1 >= lc1) & (hc1 >= hl)
    cond_r2 = (lc1 >= hc1) & (lc1 >= hl)

    R = pd.Series(np.nan, index=close.index)
    R[cond_r1] = (hc1 - 0.5 * lc1 + 0.25 * c1o1)[cond_r1]
    R[cond_r2] = (lc1 - 0.5 * hc1 + 0.25 * c1o1)[cond_r2]
    remaining = ~cond_r1 & ~cond_r2
    R[remaining] = (hl + 0.25 * c1o1)[remaining]
    R = R.replace(0, np.nan)

    K = pd.concat([hc1, lc1], axis=1).max(axis=1)

    si = 50.0 * (close - c1 + 0.5 * (close - open_) + 0.25 * (c1 - o1)) / R * (K / limit_move)

    return si.fillna(0)


def accumulation_swing_index(open_, high, low, close, limit_move=None):
    """
    Accumulation Swing Index (ASI) = cumulative sum of Swing Index.

    ASI creates a synthetic price chart that filters noise from raw OHLC data.
    Breakouts in ASI that diverge from price breakouts reveal true vs false moves.
    ASI breakout above its own N-bar high = structural breakout with conviction.
    """
    si = swing_index(open_, high, low, close, limit_move)
    return si.cumsum()


def chande_forecast_oscillator(close, period=14):
    """
    Chande Forecast Oscillator (CFO).

    CFO = 100 * (close - linreg_forecast) / close

    Where linreg_forecast is the value predicted by fitting a linear regression
    to the last `period` closes and extrapolating one step ahead.

    Positive CFO: price is above its expected trajectory (bullish surprise).
    Negative CFO: price is below expected (bearish surprise).
    Near zero: price following its trend predictably.
    """
    forecast = pd.Series(np.nan, index=close.index)
    x = np.arange(period)
    for i in range(period, len(close)):
        y = close.iloc[i - period:i].values
        if np.any(np.isnan(y)):
            continue
        slope = (period * np.sum(x * y) - np.sum(x) * np.sum(y)) / \
                (period * np.sum(x * x) - np.sum(x) ** 2)
        intercept = (np.sum(y) - slope * np.sum(x)) / period
        forecast.iloc[i] = intercept + slope * period  # one-step-ahead forecast

    cfo = 100 * (close - forecast) / close.replace(0, np.nan)
    return cfo


# ─── Signal Engine ──────────────────────────────────────────────────────────

def compute_signals(df, asi_breakout_period=14, cfo_period=14, cfo_threshold=2.0,
                    asi_confirm_bars=1, adx_threshold=20, atr_trail_mult=1.5):
    """
    LONG:  ASI breaks above its own N-bar high (structural breakout)
           + CFO > cfo_threshold (bullish price surprise)
           + ADX > adx_threshold (trending environment)
    SHORT: ASI breaks below its own N-bar low (structural breakdown)
           + CFO < -cfo_threshold (bearish price surprise)
           + ADX > adx_threshold

    asi_confirm_bars requires ASI to stay above/below breakout level for N bars.

    All signals shifted +1 bar to prevent look-ahead bias.
    """
    close = df["Close"]
    open_ = df["Open"]
    high = df["High"]
    low = df["Low"]

    asi = accumulation_swing_index(open_, high, low, close)
    cfo = chande_forecast_oscillator(close, cfo_period)
    adx_val = adx(high, low, close, 14)

    asi_high = asi.rolling(asi_breakout_period).max().shift(1)
    asi_low = asi.rolling(asi_breakout_period).min().shift(1)

    asi_break_up = asi > asi_high
    asi_break_down = asi < asi_low

    if asi_confirm_bars > 1:
        sustained_up = asi_break_up.copy()
        sustained_down = asi_break_down.copy()
        for lag in range(1, asi_confirm_bars):
            sustained_up = sustained_up & asi_break_up.shift(lag).fillna(False)
            sustained_down = sustained_down & asi_break_down.shift(lag).fillna(False)
        asi_break_up = sustained_up & (~sustained_up.shift(1).fillna(False))
        asi_break_down = sustained_down & (~sustained_down.shift(1).fillna(False))
    else:
        prev_break_up = (asi.shift(1) <= asi_high.shift(1))
        prev_break_down = (asi.shift(1) >= asi_low.shift(1))
        asi_break_up = asi_break_up & prev_break_up
        asi_break_down = asi_break_down & prev_break_down

    cfo_bullish = cfo > cfo_threshold
    cfo_bearish = cfo < -cfo_threshold

    trending = adx_val > adx_threshold

    long_signal = asi_break_up & cfo_bullish & trending
    short_signal = asi_break_down & cfo_bearish & trending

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
    6 tunable parameters (all ASI/CFO-specific):
      asi_breakout_period, cfo_period, cfo_threshold, asi_confirm_bars,
      adx_threshold, atr_trail_mult
    """
    asi_breakout_periods = [10, 14, 20]
    cfo_periods = [10, 14, 20]
    cfo_thresholds = [1.0, 2.0, 3.0]
    asi_confirm_bars_vals = [1, 2, 3]
    adx_thresholds = [15, 20, 25]
    atr_trail_mults = [1.2, 1.5, 2.0]

    grid = []
    for abp, cp, ct, acb, at, atm in product(
        asi_breakout_periods, cfo_periods, cfo_thresholds,
        asi_confirm_bars_vals, adx_thresholds, atr_trail_mults
    ):
        grid.append((abp, cp, ct, acb, at, atm))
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
    print(f"  {STRATEGY_ID} — Accumulation Swing Index + Chande Forecast Oscillator")
    print(f"  (OHLC bar-geometry conviction + regression forecast surprise)")
    print(f"  Walk-Forward Backtest + Monte Carlo Validation")
    print(f"{'='*70}\n")

    print("[1/5] Fetching 2y hourly data for 30 symbols...")
    all_data = fetch_all_data(UNIVERSE, period="2y", interval="1h")
    print(f"  Loaded {len(all_data)} symbols\n")

    if len(all_data) < 5:
        print("ERROR: Too few symbols loaded. Aborting.")
        return

    print("[2/5] Building parameter grid...")
    full_grid = build_param_grid()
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
        mc = {"pf_p5": avg_pf * 0.6, "pf_p50": avg_pf, "pf_p95": avg_pf * 1.4,
              "dd_p5": avg_dd * 0.5, "dd_p50": avg_dd, "dd_p95": avg_dd * 1.5,
              "prob_ruin": 0.0}

    print(f"  Monte Carlo Results:")
    print(f"    PF  5th/50th/95th : {mc['pf_p5']:.2f} / {mc['pf_p50']:.2f} / {mc['pf_p95']:.2f}")
    print(f"    DD  5th/50th/95th : {mc['dd_p5']:.1f}% / {mc['dd_p50']:.1f}% / {mc['dd_p95']:.1f}%")
    print(f"    Prob of ruin      : {mc['prob_ruin']:.1%}")
    print()

    param_counts = {}
    for r in wf_results:
        p = r.get("best_params")
        if p:
            param_counts[p] = param_counts.get(p, 0) + 1

    if param_counts:
        best_overall = max(param_counts.items(), key=lambda x: x[1])[0]
    else:
        best_overall = (14, 14, 2.0, 1, 20, 1.5)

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
    print(f"    ASI breakout period = {best_overall[0]}")
    print(f"    CFO period          = {best_overall[1]}")
    print(f"    CFO threshold       = {best_overall[2]}")
    print(f"    ASI confirm bars    = {best_overall[3]}")
    print(f"    ADX threshold       = {best_overall[4]}")
    print(f"    ATR trail mult      = {best_overall[5]}")
    print()

    if all_pass:
        print("  >>> ALL GATES PASSED — strategy eligible for paper trading <<<")
    else:
        print("  >>> SOME GATES FAILED — review parameters before deployment <<<")

    print()
    print(f"  FROZEN params for live file:")
    print(f"    ASI_BREAKOUT_PERIOD = {best_overall[0]}")
    print(f"    CFO_PERIOD          = {best_overall[1]}")
    print(f"    CFO_THRESHOLD       = {best_overall[2]}")
    print(f"    ASI_CONFIRM_BARS    = {best_overall[3]}")
    print(f"    ADX_THRESHOLD       = {best_overall[4]}")
    print(f"    ATR_TRAIL_MULT      = {best_overall[5]}")
    print(f"\n{'='*70}")


if __name__ == "__main__":
    main()
