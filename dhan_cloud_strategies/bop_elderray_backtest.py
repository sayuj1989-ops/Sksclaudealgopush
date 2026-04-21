"""
BOP-ELDERRAY-WF  —  Balance of Power + Elder Ray Bull/Bear Power
Backtest with walk-forward validation + Monte Carlo bootstrap

Strategy #39 in the hourly rotation series.

Signal family:
  - Balance of Power (BOP): (Close - Open) / (High - Low), smoothed with SMA.
    Measures who controls the bar — buyers (BOP > 0) or sellers (BOP < 0) —
    by comparing candlestick body to full range. Unlike CMF (volume-weighted
    close location), RVI (close-open / high-low with SWMA smoothing), or AO
    (median-price SMA spread), BOP is an unweighted body-to-range ratio
    smoothed with a simple moving average.
  - Elder Ray Bull Power: High - EMA(close, N). Measures buying enthusiasm
    above the EMA equilibrium line (how far buyers can push price above
    consensus). Bear Power: Low - EMA(close, N). Measures selling pressure
    below equilibrium. Unlike Force Index (#20, close_diff * volume) or
    Vortex (#31, directional movement ratios), Elder Ray uses raw wick
    distance from EMA — a fundamentally different axis.
  - ADX trending filter (shared, used as filter only)

Entry: BOP smoothed crosses threshold (buyer/seller regime shift)
       + Elder Ray confirms directional conviction (Bull/Bear Power polarity)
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

STRATEGY_ID = "BOP-ELDERRAY-WF"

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


def balance_of_power(open_, high, low, close, smooth_period=14):
    """
    BOP = (Close - Open) / (High - Low)

    Raw BOP is noisy (-1 to +1 per bar), so we smooth with SMA.
    Positive smoothed BOP = buyers controlling price action.
    Negative smoothed BOP = sellers in control.

    Different from CMF (volume-weighted), RVI (SWMA-smoothed ratio),
    and AO (SMA of median price spread).
    """
    range_ = (high - low).replace(0, np.nan)
    raw_bop = (close - open_) / range_
    raw_bop = raw_bop.fillna(0).clip(-1, 1)
    return sma(raw_bop, smooth_period)


def elder_ray(close, high, low, ema_period=13):
    """
    Bull Power = High - EMA(close, N)
    Bear Power = Low  - EMA(close, N)

    Bull Power > 0 means buyers pushed price above the EMA equilibrium —
    the larger the value, the stronger the buying enthusiasm.
    Bear Power < 0 means sellers pushed price below equilibrium.

    Unlike Force Index (Δclose × volume), this measures RAW wick extension
    from the consensus line. No volume component.
    """
    ema_line = ema(close, ema_period)
    bull_power = high - ema_line
    bear_power = low - ema_line
    return bull_power, bear_power


# ─── Screening / Rotation ─────────────────────────────────────────────────

def compute_composite_score(df):
    """Rank stocks by momentum, volatility, volume surge, RSI distance, ADX."""
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    momentum = c.pct_change(3).iloc[-1] if len(c) >= 4 else 0
    atr_val = atr(h, l, c, 14)
    norm_vol = (atr_val / c).iloc[-1] if len(c) >= 15 else 0
    vol_surge = (v.iloc[-1] / sma(v, 20).iloc[-1]) if len(v) >= 21 and sma(v, 20).iloc[-1] > 0 else 0
    rsi_val = rsi(c, 14).iloc[-1] if len(c) >= 15 else 50
    rsi_dist = abs(rsi_val - 50) / 50
    adx_val = adx(h, l, c, 14).iloc[-1] if len(c) >= 28 else 0

    score = (0.30 * momentum + 0.25 * norm_vol + 0.20 * vol_surge +
             0.15 * rsi_dist + 0.10 * (adx_val / 100))
    return score if np.isfinite(score) else 0


# ─── Signal Engine ─────────────────────────────────────────────────────────

def generate_signals(open_, high, low, close, volume,
                     bop_smooth=14, bop_threshold=0.10,
                     er_ema_period=13, er_bull_rising_bars=2,
                     adx_threshold=20, atr_period=14):
    """
    LONG entry conditions (all must be true):
      1. Smoothed BOP crosses above +bop_threshold (buyer regime established)
      2. Bull Power > 0 AND rising over er_bull_rising_bars (buyers extending above EMA)
      3. ADX > adx_threshold (trending environment)

    SHORT entry conditions (mirror):
      1. Smoothed BOP crosses below -bop_threshold (seller regime established)
      2. Bear Power < 0 AND falling over er_bull_rising_bars (sellers pressing below EMA)
      3. ADX > adx_threshold

    All signals shifted +1 bar to prevent look-ahead bias.

    Tunable params (6 total):
      bop_smooth, bop_threshold, er_ema_period, er_bull_rising_bars,
      adx_threshold, atr_period
    """
    bop = balance_of_power(open_, high, low, close, bop_smooth)
    bull_pwr, bear_pwr = elder_ray(close, high, low, er_ema_period)
    adx_val = adx(high, low, close, 14)
    atr_val = atr(high, low, close, atr_period)

    bop_prev = bop.shift(1)
    bop_long_cross = (bop > bop_threshold) & (bop_prev <= bop_threshold)
    bop_long_above = bop > bop_threshold

    bull_positive = bull_pwr > 0
    bull_rising = bull_pwr > bull_pwr.shift(1)
    bull_rising_streak = bull_rising.rolling(er_bull_rising_bars).sum() == er_bull_rising_bars

    trending = adx_val > adx_threshold

    long_entry = (bop_long_cross | bop_long_above) & bull_positive & bull_rising_streak & trending

    bop_short_cross = (bop < -bop_threshold) & (bop_prev >= -bop_threshold)
    bop_short_below = bop < -bop_threshold

    bear_negative = bear_pwr < 0
    bear_falling = bear_pwr < bear_pwr.shift(1)
    bear_falling_streak = bear_falling.rolling(er_bull_rising_bars).sum() == er_bull_rising_bars

    short_entry = (bop_short_cross | bop_short_below) & bear_negative & bear_falling_streak & trending

    long_exit_signal = (bop < 0) | (bull_pwr < 0)
    short_exit_signal = (bop > 0) | (bear_pwr > 0)

    long_entry = long_entry.shift(1).fillna(False).astype(bool)
    short_entry = short_entry.shift(1).fillna(False).astype(bool)
    long_exit_signal = long_exit_signal.shift(1).fillna(False).astype(bool)
    short_exit_signal = short_exit_signal.shift(1).fillna(False).astype(bool)

    return long_entry, short_entry, long_exit_signal, short_exit_signal, atr_val


# ─── ATR-based Exit Logic (vectorized) ────────────────────────────────────

def apply_exits(close, entries_long, entries_short, exits_long_sig, exits_short_sig,
                atr_val, trail_mult=1.5, tp_mult=2.5, max_bars=4):
    """Combine signal exits with ATR trailing stop and profit target."""
    n = len(close)
    final_entries_long = np.zeros(n, dtype=bool)
    final_exits_long = np.zeros(n, dtype=bool)
    final_entries_short = np.zeros(n, dtype=bool)
    final_exits_short = np.zeros(n, dtype=bool)

    in_long = False
    in_short = False
    entry_price = 0.0
    highest_since = 0.0
    lowest_since = 999999.0
    bars_held = 0

    c = close.values
    a = atr_val.values
    el = entries_long.values
    es = entries_short.values
    xl = exits_long_sig.values
    xs = exits_short_sig.values

    for i in range(n):
        if in_long:
            bars_held += 1
            if c[i] > highest_since:
                highest_since = c[i]
            trail_stop = highest_since - trail_mult * a[i] if np.isfinite(a[i]) else entry_price * 0.97
            tp = entry_price + tp_mult * a[i] if np.isfinite(a[i]) else entry_price * 1.05

            if c[i] <= trail_stop or c[i] >= tp or xl[i] or bars_held >= max_bars:
                final_exits_long[i] = True
                in_long = False

        elif in_short:
            bars_held += 1
            if c[i] < lowest_since:
                lowest_since = c[i]
            trail_stop = lowest_since + trail_mult * a[i] if np.isfinite(a[i]) else entry_price * 1.03
            tp = entry_price - tp_mult * a[i] if np.isfinite(a[i]) else entry_price * 0.95

            if c[i] >= trail_stop or c[i] <= tp or xs[i] or bars_held >= max_bars:
                final_exits_short[i] = True
                in_short = False

        else:
            if el[i] and not es[i]:
                final_entries_long[i] = True
                in_long = True
                entry_price = c[i]
                highest_since = c[i]
                bars_held = 0
            elif es[i]:
                final_entries_short[i] = True
                in_short = True
                entry_price = c[i]
                lowest_since = c[i]
                bars_held = 0

    return (pd.Series(final_entries_long, index=close.index),
            pd.Series(final_exits_long, index=close.index),
            pd.Series(final_entries_short, index=close.index),
            pd.Series(final_exits_short, index=close.index))


# ─── Data Fetching ─────────────────────────────────────────────────────────

def fetch_data(symbols, period="2y", interval="1h"):
    all_data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df is not None and len(df) > 100:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                all_data[sym] = df
        except Exception:
            pass
    return all_data


# ─── Regime Detection (NIFTY50 proxy) ─────────────────────────────────────

def detect_regime(nifty_df):
    c = nifty_df["Close"]
    h = nifty_df["High"]
    l = nifty_df["Low"]
    ema21 = ema(c, 21)
    ema55 = ema(c, 55)
    adx_val = adx(h, l, c, 14)
    atr_val = atr(h, l, c, 14)
    norm_atr = atr_val / c
    avg_norm_atr = sma(norm_atr, 20)

    regimes = pd.Series("RANGING", index=c.index)
    regimes[(ema21 > ema55) & (adx_val > 25)] = "TRENDING_UP"
    regimes[(ema21 < ema55) & (adx_val > 25)] = "TRENDING_DOWN"
    regimes[norm_atr > 2 * avg_norm_atr] = "VOLATILE"
    return regimes


def regime_size_factor(regime):
    factors = {"TRENDING_UP": 1.0, "TRENDING_DOWN": 1.0, "RANGING": 0.5, "VOLATILE": 0.25}
    return factors.get(regime, 0.5)


# ─── Walk-Forward Engine ──────────────────────────────────────────────────

def run_single_backtest(all_data, params, start_idx=None, end_idx=None):
    """Run backtest for given params across universe, return portfolio stats."""
    bop_smooth, bop_threshold, er_ema_period, er_bull_rising_bars, adx_thresh, atr_period = params

    all_entries = []
    all_exits = []
    all_close = []
    sym_metrics = {}

    for sym, df in all_data.items():
        if start_idx is not None:
            df = df.iloc[start_idx:end_idx]
        if len(df) < 60:
            continue

        o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
        le, se, lx, sx, atr_v = generate_signals(
            o, h, l, c, v,
            bop_smooth=int(bop_smooth),
            bop_threshold=bop_threshold,
            er_ema_period=int(er_ema_period),
            er_bull_rising_bars=int(er_bull_rising_bars),
            adx_threshold=adx_thresh,
            atr_period=int(atr_period),
        )

        el_f, xl_f, es_f, xs_f = apply_exits(c, le, se, lx, sx, atr_v)

        entries = el_f | es_f
        exits = xl_f | xs_f

        all_entries.append(entries)
        all_exits.append(exits)
        all_close.append(c)

    if not all_entries:
        return None, {}

    entries_df = pd.concat(all_entries, axis=1, keys=list(all_data.keys())[:len(all_entries)])
    exits_df = pd.concat(all_exits, axis=1, keys=list(all_data.keys())[:len(all_exits)])
    close_df = pd.concat(all_close, axis=1, keys=list(all_data.keys())[:len(all_close)])

    idx = entries_df.index.intersection(exits_df.index).intersection(close_df.index)
    entries_df = entries_df.loc[idx]
    exits_df = exits_df.loc[idx]
    close_df = close_df.loc[idx]

    try:
        pf = vbt.Portfolio.from_signals(
            close=close_df,
            entries=entries_df,
            exits=exits_df,
            init_cash=500_000,
            fees=TOTAL_FEES_PCT / 2,
            slippage=0.0002,
            freq="1h",
        )
        return pf, sym_metrics
    except Exception:
        return None, {}


def walk_forward(all_data, param_grid, n_folds=4, train_ratio=0.7):
    """Walk-forward optimization: train on 70%, test on 30% per fold."""
    sample_sym = next(iter(all_data.values()))
    n_bars = len(sample_sym)

    fold_size = n_bars // n_folds
    results = []

    print(f"\n{'='*70}")
    print(f"WALK-FORWARD VALIDATION — {n_folds} folds, {len(param_grid)} param combos")
    print(f"{'='*70}")

    for fold in range(n_folds):
        fold_start = fold * fold_size
        fold_end = min((fold + 1) * fold_size, n_bars)
        train_end = fold_start + int((fold_end - fold_start) * train_ratio)

        print(f"\n--- Fold {fold+1}/{n_folds} | Train: bars {fold_start}-{train_end} | Test: bars {train_end}-{fold_end} ---")

        best_calmar = -np.inf
        best_params = param_grid[0]

        for params in param_grid:
            pf, _ = run_single_backtest(all_data, params, fold_start, train_end)
            if pf is None:
                continue
            try:
                total_return = pf.total_return()
                if isinstance(total_return, pd.Series):
                    total_return = total_return.mean()
                max_dd = pf.max_drawdown()
                if isinstance(max_dd, pd.Series):
                    max_dd = max_dd.mean()
                calmar = total_return / max(abs(max_dd), 0.01)
                if calmar > best_calmar:
                    best_calmar = calmar
                    best_params = params
            except Exception:
                continue

        print(f"  Best train params: {best_params} (Calmar: {best_calmar:.3f})")

        pf_test, _ = run_single_backtest(all_data, best_params, train_end, fold_end)
        if pf_test is None:
            print("  OOS: No trades")
            results.append({
                "fold": fold + 1,
                "params": best_params,
                "pf": 0, "sharpe": 0, "max_dd": 1.0, "win_rate": 0,
                "total_return": 0, "trades": 0,
            })
            continue

        try:
            stats = pf_test.stats()
            trades = pf_test.trades.records_readable if hasattr(pf_test.trades, 'records_readable') else pd.DataFrame()
            n_trades = len(trades) if isinstance(trades, pd.DataFrame) else 0

            total_return = pf_test.total_return()
            if isinstance(total_return, pd.Series):
                total_return = total_return.mean()
            max_dd = pf_test.max_drawdown()
            if isinstance(max_dd, pd.Series):
                max_dd = max_dd.mean()
            sharpe = pf_test.sharpe_ratio()
            if isinstance(sharpe, pd.Series):
                sharpe = sharpe.mean()

            try:
                winning = trades[trades["PnL"] > 0] if "PnL" in trades.columns else pd.DataFrame()
                losing = trades[trades["PnL"] <= 0] if "PnL" in trades.columns else pd.DataFrame()
                win_rate = len(winning) / max(n_trades, 1)
                avg_win = winning["PnL"].mean() if len(winning) > 0 else 0
                avg_loss = abs(losing["PnL"].mean()) if len(losing) > 0 else 1
                pf_ratio = avg_win * len(winning) / max(avg_loss * len(losing), 1)
            except Exception:
                win_rate = 0
                pf_ratio = 0

            fold_result = {
                "fold": fold + 1,
                "params": best_params,
                "pf": pf_ratio,
                "sharpe": sharpe if np.isfinite(sharpe) else 0,
                "max_dd": abs(max_dd),
                "win_rate": win_rate,
                "total_return": total_return,
                "trades": n_trades,
            }
            results.append(fold_result)

            print(f"  OOS: PF={pf_ratio:.2f} | Sharpe={fold_result['sharpe']:.2f} | "
                  f"DD={fold_result['max_dd']:.1%} | WR={win_rate:.1%} | Trades={n_trades}")

        except Exception as e:
            print(f"  OOS error: {e}")
            results.append({
                "fold": fold + 1, "params": best_params,
                "pf": 0, "sharpe": 0, "max_dd": 1.0, "win_rate": 0,
                "total_return": 0, "trades": 0,
            })

    return results


# ─── Monte Carlo Bootstrap ────────────────────────────────────────────────

def monte_carlo_bootstrap(pf, n_simulations=1000):
    """Resample trade P&Ls to build confidence intervals."""
    try:
        trades = pf.trades.records_readable
        if "PnL" not in trades.columns or len(trades) < 10:
            print("  Not enough trades for Monte Carlo")
            return None
    except Exception:
        print("  Could not extract trades for Monte Carlo")
        return None

    pnls = trades["PnL"].values
    n_trades = len(pnls)

    mc_pfs = []
    mc_dds = []
    mc_returns = []
    ruin_count = 0

    for _ in range(n_simulations):
        sample = np.random.choice(pnls, size=n_trades, replace=True)
        equity = 500_000 + np.cumsum(sample)
        peak = np.maximum.accumulate(equity)
        dd = (peak - equity) / peak
        max_dd = dd.max()

        total_ret = (equity[-1] - 500_000) / 500_000
        wins = sample[sample > 0]
        losses = sample[sample <= 0]
        gross_win = wins.sum() if len(wins) > 0 else 0
        gross_loss = abs(losses.sum()) if len(losses) > 0 else 1
        pf_val = gross_win / max(gross_loss, 1)

        mc_pfs.append(pf_val)
        mc_dds.append(max_dd)
        mc_returns.append(total_ret)
        if equity.min() < 500_000 * 0.5:
            ruin_count += 1

    mc_pfs = np.array(mc_pfs)
    mc_dds = np.array(mc_dds)
    mc_returns = np.array(mc_returns)

    result = {
        "pf_p5": np.percentile(mc_pfs, 5),
        "pf_p50": np.percentile(mc_pfs, 50),
        "pf_p95": np.percentile(mc_pfs, 95),
        "dd_p5": np.percentile(mc_dds, 5),
        "dd_p50": np.percentile(mc_dds, 50),
        "dd_p95": np.percentile(mc_dds, 95),
        "return_p5": np.percentile(mc_returns, 5),
        "return_p50": np.percentile(mc_returns, 50),
        "return_p95": np.percentile(mc_returns, 95),
        "ruin_prob": ruin_count / n_simulations,
    }

    print(f"\n{'='*70}")
    print("MONTE CARLO BOOTSTRAP — {n_simulations} simulations")
    print(f"{'='*70}")
    print(f"  Profit Factor   p5={result['pf_p5']:.2f}  p50={result['pf_p50']:.2f}  p95={result['pf_p95']:.2f}")
    print(f"  Max Drawdown    p5={result['dd_p5']:.1%}  p50={result['dd_p50']:.1%}  p95={result['dd_p95']:.1%}")
    print(f"  Total Return    p5={result['return_p5']:.1%}  p50={result['return_p50']:.1%}  p95={result['return_p95']:.1%}")
    print(f"  Ruin Probability: {result['ruin_prob']:.2%}")

    return result


# ─── Per-Symbol Breakdown ─────────────────────────────────────────────────

def per_symbol_breakdown(all_data, params):
    """Run best params on full data, report per-symbol metrics."""
    bop_smooth, bop_threshold, er_ema_period, er_bull_rising_bars, adx_thresh, atr_period = params

    print(f"\n{'='*70}")
    print("PER-SYMBOL PERFORMANCE BREAKDOWN")
    print(f"{'='*70}")
    print(f"{'Symbol':<20} {'Trades':>7} {'WR':>7} {'PF':>7} {'Net P&L':>12}")
    print("-" * 55)

    total_trades = 0
    total_pnl = 0

    for sym, df in all_data.items():
        if len(df) < 60:
            continue
        o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
        le, se, lx, sx, atr_v = generate_signals(
            o, h, l, c, v,
            bop_smooth=int(bop_smooth), bop_threshold=bop_threshold,
            er_ema_period=int(er_ema_period), er_bull_rising_bars=int(er_bull_rising_bars),
            adx_threshold=adx_thresh, atr_period=int(atr_period),
        )
        el_f, xl_f, es_f, xs_f = apply_exits(c, le, se, lx, sx, atr_v)
        entries = el_f | es_f
        exits = xl_f | xs_f

        try:
            pf = vbt.Portfolio.from_signals(
                close=c, entries=entries, exits=exits,
                init_cash=100_000, fees=TOTAL_FEES_PCT / 2, slippage=0.0002, freq="1h",
            )
            trades = pf.trades.records_readable
            n = len(trades)
            if n == 0:
                continue
            wins = len(trades[trades["PnL"] > 0])
            wr = wins / n
            gross_w = trades[trades["PnL"] > 0]["PnL"].sum() if wins > 0 else 0
            gross_l = abs(trades[trades["PnL"] <= 0]["PnL"].sum()) if n - wins > 0 else 1
            pf_val = gross_w / max(gross_l, 1)
            net_pnl = trades["PnL"].sum()
            total_trades += n
            total_pnl += net_pnl
            print(f"  {sym:<18} {n:>7} {wr:>6.1%} {pf_val:>7.2f} {net_pnl:>12,.0f}")
        except Exception:
            continue

    print("-" * 55)
    print(f"  {'TOTAL':<18} {total_trades:>7} {'':>7} {'':>7} {total_pnl:>12,.0f}")


# ─── Parameter Grid ───────────────────────────────────────────────────────

def build_param_grid():
    """6 tunable parameters, constrained to avoid overfitting."""
    bop_smooth_range = [10, 14, 20]
    bop_threshold_range = [0.05, 0.10, 0.15]
    er_ema_range = [10, 13, 18]
    er_rising_bars_range = [2, 3]
    adx_thresh_range = [18, 22]
    atr_period_range = [14]

    grid = list(product(
        bop_smooth_range, bop_threshold_range, er_ema_range,
        er_rising_bars_range, adx_thresh_range, atr_period_range,
    ))
    return grid


# ─── Validation Gates ─────────────────────────────────────────────────────

def check_gates(wf_results, mc_result):
    """Check all validation gates and report pass/fail."""
    print(f"\n{'='*70}")
    print("VALIDATION GATES")
    print(f"{'='*70}")

    gates = []
    total_oos_trades = sum(r["trades"] for r in wf_results)
    avg_sharpe = np.mean([r["sharpe"] for r in wf_results if r["trades"] > 0])
    avg_wr = np.mean([r["win_rate"] for r in wf_results if r["trades"] > 0])
    avg_pf = np.mean([r["pf"] for r in wf_results if r["trades"] > 0])
    max_dd_all = max(r["max_dd"] for r in wf_results) if wf_results else 1.0

    gates.append(("PF (avg OOS folds)", avg_pf, "> 1.5", avg_pf > 1.5))
    gates.append(("Max DD (worst fold)", max_dd_all, "< 10%", max_dd_all < 0.10))
    gates.append(("Total OOS trades", total_oos_trades, ">= 80", total_oos_trades >= 80))
    gates.append(("Sharpe (avg OOS)", avg_sharpe, "> 1.2", avg_sharpe > 1.2))
    gates.append(("Win Rate (avg OOS)", avg_wr, "> 42%", avg_wr > 0.42))

    if mc_result:
        gates.append(("MC PF p5", mc_result["pf_p5"], "> 1.2", mc_result["pf_p5"] > 1.2))
        gates.append(("MC DD p95", mc_result["dd_p95"], "< 15%", mc_result["dd_p95"] < 0.15))
        gates.append(("Ruin prob", mc_result["ruin_prob"], "< 1%", mc_result["ruin_prob"] < 0.01))

    all_pass = True
    for name, value, threshold, passed in gates:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        if isinstance(value, float) and value < 1:
            print(f"  [{status}] {name}: {value:.2%} (need {threshold})")
        else:
            print(f"  [{status}] {name}: {value:.2f} (need {threshold})")

    print(f"\n  Overall: {'ALL GATES PASSED' if all_pass else 'SOME GATES FAILED'}")
    return all_pass


# ─── Main ─────────────────────────────────────────────────────────────────

def main():
    print(f"\n{'#'*70}")
    print(f"#  {STRATEGY_ID}  —  Balance of Power + Elder Ray Bull/Bear Power")
    print(f"#  Backtest: Walk-Forward + Monte Carlo Bootstrap")
    print(f"{'#'*70}")

    print("\n[1/5] Fetching 2 years of hourly data for 30 symbols...")
    all_data = fetch_data(UNIVERSE, period="2y", interval="1h")
    print(f"  Loaded {len(all_data)} symbols")

    if len(all_data) < 15:
        print("  WARNING: Fewer than 15 symbols loaded. Results may be unreliable.")

    nifty_data = fetch_data(["^NSEI"], period="2y", interval="1h")
    if "^NSEI" in nifty_data:
        regimes = detect_regime(nifty_data["^NSEI"])
        regime_counts = regimes.value_counts()
        print(f"  NIFTY regime distribution: {dict(regime_counts)}")

    print("\n[2/5] Building parameter grid...")
    param_grid = build_param_grid()
    print(f"  {len(param_grid)} parameter combinations")

    print("\n[3/5] Running walk-forward validation...")
    wf_results = walk_forward(all_data, param_grid, n_folds=4, train_ratio=0.7)

    print("\n[4/5] Running Monte Carlo bootstrap on full-data best params...")
    best_fold = max(wf_results, key=lambda r: r["pf"] if r["trades"] > 0 else 0)
    best_params = best_fold["params"]
    print(f"  Using best params from fold {best_fold['fold']}: {best_params}")

    pf_full, _ = run_single_backtest(all_data, best_params)
    mc_result = None
    if pf_full is not None:
        mc_result = monte_carlo_bootstrap(pf_full, n_simulations=1000)

        print(f"\n{'='*70}")
        print("FULL-DATA PORTFOLIO STATS")
        print(f"{'='*70}")
        try:
            stats = pf_full.stats()
            print(stats.to_string())
        except Exception as e:
            print(f"  Could not print stats: {e}")

    per_symbol_breakdown(all_data, best_params)

    print("\n[5/5] Checking validation gates...")
    all_pass = check_gates(wf_results, mc_result)

    print(f"\n{'='*70}")
    print(f"FROZEN PARAMETERS FOR LIVE DEPLOYMENT")
    print(f"{'='*70}")
    print(f"  BOP_SMOOTH_PERIOD   = {int(best_params[0])}")
    print(f"  BOP_THRESHOLD       = {best_params[1]}")
    print(f"  ER_EMA_PERIOD       = {int(best_params[2])}")
    print(f"  ER_BULL_RISING_BARS = {int(best_params[3])}")
    print(f"  ADX_THRESHOLD       = {best_params[4]}")
    print(f"  ATR_PERIOD          = {int(best_params[5])}")

    return all_pass


if __name__ == "__main__":
    main()
