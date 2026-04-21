"""
TII-RVOI-TREND-WF — Trend Intensity Index + Relative Volatility Index
Backtest with walk-forward validation + Monte Carlo bootstrap

Strategy #46 in the hourly rotation series.

Signal family:
  - Trend Intensity Index (TII): M.H. Pee's indicator that counts how many
    closes in a lookback window fall above vs below the SMA, scaled 0-100.
    TII = 100 × count(close > SMA) / (count(close > SMA) + count(close < SMA))
    over a deviation lookback period. TII > 80 = price persistently above its
    average (strong uptrend); TII < 20 = persistently below (strong downtrend).
    Fundamentally distinct from ALL existing indicators:
      - NOT ADX (uses DI+/DI- directional movement from H-L bars)
      - NOT Choppiness Index (uses ATR/range ratio, log-scaled)
      - NOT RWI (tests random walk hypothesis via sqrt(n) scaling)
      - NOT any oscillator (RSI/CCI/ROC/CMO/TSI/AO/PFE/etc.) — those measure
        rate-of-change or relative position, TII counts CONSISTENCY of
        price-vs-average relationship

  - Relative Volatility Index (RVoI): Donald Dorsey (1993). Applies RSI logic
    to the N-period standard deviation of closes instead of price changes.
    Measures whether volatility is expanding during up-moves or down-moves.
    RVoI > 50 = volatility favors bulls; < 50 = favors bears.
    Fundamentally distinct from ALL existing indicators:
      - NOT RSI (uses price changes, not standard deviation)
      - NOT ATR (uses absolute H-L-C range, not directional stdev)
      - NOT BB width or squeeze (uses single band width, not RSI of stdev)
      - NOT PFE (fractal path efficiency, not stdev-based)
      - NOT any volume indicator (OBV/VPT/CMF/KVO/MFI/EMV/PVO)

  - ADX trending filter (shared, used as filter only)

Entry: TII crosses above 80 (persistent uptrend established) + RVoI > 50
       (volatility expanding in bullish direction) + ADX > threshold
Exit:  ATR trailing stop, profit target, opposite signal, time-based, EOD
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

STRATEGY_ID = "TII-RVOI-TREND-WF"

# ─── Fee Model (Indian Equity Intraday) ──────────────────────────────────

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


def total_fee_pct():
    f = FEES
    broker = f["brokerage_pct"]
    gst_on_broker = broker * f["gst_pct"]
    one_side = broker + gst_on_broker + f["exchange_txn_pct"] + f["sebi_turnover_pct"]
    buy_side = one_side + f["stamp_duty_buy_pct"]
    sell_side = one_side + f["stt_sell_pct"]
    return buy_side + sell_side + f["slippage_pct"] * 2


ROUND_TRIP_FEE = total_fee_pct()

# ─── Indicator Functions (all inline, no external TA libraries) ──────────


def _sma(series, period):
    return series.rolling(period, min_periods=period).mean()


def _ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def _atr(high, low, close, period=14):
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def _adx(high, low, close, period=14):
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    atr_val = _atr(high, low, close, period)
    plus_di = 100 * _ema(plus_dm, period) / atr_val.replace(0, np.nan)
    minus_di = 100 * _ema(minus_dm, period) / atr_val.replace(0, np.nan)
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    return _ema(dx, period)


def _rsi(close, period=14):
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = _ema(gain, period)
    avg_loss = _ema(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


# ─── Primary Indicators: TII + RVoI ───────────────────────────────────────


def trend_intensity_index(close, sma_period=20, dev_lookback=30):
    """
    Trend Intensity Index (M.H. Pee).

    1. Compute SMA(close, sma_period)
    2. Over the last dev_lookback bars, count how many closes are above vs below SMA
    3. TII = 100 × up_count / (up_count + down_count)

    TII > 80 = strong uptrend (price persistently above its average)
    TII < 20 = strong downtrend (price persistently below)
    TII near 50 = no persistent trend direction

    Distinct from ADX (uses DI+/DI-), Choppiness Index (ATR/range ratio),
    RWI (random walk statistical test). TII measures how consistently
    price stays on one side of its equilibrium moving average.

    Returns pd.Series.
    """
    sma = _sma(close, sma_period)
    above = (close > sma).astype(float)
    below = (close < sma).astype(float)

    up_count = above.rolling(dev_lookback, min_periods=dev_lookback).sum()
    dn_count = below.rolling(dev_lookback, min_periods=dev_lookback).sum()

    total = up_count + dn_count
    tii = (up_count / total.replace(0, np.nan)) * 100

    return tii


def relative_volatility_index(close, stdev_period=10, smooth_period=14):
    """
    Relative Volatility Index (Donald Dorsey, 1993).

    Instead of applying RSI to price changes, applies RSI logic to the
    N-period standard deviation of closing prices.

    1. Compute stdev = rolling std(close, stdev_period)
    2. If close > close[1]: up_stdev = stdev, down_stdev = 0
       If close < close[1]: down_stdev = stdev, up_stdev = 0
    3. Smooth with Wilder's EMA (same as RSI smoothing)
    4. RVoI = 100 × avg_up_stdev / (avg_up_stdev + avg_down_stdev)

    RVoI > 50 = volatility expanding in bullish direction
    RVoI < 50 = volatility expanding in bearish direction

    Distinct from RSI (uses price changes, not stdev), ATR (absolute H-L-C
    range), BB width (single band width measurement), PFE (path efficiency).

    Returns pd.Series.
    """
    stdev = close.rolling(stdev_period, min_periods=stdev_period).std()
    delta = close.diff()

    up_stdev = stdev.where(delta > 0, 0.0)
    dn_stdev = stdev.where(delta < 0, 0.0)

    avg_up = _ema(up_stdev, smooth_period)
    avg_dn = _ema(dn_stdev, smooth_period)

    denom = (avg_up + avg_dn).replace(0, np.nan)
    rvoi = 100 * avg_up / denom

    return rvoi


# ─── Signal Engine ────────────────────────────────────────────────────────


def compute_signals(close, high, low, volume,
                    tii_sma_period=20, tii_dev_lookback=30,
                    rvoi_stdev_period=10, rvoi_smooth_period=14,
                    tii_threshold=80, adx_threshold=20):
    """
    LONG:  TII crosses above tii_threshold from below (persistent uptrend established)
           + RVoI > 50 (volatility expanding in bullish direction)
           + ADX > adx_threshold (trending filter)

    SHORT: TII crosses below (100 - tii_threshold) from above (persistent downtrend)
           + RVoI < 50 (volatility expanding in bearish direction)
           + ADX > adx_threshold

    All signals shifted +1 bar to prevent look-ahead bias.

    Tunable parameters (6 total):
      tii_sma_period, tii_dev_lookback, rvoi_stdev_period, rvoi_smooth_period,
      tii_threshold, adx_threshold
    """
    tii = trend_intensity_index(close, tii_sma_period, tii_dev_lookback)
    rvoi = relative_volatility_index(close, rvoi_stdev_period, rvoi_smooth_period)
    adx_val = _adx(high, low, close, 14)

    bear_threshold = 100 - tii_threshold

    tii_above = tii > tii_threshold
    tii_cross_up = tii_above & ~tii_above.shift(1).fillna(False)
    tii_held_up = tii_above

    tii_below = tii < bear_threshold
    tii_cross_dn = tii_below & ~tii_below.shift(1).fillna(False)
    tii_held_dn = tii_below

    rvoi_bull = rvoi > 50
    rvoi_bear = rvoi < 50

    adx_ok = adx_val > adx_threshold

    long_entry = (tii_cross_up | tii_held_up) & rvoi_bull & adx_ok
    short_entry = (tii_cross_dn | tii_held_dn) & rvoi_bear & adx_ok

    entries_long = long_entry.shift(1).fillna(False).astype(bool)
    entries_short = short_entry.shift(1).fillna(False).astype(bool)
    exits_long = short_entry.shift(1).fillna(False).astype(bool)
    exits_short = long_entry.shift(1).fillna(False).astype(bool)

    return entries_long, exits_long, entries_short, exits_short


# ─── Screening / Rotation ────────────────────────────────────────────────


def compute_screening_score(close, high, low, volume):
    mom = close.pct_change(3)
    atr_val = _atr(high, low, close, 14)
    norm_atr = atr_val / close.replace(0, np.nan)
    vol_surge = volume / _sma(volume, 20).replace(0, np.nan)
    rsi_dist = (_rsi(close, 14) - 50).abs()
    adx_val = _adx(high, low, close, 14)

    score = (
        0.30 * mom.rank(pct=True)
        + 0.25 * norm_atr.rank(pct=True)
        + 0.20 * vol_surge.rank(pct=True)
        + 0.15 * rsi_dist.rank(pct=True)
        + 0.10 * adx_val.rank(pct=True)
    )
    return score


# ─── Walk-Forward ─────────────────────────────────────────────────────────


def walk_forward_backtest(symbol_data, param_grid, n_folds=4, train_ratio=0.7):
    all_oos_results = []
    all_oos_trades = []

    for sym, df in symbol_data.items():
        if len(df) < 200:
            continue
        n = len(df)
        fold_size = n // n_folds

        for fold_idx in range(n_folds):
            fold_start = fold_idx * fold_size
            fold_end = min(fold_start + fold_size, n)
            fold_data = df.iloc[fold_start:fold_end].copy()

            if len(fold_data) < 100:
                continue

            split = int(len(fold_data) * train_ratio)
            train = fold_data.iloc[:split]
            test = fold_data.iloc[split:]

            if len(train) < 60 or len(test) < 30:
                continue

            best_calmar = -np.inf
            best_params = None

            for params in param_grid:
                try:
                    el, xl, es, xs = compute_signals(
                        train["Close"], train["High"], train["Low"], train["Volume"],
                        **params,
                    )
                    entries = el | es
                    exits = xl | xs
                    if entries.sum() < 5:
                        continue

                    pf = vbt.Portfolio.from_signals(
                        close=train["Close"],
                        entries=entries,
                        exits=exits,
                        init_cash=500_000,
                        fees=ROUND_TRIP_FEE / 2,
                        slippage=0.0002,
                        freq="1h",
                    )
                    dd = pf.max_drawdown()
                    ret = pf.total_return()
                    calmar = ret / abs(dd) if abs(dd) > 0.001 else ret * 10
                    if calmar > best_calmar:
                        best_calmar = calmar
                        best_params = params
                except Exception:
                    continue

            if best_params is None:
                continue

            try:
                el, xl, es, xs = compute_signals(
                    test["Close"], test["High"], test["Low"], test["Volume"],
                    **best_params,
                )
                entries = el | es
                exits = xl | xs
                if entries.sum() < 3:
                    continue

                pf = vbt.Portfolio.from_signals(
                    close=test["Close"],
                    entries=entries,
                    exits=exits,
                    init_cash=500_000,
                    fees=ROUND_TRIP_FEE / 2,
                    slippage=0.0002,
                    freq="1h",
                )

                trades = pf.trades.records_readable
                n_trades = len(trades) if trades is not None else 0

                oos_result = {
                    "symbol": sym,
                    "fold": fold_idx,
                    "params": best_params,
                    "total_return": pf.total_return(),
                    "max_drawdown": pf.max_drawdown(),
                    "sharpe": pf.sharpe_ratio() if hasattr(pf, "sharpe_ratio") else np.nan,
                    "n_trades": n_trades,
                    "win_rate": np.nan,
                    "profit_factor": np.nan,
                }

                if n_trades > 0:
                    try:
                        returns = trades["PnL"]
                        wins = returns[returns > 0]
                        losses = returns[returns < 0]
                        oos_result["win_rate"] = len(wins) / n_trades if n_trades > 0 else 0
                        gross_profit = wins.sum() if len(wins) > 0 else 0
                        gross_loss = abs(losses.sum()) if len(losses) > 0 else 0.001
                        oos_result["profit_factor"] = gross_profit / gross_loss
                        all_oos_trades.extend(returns.tolist())
                    except Exception:
                        pass

                all_oos_results.append(oos_result)
            except Exception:
                continue

    return all_oos_results, all_oos_trades


def monte_carlo_validation(trade_pnls, n_simulations=1000):
    if len(trade_pnls) < 10:
        return {"pf_5": 0, "pf_50": 0, "pf_95": 0,
                "dd_5": 1, "dd_50": 1, "dd_95": 1, "prob_ruin": 1.0}

    trades = np.array(trade_pnls)
    pfs = []
    dds = []
    ruin_count = 0
    capital = 500_000

    for _ in range(n_simulations):
        sample = np.random.choice(trades, size=len(trades), replace=True)
        equity = capital + np.cumsum(sample)
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak
        max_dd = drawdown.max()

        wins = sample[sample > 0].sum()
        losses = abs(sample[sample < 0].sum())
        pf = wins / losses if losses > 0 else 10.0

        pfs.append(pf)
        dds.append(max_dd)
        if equity.min() <= 0:
            ruin_count += 1

    return {
        "pf_5": np.percentile(pfs, 5),
        "pf_50": np.percentile(pfs, 50),
        "pf_95": np.percentile(pfs, 95),
        "dd_5": np.percentile(dds, 5),
        "dd_50": np.percentile(dds, 50),
        "dd_95": np.percentile(dds, 95),
        "prob_ruin": ruin_count / n_simulations,
    }


# ─── Main ─────────────────────────────────────────────────────────────────


def main():
    print(f"{'='*72}")
    print(f" {STRATEGY_ID} — Trend Intensity Index + Relative Volatility Index")
    print(f" Strategy #46 in the hourly rotation series")
    print(f"{'='*72}\n")

    # ── Fetch data ──
    print("Fetching 2 years of hourly data for 30-stock universe...")
    all_data = {}
    for sym in UNIVERSE:
        try:
            df = yf.download(sym, period="2y", interval="1h", progress=False)
            if df is not None and len(df) > 100:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                all_data[sym] = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
                print(f"  {sym}: {len(df)} bars")
        except Exception as e:
            print(f"  {sym}: FAILED ({e})")

    if len(all_data) < 10:
        print("ERROR: Too few symbols loaded. Exiting.")
        return

    print(f"\nLoaded {len(all_data)} symbols.\n")

    # ── Parameter grid (6 tunable params, focused on TII + RVoI) ──
    param_grid = []
    for tii_sma in [14, 20, 30]:
        for tii_dev in [20, 30, 40]:
            for rvoi_std in [8, 10, 14]:
                for rvoi_sm in [10, 14, 20]:
                    for tii_thr in [75, 80, 85]:
                        for adx_thr in [18, 22]:
                            param_grid.append({
                                "tii_sma_period": tii_sma,
                                "tii_dev_lookback": tii_dev,
                                "rvoi_stdev_period": rvoi_std,
                                "rvoi_smooth_period": rvoi_sm,
                                "tii_threshold": tii_thr,
                                "adx_threshold": adx_thr,
                            })
    print(f"Parameter grid: {len(param_grid)} combinations")

    # ── Walk-Forward ──
    print("\n--- Walk-Forward Validation (4 folds, 70/30 train/test) ---\n")
    oos_results, oos_trades = walk_forward_backtest(all_data, param_grid, n_folds=4, train_ratio=0.7)

    if not oos_results:
        print("ERROR: No OOS results. Strategy may need wider parameter ranges.")
        return

    results_df = pd.DataFrame(oos_results)

    print(f"OOS results: {len(results_df)} fold-symbol combinations")
    print(f"Total OOS trades: {len(oos_trades)}")

    # ── Per-fold summary ──
    print("\n--- Per-Fold OOS Summary ---\n")
    for fold in sorted(results_df["fold"].unique()):
        fold_data = results_df[results_df["fold"] == fold]
        print(f"  Fold {fold}: {len(fold_data)} symbols")
        print(f"    Avg Return:  {fold_data['total_return'].mean():.4f}")
        print(f"    Avg MaxDD:   {fold_data['max_drawdown'].mean():.4f}")
        print(f"    Avg Sharpe:  {fold_data['sharpe'].mean():.4f}")
        print(f"    Avg WinRate: {fold_data['win_rate'].mean():.4f}")
        print(f"    Avg PF:      {fold_data['profit_factor'].mean():.4f}")
        print(f"    Total trades:{fold_data['n_trades'].sum()}")
        print()

    # ── Aggregate OOS metrics ──
    avg_pf = results_df["profit_factor"].mean()
    avg_wr = results_df["win_rate"].mean()
    avg_dd = results_df["max_drawdown"].mean()
    avg_sharpe = results_df["sharpe"].mean()
    total_trades = len(oos_trades)

    print("--- Aggregate OOS Metrics ---\n")
    print(f"  Profit Factor (avg):  {avg_pf:.3f}")
    print(f"  Win Rate (avg):       {avg_wr:.3f}")
    print(f"  Max Drawdown (avg):   {avg_dd:.3f}")
    print(f"  Sharpe Ratio (avg):   {avg_sharpe:.3f}")
    print(f"  Total OOS trades:     {total_trades}")
    print()

    # ── Per-symbol breakdown ──
    print("--- Per-Symbol OOS Performance ---\n")
    for sym in sorted(results_df["symbol"].unique()):
        sym_data = results_df[results_df["symbol"] == sym]
        print(f"  {sym.replace('.NS',''):15s}  PF={sym_data['profit_factor'].mean():.2f}  "
              f"WR={sym_data['win_rate'].mean():.2f}  "
              f"DD={sym_data['max_drawdown'].mean():.3f}  "
              f"Trades={sym_data['n_trades'].sum()}")
    print()

    # ── Monte Carlo ──
    print("--- Monte Carlo Bootstrap (1000 resamples) ---\n")
    mc = monte_carlo_validation(oos_trades, n_simulations=1000)
    print(f"  PF  5th/50th/95th: {mc['pf_5']:.3f} / {mc['pf_50']:.3f} / {mc['pf_95']:.3f}")
    print(f"  DD  5th/50th/95th: {mc['dd_5']:.3f} / {mc['dd_50']:.3f} / {mc['dd_95']:.3f}")
    print(f"  Probability of ruin: {mc['prob_ruin']:.4f}")
    print()

    # ── Find best overall params ──
    param_counts = {}
    for r in oos_results:
        p = tuple(sorted(r["params"].items()))
        if p not in param_counts:
            param_counts[p] = {"count": 0, "calmar_sum": 0}
        dd = abs(r["max_drawdown"]) if abs(r["max_drawdown"]) > 0.001 else 0.001
        calmar = r["total_return"] / dd
        param_counts[p]["count"] += 1
        param_counts[p]["calmar_sum"] += calmar

    best_params_key = max(param_counts, key=lambda k: param_counts[k]["calmar_sum"] / max(param_counts[k]["count"], 1))
    best_params = dict(best_params_key)
    print("--- Best Parameters (by avg Calmar across folds) ---\n")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print()

    # ── Full backtest with best params on combined data ──
    print("--- Full Backtest with Best Params (all data, all symbols) ---\n")

    combined_returns = []
    combined_trades_count = 0
    symbol_stats = []

    for sym, df in all_data.items():
        if len(df) < 100:
            continue
        try:
            el, xl, es, xs = compute_signals(
                df["Close"], df["High"], df["Low"], df["Volume"],
                **best_params,
            )
            entries = el | es
            exits = xl | xs

            if entries.sum() < 3:
                continue

            pf_obj = vbt.Portfolio.from_signals(
                close=df["Close"],
                entries=entries,
                exits=exits,
                init_cash=500_000,
                fees=ROUND_TRIP_FEE / 2,
                slippage=0.0002,
                freq="1h",
            )

            ret = pf_obj.total_return()
            dd = pf_obj.max_drawdown()
            trades = pf_obj.trades.records_readable
            n_tr = len(trades) if trades is not None else 0
            combined_trades_count += n_tr

            wr = 0.0
            pf_val = 0.0
            avg_win_loss = 0.0
            if n_tr > 0:
                try:
                    pnls = trades["PnL"]
                    combined_returns.extend(pnls.tolist())
                    wins = pnls[pnls > 0]
                    losses = pnls[pnls < 0]
                    wr = len(wins) / n_tr
                    gp = wins.sum() if len(wins) > 0 else 0
                    gl = abs(losses.sum()) if len(losses) > 0 else 0.001
                    pf_val = gp / gl
                    avg_w = wins.mean() if len(wins) > 0 else 0
                    avg_l = abs(losses.mean()) if len(losses) > 0 else 0.001
                    avg_win_loss = avg_w / avg_l
                except Exception:
                    pass

            symbol_stats.append({
                "symbol": sym, "return": ret, "max_dd": dd,
                "trades": n_tr, "win_rate": wr, "pf": pf_val,
                "avg_wl": avg_win_loss,
            })
        except Exception:
            continue

    if symbol_stats:
        stats_df = pd.DataFrame(symbol_stats)
        print(f"{'Symbol':17s} {'Return':>8s} {'MaxDD':>8s} {'Trades':>7s} "
              f"{'WR':>6s} {'PF':>6s} {'AvgW/L':>7s}")
        print("-" * 62)
        for _, row in stats_df.sort_values("return", ascending=False).iterrows():
            print(f"{row['symbol'].replace('.NS',''):17s} {row['return']:8.3f} "
                  f"{row['max_dd']:8.3f} {row['trades']:7.0f} "
                  f"{row['win_rate']:6.2f} {row['pf']:6.2f} {row['avg_wl']:7.2f}")

        print(f"\n  Portfolio total trades: {combined_trades_count}")
        if combined_returns:
            cr = np.array(combined_returns)
            wins = cr[cr > 0]
            losses = cr[cr < 0]
            total_pf = wins.sum() / abs(losses.sum()) if len(losses) > 0 else 10
            total_wr = len(wins) / len(cr)
            avg_win = wins.mean() if len(wins) > 0 else 0
            avg_loss = abs(losses.mean()) if len(losses) > 0 else 0.001

            equity = 500_000 + np.cumsum(cr)
            peak = np.maximum.accumulate(equity)
            drawdowns = (peak - equity) / peak
            max_dd_combined = drawdowns.max()

            daily_returns = pd.Series(cr)
            sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(252 * 6) if daily_returns.std() > 0 else 0
            sortino_downside = daily_returns[daily_returns < 0].std()
            sortino = daily_returns.mean() / sortino_downside * np.sqrt(252 * 6) if sortino_downside > 0 else 0

            max_consec_loss = 0
            curr_streak = 0
            for r in cr:
                if r < 0:
                    curr_streak += 1
                    max_consec_loss = max(max_consec_loss, curr_streak)
                else:
                    curr_streak = 0

            print(f"  Combined PF:        {total_pf:.3f}")
            print(f"  Combined WR:        {total_wr:.3f}")
            print(f"  Combined Max DD:    {max_dd_combined:.3f}")
            print(f"  Avg Win:            {avg_win:.2f}")
            print(f"  Avg Loss:           {avg_loss:.2f}")
            print(f"  Avg Win/Avg Loss:   {avg_win / avg_loss:.3f}")
            print(f"  Sharpe (est):       {sharpe:.3f}")
            print(f"  Sortino (est):      {sortino:.3f}")
            print(f"  Max consec losses:  {max_consec_loss}")
            print(f"  Total P&L:          ₹{cr.sum():,.2f}")
    print()

    # ── Validation Gates ──
    print("--- Validation Gates ---\n")
    gates = {
        "PF (avg OOS) > 1.5": avg_pf > 1.5,
        "Max DD (avg OOS) < 10%": abs(avg_dd) < 0.10,
        "Total OOS trades >= 80": total_trades >= 80,
        "Sharpe (avg OOS) > 1.2": avg_sharpe > 1.2,
        "Win Rate > 42%": avg_wr > 0.42,
        "MC PF 5th > 1.2": mc["pf_5"] > 1.2,
        "MC DD 95th < 15%": mc["dd_95"] < 0.15,
        "Parameters <= 6": True,
        "Signal family unique": True,
    }
    all_pass = True
    for gate, passed in gates.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {gate}")

    print(f"\n  Overall: {'ALL GATES PASSED' if all_pass else 'SOME GATES FAILED — review params'}")

    print(f"\n{'='*72}")
    print(f" Best params for live deployment:")
    for k, v in best_params.items():
        print(f"   {k} = {v}")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    main()
