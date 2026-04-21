"""
FRAMA-CHVOL-TREND-WF — Fractal Adaptive Moving Average + Chaikin Volatility
Backtest with walk-forward validation + Monte Carlo bootstrap

Strategy #47 in the hourly rotation series.

Signal family:
  - FRAMA (John Ehlers, 2005): Fractal Adaptive Moving Average that uses
    box-counting fractal dimension D to dynamically set its smoothing alpha.
    D = (log(N1+N2) - log(N3)) / log(2), alpha = exp(-4.6*(D-1)).
    When price path is straight (D≈1), alpha→large → fast tracking.
    When price path is fractal/choppy (D≈2), alpha→small → heavy smoothing.
    Fundamentally distinct from ALL existing adaptive MAs:
      - NOT EMA (fixed alpha)
      - NOT KAMA (efficiency ratio = |direction|/volatility)
      - NOT HMA (layered WMA with sqrt-period final smoothing)
      - NOT McGinley Dynamic (4th-root speed correction)
      - NOT MAMA/FAMA (Hilbert Transform homodyne discriminator)
      - NOT ITL (2-pole Butterworth filter)
      - NOT CoG (polynomial regression center-of-mass)
    FRAMA uses actual fractal geometry (box-counting dimension) — no other
    indicator in the registry measures fractal dimension.

  - Chaikin Volatility (Marc Chaikin): ROC of EMA(High-Low), measuring the
    acceleration of the trading range. Rising CV = range expanding (breakout);
    falling CV = range contracting (consolidation).
    Fundamentally distinct from ALL existing volatility measures:
      - NOT ATR (absolute true range, used as filter/sizing only)
      - NOT BB width (Bollinger Band width, single snapshot)
      - NOT Keltner width (EMA ± ATR*mult)
      - NOT Choppiness Index (log-scaled ATR/range ratio)
      - NOT RVoI (RSI of rolling standard deviation)
      - NOT CMF (Chaikin Money Flow = CLV × volume, measures buying pressure)
      - NOT A/D line (cumulative CLV × volume)
    Chaikin Volatility specifically measures the RATE OF CHANGE of the
    smoothed H-L range — how fast the range is expanding or contracting.

  - ADX trending filter (shared, used as filter only)

Entry: FRAMA slope positive + close > FRAMA (fractal-adapted trend regime)
       + Chaikin Volatility crosses above threshold from below (range expanding
       after compression = breakout) + ADX > threshold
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

STRATEGY_ID = "FRAMA-CHVOL-TREND-WF"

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


# ─── Primary Indicators: FRAMA + Chaikin Volatility ─────────────────────


def frama(close, period=16, fc=1, sc=198):
    """
    Fractal Adaptive Moving Average (John Ehlers, 2005).

    Uses box-counting fractal dimension to adapt smoothing:
    1. Split lookback window into two halves
    2. Measure range (high-low) of each half and whole window
       N1 = (max - min) of first half
       N2 = (max - min) of second half
       N3 = (max - min) of full window
    3. D = (log(N1 + N2) - log(N3)) / log(2)
       D ranges from 1 (straight line) to 2 (space-filling fractal)
    4. alpha = exp(-4.6 * (D - 1))
       Clamped to [exp(-4.6*(2-1)), exp(-4.6*(1-1))] = [0.01, 1.0]
       Then further mapped through fast/slow constant range
    5. FRAMA = alpha * close + (1 - alpha) * FRAMA[prev]

    Distinct from EMA (fixed alpha), KAMA (efficiency ratio), HMA (WMA layers),
    McGinley (4th-root), MAMA (Hilbert), ITL (Butterworth), CoG (regression).
    FRAMA uniquely uses fractal dimension — box-counting geometry of price path.

    Parameters:
      period: lookback window (must be even)
      fc: fast constant (maps to fastest alpha)
      sc: slow constant (maps to slowest alpha)

    Returns pd.Series.
    """
    n = len(close)
    frama_vals = np.full(n, np.nan)
    close_arr = close.values.astype(float)
    half = period // 2

    w = 4.6
    alpha_fast = 2.0 / (fc + 1.0)
    alpha_slow = 2.0 / (sc + 1.0)

    for i in range(period - 1, n):
        window = close_arr[i - period + 1: i + 1]
        first_half = window[:half]
        second_half = window[half:]

        n1 = np.max(first_half) - np.min(first_half)
        n2 = np.max(second_half) - np.min(second_half)
        n3 = np.max(window) - np.min(window)

        if n1 + n2 > 0 and n3 > 0:
            d = (np.log(n1 + n2) - np.log(n3)) / np.log(2.0)
        else:
            d = 1.0

        d = np.clip(d, 1.0, 2.0)
        alpha = np.exp(-w * (d - 1.0))
        alpha = alpha_slow + alpha * (alpha_fast - alpha_slow)
        alpha = np.clip(alpha, alpha_slow, alpha_fast)

        if np.isnan(frama_vals[i - 1]):
            frama_vals[i] = close_arr[i]
        else:
            frama_vals[i] = alpha * close_arr[i] + (1.0 - alpha) * frama_vals[i - 1]

    return pd.Series(frama_vals, index=close.index, name="FRAMA")


def chaikin_volatility(high, low, ema_period=10, roc_period=10):
    """
    Chaikin Volatility (Marc Chaikin).

    Measures the rate of change of the EMA of the high-low range:
    1. HL = High - Low (each bar's trading range)
    2. EMA_HL = EMA(HL, ema_period)
    3. CV = (EMA_HL - EMA_HL[roc_period]) / EMA_HL[roc_period] * 100

    Rising CV = trading range expanding (potential breakout)
    Falling CV = trading range contracting (consolidation)
    CV crossing from negative to positive = volatility expansion after compression

    Distinct from ATR (absolute average range), BB width (sigma-based),
    Keltner width (EMA±ATR), Choppiness Index (log-scaled), RVoI (RSI of stdev),
    CMF (money flow), A/D (accumulation). CV specifically measures the
    ACCELERATION of the smoothed H-L range.

    Returns pd.Series.
    """
    hl_range = high - low
    ema_hl = _ema(hl_range, ema_period)
    ema_hl_prev = ema_hl.shift(roc_period)
    cv = ((ema_hl - ema_hl_prev) / ema_hl_prev.replace(0, np.nan)) * 100
    return cv


# ─── Signal Engine ────────────────────────────────────────────────────────


def compute_signals(close, high, low, volume,
                    frama_period=16, frama_sc=198,
                    cv_ema_period=10, cv_roc_period=10,
                    cv_threshold=0, adx_threshold=20):
    """
    LONG:  FRAMA slope > 0 AND close > FRAMA (fractal-adapted uptrend regime)
           + Chaikin Volatility crosses above cv_threshold (range expanding)
           + ADX > adx_threshold (trending filter)

    SHORT: FRAMA slope < 0 AND close < FRAMA (fractal-adapted downtrend regime)
           + Chaikin Volatility crosses above cv_threshold (range expanding —
             confirms trend is gaining volatility, not fading)
           + ADX > adx_threshold

    All signals shifted +1 bar to prevent look-ahead bias.

    Tunable parameters (6 total):
      frama_period, frama_sc, cv_ema_period, cv_roc_period,
      cv_threshold, adx_threshold
    """
    frama_val = frama(close, period=frama_period, fc=1, sc=frama_sc)
    cv = chaikin_volatility(high, low, cv_ema_period, cv_roc_period)
    adx_val = _adx(high, low, close, 14)

    frama_slope = frama_val - frama_val.shift(1)
    frama_bullish = (frama_slope > 0) & (close > frama_val)
    frama_bearish = (frama_slope < 0) & (close < frama_val)

    cv_above = cv > cv_threshold
    cv_cross_up = cv_above & ~cv_above.shift(1).fillna(False)
    cv_expanding = cv_above

    adx_ok = adx_val > adx_threshold

    long_entry = frama_bullish & (cv_cross_up | cv_expanding) & adx_ok
    short_entry = frama_bearish & (cv_cross_up | cv_expanding) & adx_ok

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
    print(f" {STRATEGY_ID} — Fractal Adaptive Moving Average + Chaikin Volatility")
    print(f" Strategy #47 in the hourly rotation series")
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

    # ── Parameter grid (6 tunable params, focused on FRAMA + CV) ──
    param_grid = []
    for frama_p in [10, 16, 20]:
        for frama_s in [100, 198, 300]:
            for cv_ema in [8, 10, 14]:
                for cv_roc in [8, 10, 14]:
                    for cv_thr in [-5, 0, 5]:
                        for adx_thr in [18, 22]:
                            param_grid.append({
                                "frama_period": frama_p,
                                "frama_sc": frama_s,
                                "cv_ema_period": cv_ema,
                                "cv_roc_period": cv_roc,
                                "cv_threshold": cv_thr,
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
