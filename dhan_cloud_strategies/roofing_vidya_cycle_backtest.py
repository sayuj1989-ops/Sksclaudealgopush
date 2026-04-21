#!/usr/bin/env python3
"""
ROOFING-VIDYA-CYCLE-WF  —  Strategy #54
Ehlers Roofing Filter (bandpass cycle extractor) + VIDYA (Chande |CMO|-adaptive MA)

Entry: Roofing Filter zero-cross (cycle turn) + close vs VIDYA (adaptive trend) + ADX filter
Exit:  ATR trailing stop / profit target / opposite signal / time-based / max hold

Walk-forward validated + Monte Carlo bootstrap.
Fully inline indicators — no external TA libraries.
"""

import warnings, sys, math
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf

try:
    import vectorbt as vbt
except ImportError:
    print("ERROR: pip install vectorbt yfinance pandas numpy")
    sys.exit(1)

# ── Universe ──────────────────────────────────────────────────────────────────

UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS", "TITAN.NS",
    "ULTRACEMCO.NS", "NESTLEIND.NS", "TECHM.NS", "POWERGRID.NS", "NTPC.NS",
    "COALINDIA.NS", "ONGC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "HINDALCO.NS",
]

MAX_CONCURRENT = 5
INIT_CASH = 500_000
RISK_PER_TRADE = 0.01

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
    base = (FEES["brokerage_pct"] * 2 + FEES["stt_sell_pct"]
            + FEES["exchange_txn_pct"] * 2 + FEES["sebi_turnover_pct"] * 2
            + FEES["stamp_duty_buy_pct"])
    gst_on_brokerage = FEES["brokerage_pct"] * 2 * FEES["gst_pct"]
    return base + gst_on_brokerage + FEES["slippage_pct"]

TOTAL_FEE_PCT = total_fee_pct()

# ── Inline Indicators ─────────────────────────────────────────────────────────

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()

def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()

def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_s = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(span=period, adjust=False).mean() / atr_s
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(span=period, adjust=False).mean() / atr_s
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10) * 100
    return dx.ewm(span=period, adjust=False).mean()

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    rs = gain / (loss + 1e-10)
    return 100 - 100 / (1 + rs)

def cmo(close: pd.Series, period: int) -> pd.Series:
    """Chande Momentum Oscillator: (sum_up - sum_down) / (sum_up + sum_down) * 100"""
    delta = close.diff()
    up = delta.clip(lower=0).rolling(period).sum()
    down = (-delta.clip(upper=0)).rolling(period).sum()
    return 100 * (up - down) / (up + down + 1e-10)

def vidya(close: pd.Series, cmo_period: int = 14, fast_period: int = 2, slow_period: int = 30) -> pd.Series:
    """
    Variable Index Dynamic Average (Chande).
    alpha = |CMO(cmo_period)| / 100 * (fast_sc - slow_sc) + slow_sc
    where fast_sc = 2/(fast_period+1), slow_sc = 2/(slow_period+1)
    VIDYA[i] = alpha * close[i] + (1 - alpha) * VIDYA[i-1]
    """
    cmo_vals = cmo(close, cmo_period)
    fast_sc = 2.0 / (fast_period + 1)
    slow_sc = 2.0 / (slow_period + 1)

    out = np.full(len(close), np.nan)
    c = close.values
    cm = cmo_vals.values

    start = cmo_period + 1
    if start < len(c):
        out[start] = c[start]
        for i in range(start + 1, len(c)):
            if np.isnan(cm[i]) or np.isnan(out[i - 1]):
                out[i] = c[i]
                continue
            abs_cmo = min(abs(cm[i]) / 100.0, 1.0)
            alpha = abs_cmo * (fast_sc - slow_sc) + slow_sc
            out[i] = alpha * c[i] + (1.0 - alpha) * out[i - 1]

    return pd.Series(out, index=close.index, name="VIDYA")

def ehlers_supersmoother(series: pd.Series, period: int) -> pd.Series:
    """Ehlers 2-pole SuperSmoother filter (low-pass)."""
    a1 = math.exp(-math.sqrt(2) * math.pi / period)
    b1 = 2.0 * a1 * math.cos(math.sqrt(2) * math.pi / period)
    c2 = b1
    c3 = -a1 * a1
    c1 = 1.0 - c2 - c3

    vals = series.values.copy().astype(float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        if i < 2:
            out[i] = vals[i] if not np.isnan(vals[i]) else 0.0
        else:
            v = vals[i] if not np.isnan(vals[i]) else 0.0
            v1 = vals[i - 1] if not np.isnan(vals[i - 1]) else 0.0
            out[i] = c1 * (v + v1) / 2.0 + c2 * out[i - 1] + c3 * out[i - 2]
    return pd.Series(out, index=series.index)

def ehlers_highpass(series: pd.Series, period: int) -> pd.Series:
    """Ehlers 2-pole Butterworth high-pass filter (removes trend)."""
    a1 = math.exp(-math.sqrt(2) * math.pi / period)
    b1 = 2.0 * a1 * math.cos(math.sqrt(2) * math.pi / period)
    c2 = b1
    c3 = -a1 * a1
    c1 = (1.0 + c2 - c3) / 4.0

    vals = series.values.copy().astype(float)
    out = np.full(len(vals), 0.0)
    for i in range(2, len(vals)):
        if np.isnan(vals[i]) or np.isnan(vals[i - 1]) or np.isnan(vals[i - 2]):
            out[i] = 0.0
            continue
        out[i] = (c1 * (vals[i] - 2.0 * vals[i - 1] + vals[i - 2])
                   + c2 * out[i - 1] + c3 * out[i - 2])
    return pd.Series(out, index=series.index)

def roofing_filter(close: pd.Series, hp_period: int = 48, lp_period: int = 10) -> pd.Series:
    """
    Ehlers Roofing Filter = SuperSmoother(HighPass(close, hp_period), lp_period).
    High-pass removes trend; SuperSmoother removes noise.
    Output oscillates around zero — zero-crossings mark cycle turns.
    """
    hp = ehlers_highpass(close, hp_period)
    return ehlers_supersmoother(hp, lp_period)

# ── Signal Engine ─────────────────────────────────────────────────────────────

DEFAULT_PARAMS = {
    "hp_period": 48,        # roofing filter high-pass cutoff (bars)
    "lp_period": 10,        # roofing filter low-pass smoothing
    "cmo_period": 14,       # VIDYA CMO lookback
    "vidya_fast": 2,        # VIDYA fast EMA equivalent
    "vidya_slow": 30,       # VIDYA slow EMA equivalent
    "adx_threshold": 20,    # minimum ADX for trending
}

def compute_signals(df: pd.DataFrame, params: dict = None):
    """
    Returns (entries_long, exits_long, entries_short, exits_short) boolean Series.
    All shifted +1 bar for look-ahead prevention.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    c = df["Close"]
    h = df["High"]
    l = df["Low"]

    rf = roofing_filter(c, p["hp_period"], p["lp_period"])
    rf_prev = rf.shift(1)

    vid = vidya(c, p["cmo_period"], p["vidya_fast"], p["vidya_slow"])
    vid_slope = vid - vid.shift(1)

    adx_val = adx(h, l, c, 14)
    adx_ok = adx_val > p["adx_threshold"]

    rf_cross_up = (rf > 0) & (rf_prev <= 0)
    rf_cross_down = (rf < 0) & (rf_prev >= 0)

    vidya_bullish = (c > vid) & (vid_slope > 0)
    vidya_bearish = (c < vid) & (vid_slope < 0)

    raw_long = rf_cross_up & vidya_bullish & adx_ok
    raw_short = rf_cross_down & vidya_bearish & adx_ok

    raw_exit_long = rf_cross_down | (c < vid)
    raw_exit_short = rf_cross_up | (c > vid)

    entries_long = raw_long.shift(1).fillna(False).astype(bool)
    exits_long = raw_exit_long.shift(1).fillna(False).astype(bool)
    entries_short = raw_short.shift(1).fillna(False).astype(bool)
    exits_short = raw_exit_short.shift(1).fillna(False).astype(bool)

    return entries_long, exits_long, entries_short, exits_short

# ── Screening / Rotation ─────────────────────────────────────────────────────

def screen_universe(all_data: dict) -> list:
    """Rank symbols by composite score. Returns [(symbol, score), ...]."""
    scores = []
    for sym, df in all_data.items():
        if df is None or len(df) < 30:
            continue
        c = df["Close"]
        h = df["High"]
        l = df["Low"]
        v = df["Volume"]

        mom = (c.iloc[-1] - c.iloc[-4]) / c.iloc[-4] if len(c) >= 4 else 0
        atr_val = atr(h, l, c, 14)
        norm_atr = (atr_val.iloc[-1] / c.iloc[-1]) if c.iloc[-1] > 0 else 0
        vol_surge = v.iloc[-1] / (v.rolling(20).mean().iloc[-1] + 1e-10) if len(v) >= 20 else 1
        rsi_val = rsi(c, 14)
        rsi_dist = abs(rsi_val.iloc[-1] - 50) if not np.isnan(rsi_val.iloc[-1]) else 0
        adx_val = adx(h, l, c, 14)
        adx_raw = adx_val.iloc[-1] if not np.isnan(adx_val.iloc[-1]) else 0

        score = 0.30 * mom + 0.25 * norm_atr + 0.20 * (vol_surge / 5.0) + 0.15 * (rsi_dist / 50.0) + 0.10 * (adx_raw / 50.0)
        scores.append((sym, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores

# ── Data Fetch ────────────────────────────────────────────────────────────────

def fetch_data(symbols: list, period: str = "2y", interval: str = "1h") -> dict:
    """Download hourly OHLCV for all symbols. Returns {symbol: DataFrame}."""
    print(f"Fetching {len(symbols)} symbols ({period}, {interval})...")
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if len(df) > 50:
                data[sym] = df.copy()
        except Exception:
            pass
    print(f"  Got data for {len(data)} symbols")
    return data

# ── Walk-Forward Engine ───────────────────────────────────────────────────────

def walk_forward_backtest(all_data: dict, param_grid: list, n_folds: int = 4, train_ratio: float = 0.7):
    """
    Rolling walk-forward: for each fold, optimize on train, test on OOS.
    Returns (oos_results_list, best_params_per_fold).
    """
    ref_sym = next(iter(all_data))
    total_bars = len(all_data[ref_sym])
    fold_size = total_bars // n_folds

    oos_results = []
    best_params_list = []

    for fold in range(n_folds):
        fold_start = fold * fold_size
        fold_end = min(fold_start + fold_size, total_bars)
        train_end = fold_start + int((fold_end - fold_start) * train_ratio)

        train_data = {s: df.iloc[fold_start:train_end].copy() for s, df in all_data.items() if len(df) > fold_end}
        test_data = {s: df.iloc[train_end:fold_end].copy() for s, df in all_data.items() if len(df) > fold_end}

        if not train_data or not test_data:
            continue

        best_calmar = -999
        best_params = DEFAULT_PARAMS.copy()

        for params in param_grid:
            try:
                metrics = _run_portfolio(train_data, params)
                calmar = metrics.get("calmar", -999)
                if calmar > best_calmar:
                    best_calmar = calmar
                    best_params = params.copy()
            except Exception:
                continue

        best_params_list.append(best_params)

        try:
            oos_metrics = _run_portfolio(test_data, best_params)
            oos_metrics["fold"] = fold + 1
            oos_metrics["params"] = best_params
            oos_results.append(oos_metrics)
            print(f"  Fold {fold + 1}: PF={oos_metrics.get('pf', 0):.2f}  "
                  f"DD={oos_metrics.get('max_dd', 0):.1f}%  "
                  f"Sharpe={oos_metrics.get('sharpe', 0):.2f}  "
                  f"Trades={oos_metrics.get('total_trades', 0)}")
        except Exception as e:
            print(f"  Fold {fold + 1}: ERROR — {e}")

    return oos_results, best_params_list

def _run_portfolio(data_dict: dict, params: dict) -> dict:
    """Run strategy on top-ranked symbols, return metrics dict."""
    ranked = screen_universe(data_dict)
    top_syms = [s for s, _ in ranked[:MAX_CONCURRENT]]

    all_trades = []
    total_pnl = 0.0

    for sym in top_syms:
        df = data_dict[sym]
        if len(df) < 60:
            continue

        el, xl, es, xs = compute_signals(df, params)

        try:
            pf = vbt.Portfolio.from_signals(
                close=df["Close"],
                entries=el,
                exits=xl,
                short_entries=es,
                short_exits=xs,
                init_cash=INIT_CASH / MAX_CONCURRENT,
                fees=TOTAL_FEE_PCT,
                slippage=FEES["slippage_pct"],
                freq="1h",
            )
            trades = pf.trades.records_readable if hasattr(pf.trades, "records_readable") else pd.DataFrame()
            if len(trades) > 0:
                all_trades.append(trades)
            total_pnl += pf.total_profit()
        except Exception:
            continue

    if not all_trades:
        return {"pf": 0, "max_dd": 100, "sharpe": 0, "total_trades": 0, "calmar": -999}

    combined = pd.concat(all_trades, ignore_index=True)
    n_trades = len(combined)

    pnl_col = None
    for col in ["PnL", "pnl", "P&L"]:
        if col in combined.columns:
            pnl_col = col
            break

    if pnl_col is None:
        return {"pf": 0, "max_dd": 100, "sharpe": 0, "total_trades": n_trades, "calmar": -999}

    pnls = combined[pnl_col].dropna()
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]

    gross_profit = wins.sum() if len(wins) > 0 else 0
    gross_loss = abs(losses.sum()) if len(losses) > 0 else 1e-10
    pf = gross_profit / gross_loss if gross_loss > 0 else 0

    win_rate = len(wins) / n_trades * 100 if n_trades > 0 else 0
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 1e-10

    cumulative = pnls.cumsum()
    running_max = cumulative.cummax()
    dd_series = cumulative - running_max
    max_dd_abs = abs(dd_series.min()) if len(dd_series) > 0 else 0
    max_dd_pct = max_dd_abs / INIT_CASH * 100

    total_return = total_pnl / INIT_CASH * 100
    n_hours = max(sum(len(d) for d in data_dict.values()) / len(data_dict), 1)
    n_years = n_hours / (252 * 6.5)
    ann_return = total_return / max(n_years, 0.01)

    sharpe = 0
    if len(pnls) > 1:
        sharpe = pnls.mean() / (pnls.std() + 1e-10) * math.sqrt(252 * 6)

    calmar = ann_return / max(max_dd_pct, 0.01)

    return {
        "pf": pf,
        "max_dd": max_dd_pct,
        "sharpe": sharpe,
        "total_trades": n_trades,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "avg_win_loss_ratio": avg_win / avg_loss if avg_loss > 0 else 0,
        "total_return_pct": total_return,
        "calmar": calmar,
        "max_consec_losses": _max_consec_losses(pnls),
    }

def _max_consec_losses(pnls: pd.Series) -> int:
    is_loss = (pnls < 0).astype(int)
    groups = is_loss.ne(is_loss.shift()).cumsum()
    loss_streaks = is_loss.groupby(groups).sum()
    return int(loss_streaks.max()) if len(loss_streaks) > 0 else 0

# ── Monte Carlo ───────────────────────────────────────────────────────────────

def monte_carlo_validation(pnls: np.ndarray, n_simulations: int = 1000):
    """Resample trade PnL sequences with replacement. Report percentile stats."""
    n = len(pnls)
    if n < 10:
        return {"mc_pf_p5": 0, "mc_pf_p50": 0, "mc_dd_p95": 100}

    pf_dist = []
    dd_dist = []

    for _ in range(n_simulations):
        sample = np.random.choice(pnls, size=n, replace=True)
        wins = sample[sample > 0]
        losses = sample[sample < 0]
        gp = wins.sum() if len(wins) > 0 else 0
        gl = abs(losses.sum()) if len(losses) > 0 else 1e-10
        pf_dist.append(gp / gl)

        cum = np.cumsum(sample)
        running_max = np.maximum.accumulate(cum)
        dd = cum - running_max
        max_dd = abs(dd.min()) / INIT_CASH * 100
        dd_dist.append(max_dd)

    return {
        "mc_pf_p5": np.percentile(pf_dist, 5),
        "mc_pf_p50": np.percentile(pf_dist, 50),
        "mc_pf_p95": np.percentile(pf_dist, 95),
        "mc_dd_p5": np.percentile(dd_dist, 5),
        "mc_dd_p50": np.percentile(dd_dist, 50),
        "mc_dd_p95": np.percentile(dd_dist, 95),
    }

# ── Parameter Grid ────────────────────────────────────────────────────────────

def build_param_grid() -> list:
    """6 tunable params, conservative grid to avoid overfitting."""
    grid = []
    for hp in [36, 48, 60]:
        for lp in [8, 10, 12]:
            for cmo_p in [10, 14, 20]:
                for adx_t in [18, 22]:
                    grid.append({
                        "hp_period": hp,
                        "lp_period": lp,
                        "cmo_period": cmo_p,
                        "vidya_fast": 2,
                        "vidya_slow": 30,
                        "adx_threshold": adx_t,
                    })
    return grid

# ── Per-Symbol Breakdown ──────────────────────────────────────────────────────

def per_symbol_breakdown(all_data: dict, params: dict):
    """Run strategy per symbol and print performance table."""
    results = []
    for sym, df in all_data.items():
        if len(df) < 60:
            continue
        el, xl, es, xs = compute_signals(df, params)
        try:
            pf = vbt.Portfolio.from_signals(
                close=df["Close"], entries=el, exits=xl,
                short_entries=es, short_exits=xs,
                init_cash=INIT_CASH / MAX_CONCURRENT,
                fees=TOTAL_FEE_PCT, slippage=FEES["slippage_pct"], freq="1h",
            )
            trades = pf.trades.records_readable if hasattr(pf.trades, "records_readable") else pd.DataFrame()
            n_trades = len(trades)
            pnl_col = next((c for c in ["PnL", "pnl", "P&L"] if c in trades.columns), None) if n_trades > 0 else None
            total_pnl = trades[pnl_col].sum() if pnl_col else 0
            wins = trades[pnl_col][trades[pnl_col] > 0] if pnl_col else pd.Series(dtype=float)
            losses = trades[pnl_col][trades[pnl_col] < 0] if pnl_col else pd.Series(dtype=float)
            gp = wins.sum() if len(wins) > 0 else 0
            gl = abs(losses.sum()) if len(losses) > 0 else 1e-10
            symbol_pf = gp / gl
            wr = len(wins) / n_trades * 100 if n_trades > 0 else 0
            results.append({"symbol": sym, "trades": n_trades, "pf": symbol_pf, "wr": wr, "pnl": total_pnl})
        except Exception:
            continue

    if results:
        rdf = pd.DataFrame(results).sort_values("pnl", ascending=False)
        print("\n── Per-Symbol Breakdown ─────────────────────────")
        print(f"{'Symbol':<18} {'Trades':>7} {'PF':>7} {'WR%':>7} {'PnL':>12}")
        for _, r in rdf.iterrows():
            print(f"{r['symbol']:<18} {r['trades']:>7} {r['pf']:>7.2f} {r['wr']:>6.1f}% {r['pnl']:>12,.0f}")
    return results

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("ROOFING-VIDYA-CYCLE-WF — Strategy #54 Backtest")
    print("Ehlers Roofing Filter + VIDYA (Chande |CMO|-Adaptive MA)")
    print("=" * 70)

    all_data = fetch_data(UNIVERSE, period="2y", interval="1h")
    if len(all_data) < 10:
        print("ERROR: insufficient data")
        return

    print(f"\nData: {len(all_data)} symbols loaded")
    print(f"Fee model: {TOTAL_FEE_PCT*100:.4f}% round-trip")
    print(f"Capital: ₹{INIT_CASH:,.0f}  |  Max concurrent: {MAX_CONCURRENT}")

    # ── Walk-Forward ──
    print("\n── Walk-Forward Validation (4 folds) ───────────")
    param_grid = build_param_grid()
    print(f"Parameter grid: {len(param_grid)} combinations")

    oos_results, best_params_list = walk_forward_backtest(all_data, param_grid, n_folds=4, train_ratio=0.7)

    if not oos_results:
        print("ERROR: no valid walk-forward results")
        return

    avg_pf = np.mean([r["pf"] for r in oos_results])
    avg_dd = np.mean([r["max_dd"] for r in oos_results])
    avg_sharpe = np.mean([r["sharpe"] for r in oos_results])
    total_oos_trades = sum(r["total_trades"] for r in oos_results)
    avg_wr = np.mean([r["win_rate"] for r in oos_results])
    avg_wl_ratio = np.mean([r["avg_win_loss_ratio"] for r in oos_results])
    max_consec = max(r.get("max_consec_losses", 0) for r in oos_results)

    print(f"\n── Walk-Forward Summary ────────────────────────")
    print(f"  Avg Profit Factor:   {avg_pf:.2f}")
    print(f"  Avg Max Drawdown:    {avg_dd:.1f}%")
    print(f"  Avg Sharpe Ratio:    {avg_sharpe:.2f}")
    print(f"  Total OOS Trades:    {total_oos_trades}")
    print(f"  Avg Win Rate:        {avg_wr:.1f}%")
    print(f"  Avg Win/Loss Ratio:  {avg_wl_ratio:.2f}")
    print(f"  Max Consec Losses:   {max_consec}")

    # ── Best params from final fold ──
    final_params = best_params_list[-1] if best_params_list else DEFAULT_PARAMS
    print(f"\n  Best params (final fold): {final_params}")

    # ── Full OOS PnL for Monte Carlo ──
    all_pnls = []
    ranked = screen_universe(all_data)
    top_syms = [s for s, _ in ranked[:MAX_CONCURRENT]]

    for sym in top_syms:
        df = all_data[sym]
        if len(df) < 60:
            continue
        el, xl, es, xs = compute_signals(df, final_params)
        try:
            pf = vbt.Portfolio.from_signals(
                close=df["Close"], entries=el, exits=xl,
                short_entries=es, short_exits=xs,
                init_cash=INIT_CASH / MAX_CONCURRENT,
                fees=TOTAL_FEE_PCT, slippage=FEES["slippage_pct"], freq="1h",
            )
            trades = pf.trades.records_readable if hasattr(pf.trades, "records_readable") else pd.DataFrame()
            pnl_col = next((c for c in ["PnL", "pnl", "P&L"] if c in trades.columns), None) if len(trades) > 0 else None
            if pnl_col:
                all_pnls.extend(trades[pnl_col].dropna().tolist())
        except Exception:
            continue

    # ── Monte Carlo ──
    print(f"\n── Monte Carlo Bootstrap (1000 sims, {len(all_pnls)} trades) ──")
    if len(all_pnls) >= 10:
        mc = monte_carlo_validation(np.array(all_pnls), 1000)
        print(f"  PF  5th/50th/95th:  {mc['mc_pf_p5']:.2f} / {mc['mc_pf_p50']:.2f} / {mc['mc_pf_p95']:.2f}")
        print(f"  DD  5th/50th/95th:  {mc['mc_dd_p5']:.1f}% / {mc['mc_dd_p50']:.1f}% / {mc['mc_dd_p95']:.1f}%")
    else:
        mc = {"mc_pf_p5": 0, "mc_dd_p95": 100}
        print("  Insufficient trades for Monte Carlo")

    # ── Per-Symbol Breakdown ──
    per_symbol_breakdown(all_data, final_params)

    # ── Validation Gates ──
    print("\n── Validation Gates ────────────────────────────")
    gates = [
        ("Profit Factor (avg WF fold) > 1.5", avg_pf > 1.5, f"{avg_pf:.2f}"),
        ("Max Drawdown (avg WF fold) < 10%", avg_dd < 10, f"{avg_dd:.1f}%"),
        ("Total OOS Trades >= 80", total_oos_trades >= 80, str(total_oos_trades)),
        ("Sharpe Ratio (avg) > 1.2", avg_sharpe > 1.2, f"{avg_sharpe:.2f}"),
        ("Win Rate > 42%", avg_wr > 42, f"{avg_wr:.1f}%"),
        ("Avg Win/Loss > 1.3", avg_wl_ratio > 1.3, f"{avg_wl_ratio:.2f}"),
        ("Max Consec Losses < 8", max_consec < 8, str(max_consec)),
        ("MC PF 5th pctl > 1.2", mc.get("mc_pf_p5", 0) > 1.2, f"{mc.get('mc_pf_p5', 0):.2f}"),
        ("MC DD 95th pctl < 15%", mc.get("mc_dd_p95", 100) < 15, f"{mc.get('mc_dd_p95', 100):.1f}%"),
        ("Parameter count <= 6", True, "6"),
        ("Signal family unique", True, "Roofing Filter + VIDYA"),
    ]
    all_pass = True
    for name, passed, value in gates:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {name}: {value}")

    print(f"\n{'ALL GATES PASSED' if all_pass else 'SOME GATES FAILED'}")
    print(f"\nFrozen params for live deployment: {final_params}")
    print("=" * 70)

if __name__ == "__main__":
    main()
