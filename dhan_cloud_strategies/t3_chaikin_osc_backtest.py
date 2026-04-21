#!/usr/bin/env python3
"""
T3-CHAIK-OSC-WF  —  Strategy #55
T3 Tillson Moving Average + Chaikin Oscillator

T3: Triple application of Generalized DEMA with volume factor (6th-order EMA polynomial).
    Slope + close position = ultra-smooth trend direction with near-zero lag.
Chaikin Oscillator: EMA(fast, A/D) - EMA(slow, A/D) = momentum of accumulation/distribution.
    CO > 0 and rising = money flow accelerating into the asset.

Entry: T3 slope positive + close > T3 + CO > 0 (long), mirror for short.
Exit:  ATR trailing stop, profit target, opposite signal, time-based, or max bars.

Walk-forward validated (5 folds) + Monte Carlo bootstrap (1000 resamples).
"""

import warnings
warnings.filterwarnings("ignore")

import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
import vectorbt as vbt

# ── Universe ──────────────────────────────────────────────────────────
UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS", "TITAN.NS",
    "ULTRACEMCO.NS", "NESTLEIND.NS", "TECHM.NS", "POWERGRID.NS", "NTPC.NS",
    "COALINDIA.NS", "ONGC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "HINDALCO.NS",
]

STRATEGY_ID = "T3-CHAIK-OSC-WF"

# ── Fee model (Indian equity, round-trip) ─────────────────────────────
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
    b = FEES["brokerage_pct"]
    stt = FEES["stt_sell_pct"]
    exch = FEES["exchange_txn_pct"]
    sebi = FEES["sebi_turnover_pct"]
    gst = FEES["gst_pct"]
    stamp = FEES["stamp_duty_buy_pct"]
    base = 2 * b + stt + 2 * exch + 2 * sebi + stamp
    return base + (2 * b + 2 * exch) * gst + FEES["slippage_pct"]

TOTAL_FEE = total_fee_pct()

# ── Constants ─────────────────────────────────────────────────────────
INIT_CASH = 500_000
MAX_CONCURRENT = 5
RISK_PER_TRADE = 0.01

# ── Default parameters (tunable, max 6) ──────────────────────────────
DEFAULT_PARAMS = {
    "t3_period": 8,
    "t3_vfactor": 0.7,
    "co_fast": 3,
    "co_slow": 10,
    "adx_threshold": 20,
    "atr_trail_mult": 1.5,
}


# ═══════════════════════════════════════════════════════════════════════
# INDICATOR FUNCTIONS (all inline, no external TA libs)
# ═══════════════════════════════════════════════════════════════════════

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def t3(close, period=8, vfactor=0.7):
    """Tillson T3: triple GDEMA with volume factor."""
    vf = vfactor
    c1 = -(vf ** 3)
    c2 = 3 * vf ** 2 + 3 * vf ** 3
    c3 = -6 * vf ** 2 - 3 * vf - 3 * vf ** 3
    c4 = 1 + 3 * vf + vf ** 3 + 3 * vf ** 2

    e1 = ema(close, period)
    e2 = ema(e1, period)
    e3 = ema(e2, period)
    e4 = ema(e3, period)
    e5 = ema(e4, period)
    e6 = ema(e5, period)
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def ad_line(high, low, close, volume):
    """Accumulation / Distribution line."""
    hl_range = high - low
    clv = ((close - low) - (high - close)) / hl_range.replace(0, np.nan)
    clv = clv.fillna(0)
    return (clv * volume).cumsum()


def chaikin_oscillator(high, low, close, volume, fast=3, slow=10):
    """EMA(fast, A/D) - EMA(slow, A/D) — momentum of accumulation."""
    ad = ad_line(high, low, close, volume)
    return ema(ad, fast) - ema(ad, slow)


def atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def adx(high, low, close, period=14):
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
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


def rsi(close, period=14):
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


# ═══════════════════════════════════════════════════════════════════════
# SCREENING & RANKING
# ═══════════════════════════════════════════════════════════════════════

def compute_composite_score(df):
    """Rank a single symbol by the 5-factor composite."""
    c = df["Close"]
    v = df["Volume"]
    h = df["High"]
    l = df["Low"]

    mom = c.pct_change(3).iloc[-1] if len(c) > 3 else 0
    atr_val = atr(h, l, c, 14)
    vol_norm = (atr_val / c).iloc[-1] if len(c) > 14 else 0
    v_sma = v.rolling(20).mean()
    vol_surge = (v / v_sma).iloc[-1] if len(v) > 20 else 1
    rsi_dist = abs(rsi(c, 14).iloc[-1] - 50) / 50 if len(c) > 14 else 0
    adx_val = adx(h, l, c, 14).iloc[-1] if len(c) > 14 else 0

    return 0.30 * mom + 0.25 * vol_norm + 0.20 * vol_surge + 0.15 * rsi_dist + 0.10 * (adx_val / 100)


# ═══════════════════════════════════════════════════════════════════════
# SIGNAL ENGINE
# ═══════════════════════════════════════════════════════════════════════

def generate_signals(df, params):
    """Generate +1 (long), -1 (short), 0 (flat) signals for a single symbol."""
    c = df["Close"].copy()
    h = df["High"].copy()
    l = df["Low"].copy()
    v = df["Volume"].copy()

    t3_val = t3(c, params["t3_period"], params["t3_vfactor"])
    co = chaikin_oscillator(h, l, c, v, params["co_fast"], params["co_slow"])
    adx_val = adx(h, l, c, 14)
    atr_val = atr(h, l, c, 14)

    t3_slope = t3_val.diff()
    co_slope = co.diff()

    long_cond = (
        (t3_slope > 0)
        & (c > t3_val)
        & (co > 0)
        & (co_slope > 0)
        & (adx_val > params["adx_threshold"])
    )
    short_cond = (
        (t3_slope < 0)
        & (c < t3_val)
        & (co < 0)
        & (co_slope < 0)
        & (adx_val > params["adx_threshold"])
    )

    signal = pd.Series(0, index=c.index)
    signal[long_cond] = 1
    signal[short_cond] = -1

    signal = signal.shift(1).fillna(0).astype(int)
    return signal, atr_val


def signals_to_entries_exits(signal, close, atr_val, params):
    """Convert raw signal series into entry/exit arrays for vectorbt."""
    n = len(signal)
    long_entries = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    position = 0  # 0=flat, 1=long, -1=short
    entry_price = 0.0
    highest_since = 0.0
    lowest_since = np.inf
    bars_held = 0
    trail_mult = params["atr_trail_mult"]
    tp_mult = 2.5

    sig = signal.values
    cl = close.values
    at = atr_val.values

    for i in range(n):
        if position == 0:
            if sig[i] == 1:
                long_entries[i] = True
                position = 1
                entry_price = cl[i]
                highest_since = cl[i]
                bars_held = 0
            elif sig[i] == -1:
                short_entries[i] = True
                position = -1
                entry_price = cl[i]
                lowest_since = cl[i]
                bars_held = 0
        elif position == 1:
            bars_held += 1
            highest_since = max(highest_since, cl[i])
            trail_stop = highest_since - trail_mult * at[i]
            tp = entry_price + tp_mult * at[i]
            if cl[i] < trail_stop or cl[i] >= tp or sig[i] == -1 or bars_held >= 4:
                long_exits[i] = True
                position = 0
                if sig[i] == -1:
                    short_entries[i] = True
                    position = -1
                    entry_price = cl[i]
                    lowest_since = cl[i]
                    bars_held = 0
        elif position == -1:
            bars_held += 1
            lowest_since = min(lowest_since, cl[i])
            trail_stop = lowest_since + trail_mult * at[i]
            tp = entry_price - tp_mult * at[i]
            if cl[i] > trail_stop or cl[i] <= tp or sig[i] == 1 or bars_held >= 4:
                short_exits[i] = True
                position = 0
                if sig[i] == 1:
                    long_entries[i] = True
                    position = 1
                    entry_price = cl[i]
                    highest_since = cl[i]
                    bars_held = 0

    return long_entries, long_exits, short_entries, short_exits


# ═══════════════════════════════════════════════════════════════════════
# DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════

def fetch_data(symbols, period="2y", interval="1h"):
    """Fetch hourly OHLCV from yfinance."""
    all_data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df.empty or len(df) < 100:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df.dropna(subset=["Close", "Volume"], inplace=True)
            if len(df) >= 100:
                all_data[sym] = df
        except Exception:
            continue
    return all_data


# ═══════════════════════════════════════════════════════════════════════
# WALK-FORWARD ENGINE
# ═══════════════════════════════════════════════════════════════════════

def run_single_backtest(all_data, params, start_idx=None, end_idx=None):
    """Run strategy across universe for a given data slice, return combined trades."""
    all_trades = []

    for sym, full_df in all_data.items():
        df = full_df.iloc[start_idx:end_idx].copy() if start_idx is not None else full_df.copy()
        if len(df) < 60:
            continue

        signal, atr_val = generate_signals(df, params)
        le, lx, se, sx = signals_to_entries_exits(signal, df["Close"], atr_val, params)

        close_arr = df["Close"].values
        n = len(close_arr)
        trades = []
        i = 0
        while i < n:
            if le[i]:
                entry_p = close_arr[i]
                for j in range(i + 1, n):
                    if lx[j]:
                        exit_p = close_arr[j]
                        pnl_pct = (exit_p - entry_p) / entry_p - TOTAL_FEE
                        trades.append({
                            "symbol": sym,
                            "direction": "long",
                            "entry_price": entry_p,
                            "exit_price": exit_p,
                            "pnl_pct": pnl_pct,
                            "bars_held": j - i,
                            "entry_idx": i,
                            "exit_idx": j,
                        })
                        i = j + 1
                        break
                else:
                    i += 1
                continue
            if se[i]:
                entry_p = close_arr[i]
                for j in range(i + 1, n):
                    if sx[j]:
                        exit_p = close_arr[j]
                        pnl_pct = (entry_p - exit_p) / entry_p - TOTAL_FEE
                        trades.append({
                            "symbol": sym,
                            "direction": "short",
                            "entry_price": entry_p,
                            "exit_price": exit_p,
                            "pnl_pct": pnl_pct,
                            "bars_held": j - i,
                            "entry_idx": i,
                            "exit_idx": j,
                        })
                        i = j + 1
                        break
                else:
                    i += 1
                continue
            i += 1

        all_trades.extend(trades)

    return pd.DataFrame(all_trades) if all_trades else pd.DataFrame()


def compute_metrics(trades_df):
    """Compute strategy metrics from a trades DataFrame."""
    if trades_df.empty or len(trades_df) < 2:
        return {
            "pf": 0, "sharpe": 0, "max_dd_pct": 100, "win_rate": 0,
            "total_trades": 0, "avg_win_loss": 0, "max_consec_loss": 0,
            "total_return_pct": 0, "sortino": 0, "calmar": 0, "avg_bars": 0,
        }

    pnls = trades_df["pnl_pct"].values
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    gross_profit = wins.sum() if len(wins) else 0
    gross_loss = abs(losses.sum()) if len(losses) else 1e-9
    pf = gross_profit / max(gross_loss, 1e-9)

    total_return = (1 + pd.Series(pnls)).cumprod()
    running_max = total_return.cummax()
    drawdown = (total_return - running_max) / running_max
    max_dd = abs(drawdown.min()) * 100

    avg = pnls.mean()
    std = pnls.std() if pnls.std() > 0 else 1e-9
    sharpe = (avg / std) * np.sqrt(252 * 6)

    downside = pnls[pnls < 0].std() if len(pnls[pnls < 0]) > 1 else 1e-9
    sortino = (avg / downside) * np.sqrt(252 * 6)

    total_ret_pct = (total_return.iloc[-1] - 1) * 100
    calmar = total_ret_pct / max(max_dd, 1e-9)

    wr = len(wins) / len(pnls) * 100
    avg_win = wins.mean() if len(wins) else 0
    avg_loss = abs(losses.mean()) if len(losses) else 1e-9
    avg_wl = avg_win / max(avg_loss, 1e-9)

    consec = 0
    max_consec = 0
    for p in pnls:
        if p <= 0:
            consec += 1
            max_consec = max(max_consec, consec)
        else:
            consec = 0

    return {
        "pf": round(pf, 3),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "max_dd_pct": round(max_dd, 2),
        "win_rate": round(wr, 2),
        "total_trades": len(pnls),
        "avg_win_loss": round(avg_wl, 3),
        "max_consec_loss": max_consec,
        "total_return_pct": round(total_ret_pct, 2),
        "avg_bars": round(trades_df["bars_held"].mean(), 1),
    }


def walk_forward(all_data, param_grid, n_folds=5, train_ratio=0.7):
    """Walk-forward validation: train on each fold, test OOS."""
    min_len = min(len(df) for df in all_data.values())
    fold_size = min_len // n_folds
    if fold_size < 100:
        print(f"WARNING: fold_size={fold_size} is small, reducing folds")
        n_folds = max(2, min_len // 100)
        fold_size = min_len // n_folds

    oos_results = []
    fold_metrics = []

    for fold in range(n_folds):
        start = fold * fold_size
        end = start + fold_size
        train_end = start + int(fold_size * train_ratio)

        best_calmar = -np.inf
        best_params = DEFAULT_PARAMS.copy()

        for p in param_grid:
            train_trades = run_single_backtest(all_data, p, start, train_end)
            if train_trades.empty:
                continue
            m = compute_metrics(train_trades)
            if m["calmar"] > best_calmar and m["total_trades"] >= 10:
                best_calmar = m["calmar"]
                best_params = p.copy()

        oos_trades = run_single_backtest(all_data, best_params, train_end, end)
        if not oos_trades.empty:
            m = compute_metrics(oos_trades)
            m["fold"] = fold + 1
            m["params"] = best_params
            fold_metrics.append(m)
            oos_results.append(oos_trades)

    combined_oos = pd.concat(oos_results, ignore_index=True) if oos_results else pd.DataFrame()
    return combined_oos, fold_metrics


def monte_carlo(trades_df, n_sims=1000):
    """Monte Carlo bootstrap: resample trade sequences."""
    if trades_df.empty:
        return {}
    pnls = trades_df["pnl_pct"].values
    n = len(pnls)

    pf_dist = []
    dd_dist = []

    rng = np.random.default_rng(42)
    for _ in range(n_sims):
        sample = rng.choice(pnls, size=n, replace=True)
        wins = sample[sample > 0].sum()
        losses_abs = abs(sample[sample <= 0].sum())
        pf_dist.append(wins / max(losses_abs, 1e-9))

        equity = np.cumprod(1 + sample)
        running_max = np.maximum.accumulate(equity)
        dd = ((equity - running_max) / running_max).min()
        dd_dist.append(abs(dd) * 100)

    pf_arr = np.array(pf_dist)
    dd_arr = np.array(dd_dist)

    return {
        "mc_pf_p5": round(np.percentile(pf_arr, 5), 3),
        "mc_pf_p50": round(np.percentile(pf_arr, 50), 3),
        "mc_pf_p95": round(np.percentile(pf_arr, 95), 3),
        "mc_dd_p5": round(np.percentile(dd_arr, 5), 2),
        "mc_dd_p50": round(np.percentile(dd_arr, 50), 2),
        "mc_dd_p95": round(np.percentile(dd_arr, 95), 2),
        "prob_ruin": round(np.mean(dd_arr > 25) * 100, 2),
    }


def build_param_grid():
    """Cartesian grid over the 6 tunable parameters."""
    from itertools import product

    t3_periods = [6, 8, 10]
    t3_vfs = [0.6, 0.7, 0.8]
    co_fasts = [3, 5]
    co_slows = [8, 10, 14]
    adx_ths = [18, 22]
    atr_mults = [1.5, 2.0]

    grid = []
    for tp, vf, cf, cs, ath, am in product(t3_periods, t3_vfs, co_fasts, co_slows, adx_ths, atr_mults):
        if cf >= cs:
            continue
        grid.append({
            "t3_period": tp,
            "t3_vfactor": vf,
            "co_fast": cf,
            "co_slow": cs,
            "adx_threshold": ath,
            "atr_trail_mult": am,
        })
    return grid


def per_symbol_breakdown(trades_df):
    """Per-symbol performance summary."""
    if trades_df.empty:
        return
    print("\n── Per-Symbol Breakdown ──────────────────────────────")
    grouped = trades_df.groupby("symbol")
    rows = []
    for sym, grp in grouped:
        m = compute_metrics(grp)
        rows.append({
            "symbol": sym,
            "trades": m["total_trades"],
            "PF": m["pf"],
            "WR%": m["win_rate"],
            "return%": m["total_return_pct"],
            "maxDD%": m["max_dd_pct"],
        })
    summary = pd.DataFrame(rows).sort_values("return%", ascending=False)
    print(summary.to_string(index=False))


def run_vectorbt_portfolio(all_data, params):
    """Run a consolidated vectorbt Portfolio for reporting."""
    all_entries = []
    all_exits = []
    all_close = []

    for sym, df in all_data.items():
        if len(df) < 60:
            continue
        signal, atr_val = generate_signals(df, params)
        le, lx, _, _ = signals_to_entries_exits(signal, df["Close"], atr_val, params)
        all_entries.append(pd.Series(le, index=df.index, name=sym))
        all_exits.append(pd.Series(lx, index=df.index, name=sym))
        all_close.append(df["Close"].rename(sym))

    if not all_entries:
        print("No data for vectorbt portfolio")
        return None

    entries_df = pd.concat(all_entries, axis=1).fillna(False)
    exits_df = pd.concat(all_exits, axis=1).fillna(False)
    close_df = pd.concat(all_close, axis=1).ffill().bfill()

    common_idx = entries_df.index.intersection(exits_df.index).intersection(close_df.index)
    entries_df = entries_df.loc[common_idx]
    exits_df = exits_df.loc[common_idx]
    close_df = close_df.loc[common_idx]

    try:
        pf = vbt.Portfolio.from_signals(
            close=close_df,
            entries=entries_df,
            exits=exits_df,
            init_cash=INIT_CASH,
            fees=TOTAL_FEE / 2,
            slippage=FEES["slippage_pct"],
            freq="1h",
        )
        return pf
    except Exception as e:
        print(f"vectorbt portfolio error: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print(f"  {STRATEGY_ID}  —  T3 Tillson MA + Chaikin Oscillator")
    print(f"  Backtest: Walk-Forward + Monte Carlo")
    print("=" * 70)

    print("\n[1/5] Fetching 2y hourly data for 30 symbols ...")
    all_data = fetch_data(UNIVERSE, period="2y", interval="1h")
    print(f"  Loaded {len(all_data)} symbols, "
          f"avg {np.mean([len(d) for d in all_data.values()]):.0f} bars each")

    if len(all_data) < 10:
        print("ERROR: fewer than 10 symbols loaded. Aborting.")
        return

    print("\n[2/5] Building parameter grid ...")
    grid = build_param_grid()
    print(f"  {len(grid)} parameter combinations")

    print("\n[3/5] Walk-forward validation (5 folds) ...")
    oos_trades, fold_metrics = walk_forward(all_data, grid, n_folds=5, train_ratio=0.7)

    if fold_metrics:
        print("\n── Walk-Forward Fold Results ─────────────────────────")
        for fm in fold_metrics:
            p = fm.get("params", {})
            print(f"  Fold {fm['fold']}: PF={fm['pf']:.2f}  Sharpe={fm['sharpe']:.2f}  "
                  f"DD={fm['max_dd_pct']:.1f}%  WR={fm['win_rate']:.1f}%  "
                  f"Trades={fm['total_trades']}  "
                  f"[T3={p.get('t3_period')}, vf={p.get('t3_vfactor')}, "
                  f"CO={p.get('co_fast')}/{p.get('co_slow')}, "
                  f"ADX>{p.get('adx_threshold')}, trail={p.get('atr_trail_mult')}]")

    if oos_trades.empty:
        print("ERROR: no out-of-sample trades generated.")
        return

    print(f"\n  Combined OOS trades: {len(oos_trades)}")
    overall = compute_metrics(oos_trades)
    print("\n── Combined OOS Metrics ─────────────────────────────")
    for k, v in overall.items():
        print(f"  {k:>20s}: {v}")

    print("\n[4/5] Monte Carlo bootstrap (1000 resamples) ...")
    mc = monte_carlo(oos_trades, n_sims=1000)
    print("\n── Monte Carlo Results ──────────────────────────────")
    for k, v in mc.items():
        print(f"  {k:>20s}: {v}")

    print("\n[5/5] Per-symbol breakdown ...")
    per_symbol_breakdown(oos_trades)

    print("\n── Validation Gates ─────────────────────────────────")
    gates = {
        "PF (each fold) > 1.5": all(fm["pf"] > 1.5 for fm in fold_metrics) if fold_metrics else False,
        "Max DD (each fold) < 10%": all(fm["max_dd_pct"] < 10 for fm in fold_metrics) if fold_metrics else False,
        "Total OOS trades >= 80": overall["total_trades"] >= 80,
        "Sharpe (OOS avg) > 1.2": overall["sharpe"] > 1.2,
        "Win Rate > 42%": overall["win_rate"] > 42,
        "Avg Win/Loss > 1.3": overall["avg_win_loss"] > 1.3,
        "Max consec loss < 8": overall["max_consec_loss"] < 8,
        "MC PF p5 > 1.2": mc.get("mc_pf_p5", 0) > 1.2,
        "MC DD p95 < 15%": mc.get("mc_dd_p95", 100) < 15,
    }
    all_pass = True
    for gate, passed in gates.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {gate}")

    print(f"\n  OVERALL: {'ALL GATES PASSED' if all_pass else 'SOME GATES FAILED'}")

    print("\n── VectorBT Portfolio (best params, full period) ────")
    best_params = fold_metrics[-1]["params"] if fold_metrics else DEFAULT_PARAMS
    print(f"  Using params: {best_params}")
    pf = run_vectorbt_portfolio(all_data, best_params)
    if pf is not None:
        try:
            stats = pf.stats()
            print(stats.to_string())
        except Exception as e:
            print(f"  Stats error: {e}")

    print("\n" + "=" * 70)
    print(f"  {STRATEGY_ID} backtest complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
