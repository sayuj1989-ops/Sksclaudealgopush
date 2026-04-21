"""
Choppiness Index + Relative Vigor Index — Hourly Symbol Rotator Backtest
Strategy ID: CHOP-RVI-TREND-WF
Signal Family: AD — CI regime transition (choppy→trending) confirmed by RVI direction

Entry: CI drops below threshold (trend emerging from consolidation) + RVI crosses signal
       line in trade direction + ADX trending filter
Exit:  CI rises back above choppy threshold, RVI reversal, ATR trailing stop, ATR target, EOD
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from itertools import product
from datetime import timedelta, timezone

try:
    import vectorbt as vbt
    HAS_VBT = True
except ImportError:
    HAS_VBT = False
    print("vectorbt not installed — using built-in simulation only")

IST = timezone(timedelta(hours=5, minutes=30))

UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "WIPRO.NS", "HCLTECH.NS", "ADANIENT.NS", "TITAN.NS",
    "ULTRACEMCO.NS", "NESTLEIND.NS", "TECHM.NS", "POWERGRID.NS", "NTPC.NS",
    "COALINDIA.NS", "ONGC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "HINDALCO.NS",
]

INIT_CASH = 500_000
MAX_CONCURRENT = 5
PER_POS = INIT_CASH / MAX_CONCURRENT
ROUND_TRIP_FEE = 0.0012
FEES_PER_SIDE = 0.0005
SLIPPAGE = 0.0002

DEFAULT_PARAMS = dict(
    chop_period=14, chop_trend_thresh=45,
    rvi_period=10, rvi_signal_period=4,
    ci_exit_thresh=55, adx_min=20,
)

PARAM_GRID = dict(
    chop_period=[10, 14, 20],
    chop_trend_thresh=[38, 45, 50],
    rvi_period=[8, 10, 14],
    rvi_signal_period=[4, 6],
    ci_exit_thresh=[55, 60, 65],
    adx_min=[18, 20, 25],
)


# ── Inline Indicators ─────────────────────────────────────

def _ema(s, p):
    return s.ewm(span=p, adjust=False).mean()


def _sma(s, p):
    return s.rolling(p, min_periods=p).mean()


def _atr(h, l, c, p=14):
    tr = pd.concat(
        [h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(p, min_periods=p).mean()


def _rsi(c, p=14):
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
    lo = (-d).clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
    return 100 - 100 / (1 + g / lo.replace(0, 1e-10))


def _adx(h, l, c, p=14):
    plus_dm = h.diff().clip(lower=0)
    minus_dm = (-l.diff()).clip(lower=0)
    mask = plus_dm > minus_dm
    plus_dm = plus_dm.where(mask, 0.0)
    minus_dm = minus_dm.where(~mask, 0.0)
    tr = pd.concat(
        [h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1
    ).max(axis=1)
    atr_s = tr.ewm(alpha=1 / p, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / p, adjust=False).mean() / atr_s.replace(0, 1e-10)
    mdi = 100 * minus_dm.ewm(alpha=1 / p, adjust=False).mean() / atr_s.replace(0, 1e-10)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, 1e-10)
    return dx.ewm(alpha=1 / p, adjust=False).mean().fillna(0)


def _choppiness_index(high, low, close, period=14):
    """
    Choppiness Index = 100 * LOG10(SUM(ATR(1), period) / (HH - LL)) / LOG10(period)
    High CI (>61.8) = choppy/consolidating, Low CI (<38.2) = strongly trending.
    """
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1
    ).max(axis=1)
    atr1_sum = tr.rolling(period, min_periods=period).sum()
    hh = high.rolling(period, min_periods=period).max()
    ll = low.rolling(period, min_periods=period).min()
    hl_range = (hh - ll).replace(0, 1e-10)
    ci = 100.0 * np.log10(atr1_sum / hl_range) / np.log10(period)
    return ci


def _relative_vigor_index(open_, high, low, close, period=10, signal_period=4):
    """
    RVI uses symmetric-weighted MA (1,2,2,1)/6 on (Close-Open) and (High-Low),
    then ratio smoothed over `period` bars. Signal line is SWMA of RVI.
    """
    co = close - open_
    hl = (high - low).replace(0, 1e-10)

    def _swma(s):
        return (s + 2 * s.shift(1) + 2 * s.shift(2) + s.shift(3)) / 6.0

    co_swma = _swma(co)
    hl_swma = _swma(hl)

    num = co_swma.rolling(period, min_periods=period).sum()
    den = hl_swma.rolling(period, min_periods=period).sum().replace(0, 1e-10)
    rvi = num / den

    rvi_signal = _swma(rvi)

    return rvi, rvi_signal


# ── Signal Engine ──────────────────────────────────────────

def compute_signals_cached(cache, sym, params, start_date=None, end_date=None):
    cp = params["chop_period"]
    ct = params["chop_trend_thresh"]
    rp = params["rvi_period"]
    rs = params["rvi_signal_period"]
    ce = params["ci_exit_thresh"]
    am = params["adx_min"]

    ci_v = cache[sym]["ci"][cp]
    rvi_v = cache[sym]["rvi"][(rp, rs)]
    rvi_sig = cache[sym]["rvi_signal"][(rp, rs)]
    adx_v = cache[sym]["adx14"]
    atr_v = cache[sym]["atr14"]
    c = cache[sym]["close"]

    if start_date is not None:
        mask = (c.index >= start_date) & (c.index <= end_date)
        ci_v = ci_v.loc[mask]
        rvi_v = rvi_v.loc[mask]
        rvi_sig = rvi_sig.loc[mask]
        adx_v = adx_v.loc[mask]
        atr_v = atr_v.loc[mask]
        c = c.loc[mask]

    adx_ok = adx_v > am

    ci_trending = ci_v < ct
    ci_was_choppy = ci_v.shift(1) >= ct
    ci_transition = ci_trending & ci_was_choppy

    rvi_diff = rvi_v - rvi_sig
    rvi_cross_up = (rvi_diff > 0) & (rvi_diff.shift(1) <= 0)
    rvi_cross_dn = (rvi_diff < 0) & (rvi_diff.shift(1) >= 0)

    rvi_bullish = rvi_diff > 0
    rvi_bearish = rvi_diff < 0

    raw_long = ci_trending & rvi_bullish & adx_ok & (ci_transition | rvi_cross_up)
    raw_short = ci_trending & rvi_bearish & adx_ok & (ci_transition | rvi_cross_dn)

    ci_choppy_again = ci_v > ce
    rvi_flip_long = rvi_cross_dn
    rvi_flip_short = rvi_cross_up
    exit_long = ci_choppy_again | rvi_flip_long
    exit_short = ci_choppy_again | rvi_flip_short

    le = raw_long.shift(1).fillna(False).astype(bool)
    se = raw_short.shift(1).fillna(False).astype(bool)
    lx = (raw_short | exit_long).shift(1).fillna(False).astype(bool)
    sx = (raw_long | exit_short).shift(1).fillna(False).astype(bool)

    try:
        eod = c.index.hour >= 15
        lx = lx | eod
        sx = sx | eod
    except AttributeError:
        pass

    atr_trail = 1.5
    atr_target = 2.5
    sl = (atr_trail * atr_v / c.replace(0, 1e-10)).fillna(0.02).clip(0.003, 0.10)
    tp = (atr_target * atr_v / c.replace(0, 1e-10)).fillna(0.05).clip(0.005, 0.15)

    return le, se, lx, sx, sl, tp, c


# ── Screening ──────────────────────────────────────────────

def compute_screening(data_dict, symbols):
    mom_d, vol_d, vs_d, rsi_d, adx_d = {}, {}, {}, {}, {}
    for sym in symbols:
        df = data_dict[sym]
        c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
        mom_d[sym] = (c - c.shift(3)) / c.shift(3).replace(0, 1e-10)
        vol_d[sym] = _atr(h, l, c, 14) / c.replace(0, 1e-10)
        vs_d[sym] = v / v.rolling(20, min_periods=5).mean().replace(0, 1e-10)
        rsi_d[sym] = (_rsi(c, 14) - 50).abs()
        adx_d[sym] = _adx(h, l, c, 14)

    n = len(symbols)

    def cs_rank(d):
        df = pd.DataFrame(d)
        return df.rank(axis=1, method="average") / n

    score = (
        0.30 * cs_rank(mom_d) + 0.25 * cs_rank(vol_d) + 0.20 * cs_rank(vs_d)
        + 0.15 * cs_rank(rsi_d) + 0.10 * cs_rank(adx_d)
    )
    rank = score.rank(axis=1, ascending=False, method="first")
    return (rank <= MAX_CONCURRENT).shift(1).fillna(False)


# ── Precomputation ─────────────────────────────────────────

def precompute_indicators(data_dict, symbols):
    chop_periods = sorted(set(PARAM_GRID["chop_period"]))
    rvi_periods = sorted(set(PARAM_GRID["rvi_period"]))
    rvi_signals = sorted(set(PARAM_GRID["rvi_signal_period"]))

    cache = {}
    total = len(symbols)
    for idx, sym in enumerate(symbols):
        df = data_dict[sym]
        o, c, h, l, v = df["Open"], df["Close"], df["High"], df["Low"], df["Volume"]

        ci_cache = {}
        for cp in chop_periods:
            ci_cache[cp] = _choppiness_index(h, l, c, cp)

        rvi_cache = {}
        rvi_sig_cache = {}
        for rp in rvi_periods:
            for rs in rvi_signals:
                rvi_val, rvi_signal = _relative_vigor_index(o, h, l, c, rp, rs)
                rvi_cache[(rp, rs)] = rvi_val
                rvi_sig_cache[(rp, rs)] = rvi_signal

        cache[sym] = {
            "ci": ci_cache,
            "rvi": rvi_cache,
            "rvi_signal": rvi_sig_cache,
            "adx14": _adx(h, l, c, 14),
            "atr14": _atr(h, l, c, 14),
            "close": c,
        }
        if (idx + 1) % 10 == 0 or idx == total - 1:
            print(f"  Precomputed {idx + 1}/{total} symbols")

    return cache


# ── Trade Simulation ───────────────────────────────────────

def simulate_trades(close, entries, exits, sl_pct, tp_pct, direction=1):
    c_arr = close.values if hasattr(close, "values") else close
    e_arr = entries.values if hasattr(entries, "values") else entries
    x_arr = exits.values if hasattr(exits, "values") else exits
    sl_arr = sl_pct.values if hasattr(sl_pct, "values") else sl_pct
    tp_arr = tp_pct.values if hasattr(tp_pct, "values") else tp_pct

    trades = []
    in_trade = False
    entry_price = max_fav = entry_sl = entry_tp = 0.0
    bars_held = 0

    for i in range(len(c_arr)):
        c = float(c_arr[i])
        if c <= 0:
            continue

        if not in_trade and bool(e_arr[i]):
            entry_price = c
            max_fav = c
            entry_sl = float(sl_arr[i])
            entry_tp = float(tp_arr[i])
            in_trade = True
            bars_held = 0
            continue

        if in_trade:
            bars_held += 1
            hit = False
            if direction == 1:
                if c > max_fav:
                    max_fav = c
                hit = (
                    c <= max_fav * (1 - entry_sl)
                    or c >= entry_price * (1 + entry_tp)
                    or bool(x_arr[i])
                    or bars_held >= 4
                )
            else:
                if c < max_fav:
                    max_fav = c
                hit = (
                    c >= max_fav * (1 + entry_sl)
                    or c <= entry_price * (1 - entry_tp)
                    or bool(x_arr[i])
                    or bars_held >= 4
                )
            if hit:
                if direction == 1:
                    pnl = c / entry_price - 1 - ROUND_TRIP_FEE
                else:
                    pnl = 1 - c / entry_price - ROUND_TRIP_FEE
                trades.append(pnl)
                in_trade = False

    return trades


def run_simulation(cache, symbols, screen_mask, params, start_date, end_date):
    all_trades = []
    for sym in symbols:
        le, se, lx, sx, sl, tp, c = compute_signals_cached(
            cache, sym, params, start_date, end_date
        )
        if len(c) < 50:
            continue
        sm = screen_mask.get(sym)
        if sm is not None:
            sm = sm.reindex(le.index).fillna(False)
            le = le & sm
            se = se & sm
        all_trades.extend(simulate_trades(c, le, lx, sl, tp, 1))
        all_trades.extend(simulate_trades(c, se, sx, sl, tp, -1))
    return all_trades


# ── Metrics ────────────────────────────────────────────────

def metrics_from_trades(trades):
    empty = dict(
        calmar=0, pf=0, sharpe=0, sortino=0, dd=1.0, wr=0,
        total_return=0, total_trades=0, avg_win_loss=0, max_consec_loss=0,
    )
    if not trades:
        return empty

    t = np.array(trades)
    n = len(t)
    equity = np.cumprod(1 + t)
    total_ret = equity[-1] - 1
    running_max = np.maximum.accumulate(equity)
    dd = (equity - running_max) / np.where(running_max == 0, 1, running_max)
    max_dd = abs(dd.min()) if len(dd) > 0 else 0

    wins = t[t > 0]
    losses = t[t <= 0]
    gp = wins.sum() if len(wins) > 0 else 0
    gl = abs(losses.sum()) if len(losses) > 0 else 0.001
    pf = gp / max(gl, 0.001)
    wr = len(wins) / n

    sharpe = t.mean() / max(t.std(), 1e-10) * np.sqrt(252 * 6) if n > 1 else 0
    down_std = losses.std() if len(losses) > 1 else 1e-10
    sortino = t.mean() / max(down_std, 1e-10) * np.sqrt(252 * 6) if n > 1 else 0
    calmar = total_ret / max(max_dd, 0.001)

    avg_w = wins.mean() if len(wins) > 0 else 0
    avg_l = abs(losses.mean()) if len(losses) > 0 else 0.001
    avg_wl = avg_w / max(avg_l, 0.001)

    consec = max_c = 0
    for x in t:
        if x <= 0:
            consec += 1
            max_c = max(max_c, consec)
        else:
            consec = 0

    var_95 = np.percentile(t, 5) if n >= 20 else 0
    var_99 = np.percentile(t, 1) if n >= 20 else 0
    cvar = t[t <= var_95].mean() if np.sum(t <= var_95) > 0 else 0

    return dict(
        calmar=calmar, pf=pf, sharpe=sharpe, sortino=sortino, dd=max_dd,
        wr=wr, total_return=total_ret, total_trades=n, avg_win_loss=avg_wl,
        max_consec_loss=max_c, var_95=var_95, var_99=var_99, cvar=cvar,
    )


# ── Walk-Forward ───────────────────────────────────────────

def walk_forward(data_dict, cache, symbols, screen_mask, n_folds=4):
    ref_sym = symbols[0]
    dates = data_dict[ref_sym].index
    n_bars = len(dates)
    first_train = int(n_bars * 0.30)
    remaining = n_bars - first_train
    test_size = remaining // n_folds

    param_names = list(PARAM_GRID.keys())
    combos = list(product(*PARAM_GRID.values()))
    print(f"Grid: {len(combos)} combinations, {n_folds} folds")

    all_oos = []
    all_trades = []
    best_params = DEFAULT_PARAMS.copy()

    for fold in range(n_folds):
        ts_idx = first_train + fold * test_size
        te_idx = min(ts_idx + test_size, n_bars - 1)
        train_end = dates[ts_idx]
        test_start = dates[ts_idx]
        test_end = dates[te_idx]

        print(f"\nFold {fold + 1}/{n_folds}:  "
              f"Train [..{train_end.date()}]  Test [{test_start.date()}..{test_end.date()}]")

        best_calmar = -np.inf
        for combo in combos:
            params = dict(zip(param_names, combo))
            trades = run_simulation(
                cache, symbols, screen_mask, params, dates[0], train_end
            )
            m = metrics_from_trades(trades)
            if m["calmar"] > best_calmar and m["total_trades"] >= 15:
                best_calmar = m["calmar"]
                best_params = params.copy()

        print(f"  Best train: {best_params}  Calmar={best_calmar:.2f}")

        oos_trades = run_simulation(
            cache, symbols, screen_mask, best_params, test_start, test_end
        )
        oos_m = metrics_from_trades(oos_trades)
        all_oos.append(oos_m)
        all_trades.extend(oos_trades)

        print(f"  OOS: PF={oos_m['pf']:.2f}  Sharpe={oos_m['sharpe']:.2f}  "
              f"DD={oos_m['dd']:.1%}  WR={oos_m['wr']:.1%}  "
              f"Trades={oos_m['total_trades']}  MaxConsecLoss={oos_m['max_consec_loss']}")

    return all_oos, all_trades, best_params


# ── Monte Carlo ────────────────────────────────────────────

def monte_carlo(trades, n_sims=1000):
    if len(trades) < 10:
        return dict(pf_5=0, pf_50=0, pf_95=0, dd_5=0, dd_50=0, dd_95=0, prob_ruin=1)

    t = np.array(trades)
    n = len(t)
    pfs, dds = [], []

    for _ in range(n_sims):
        s = np.random.choice(t, size=n, replace=True)
        eq = np.cumprod(1 + s)
        rm = np.maximum.accumulate(eq)
        dd = abs(((eq - rm) / np.where(rm == 0, 1, rm)).min())
        w = s[s > 0]
        lo = s[s <= 0]
        gp = w.sum() if len(w) else 0
        gl = abs(lo.sum()) if len(lo) else 0.001
        pfs.append(gp / max(gl, 0.001))
        dds.append(dd)

    pfs, dds = np.array(pfs), np.array(dds)
    return dict(
        pf_5=np.percentile(pfs, 5), pf_50=np.percentile(pfs, 50),
        pf_95=np.percentile(pfs, 95),
        dd_5=np.percentile(dds, 5), dd_50=np.percentile(dds, 50),
        dd_95=np.percentile(dds, 95),
        prob_ruin=float(np.mean(dds > 0.20)),
    )


# ── Per-Symbol Breakdown ─────────────────────────────────

def per_symbol_analysis(cache, symbols, screen_mask, params):
    print("\n" + "=" * 70)
    print("PER-SYMBOL PERFORMANCE (full dataset, best params)")
    print("=" * 70)

    rows = []
    for sym in symbols:
        le, se, lx, sx, sl, tp, c = compute_signals_cached(cache, sym, params)
        if len(c) < 100:
            continue
        sm = screen_mask.get(sym)
        if sm is not None:
            sm = sm.reindex(le.index).fillna(False)
            le = le & sm
            se = se & sm

        long_trades = simulate_trades(c, le, lx, sl, tp, 1)
        short_trades = simulate_trades(c, se, sx, sl, tp, -1)
        all_t = long_trades + short_trades

        if not all_t:
            continue

        m = metrics_from_trades(all_t)
        rows.append(dict(
            symbol=sym, pf=m["pf"], wr=m["wr"],
            total_return=m["total_return"], dd=m["dd"],
            trades=m["total_trades"],
        ))

    if rows:
        rows.sort(key=lambda x: x["total_return"], reverse=True)
        print(f"\n{'Symbol':<20} {'PF':>8} {'WR':>8} {'Return':>10} {'MaxDD':>10} {'Trades':>8}")
        print("-" * 64)
        for r in rows:
            print(f"{r['symbol']:<20} {r['pf']:>7.2f} {r['wr']:>7.1%} "
                  f"{r['total_return']:>9.1%} {r['dd']:>9.1%} {r['trades']:>8}")


# ── VBT Analysis ──────────────────────────────────────────

def vbt_analysis(data_dict, cache, symbols, screen_mask, params):
    if not HAS_VBT:
        return
    print("\n" + "=" * 70)
    print("VECTORBT PER-SYMBOL ANALYSIS (full dataset, best params)")
    print("=" * 70)

    rows = []
    for sym in symbols:
        le, se, lx, sx, sl, tp, c = compute_signals_cached(cache, sym, params)
        if len(c) < 100:
            continue
        sm = screen_mask.get(sym)
        if sm is not None:
            sm = sm.reindex(le.index).fillna(False)
            le = le & sm

        if le.sum() == 0:
            continue

        try:
            pf = vbt.Portfolio.from_signals(
                close=c, entries=le, exits=lx,
                init_cash=PER_POS, fees=FEES_PER_SIDE, slippage=SLIPPAGE,
                freq="1h", sl_stop=sl, sl_trail=True, tp_stop=tp,
            )
        except (TypeError, Exception):
            try:
                pf = vbt.Portfolio.from_signals(
                    close=c, entries=le, exits=lx,
                    init_cash=PER_POS, fees=FEES_PER_SIDE, slippage=SLIPPAGE,
                    freq="1h",
                )
            except Exception:
                continue

        try:
            tr = pf.total_return()
            mdd = pf.max_drawdown()
            tc = pf.trades.count() if hasattr(pf.trades, "count") else 0
            rows.append(dict(symbol=sym, ret=tr, mdd=mdd, trades=tc))
        except Exception:
            continue

    if rows:
        rows.sort(key=lambda x: x["ret"], reverse=True)
        print(f"\n{'Symbol':<20} {'Return':>10} {'MaxDD':>10} {'Trades':>8}")
        print("-" * 50)
        for r in rows:
            print(f"{r['symbol']:<20} {r['ret']:>9.1%} {r['mdd']:>9.1%} {r['trades']:>8}")


# ── Main ──────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("CHOP-RVI-TREND-WF | Choppiness Index + Relative Vigor Index")
    print("Family AD: CI regime transition + RVI directional vigor")
    print("=" * 70)

    print("\nFetching 2y hourly data for 30 symbols...")
    raw = yf.download(UNIVERSE, period="2y", interval="1h",
                      group_by="ticker", progress=True)

    data_dict = {}
    valid_syms = []
    for sym in UNIVERSE:
        try:
            df = raw[sym][["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(df) > 200:
                data_dict[sym] = df
                valid_syms.append(sym)
        except (KeyError, TypeError):
            continue
    print(f"Valid symbols: {len(valid_syms)}/{len(UNIVERSE)}")

    if len(valid_syms) < 10:
        print("Too few symbols with data. Aborting.")
        return

    print("\nPrecomputing indicators...")
    cache = precompute_indicators(data_dict, valid_syms)

    print("\nComputing screening ranks...")
    screen_df = compute_screening(data_dict, valid_syms)
    screen_mask = {}
    for sym in valid_syms:
        if sym in screen_df.columns:
            screen_mask[sym] = screen_df[sym]

    print("\n" + "=" * 70)
    print("WALK-FORWARD VALIDATION")
    print("=" * 70)
    all_oos, all_trades, best_params = walk_forward(
        data_dict, cache, valid_syms, screen_mask, n_folds=4
    )

    print("\n" + "=" * 70)
    print("OOS AGGREGATE RESULTS")
    print("=" * 70)
    agg = metrics_from_trades(all_trades)
    print(f"  Profit Factor:    {agg['pf']:.2f}")
    print(f"  Sharpe Ratio:     {agg['sharpe']:.2f}")
    print(f"  Sortino Ratio:    {agg['sortino']:.2f}")
    print(f"  Calmar Ratio:     {agg['calmar']:.2f}")
    print(f"  Total Return:     {agg['total_return']:.1%}")
    print(f"  Max Drawdown:     {agg['dd']:.1%}")
    print(f"  Win Rate:         {agg['wr']:.1%}")
    print(f"  Avg Win/Loss:     {agg['avg_win_loss']:.2f}")
    print(f"  Total Trades:     {agg['total_trades']}")
    print(f"  Max Consec Loss:  {agg['max_consec_loss']}")
    print(f"  VaR 95%:          {agg.get('var_95', 0):.4f}")
    print(f"  VaR 99%:          {agg.get('var_99', 0):.4f}")
    print(f"  CVaR:             {agg.get('cvar', 0):.4f}")

    print(f"\n  Best params: {best_params}")

    print("\n" + "=" * 70)
    print("MONTE CARLO BOOTSTRAP (1000 resamples)")
    print("=" * 70)
    mc = monte_carlo(all_trades, n_sims=1000)
    print(f"  PF  5th/50th/95th: {mc['pf_5']:.2f} / {mc['pf_50']:.2f} / {mc['pf_95']:.2f}")
    print(f"  DD  5th/50th/95th: {mc['dd_5']:.1%} / {mc['dd_50']:.1%} / {mc['dd_95']:.1%}")
    print(f"  Probability of ruin (DD>20%): {mc['prob_ruin']:.1%}")

    print("\n" + "=" * 70)
    print("VALIDATION GATES")
    print("=" * 70)
    gates = {
        "PF > 1.5 (each fold)": all(m["pf"] > 1.5 for m in all_oos),
        "DD < 10% (each fold)": all(m["dd"] < 0.10 for m in all_oos),
        "Total OOS trades >= 80": agg["total_trades"] >= 80,
        "Sharpe > 1.2 (agg)": agg["sharpe"] > 1.2,
        "Win Rate > 42%": agg["wr"] > 0.42,
        "Avg Win/Loss > 1.3": agg["avg_win_loss"] > 1.3,
        "Max consec loss < 8": agg["max_consec_loss"] < 8,
        "MC PF 5th > 1.2": mc["pf_5"] > 1.2,
        "MC DD 95th < 15%": mc["dd_95"] < 0.15,
        "Params <= 6": len(best_params) <= 6,
    }
    all_pass = True
    for gate, passed in gates.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {gate}")

    print(f"\n  OVERALL: {'ALL GATES PASSED' if all_pass else 'SOME GATES FAILED'}")

    per_symbol_analysis(cache, valid_syms, screen_mask, best_params)
    vbt_analysis(data_dict, cache, valid_syms, screen_mask, best_params)

    print("\n" + "=" * 70)
    print("DONE — CHOP-RVI-TREND-WF backtest complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
