"""
Ehlers Fisher Transform + Instantaneous Trendline — Hourly Symbol Rotator Backtest
Strategy ID: FISHER-ITL-WF
Signal Family: X — Fisher Transform reversal from extreme territory + ITL trend filter

Entry: Fisher crosses its lag from extreme zone + close vs ITL direction + ADX filter
Exit:  Opposite Fisher cross, ATR trailing stop, ATR target, ITL crossover, EOD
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
    fisher_period=10, itl_period=14, fisher_threshold=1.0,
    confirm_bars=1, adx_threshold=20, itl_slope_min=0.0005,
)

PARAM_GRID = dict(
    fisher_period=[8, 10, 13],
    itl_period=[10, 14, 20],
    fisher_threshold=[0.8, 1.0, 1.5],
    confirm_bars=[1, 2],
    adx_threshold=[15, 20, 25],
    itl_slope_min=[0.0003, 0.0005, 0.001],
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


def _fisher_transform(high, low, period=10):
    """Ehlers Fisher Transform: normalizes price then applies ln((1+x)/(1-x))/2."""
    hl2 = (high + low) / 2.0
    highest = hl2.rolling(period, min_periods=period).max()
    lowest = hl2.rolling(period, min_periods=period).min()
    rng = (highest - lowest).replace(0, 1e-10)
    raw = 2.0 * (hl2 - lowest) / rng - 1.0
    raw = raw.clip(-0.999, 0.999)

    value = pd.Series(0.0, index=high.index, dtype=float)
    prev = 0.0
    for i in range(len(raw)):
        v = raw.iloc[i]
        if np.isnan(v):
            value.iloc[i] = 0.0
            continue
        smoothed = 0.5 * v + 0.5 * prev
        smoothed = max(-0.999, min(0.999, smoothed))
        fisher_val = 0.5 * np.log((1.0 + smoothed) / (1.0 - smoothed))
        value.iloc[i] = fisher_val
        prev = smoothed

    trigger = value.shift(1)
    return value, trigger


def _instantaneous_trendline(close, period=14):
    """Ehlers 2-pole Butterworth low-pass filter (Instantaneous Trendline)."""
    alpha = 2.0 / (period + 1.0)
    a2 = alpha * alpha
    c1 = alpha - a2 / 4.0
    c2 = a2 / 2.0
    c3 = alpha - 3.0 * a2 / 4.0
    c4 = 2.0 * (1.0 - alpha)
    c5 = (1.0 - alpha) ** 2

    itl = pd.Series(0.0, index=close.index, dtype=float)
    c_arr = close.values

    for i in range(len(c_arr)):
        if i < 2 or np.isnan(c_arr[i]):
            itl.iloc[i] = c_arr[i] if not np.isnan(c_arr[i]) else 0.0
            continue
        itl.iloc[i] = (
            c1 * c_arr[i] + c2 * c_arr[i - 1] - c3 * c_arr[i - 2]
            + c4 * itl.iloc[i - 1] - c5 * itl.iloc[i - 2]
        )

    return itl


def _itl_slope(itl, lookback=3):
    """Normalized slope of ITL over lookback bars."""
    return (itl - itl.shift(lookback)) / itl.shift(lookback).replace(0, 1e-10)


# ── Signal Engine ──────────────────────────────────────────

def compute_signals_cached(cache, sym, params, start_date=None, end_date=None):
    fp = params["fisher_period"]
    ip = params["itl_period"]

    fisher_val = cache[sym]["fisher"][(fp,)]
    fisher_trig = cache[sym]["fisher_trigger"][(fp,)]
    itl_val = cache[sym]["itl"][(ip,)]
    adx_v = cache[sym]["adx14"]
    atr_v = cache[sym]["atr14"]
    c = cache[sym]["close"]

    if start_date is not None:
        mask = (c.index >= start_date) & (c.index <= end_date)
        fisher_val = fisher_val.loc[mask]
        fisher_trig = fisher_trig.loc[mask]
        itl_val = itl_val.loc[mask]
        adx_v = adx_v.loc[mask]
        atr_v = atr_v.loc[mask]
        c = c.loc[mask]

    thresh = params["fisher_threshold"]
    confirm_n = params["confirm_bars"]
    adx_thresh = params["adx_threshold"]
    slope_min = params["itl_slope_min"]

    adx_ok = adx_v > adx_thresh

    itl_slope = _itl_slope(itl_val, 3)
    itl_up = itl_slope > slope_min
    itl_dn = itl_slope < -slope_min
    price_above_itl = c > itl_val
    price_below_itl = c < itl_val

    fisher_cross_up = (fisher_val > fisher_trig) & (fisher_val.shift(1) <= fisher_trig.shift(1))
    fisher_cross_dn = (fisher_val < fisher_trig) & (fisher_val.shift(1) >= fisher_trig.shift(1))

    fisher_was_neg = fisher_val.shift(1) < -thresh
    fisher_was_pos = fisher_val.shift(1) > thresh

    if confirm_n > 1:
        fisher_was_neg = fisher_val.rolling(confirm_n).apply(
            lambda x: all(v < -thresh for v in x[:-1]), raw=True
        ).fillna(0).astype(bool)
        fisher_was_pos = fisher_val.rolling(confirm_n).apply(
            lambda x: all(v > thresh for v in x[:-1]), raw=True
        ).fillna(0).astype(bool)

    raw_long = fisher_cross_up & fisher_was_neg & price_above_itl & itl_up & adx_ok
    raw_short = fisher_cross_dn & fisher_was_pos & price_below_itl & itl_dn & adx_ok

    exit_long = fisher_cross_dn | price_below_itl
    exit_short = fisher_cross_up | price_above_itl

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
    fisher_periods = sorted(set(PARAM_GRID["fisher_period"]))
    itl_periods = sorted(set(PARAM_GRID["itl_period"]))

    cache = {}
    total = len(symbols)
    for idx, sym in enumerate(symbols):
        df = data_dict[sym]
        c, h, l = df["Close"], df["High"], df["Low"]

        fisher_cache = {}
        fisher_trig_cache = {}
        for fp in fisher_periods:
            fv, ft = _fisher_transform(h, l, fp)
            fisher_cache[(fp,)] = fv
            fisher_trig_cache[(fp,)] = ft

        itl_cache = {}
        for ip in itl_periods:
            itl_cache[(ip,)] = _instantaneous_trendline(c, ip)

        cache[sym] = {
            "fisher": fisher_cache,
            "fisher_trigger": fisher_trig_cache,
            "itl": itl_cache,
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
        except Exception:
            continue

        rows.append(dict(symbol=sym, total_return=tr, max_dd=mdd, trades=tc))

    if rows:
        rows.sort(key=lambda x: x["total_return"], reverse=True)
        print(f"\n{'Symbol':<20} {'Return':>10} {'MaxDD':>10} {'Trades':>8}")
        print("-" * 48)
        for r in rows:
            print(f"{r['symbol']:<20} {r['total_return']:>9.1%} {r['max_dd']:>9.1%} {r['trades']:>8}")


# ── Data Fetch ─────────────────────────────────────────────

def fetch_data(symbols, period="730d", interval="1h"):
    print(f"Fetching {len(symbols)} symbols ({period}, {interval})...")
    raw = yf.download(
        symbols, period=period, interval=interval,
        group_by="ticker", progress=False, threads=True,
    )
    data = {}
    for sym in symbols:
        try:
            if len(symbols) == 1:
                df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            else:
                df = raw[sym][["Open", "High", "Low", "Close", "Volume"]].copy()
            df = df.dropna(subset=["Close"])
            if len(df) > 100:
                data[sym] = df
        except (KeyError, TypeError):
            continue
    n_bars = len(next(iter(data.values()))) if data else 0
    print(f"  OK: {len(data)}/{len(symbols)} symbols, ~{n_bars} bars each")
    return data


# ── Main ───────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("EHLERS FISHER TRANSFORM + ITL — Walk-Forward Backtest")
    print("Strategy ID: FISHER-ITL-WF  |  Family: X")
    print("=" * 70)

    data = fetch_data(UNIVERSE)
    symbols = [s for s in UNIVERSE if s in data]

    if len(symbols) < 10:
        print(f"ERROR: Only {len(symbols)} symbols — need >= 10")
        return

    print(f"\nPrecomputing indicators (Fisher Transform + ITL combos)...")
    cache = precompute_indicators(data, symbols)

    print("Computing screening ranks...")
    screen_rank = compute_screening(data, symbols)
    screen_mask = dict(screen_rank.items()) if isinstance(screen_rank, dict) else {
        col: screen_rank[col] for col in screen_rank.columns
    }

    oos_results, oos_trades, best_params = walk_forward(
        data, cache, symbols, screen_mask, n_folds=4
    )

    # ── Aggregate OOS ────────────────────
    print("\n" + "=" * 70)
    print("AGGREGATE OUT-OF-SAMPLE RESULTS")
    print("=" * 70)

    agg = metrics_from_trades(oos_trades)
    total_oos_trades = sum(r["total_trades"] for r in oos_results)
    avg_sharpe = np.mean([r["sharpe"] for r in oos_results]) if oos_results else 0

    print(f"  Profit Factor:      {agg['pf']:.2f}")
    print(f"  Sharpe Ratio:       {agg['sharpe']:.2f}  (fold avg: {avg_sharpe:.2f})")
    print(f"  Sortino Ratio:      {agg['sortino']:.2f}")
    print(f"  Max Drawdown:       {agg['dd']:.1%}")
    print(f"  Win Rate:           {agg['wr']:.1%}")
    print(f"  Avg Win / Avg Loss: {agg['avg_win_loss']:.2f}")
    print(f"  Total OOS Trades:   {total_oos_trades}")
    print(f"  Max Consec Losses:  {agg['max_consec_loss']}")
    print(f"  Total Return:       {agg['total_return']:.1%}")
    print(f"  Calmar Ratio:       {agg['calmar']:.2f}")
    print(f"  VaR 95%:            {agg['var_95']:.2%}")
    print(f"  VaR 99%:            {agg['var_99']:.2%}")
    print(f"  CVaR:               {agg['cvar']:.2%}")

    # ── Monte Carlo ──────────────────────
    mc = monte_carlo(oos_trades, n_sims=1000)
    print("\n" + "=" * 70)
    print("MONTE CARLO BOOTSTRAP (1000 resamples)")
    print("=" * 70)
    print(f"  PF   5th/50th/95th:  {mc['pf_5']:.2f} / {mc['pf_50']:.2f} / {mc['pf_95']:.2f}")
    print(f"  DD   5th/50th/95th:  {mc['dd_5']:.1%} / {mc['dd_50']:.1%} / {mc['dd_95']:.1%}")
    print(f"  Prob of ruin (DD>20%): {mc['prob_ruin']:.1%}")

    # ── Validation Gates ─────────────────
    print("\n" + "=" * 70)
    print("VALIDATION GATES")
    print("=" * 70)

    gates = [
        ("PF (each fold) > 1.5",
         all(r["pf"] > 1.5 for r in oos_results)),
        ("DD (each fold) < 10%",
         all(r["dd"] < 0.10 for r in oos_results)),
        (f"Total OOS trades >= 80  (got {total_oos_trades})",
         total_oos_trades >= 80),
        (f"Sharpe avg > 1.2  (got {avg_sharpe:.2f})",
         avg_sharpe > 1.2),
        (f"Win Rate > 42%  (got {agg['wr']:.1%})",
         agg["wr"] > 0.42),
        (f"Avg Win/Loss > 1.3  (got {agg['avg_win_loss']:.2f})",
         agg["avg_win_loss"] > 1.3),
        (f"Max consec losses < 8  (got {agg['max_consec_loss']})",
         agg["max_consec_loss"] < 8),
        (f"MC PF 5th > 1.2  (got {mc['pf_5']:.2f})",
         mc["pf_5"] > 1.2),
        (f"MC DD 95th < 15%  (got {mc['dd_95']:.1%})",
         mc["dd_95"] < 0.15),
        ("Param count <= 6", True),
    ]

    passed = 0
    for name, ok in gates:
        status = "PASS" if ok else "FAIL"
        passed += int(ok)
        print(f"  [{status}] {name}")

    print(f"\n  Result: {passed}/{len(gates)} gates passed")

    # ── Best Params ──────────────────────
    print(f"\n  FROZEN PARAMS for live: {best_params}")

    # ── Per-Symbol ───────────────────────
    per_symbol_analysis(cache, symbols, screen_mask, best_params)

    # ── VBT analysis ─────────────────────
    vbt_analysis(data, cache, symbols, screen_mask, best_params)

    print("\n" + "=" * 70)
    print("BACKTEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
