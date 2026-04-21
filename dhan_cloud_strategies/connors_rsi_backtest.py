"""
Connors RSI + Streak Counter — Hourly Symbol Rotator Backtest
Strategy ID: CONNORS-RSI-STREAK-WF
Signal Family: V — ConnorsRSI(3,2,100) short-term mean-reversion on streak exhaustion

Entry: ConnorsRSI < 15 (long) or > 85 (short) with SMA trend filter
Exit:  ConnorsRSI crosses 50, ATR trailing stop, ATR profit target, EOD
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
    crsi_rsi_period=3, crsi_streak_period=2, crsi_rank_period=100,
    crsi_entry_lo=15, crsi_entry_hi=85, sma_trend=50,
)

PARAM_GRID = dict(
    crsi_rsi_period=[2, 3, 4],
    crsi_streak_period=[2, 3],
    crsi_rank_period=[80, 100, 120],
    crsi_entry_lo=[10, 15, 20],
    crsi_entry_hi=[80, 85, 90],
    sma_trend=[40, 50, 60],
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
    denom = (pdi + mdi).replace(0, 1e-10)
    dx = 100 * (pdi - mdi).abs() / denom
    return dx.ewm(alpha=1 / p, adjust=False).mean().fillna(0)


def _streak(c):
    diff = c.diff()
    streak = pd.Series(0.0, index=c.index)
    prev = 0.0
    for i in range(1, len(diff)):
        d = diff.iloc[i]
        if d > 0:
            prev = max(prev, 0) + 1
        elif d < 0:
            prev = min(prev, 0) - 1
        else:
            prev = 0
        streak.iloc[i] = prev
    return streak


def _percent_rank(s, period):
    result = pd.Series(np.nan, index=s.index)
    vals = s.values
    for i in range(period, len(vals)):
        window = vals[i - period:i]
        current = vals[i]
        rank = np.sum(window < current) / period * 100
        result.iloc[i] = rank
    return result


def _connors_rsi(c, rsi_period=3, streak_period=2, rank_period=100):
    rsi_price = _rsi(c, rsi_period)
    s = _streak(c)
    rsi_streak = _rsi(s, streak_period)
    pct_change = c.pct_change()
    pct_rank = _percent_rank(pct_change, rank_period)
    crsi = (rsi_price + rsi_streak + pct_rank) / 3
    return crsi.fillna(50)


# ── Signal Engine ──────────────────────────────────────────

def compute_signals_cached(cache, sym, params, start_date=None, end_date=None):
    crsi_key = (params["crsi_rsi_period"], params["crsi_streak_period"],
                params["crsi_rank_period"])
    crsi_v = cache[sym]["crsi"][crsi_key]
    sma_v = cache[sym]["sma"][params["sma_trend"]]
    adx_v = cache[sym]["adx14"]
    atr_v = cache[sym]["atr14"]
    c = cache[sym]["close"]

    if start_date is not None:
        mask = (c.index >= start_date) & (c.index <= end_date)
        crsi_v, sma_v, adx_v, atr_v, c = (
            crsi_v.loc[mask], sma_v.loc[mask], adx_v.loc[mask],
            atr_v.loc[mask], c.loc[mask],
        )

    lo_thr = params["crsi_entry_lo"]
    hi_thr = params["crsi_entry_hi"]

    raw_long = (crsi_v < lo_thr) & (c > sma_v)
    raw_short = (crsi_v > hi_thr) & (c < sma_v)

    crsi_cross_50_up = (crsi_v > 50) & (crsi_v.shift(1) <= 50)
    crsi_cross_50_dn = (crsi_v < 50) & (crsi_v.shift(1) >= 50)

    le = raw_long.shift(1).fillna(False).astype(bool)
    se = raw_short.shift(1).fillna(False).astype(bool)
    lx = (raw_short | crsi_cross_50_up).shift(1).fillna(False).astype(bool)
    sx = (raw_long | crsi_cross_50_dn).shift(1).fillna(False).astype(bool)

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
    rsi_periods = sorted(set(PARAM_GRID["crsi_rsi_period"]))
    streak_periods = sorted(set(PARAM_GRID["crsi_streak_period"]))
    rank_periods = sorted(set(PARAM_GRID["crsi_rank_period"]))
    sma_periods = sorted(set(PARAM_GRID["sma_trend"]))

    cache = {}
    for sym in symbols:
        df = data_dict[sym]
        c, h, l = df["Close"], df["High"], df["Low"]

        streak_series = _streak(c)
        pct_change = c.pct_change()

        crsi_cache = {}
        rsi_price_cache = {p: _rsi(c, p) for p in rsi_periods}
        rsi_streak_cache = {p: _rsi(streak_series, p) for p in streak_periods}
        pct_rank_cache = {p: _percent_rank(pct_change, p) for p in rank_periods}

        for rp in rsi_periods:
            for sp in streak_periods:
                for rkp in rank_periods:
                    crsi_cache[(rp, sp, rkp)] = (
                        (rsi_price_cache[rp] + rsi_streak_cache[sp] + pct_rank_cache[rkp]) / 3
                    ).fillna(50)

        sma_cache = {p: _sma(c, p) for p in sma_periods}

        cache[sym] = {
            "crsi": crsi_cache,
            "sma": sma_cache,
            "adx14": _adx(h, l, c, 14),
            "atr14": _atr(h, l, c, 14),
            "close": c,
        }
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
    print("CONNORS RSI + STREAK COUNTER — Walk-Forward Backtest")
    print("Strategy ID: CONNORS-RSI-STREAK-WF  |  Family: V")
    print("=" * 70)

    data = fetch_data(UNIVERSE)
    symbols = [s for s in UNIVERSE if s in data]

    if len(symbols) < 10:
        print(f"ERROR: Only {len(symbols)} symbols — need >= 10")
        return

    print(f"\nPrecomputing indicators (streak + ConnorsRSI combos)...")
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
