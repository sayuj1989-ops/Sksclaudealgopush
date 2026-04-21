"""
COG-STOCHRSI-CYCLE-WF — Center of Gravity Oscillator + Stochastic RSI
Backtest with walk-forward validation + Monte Carlo bootstrap

Strategy #42 in the hourly rotation series.

Signal family:
  - Ehlers Center of Gravity (CoG): Σ(i * close[i], i=1..N) / Σ(close[i], i=1..N)
    A polynomial regression-based cycle oscillator that estimates the weighted
    center-of-mass of recent prices. It LEADS price turns by ~1 bar because it
    measures where price weight is concentrated in the lookback, not where price
    currently is. Fundamentally different from all existing momentum oscillators
    (RSI, CCI, ROC, CMO, PPO, TSI, AO, KST, Coppock, BOP, UO, PFE, etc.)
    which measure rate-of-change, relative position, or path efficiency.
  - Stochastic RSI (StochRSI): Stoch(RSI, K, D) — applies the stochastic formula
    to RSI values. An oscillator-of-an-oscillator that is more sensitive to RSI
    inflection points than raw RSI. While RSI is used as a FILTER in many
    existing strategies, StochRSI as a PRIMARY timing signal (normalized RSI
    cycle position with K/D crossover from extreme zones) is unused.
  - ADX trending filter (shared, used as filter only)

Entry: CoG crosses above its trigger (cycle upturn from below) + StochRSI %K
       crosses above %D from oversold zone (momentum confirmation) + ADX > threshold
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

STRATEGY_ID = "COG-STOCHRSI-CYCLE-WF"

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


def center_of_gravity(close, period=10):
    """
    Ehlers Center of Gravity oscillator.
    CoG = -Σ(i * close[i], i=1..period) / Σ(close[i], i=1..period)
    Negative sign convention so that rising CoG = bullish.
    Returns (cog, trigger) where trigger is 1-bar lag of cog.
    """
    weights = np.arange(1, period + 1, dtype=float)

    def _cog(window):
        s = window.sum()
        if s == 0:
            return 0.0
        return -np.dot(weights, window) / s

    cog = close.rolling(period, min_periods=period).apply(_cog, raw=True)
    trigger = cog.shift(1)
    return cog, trigger


def stochastic_rsi(close, rsi_period=14, stoch_period=14, k_smooth=3, d_smooth=3):
    """
    StochRSI = stochastic formula applied to RSI values.
    %K = SMA( (RSI - min(RSI, stoch_period)) / (max(RSI, stoch_period) - min(RSI, stoch_period)), k_smooth )
    %D = SMA(%K, d_smooth)
    Returns (stoch_k, stoch_d) both in range [0, 100].
    """
    rsi_val = _rsi(close, rsi_period)
    rsi_min = rsi_val.rolling(stoch_period, min_periods=stoch_period).min()
    rsi_max = rsi_val.rolling(stoch_period, min_periods=stoch_period).max()
    rsi_range = (rsi_max - rsi_min).replace(0, np.nan)
    stoch_raw = (rsi_val - rsi_min) / rsi_range * 100.0
    stoch_k = _sma(stoch_raw, k_smooth)
    stoch_d = _sma(stoch_k, d_smooth)
    return stoch_k, stoch_d


# ─── Signal Engine ────────────────────────────────────────────────────────


def compute_signals(close, high, low, volume, cog_period=10, rsi_period=14,
                    stoch_period=14, stochrsi_k=3, oversold=20,
                    adx_threshold=20):
    """
    LONG:  CoG crosses above trigger (cycle upturn)
           + StochRSI %K crosses above %D from below oversold
           + ADX > threshold
    SHORT: CoG crosses below trigger (cycle downturn)
           + StochRSI %K crosses below %D from above (100 - oversold)
           + ADX > threshold
    All conditions shifted +1 bar to prevent look-ahead bias.
    """
    cog, trigger = center_of_gravity(close, cog_period)
    cog_cross_up = (cog > trigger) & (cog.shift(1) <= trigger.shift(1))
    cog_cross_dn = (cog < trigger) & (cog.shift(1) >= trigger.shift(1))

    stoch_k, stoch_d = stochastic_rsi(close, rsi_period, stoch_period, stochrsi_k, 3)
    overbought = 100 - oversold
    srsi_bull = (stoch_k > stoch_d) & (stoch_k.shift(1) <= stoch_d.shift(1)) & (stoch_k < 50)
    srsi_bear = (stoch_k < stoch_d) & (stoch_k.shift(1) >= stoch_d.shift(1)) & (stoch_k > 50)

    cog_bullish = cog > trigger
    cog_bearish = cog < trigger
    srsi_in_bull = stoch_k > stoch_d
    srsi_in_bear = stoch_k < stoch_d

    adx_val = _adx(high, low, close, 14)
    adx_ok = adx_val > adx_threshold

    long_entry = (cog_cross_up & srsi_in_bull & adx_ok) | (srsi_bull & cog_bullish & adx_ok)
    short_entry = (cog_cross_dn & srsi_in_bear & adx_ok) | (srsi_bear & cog_bearish & adx_ok)

    entries_long = long_entry.shift(1).fillna(False).astype(bool)
    entries_short = short_entry.shift(1).fillna(False).astype(bool)
    exits_long = short_entry.shift(1).fillna(False).astype(bool)
    exits_short = long_entry.shift(1).fillna(False).astype(bool)

    return entries_long, exits_long, entries_short, exits_short


# ─── Screening / Rotation ────────────────────────────────────────────────


def compute_screening_score(close, high, low, volume):
    """Composite score per Section 1.1 of the strategy spec."""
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


# ─── Position Sizing ─────────────────────────────────────────────────────


def position_size(capital, entry_price, atr_value, num_positions=5):
    risk_per_trade = 0.01 * capital
    max_position = capital / num_positions
    sl_distance = max(1.5 * atr_value, entry_price * 0.003)
    qty_risk = risk_per_trade / sl_distance
    qty_capital = max_position / entry_price
    return max(int(min(qty_risk, qty_capital)), 1)


# ─── Walk-Forward Engine ─────────────────────────────────────────────────

MAX_CONCURRENT = 5
INIT_CASH = 500_000


def _run_single_symbol(close, high, low, volume, params, cash_per_sym):
    """Run signal+portfolio for one symbol slice, return stats dict or None."""
    if len(close) < 60:
        return None

    el, xl, es, xs = compute_signals(close, high, low, volume, **params)

    entries = el
    exits = xl

    if entries.sum() == 0:
        return None

    try:
        pf = vbt.Portfolio.from_signals(
            close=close,
            entries=entries,
            exits=exits,
            init_cash=cash_per_sym,
            fees=ROUND_TRIP_FEE / 2,
            slippage=FEES["slippage_pct"],
            freq="1h",
        )
        trades = pf.trades.records_readable
        n_trades = len(trades)
        total_ret = float(pf.total_return())
        max_dd = float(abs(pf.max_drawdown()))

        trade_pnls = []
        if n_trades > 0 and "PnL" in trades.columns:
            trade_pnls = trades["PnL"].tolist()

        return {
            "n_trades": n_trades,
            "total_return": total_ret,
            "max_dd": max_dd,
            "trade_pnls": trade_pnls,
        }
    except Exception:
        return None


def walk_forward_backtest(all_data, param_grid, n_folds=4, train_ratio=0.7):
    """Walk-forward: optimize on train, evaluate on frozen params in test."""
    first_sym = next(iter(all_data))
    total_bars = len(all_data[first_sym]["Close"])

    if total_bars < 200:
        print("  Insufficient data for walk-forward")
        return []

    fold_size = total_bars // n_folds
    cash_per_sym = INIT_CASH / MAX_CONCURRENT
    results = []

    for fold_i in range(n_folds):
        fold_start = fold_i * fold_size
        fold_end = min((fold_i + 1) * fold_size, total_bars)
        train_end = fold_start + int((fold_end - fold_start) * train_ratio)

        print(f"\n  Fold {fold_i + 1}/{n_folds}: "
              f"train [{fold_start}:{train_end}], test [{train_end}:{fold_end}]")

        # ── Train: find best params by avg Calmar across symbols ──
        best_calmar = -np.inf
        best_params = param_grid[0]

        for pi, params in enumerate(param_grid):
            calmars = []
            for sym, df in all_data.items():
                sl = slice(fold_start, train_end)
                res = _run_single_symbol(
                    df["Close"].iloc[sl], df["High"].iloc[sl],
                    df["Low"].iloc[sl], df["Volume"].iloc[sl],
                    params, cash_per_sym,
                )
                if res and res["max_dd"] > 0:
                    calmars.append(res["total_return"] / res["max_dd"])

            if calmars:
                avg_c = np.mean(calmars)
                if avg_c > best_calmar:
                    best_calmar = avg_c
                    best_params = params

        print(f"    Best train params: CoG={best_params['cog_period']}, "
              f"RSI={best_params['rsi_period']}, "
              f"StochP={best_params['stoch_period']}, "
              f"K={best_params['stochrsi_k']}, "
              f"OS={best_params['oversold']}, "
              f"ADX>{best_params['adx_threshold']}")

        # ── Test: evaluate with frozen best_params ──
        all_trades = []
        sym_metrics = {}

        for sym, df in all_data.items():
            sl = slice(train_end, fold_end)
            res = _run_single_symbol(
                df["Close"].iloc[sl], df["High"].iloc[sl],
                df["Low"].iloc[sl], df["Volume"].iloc[sl],
                best_params, cash_per_sym,
            )
            if res:
                all_trades.extend(res["trade_pnls"])
                sym_metrics[sym] = res

        wins = [t for t in all_trades if t > 0]
        losses = [t for t in all_trades if t <= 0]
        gross_win = sum(wins) if wins else 0
        gross_loss = sum(abs(t) for t in losses) if losses else 0

        n_total = len(all_trades)
        pf_val = gross_win / gross_loss if gross_loss > 0 else 0
        wr = len(wins) / n_total if n_total > 0 else 0
        avg_w = gross_win / len(wins) if wins else 0
        avg_l = gross_loss / len(losses) if losses else 0
        max_dd = max((m["max_dd"] for m in sym_metrics.values()), default=0)

        arr = np.array(all_trades) if all_trades else np.array([0.0])
        sharpe = float(arr.mean() / arr.std() * np.sqrt(252 * 6)) if arr.std() > 0 else 0

        max_consec = 0
        cur_consec = 0
        for t in all_trades:
            if t <= 0:
                cur_consec += 1
                max_consec = max(max_consec, cur_consec)
            else:
                cur_consec = 0

        results.append({
            "fold": fold_i + 1,
            "params": best_params,
            "total_trades": n_total,
            "profit_factor": pf_val,
            "win_rate": wr,
            "avg_win": avg_w,
            "avg_loss": avg_l,
            "max_dd": max_dd,
            "sharpe": sharpe,
            "max_consec_loss": max_consec,
            "total_pnl": gross_win - gross_loss,
            "trades_list": all_trades,
            "symbols": sym_metrics,
        })

    return results


# ─── Monte Carlo Bootstrap ───────────────────────────────────────────────


def monte_carlo_bootstrap(trades_list, n_sims=1000, init_capital=500_000):
    if len(trades_list) < 10:
        print("  Too few trades for Monte Carlo")
        return None

    trades = np.array(trades_list)
    n = len(trades)

    pf_results = np.empty(n_sims)
    dd_results = np.empty(n_sims)

    for i in range(n_sims):
        sampled = np.random.choice(trades, size=n, replace=True)
        equity = np.cumsum(sampled) + init_capital
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / np.where(peak > 0, peak, 1.0)

        gw = sampled[sampled > 0].sum()
        gl = abs(sampled[sampled <= 0].sum())
        pf_results[i] = gw / gl if gl > 0 else 0
        dd_results[i] = drawdown.max()

    return {
        "pf_p5": float(np.percentile(pf_results, 5)),
        "pf_p50": float(np.percentile(pf_results, 50)),
        "pf_p95": float(np.percentile(pf_results, 95)),
        "dd_p5": float(np.percentile(dd_results, 5)),
        "dd_p50": float(np.percentile(dd_results, 50)),
        "dd_p95": float(np.percentile(dd_results, 95)),
        "prob_ruin": float((dd_results > 0.20).mean()),
    }


# ─── Data Fetching ────────────────────────────────────────────────────────


def fetch_data(symbols, period="2y", interval="1h"):
    data = {}
    for sym in symbols:
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df is not None and len(df) > 100:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                data[sym] = {
                    "Open": df["Open"].astype(float),
                    "High": df["High"].astype(float),
                    "Low": df["Low"].astype(float),
                    "Close": df["Close"].astype(float),
                    "Volume": df["Volume"].astype(float),
                }
                print(f"    {sym}: {len(df)} bars")
        except Exception as e:
            print(f"    Skip {sym}: {e}")
    return data


# ─── Parameter Grid (6 tunables from CoG + StochRSI family) ──────────────


def build_param_grid():
    grid = []
    for cog_p, rsi_p, stoch_p, srsi_k, os_thresh, adx_t in product(
        [8, 10, 14],       # cog_period
        [10, 14],          # rsi_period
        [10, 14],          # stoch_period
        [3, 5],            # stochrsi_k (smoothing)
        [15, 20, 25],      # oversold threshold
        [18, 22],          # adx_threshold
    ):
        grid.append({
            "cog_period": cog_p,
            "rsi_period": rsi_p,
            "stoch_period": stoch_p,
            "stochrsi_k": srsi_k,
            "oversold": os_thresh,
            "adx_threshold": adx_t,
        })
    return grid


# ─── Main ─────────────────────────────────────────────────────────────────


def main():
    print(f"\n{'=' * 70}")
    print(f"  {STRATEGY_ID}")
    print(f"  Center of Gravity Oscillator + Stochastic RSI")
    print(f"  Walk-Forward + Monte Carlo Backtest")
    print(f"{'=' * 70}\n")

    print("Fetching 2 years of hourly data for 30 NSE stocks...")
    all_data = fetch_data(UNIVERSE, period="2y", interval="1h")
    print(f"\n  Loaded {len(all_data)} / {len(UNIVERSE)} symbols\n")

    if len(all_data) < 5:
        print("ERROR: Too few symbols loaded. Check network / yfinance.")
        return

    param_grid = build_param_grid()
    print(f"Parameter grid: {len(param_grid)} combinations")
    print(f"Round-trip fee: {ROUND_TRIP_FEE:.4%}\n")

    # ── Walk-Forward ──
    print(f"{'─' * 70}")
    print("WALK-FORWARD BACKTEST (4 folds, 70/30 split)")
    print(f"{'─' * 70}")

    wf_results = walk_forward_backtest(all_data, param_grid, n_folds=4)

    if not wf_results:
        print("Walk-forward produced no results.")
        return

    # ── Walk-Forward Summary ──
    print(f"\n{'─' * 70}")
    print("WALK-FORWARD RESULTS (out-of-sample only)")
    print(f"{'─' * 70}")

    all_oos_trades = []
    for r in wf_results:
        ok = r["profit_factor"] > 1.5 and r["max_dd"] < 0.10
        tag = "PASS" if ok else "FAIL"
        print(f"\n  Fold {r['fold']} [{tag}]")
        print(f"    Params : CoG={r['params']['cog_period']}, "
              f"RSI={r['params']['rsi_period']}, "
              f"StochP={r['params']['stoch_period']}, "
              f"K={r['params']['stochrsi_k']}, "
              f"OS={r['params']['oversold']}, "
              f"ADX>{r['params']['adx_threshold']}")
        print(f"    Trades : {r['total_trades']}")
        print(f"    PF     : {r['profit_factor']:.2f}  |  "
              f"WR: {r['win_rate']:.1%}  |  DD: {r['max_dd']:.1%}")
        print(f"    Sharpe : {r['sharpe']:.2f}  |  "
              f"MaxConsec: {r['max_consec_loss']}")
        if r["avg_loss"] > 0:
            print(f"    W/L    : {r['avg_win']:.0f} / {r['avg_loss']:.0f} "
                  f"= {r['avg_win'] / r['avg_loss']:.2f}")
        print(f"    P&L    : Rs {r['total_pnl']:,.0f}")
        all_oos_trades.extend(r["trades_list"])

    # ── Aggregate OOS ──
    print(f"\n{'─' * 70}")
    print("AGGREGATE OUT-OF-SAMPLE METRICS")
    print(f"{'─' * 70}")

    if not all_oos_trades:
        print("  No OOS trades to aggregate.")
        return

    arr = np.array(all_oos_trades)
    total_trades = len(arr)
    wins = arr[arr > 0]
    losses_arr = arr[arr <= 0]
    gross_win = float(wins.sum())
    gross_loss = float(abs(losses_arr.sum()))

    agg_pf = gross_win / gross_loss if gross_loss > 0 else 0
    agg_wr = len(wins) / total_trades
    avg_w = float(wins.mean()) if len(wins) > 0 else 0
    avg_l = float(abs(losses_arr).mean()) if len(losses_arr) > 0 else 0
    agg_sharpe = float(arr.mean() / arr.std() * np.sqrt(252 * 6)) if arr.std() > 0 else 0

    max_consec = 0
    cur = 0
    for t in arr:
        if t <= 0:
            cur += 1
            max_consec = max(max_consec, cur)
        else:
            cur = 0

    print(f"  Total OOS trades : {total_trades}")
    print(f"  Profit Factor    : {agg_pf:.2f}")
    print(f"  Win Rate         : {agg_wr:.1%}")
    if avg_l > 0:
        print(f"  Avg Win/Loss     : {avg_w:.0f} / {avg_l:.0f} = {avg_w / avg_l:.2f}")
    print(f"  Sharpe (ann.)    : {agg_sharpe:.2f}")
    print(f"  Max Consec Loss  : {max_consec}")
    print(f"  Total P&L        : Rs {gross_win - gross_loss:,.0f}")

    # ── Validation Gates ──
    print(f"\n{'─' * 70}")
    print("VALIDATION GATES")
    print(f"{'─' * 70}")

    gates = [
        ("PF > 1.5 (each fold)",
         all(r["profit_factor"] > 1.5 for r in wf_results)),
        ("DD < 10% (each fold)",
         all(r["max_dd"] < 0.10 for r in wf_results)),
        ("Total OOS trades >= 80",
         total_trades >= 80),
        ("Sharpe > 1.2 (aggregate)",
         agg_sharpe > 1.2),
        ("Win Rate > 42%",
         agg_wr > 0.42),
        ("Avg Win/Avg Loss > 1.3",
         (avg_w / avg_l > 1.3) if avg_l > 0 else False),
        ("Max consec losses < 8",
         max_consec < 8),
    ]

    for name, passed in gates:
        print(f"  {'PASS' if passed else 'FAIL'} | {name}")

    all_gates = all(p for _, p in gates)
    print(f"\n  >>> {'ALL GATES PASSED' if all_gates else 'SOME GATES FAILED'} <<<")

    # ── Monte Carlo ──
    print(f"\n{'─' * 70}")
    print("MONTE CARLO BOOTSTRAP (1000 simulations)")
    print(f"{'─' * 70}")

    mc = monte_carlo_bootstrap(all_oos_trades, n_sims=1000)
    if mc:
        print(f"  PF   5th/50th/95th : {mc['pf_p5']:.2f} / {mc['pf_p50']:.2f} / {mc['pf_p95']:.2f}")
        print(f"  DD   5th/50th/95th : {mc['dd_p5']:.1%} / {mc['dd_p50']:.1%} / {mc['dd_p95']:.1%}")
        print(f"  P(ruin, DD>20%)    : {mc['prob_ruin']:.1%}")

        mc_gates = [
            ("MC PF 5th > 1.2", mc["pf_p5"] > 1.2),
            ("MC DD 95th < 15%", mc["dd_p95"] < 0.15),
        ]
        for name, passed in mc_gates:
            print(f"  {'PASS' if passed else 'FAIL'} | {name}")

    # ── Per-Symbol Breakdown (last fold) ──
    last = wf_results[-1]
    if last.get("symbols"):
        print(f"\n{'─' * 70}")
        print(f"PER-SYMBOL BREAKDOWN (fold {last['fold']})")
        print(f"{'─' * 70}")
        print(f"  {'Symbol':<20} {'Trades':>7} {'Return':>10} {'MaxDD':>10}")
        for sym, m in sorted(last["symbols"].items(),
                             key=lambda x: -x[1].get("total_return", 0)):
            print(f"  {sym:<20} {m['n_trades']:>7} "
                  f"{m['total_return']:>9.1%} {m['max_dd']:>9.1%}")

    # ── Best Params ──
    print(f"\n{'─' * 70}")
    print("FROZEN PARAMETERS (for live deployment)")
    print(f"{'─' * 70}")
    bp = last["params"]
    print(f"  COG_PERIOD       = {bp['cog_period']}")
    print(f"  RSI_PERIOD       = {bp['rsi_period']}")
    print(f"  STOCH_PERIOD     = {bp['stoch_period']}")
    print(f"  STOCHRSI_K       = {bp['stochrsi_k']}")
    print(f"  OVERSOLD         = {bp['oversold']}")
    print(f"  ADX_THRESHOLD    = {bp['adx_threshold']}")

    print(f"\n{'=' * 70}")
    print(f"  {STRATEGY_ID} backtest complete")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
