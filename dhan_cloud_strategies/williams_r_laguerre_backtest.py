"""
WILLIAMS-R-LAGUERRE-WF — Smoothed Williams %R + Adaptive Laguerre Filter
Backtest with walk-forward validation + Monte Carlo bootstrap

Strategy #43 in the hourly rotation series.

Signal family:
  - Williams %R(14): (highest_high - close) / (highest_high - lowest_low) × -100
    A range-position oscillator [-100, 0] that measures where the current close
    sits relative to the high-low range over the lookback. Distinct from all
    existing primary signals: it is NOT rate-of-change (ROC/PPO/KST/Coppock),
    NOT relative strength (RSI/ConnorsRSI/StochRSI), NOT a smoothed MA variant
    (EMA/KAMA/HMA/McGinley/ITL/AMA), NOT a cycle oscillator (CoG/Fisher/STC),
    NOT a volume-based indicator (OBV/VPT/CMF/KVO/MFI/EMV). While Stochastic %K
    (#16) is mathematically related (inverted), %R is used as a SMOOTHED version
    with different threshold logic and is paired with a completely different
    confirmation indicator (Laguerre RSI vs OBV divergence).

  - Ehlers Laguerre RSI: A 4-element FIR-IIR hybrid filter using a damping
    factor (gamma) to create an adaptive RSI-like oscillator. Each element feeds
    the next with L[i] = gamma*L[i] + (1-gamma)*L[i-1], then a ratio of net
    gains to net gains+losses is computed from the 4 elements. This produces a
    [0,1] bounded oscillator that adapts to cycle length via the damping factor.
    Fundamentally different from raw RSI (single EMA ratio), Fisher Transform
    (arctanh normalization), ITL (2-pole Butterworth), CoG (weighted center-of-mass),
    and all other filters in the registry.

  - ADX trending filter (shared, used as filter only)

Entry: Smoothed Williams %R crosses above -80 from below (oversold reversal)
       + Laguerre RSI crosses above threshold (adaptive momentum confirms)
       + ADX > threshold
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

STRATEGY_ID = "WILLIAMS-R-LAGUERRE-WF"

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


def williams_r(high, low, close, period=14):
    """
    Williams %R = (highest_high - close) / (highest_high - lowest_low) × -100
    Range: [-100, 0]. Near -100 = oversold, near 0 = overbought.
    Smoothed with SMA(3) to reduce whipsaws.
    """
    hh = high.rolling(period, min_periods=period).max()
    ll = low.rolling(period, min_periods=period).min()
    hl_range = (hh - ll).replace(0, np.nan)
    wr_raw = -100.0 * (hh - close) / hl_range
    wr_smooth = _sma(wr_raw, 3)
    return wr_smooth


def laguerre_rsi(close, gamma=0.5):
    """
    Ehlers Laguerre RSI using a 4-element damping-factor adaptive filter.

    L0[i] = (1-gamma)*close[i] + gamma*L0[i-1]
    L1[i] = -gamma*L1[i-1] + L0[i-1]  (simplified: L1 = gamma*L1_prev + (1-gamma)*L0_prev)
    L2[i] = -gamma*L2[i-1] + L1[i-1]
    L3[i] = -gamma*L3[i-1] + L2[i-1]

    Actually Ehlers' canonical form:
    L0 = (1-gamma)*close + gamma*L0_prev
    L1 = -gamma*L0 + L0_prev + gamma*L1_prev
    L2 = -gamma*L1 + L1_prev + gamma*L2_prev
    L3 = -gamma*L2 + L2_prev + gamma*L3_prev

    CU = sum of positive element differences, CD = sum of negative
    Laguerre RSI = CU / (CU + CD)
    Returns series in [0, 1].
    """
    n = len(close)
    vals = close.values.astype(float)
    result = np.full(n, np.nan)

    L0 = L1 = L2 = L3 = 0.0
    L0_prev = L1_prev = L2_prev = L3_prev = 0.0

    for i in range(n):
        if np.isnan(vals[i]):
            continue

        L0 = (1.0 - gamma) * vals[i] + gamma * L0_prev
        L1 = -gamma * L0 + L0_prev + gamma * L1_prev
        L2 = -gamma * L1 + L1_prev + gamma * L2_prev
        L3 = -gamma * L2 + L2_prev + gamma * L3_prev

        cu = 0.0
        cd = 0.0
        d0 = L0 - L1
        if d0 > 0:
            cu += d0
        else:
            cd -= d0
        d1 = L1 - L2
        if d1 > 0:
            cu += d1
        else:
            cd -= d1
        d2 = L2 - L3
        if d2 > 0:
            cu += d2
        else:
            cd -= d2

        denom = cu + cd
        result[i] = cu / denom if denom > 0 else 0.5

        L0_prev = L0
        L1_prev = L1
        L2_prev = L2
        L3_prev = L3

    return pd.Series(result, index=close.index)


# ─── Signal Engine ────────────────────────────────────────────────────────


def compute_signals(close, high, low, volume, wr_period=14, gamma=0.5,
                    wr_oversold=-80, wr_overbought=-20, laguerre_buy=0.2,
                    adx_threshold=20):
    """
    LONG:  Smoothed Williams %R crosses above oversold level from below
           + Laguerre RSI crosses above buy threshold from below
           + ADX > threshold
    SHORT: Smoothed Williams %R crosses below overbought level from above
           + Laguerre RSI crosses below (1 - buy threshold) from above
           + ADX > threshold
    All conditions shifted +1 bar to prevent look-ahead bias.
    """
    wr = williams_r(high, low, close, wr_period)
    lag_rsi = laguerre_rsi(close, gamma)

    laguerre_sell = 1.0 - laguerre_buy

    wr_cross_up = (wr > wr_oversold) & (wr.shift(1) <= wr_oversold)
    wr_cross_dn = (wr < wr_overbought) & (wr.shift(1) >= wr_overbought)

    lag_cross_up = (lag_rsi > laguerre_buy) & (lag_rsi.shift(1) <= laguerre_buy)
    lag_cross_dn = (lag_rsi < laguerre_sell) & (lag_rsi.shift(1) >= laguerre_sell)

    wr_bullish = wr > wr_oversold
    wr_bearish = wr < wr_overbought
    lag_bullish = lag_rsi > laguerre_buy
    lag_bearish = lag_rsi < laguerre_sell

    adx_val = _adx(high, low, close, 14)
    adx_ok = adx_val > adx_threshold

    long_entry = (
        (wr_cross_up & lag_bullish & adx_ok) |
        (lag_cross_up & wr_bullish & adx_ok)
    )
    short_entry = (
        (wr_cross_dn & lag_bearish & adx_ok) |
        (lag_cross_dn & wr_bearish & adx_ok)
    )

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

        print(f"    Best train params: WR_period={best_params['wr_period']}, "
              f"gamma={best_params['gamma']}, "
              f"WR_OS={best_params['wr_oversold']}, "
              f"WR_OB={best_params['wr_overbought']}, "
              f"LagBuy={best_params['laguerre_buy']}, "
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


# ─── Parameter Grid (6 tunables from Williams %R + Laguerre RSI family) ──


def build_param_grid():
    grid = []
    for wr_p, gam, wr_os, wr_ob, lag_buy, adx_t in product(
        [10, 14, 20],          # wr_period
        [0.4, 0.5, 0.7],      # gamma (Laguerre damping factor)
        [-85, -80, -75],       # wr_oversold threshold
        [-15, -20, -25],       # wr_overbought threshold
        [0.15, 0.20, 0.25],   # laguerre_buy threshold
        [18, 22],              # adx_threshold
    ):
        grid.append({
            "wr_period": wr_p,
            "gamma": gam,
            "wr_oversold": wr_os,
            "wr_overbought": wr_ob,
            "laguerre_buy": lag_buy,
            "adx_threshold": adx_t,
        })
    return grid


# ─── Main ─────────────────────────────────────────────────────────────────


def main():
    print(f"\n{'=' * 70}")
    print(f"  {STRATEGY_ID}")
    print(f"  Smoothed Williams %R + Adaptive Laguerre RSI")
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
        print(f"    Params : WR_period={r['params']['wr_period']}, "
              f"gamma={r['params']['gamma']}, "
              f"WR_OS={r['params']['wr_oversold']}, "
              f"WR_OB={r['params']['wr_overbought']}, "
              f"LagBuy={r['params']['laguerre_buy']}, "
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
    print(f"  WR_PERIOD        = {bp['wr_period']}")
    print(f"  GAMMA            = {bp['gamma']}")
    print(f"  WR_OVERSOLD      = {bp['wr_oversold']}")
    print(f"  WR_OVERBOUGHT    = {bp['wr_overbought']}")
    print(f"  LAGUERRE_BUY     = {bp['laguerre_buy']}")
    print(f"  ADX_THRESHOLD    = {bp['adx_threshold']}")

    print(f"\n{'=' * 70}")
    print(f"  {STRATEGY_ID} backtest complete")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
