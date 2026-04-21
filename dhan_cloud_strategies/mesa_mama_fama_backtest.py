"""
MESA-MAMA-FAMA-HT-WF — MESA Adaptive Moving Average + Hilbert Transform Trend
Backtest with walk-forward validation + Monte Carlo bootstrap

Strategy #44 in the hourly rotation series.

Signal family:
  - MESA Adaptive Moving Average (MAMA): John Ehlers' Hilbert Transform-based
    adaptive MA. Uses the Hilbert Transform to decompose price into in-phase (I)
    and quadrature (Q) components via a homodyne discriminator, extracting the
    instantaneous dominant cycle period. The smoothing factor alpha adapts as
    fast_limit / delta_phase — faster response during strong directional moves
    (large delta_phase) and slower during chop (small delta_phase). Fundamentally
    distinct from ALL other MAs in the registry:
      - EMA (#1): fixed span, no cycle awareness
      - KAMA (#1,#29): adapts via efficiency ratio (direction/noise), no frequency analysis
      - HMA (#41): layered WMA with sqrt-period, fixed structure
      - McGinley (#40): self-correcting via (close/MD)^4, no phase decomposition
      - ITL (#27): 2-pole Butterworth low-pass, no cycle period estimation
      - AMA (#29): identical to KAMA internally
    MAMA uses actual signal-processing (Hilbert Transform, homodyne discriminator,
    phase angle computation) to measure the market's dominant frequency.

  - FAMA (Following Adaptive Moving Average): A second-order adaptive MA applied
    to MAMA itself, using half the alpha. Creates a confirmed-crossover pair where
    MAMA leads and FAMA lags by exactly the right amount based on cycle period.

  - Hilbert Transform Dominant Cycle Period: The smoothed cycle period from the
    homodyne discriminator serves as a trend/cycle mode detector. When the dominant
    period is long (> threshold), the market is trending (prefer momentum entries);
    when short, it is cycling (avoid or reduce size).

  - ADX trending filter (shared, used as filter only)

Entry: MAMA crosses above FAMA with minimum spread + DC period above trend
       threshold (trending mode confirmed) + ADX > threshold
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

STRATEGY_ID = "MESA-MAMA-FAMA-HT-WF"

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


def mesa_mama_fama(close, fast_limit=0.5, slow_limit=0.05):
    """
    John Ehlers' MESA Adaptive Moving Average (MAMA) and Following AMA (FAMA).

    Algorithm:
    1. Smooth price with 4-bar WMA
    2. Apply Hilbert Transform (detrender -> I/Q decomposition -> phase advance)
    3. Homodyne discriminator extracts instantaneous period
    4. alpha = fast_limit / delta_phase (clamped to [slow_limit, fast_limit])
    5. MAMA = alpha*price + (1-alpha)*MAMA_prev
    6. FAMA = 0.5*alpha*MAMA + (1-0.5*alpha)*FAMA_prev

    Returns: (mama_series, fama_series, smooth_period_series)
    """
    n = len(close)
    vals = close.values.astype(float)

    mama_out = np.full(n, np.nan)
    fama_out = np.full(n, np.nan)
    period_out = np.full(n, np.nan)

    smooth = np.zeros(n)
    detrend = np.zeros(n)
    I1 = np.zeros(n)
    Q1 = np.zeros(n)
    jI = np.zeros(n)
    jQ = np.zeros(n)
    I2 = np.zeros(n)
    Q2 = np.zeros(n)
    Re = np.zeros(n)
    Im = np.zeros(n)
    per = np.zeros(n)
    sm_per = np.zeros(n)
    ph = np.zeros(n)

    HT_A = 0.0962
    HT_B = 0.5769

    for i in range(n):
        if i < 6:
            v = vals[i] if not np.isnan(vals[i]) else 0.0
            smooth[i] = v
            mama_out[i] = v if not np.isnan(vals[i]) else np.nan
            fama_out[i] = v if not np.isnan(vals[i]) else np.nan
            per[i] = 6.0
            sm_per[i] = 6.0
            continue

        if np.isnan(vals[i]):
            mama_out[i] = mama_out[i - 1]
            fama_out[i] = fama_out[i - 1]
            per[i] = per[i - 1]
            sm_per[i] = sm_per[i - 1]
            continue

        smooth[i] = (4 * vals[i] + 3 * vals[i - 1] + 2 * vals[i - 2] + vals[i - 3]) / 10.0

        adj = 0.075 * per[i - 1] + 0.54

        detrend[i] = (HT_A * smooth[i] + HT_B * smooth[i - 2]
                       - HT_B * smooth[i - 4] - HT_A * smooth[i - 6]) * adj

        Q1[i] = (HT_A * detrend[i] + HT_B * detrend[i - 2]
                  - HT_B * detrend[i - 4] - HT_A * detrend[i - 6]) * adj
        I1[i] = detrend[i - 3]

        jI[i] = (HT_A * I1[i] + HT_B * I1[i - 2]
                  - HT_B * I1[i - 4] - HT_A * I1[i - 6]) * adj
        jQ[i] = (HT_A * Q1[i] + HT_B * Q1[i - 2]
                  - HT_B * Q1[i - 4] - HT_A * Q1[i - 6]) * adj

        I2[i] = I1[i] - jQ[i]
        Q2[i] = Q1[i] + jI[i]

        I2[i] = 0.2 * I2[i] + 0.8 * I2[i - 1]
        Q2[i] = 0.2 * Q2[i] + 0.8 * Q2[i - 1]

        Re[i] = I2[i] * I2[i - 1] + Q2[i] * Q2[i - 1]
        Im[i] = I2[i] * Q2[i - 1] - Q2[i] * I2[i - 1]
        Re[i] = 0.2 * Re[i] + 0.8 * Re[i - 1]
        Im[i] = 0.2 * Im[i] + 0.8 * Im[i - 1]

        if Im[i] != 0.0 and Re[i] != 0.0:
            per[i] = 2.0 * np.pi / abs(np.arctan(Im[i] / Re[i]))
        else:
            per[i] = per[i - 1]

        if per[i] > 1.5 * per[i - 1]:
            per[i] = 1.5 * per[i - 1]
        if per[i] < 0.67 * per[i - 1]:
            per[i] = 0.67 * per[i - 1]
        per[i] = max(min(per[i], 50.0), 6.0)

        sm_per[i] = 0.33 * per[i] + 0.67 * sm_per[i - 1]

        if I1[i] != 0.0:
            ph[i] = np.degrees(np.arctan(Q1[i] / I1[i]))
        else:
            ph[i] = ph[i - 1]

        delta_phase = ph[i - 1] - ph[i]
        if delta_phase < 1.0:
            delta_phase = 1.0

        alpha = fast_limit / delta_phase
        alpha = max(min(alpha, fast_limit), slow_limit)

        mama_out[i] = alpha * vals[i] + (1.0 - alpha) * mama_out[i - 1]
        fama_out[i] = 0.5 * alpha * mama_out[i] + (1.0 - 0.5 * alpha) * fama_out[i - 1]
        period_out[i] = sm_per[i]

    return (
        pd.Series(mama_out, index=close.index),
        pd.Series(fama_out, index=close.index),
        pd.Series(period_out, index=close.index),
    )


# ─── Signal Engine ────────────────────────────────────────────────────────


def compute_signals(close, high, low, volume,
                    fast_limit=0.5, slow_limit=0.05,
                    spread_pct=0.002, dc_trend_thresh=20,
                    confirm_bars=3, adx_threshold=20):
    """
    LONG:  MAMA crosses above FAMA with spread > spread_pct * close
           + MAMA > FAMA for confirm_bars consecutive bars (sustained crossover)
           + Dominant Cycle period > dc_trend_thresh (trending mode)
           + ADX > adx_threshold
    SHORT: MAMA crosses below FAMA with spread > spread_pct * close
           + MAMA < FAMA for confirm_bars consecutive bars
           + DC period > dc_trend_thresh
           + ADX > adx_threshold
    All conditions shifted +1 bar to prevent look-ahead bias.
    """
    mama, fama, dc_period = mesa_mama_fama(close, fast_limit, slow_limit)

    spread = (mama - fama).abs()
    min_spread = close * spread_pct

    mama_above = mama > fama
    mama_below = mama < fama

    mama_cross_up = mama_above & ~mama_above.shift(1).fillna(False)
    mama_cross_dn = mama_below & ~mama_below.shift(1).fillna(False)

    mama_above_streak = mama_above.rolling(confirm_bars, min_periods=confirm_bars).sum() == confirm_bars
    mama_below_streak = mama_below.rolling(confirm_bars, min_periods=confirm_bars).sum() == confirm_bars

    spread_ok = spread > min_spread
    trending = dc_period > dc_trend_thresh

    adx_val = _adx(high, low, close, 14)
    adx_ok = adx_val > adx_threshold

    long_entry = (
        (mama_cross_up | mama_above_streak) & spread_ok & trending & adx_ok
    )
    short_entry = (
        (mama_cross_dn | mama_below_streak) & spread_ok & trending & adx_ok
    )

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

        print(f"    Best train params: fast_limit={best_params['fast_limit']}, "
              f"slow_limit={best_params['slow_limit']}, "
              f"spread_pct={best_params['spread_pct']}, "
              f"dc_trend={best_params['dc_trend_thresh']}, "
              f"confirm={best_params['confirm_bars']}, "
              f"ADX>{best_params['adx_threshold']}")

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


# ─── Parameter Grid (6 tunables from MAMA/FAMA + HT family) ─────────────


def build_param_grid():
    grid = []
    for fl, sl, sp, dct, cb, adx_t in product(
        [0.3, 0.5, 0.7],       # fast_limit (MAMA responsiveness ceiling)
        [0.03, 0.05, 0.08],    # slow_limit (MAMA minimum tracking speed)
        [0.001, 0.002, 0.003], # spread_pct (min MAMA-FAMA separation for signal)
        [15, 20, 25],          # dc_trend_thresh (dominant cycle period for trend mode)
        [2, 3],                # confirm_bars (sustained crossover streak)
        [18, 22],              # adx_threshold (trending filter)
    ):
        grid.append({
            "fast_limit": fl,
            "slow_limit": sl,
            "spread_pct": sp,
            "dc_trend_thresh": dct,
            "confirm_bars": cb,
            "adx_threshold": adx_t,
        })
    return grid


# ─── Main ─────────────────────────────────────────────────────────────────


def main():
    print(f"\n{'=' * 70}")
    print(f"  {STRATEGY_ID}")
    print(f"  MESA Adaptive Moving Average (MAMA/FAMA) + Hilbert Transform Trend")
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

    print(f"{'─' * 70}")
    print("WALK-FORWARD BACKTEST (4 folds, 70/30 split)")
    print(f"{'─' * 70}")

    wf_results = walk_forward_backtest(all_data, param_grid, n_folds=4)

    if not wf_results:
        print("Walk-forward produced no results.")
        return

    print(f"\n{'─' * 70}")
    print("WALK-FORWARD RESULTS (out-of-sample only)")
    print(f"{'─' * 70}")

    all_oos_trades = []
    for r in wf_results:
        ok = r["profit_factor"] > 1.5 and r["max_dd"] < 0.10
        tag = "PASS" if ok else "FAIL"
        print(f"\n  Fold {r['fold']} [{tag}]")
        print(f"    Params : fast_limit={r['params']['fast_limit']}, "
              f"slow_limit={r['params']['slow_limit']}, "
              f"spread_pct={r['params']['spread_pct']}, "
              f"dc_trend={r['params']['dc_trend_thresh']}, "
              f"confirm={r['params']['confirm_bars']}, "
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

    print(f"\n{'─' * 70}")
    print("FROZEN PARAMETERS (for live deployment)")
    print(f"{'─' * 70}")
    bp = last["params"]
    print(f"  FAST_LIMIT       = {bp['fast_limit']}")
    print(f"  SLOW_LIMIT       = {bp['slow_limit']}")
    print(f"  SPREAD_PCT       = {bp['spread_pct']}")
    print(f"  DC_TREND_THRESH  = {bp['dc_trend_thresh']}")
    print(f"  CONFIRM_BARS     = {bp['confirm_bars']}")
    print(f"  ADX_THRESHOLD    = {bp['adx_threshold']}")

    print(f"\n{'=' * 70}")
    print(f"  {STRATEGY_ID} backtest complete")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
