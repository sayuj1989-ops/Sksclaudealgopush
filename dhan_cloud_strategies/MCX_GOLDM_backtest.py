"""
MCX_GOLDM_backtest.py — Backtest for MCX_GOLDM_ST strategy (v2: 15-min bars).

Data: yfinance GC=F (COMEX Gold 15m bars, 60-day max depth — yfinance limit).
      Proxy for MCX GOLDM (correlation ~0.95; strategy pattern is what matters,
      not absolute price levels).

v2 rationale: v1 (1-hour bars) had 66% EOD exits because trades couldn't reach
3xATR target in 5-hour session. v2 uses 15-min bars + tighter ATR multipliers,
so trades resolve via SL/TP within the session window.

Usage:
    python3 MCX_GOLDM_backtest.py

Gates checked (user-specified for GOLDM):
    Profit Factor >= 2.0
    Max Drawdown <= 10.0%
    Sharpe Ratio >= 2.0
    Win Rate    >= 45.0%
    Trades      >= 50

Costs modeled:
    0.05% slippage per side (0.1% round-trip) — realistic for MCX GOLDM market orders.
    MCX brokerage/taxes approximated as additional 0.02% per round-trip.

Output: trade log, summary stats, gate pass/fail matrix.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import time

# --- Match live strategy parameters exactly (v2: 15-min) ---
ST_PERIOD     = 7
ST_MULTIPLIER = 2.0
ATR_PERIOD    = 14
VOL_LOOKBACK  = 20
VOL_THRESH    = 1.3
SL_ATR_MULT   = 1.0
TP_ATR_MULT   = 2.0
INVERT_SIGNAL = False  # Diagnostic toggle: when True, flips trend-follow to counter-trend.
                       # Kept for debugging; production runs use False.
SESSION_START = time(17, 30)
SESSION_END   = time(22, 30)   # forced close at this time
ENTRY_END     = time(22, 0)    # no new entries after this

# Cost model
SLIPPAGE_PER_SIDE = 0.0005     # 5 bps
COST_ROUNDTRIP    = 0.0002     # additional 2 bps (brokerage + taxes)

# Backtest gates (user's targets for GOLDM)
GATES = {
    "profit_factor": 2.0,
    "max_drawdown_pct": 10.0,
    "sharpe_ratio": 2.0,
    "win_rate_pct": 45.0,
    "trades": 50,
}


def compute_supertrend_atr(df, period=10, mult=3.0, atr_period=14):
    """Vectorized-ish Supertrend. Returns direction series + ATR series aligned to df."""
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    n = len(cl)
    tr = np.zeros(n)
    tr[0] = hi[0] - lo[0]
    for i in range(1, n):
        tr[i] = max(hi[i] - lo[i], abs(hi[i] - cl[i - 1]), abs(lo[i] - cl[i - 1]))

    # ATR for stop-sizing (Wilder)
    atr = np.zeros(n)
    atr[atr_period - 1] = tr[:atr_period].mean()
    for i in range(atr_period, n):
        atr[i] = (atr[i - 1] * (atr_period - 1) + tr[i]) / atr_period

    # ST ATR
    st_atr = np.zeros(n)
    st_atr[period - 1] = tr[:period].mean()
    for i in range(period, n):
        st_atr[i] = (st_atr[i - 1] * (period - 1) + tr[i]) / period

    ub = np.zeros(n)
    lb = np.zeros(n)
    direction = np.ones(n, dtype=int)
    for i in range(period, n):
        hl2 = (hi[i] + lo[i]) / 2
        bu = hl2 + mult * st_atr[i]
        bl = hl2 - mult * st_atr[i]
        if i == period:
            ub[i], lb[i] = bu, bl
            direction[i] = -1 if cl[i] < ub[i] else 1
        else:
            ub[i] = bu if bu < ub[i - 1] or cl[i - 1] > ub[i - 1] else ub[i - 1]
            lb[i] = bl if bl > lb[i - 1] or cl[i - 1] < lb[i - 1] else lb[i - 1]
            if direction[i - 1] == -1 and cl[i] > ub[i]:
                direction[i] = 1
            elif direction[i - 1] == 1 and cl[i] < lb[i]:
                direction[i] = -1
            else:
                direction[i] = direction[i - 1]

    return direction, atr


def run_backtest(df, verbose=False):
    """Simulate the strategy bar-by-bar. Returns trade log DataFrame + summary dict."""
    direction, atr = compute_supertrend_atr(df, ST_PERIOD, ST_MULTIPLIER, ATR_PERIOD)
    atr_mean = pd.Series(atr).rolling(VOL_LOOKBACK).mean().values
    close = df["Close"].values
    high = df["High"].values
    low = df["Low"].values
    idx = df.index

    # IST time for session filter
    ist_hour = idx.tz_convert("Asia/Kolkata").hour if idx.tz is not None else (idx.hour + 5) % 24
    ist_min = idx.tz_convert("Asia/Kolkata").minute if idx.tz is not None else idx.minute
    ist_time_minutes = np.array(ist_hour) * 60 + np.array(ist_min)
    entry_start_min = SESSION_START.hour * 60 + SESSION_START.minute
    entry_end_min = ENTRY_END.hour * 60 + ENTRY_END.minute
    session_end_min = SESSION_END.hour * 60 + SESSION_END.minute

    in_entry_window = (ist_time_minutes >= entry_start_min) & (ist_time_minutes <= entry_end_min)
    in_session = (ist_time_minutes >= entry_start_min) & (ist_time_minutes <= session_end_min)

    trades = []
    position = None  # {"side","entry","entry_idx","sl","tp","atr_entry"}

    for i in range(ST_PERIOD + ATR_PERIOD + 1, len(df)):
        bar_time = idx[i]
        bar_close = close[i]
        bar_high = high[i]
        bar_low = low[i]

        # EXIT logic first (priority: SL/TP intra-bar, then session end, then signal reversal)
        if position:
            exit_reason = None
            exit_price = None
            if position["side"] == "LONG":
                if bar_low <= position["sl"]:
                    exit_reason, exit_price = "SL", position["sl"]
                elif bar_high >= position["tp"]:
                    exit_reason, exit_price = "TP", position["tp"]
            else:  # SHORT
                if bar_high >= position["sl"]:
                    exit_reason, exit_price = "SL", position["sl"]
                elif bar_low <= position["tp"]:
                    exit_reason, exit_price = "TP", position["tp"]

            # End-of-session forced exit
            if exit_reason is None and ist_time_minutes[i] >= session_end_min:
                exit_reason, exit_price = "EOD", bar_close

            # Signal-reversal exit (only if Supertrend flipped)
            if exit_reason is None:
                flipped = (
                    (position["side"] == "LONG" and direction[i] == -1 and direction[i - 1] == 1)
                    or (position["side"] == "SHORT" and direction[i] == 1 and direction[i - 1] == -1)
                )
                if flipped:
                    exit_reason, exit_price = "FLIP", bar_close

            if exit_reason:
                # Apply costs
                if position["side"] == "LONG":
                    pnl_raw = exit_price - position["entry"]
                else:
                    pnl_raw = position["entry"] - exit_price
                pnl_after_cost = pnl_raw - (position["entry"] + exit_price) * (SLIPPAGE_PER_SIDE + COST_ROUNDTRIP / 2)
                pct_return = pnl_after_cost / position["entry"]
                trades.append({
                    "entry_time": position["entry_time"],
                    "exit_time": bar_time,
                    "side": position["side"],
                    "entry": round(position["entry"], 2),
                    "exit": round(exit_price, 2),
                    "reason": exit_reason,
                    "pnl": round(pnl_after_cost, 2),
                    "pct": round(pct_return * 100, 3),
                    "bars": i - position["entry_idx"],
                })
                if verbose:
                    print(f"  EXIT {position['side']} @{exit_price:.2f} ({exit_reason}) pct={pct_return * 100:+.2f}%")
                position = None

        # ENTRY logic
        if position is None and in_entry_window[i] and not np.isnan(atr_mean[i]):
            vol_ratio = atr[i] / atr_mean[i] if atr_mean[i] > 0 else 999
            flipped_up = direction[i] == 1 and direction[i - 1] == -1
            flipped_down = direction[i] == -1 and direction[i - 1] == 1
            if vol_ratio <= VOL_THRESH and (flipped_up or flipped_down):
                if INVERT_SIGNAL:
                    side = "SHORT" if flipped_up else "LONG"
                else:
                    side = "LONG" if flipped_up else "SHORT"
                entry_px = bar_close
                atr_val = atr[i]
                sl = entry_px - SL_ATR_MULT * atr_val if side == "LONG" else entry_px + SL_ATR_MULT * atr_val
                tp = entry_px + TP_ATR_MULT * atr_val if side == "LONG" else entry_px - TP_ATR_MULT * atr_val
                position = {
                    "side": side, "entry": entry_px, "entry_idx": i,
                    "entry_time": bar_time, "sl": sl, "tp": tp, "atr_entry": atr_val,
                }
                if verbose:
                    print(f"ENTRY {side} @{entry_px:.2f} SL={sl:.2f} TP={tp:.2f} vol_ratio={vol_ratio:.2f}")

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        return trades_df, {"trades": 0, "insufficient_trades": True}

    # Metrics
    wins = trades_df[trades_df["pnl"] > 0]
    losses = trades_df[trades_df["pnl"] < 0]
    gross_profit = wins["pnl"].sum()
    gross_loss = abs(losses["pnl"].sum()) if not losses.empty else 1e-9
    profit_factor = gross_profit / gross_loss

    # Equity curve & drawdown (use %-returns, compounded on a nominal 1.0 equity)
    equity = (1 + trades_df["pct"] / 100).cumprod()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    max_dd_pct = abs(drawdown.min()) * 100

    # Sharpe on per-trade returns (annualized assuming ~250 trades/year as rough scale;
    # adjust by sqrt(trades_per_year) — we'll estimate from span)
    span_days = (trades_df["exit_time"].iloc[-1] - trades_df["entry_time"].iloc[0]).days or 1
    trades_per_year = len(trades_df) * 365.0 / span_days
    sharpe = (
        trades_df["pct"].mean() / trades_df["pct"].std() * np.sqrt(trades_per_year)
        if trades_df["pct"].std() > 0 else 0
    )

    win_rate_pct = len(wins) / len(trades_df) * 100
    avg_win = wins["pct"].mean() if not wins.empty else 0
    avg_loss = losses["pct"].mean() if not losses.empty else 0
    total_return_pct = (equity.iloc[-1] - 1) * 100

    summary = {
        "trades": len(trades_df),
        "win_rate_pct": round(win_rate_pct, 2),
        "profit_factor": round(profit_factor, 3),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "total_return_pct": round(total_return_pct, 2),
        "avg_win_pct": round(avg_win, 3),
        "avg_loss_pct": round(avg_loss, 3),
        "span_days": span_days,
        "trades_per_year": round(trades_per_year, 1),
        "exits_breakdown": trades_df["reason"].value_counts().to_dict(),
    }
    return trades_df, summary


def check_gates(summary):
    """Return (pass, detail_dict)."""
    if summary.get("insufficient_trades"):
        return False, {"trades_count": f"{summary['trades']} < {GATES['trades']}"}
    results = {
        "profit_factor":     (summary["profit_factor"]      >= GATES["profit_factor"],     f"{summary['profit_factor']} vs >= {GATES['profit_factor']}"),
        "max_drawdown_pct":  (summary["max_drawdown_pct"]   <= GATES["max_drawdown_pct"],  f"{summary['max_drawdown_pct']}% vs <= {GATES['max_drawdown_pct']}%"),
        "sharpe_ratio":      (summary["sharpe_ratio"]       >= GATES["sharpe_ratio"],      f"{summary['sharpe_ratio']} vs >= {GATES['sharpe_ratio']}"),
        "win_rate_pct":      (summary["win_rate_pct"]       >= GATES["win_rate_pct"],      f"{summary['win_rate_pct']}% vs >= {GATES['win_rate_pct']}%"),
        "trades":            (summary["trades"]             >= GATES["trades"],            f"{summary['trades']} vs >= {GATES['trades']}"),
    }
    all_pass = all(r[0] for r in results.values())
    return all_pass, results


def main():
    print("Downloading GC=F (COMEX Gold) 15m bars, 60 days (yfinance max for 15m)...")
    df = yf.download("GC=F", period="60d", interval="15m", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    print(f"Loaded {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    trades_df, summary = run_backtest(df, verbose=False)

    print("\n" + "=" * 60)
    print("BACKTEST SUMMARY — MCX_GOLDM_ST")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k:22s} {v}")

    print("\n" + "=" * 60)
    print("GATE CHECK (GOLDM targets)")
    print("=" * 60)
    all_pass, results = check_gates(summary)
    for gate, (ok, detail) in results.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {gate:22s} {detail}")
    print("\n  OVERALL: " + ("READY FOR DEPLOYMENT" if all_pass else "NEEDS PARAMETER TUNING"))

    # Save trade log for inspection
    if not trades_df.empty:
        out = "/tmp/MCX_GOLDM_backtest_trades.csv"
        trades_df.to_csv(out, index=False)
        print(f"\n  Trade log saved: {out}")


if __name__ == "__main__":
    main()
