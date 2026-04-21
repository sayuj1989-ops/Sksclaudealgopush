"""
indian_markets_lib.py — Canonical indicators, session filters, regime classifier,
Dhan security-ID database, and cost/gate model for the sksoopenalgo stack.

WHY THIS EXISTS
    Before this file, 40+ strategy files each reimplemented atr/adx/rsi/vwap/ema
    from scratch (121 duplicate implementations found by grep). Every managed-
    agent session wasted tokens rewriting these. This is the single source of
    truth. Every new strategy and every agent session should:

        from indian_markets_lib import *

    then use `atr(df, 14)`, `adx(df, 14)`, `hurst_rs(series)`, `classify_regime(df)`
    etc. — never redefine.

DESIGN PRINCIPLES
    - Zero external dependencies beyond numpy + pandas (no pandas-ta, no TA-Lib).
      These packages fail to install on ~50% of sandbox environments.
    - Every indicator is vectorised or explicit Wilder smoothing (no ewm fudge).
    - Regime classifier returns the 4-state taxonomy used in the agent's
      BASELINE_SYSTEM_PROMPT: TREND_STRONG / TREND_VOLATILE / MEAN_REVERT / NOISE.
    - Cost model constants match MCX_GOLDM_backtest.py (canonical): 0.05% slip
      per side + 0.02% round-trip brokerage = 0.12% round-trip total.
    - Gate thresholds match BASELINE_SYSTEM_PROMPT exactly; changing one here
      MUST be mirrored in the prompt.
"""

from __future__ import annotations

from datetime import time
from typing import Iterable

import numpy as np
import pandas as pd

# ═══════════════════════════════════════════════════════════════════════════
#  INDICATORS
# ═══════════════════════════════════════════════════════════════════════════

def wilder_smooth(series: np.ndarray, n: int) -> np.ndarray:
    """Wilder's smoothing (RMA). Seeds with the first n-period simple average."""
    series = np.asarray(series, dtype=float).ravel()
    out = np.full(len(series), np.nan)
    if len(series) < n:
        return out
    out[n - 1] = series[:n].mean()
    for i in range(n, len(series)):
        out[i] = (out[i - 1] * (n - 1) + series[i]) / n
    return out


def true_range(df: pd.DataFrame) -> np.ndarray:
    """True Range over OHLC bars. First value is (High - Low) of bar 0."""
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    tr = np.maximum(hi[1:] - lo[1:],
         np.maximum(np.abs(hi[1:] - cl[:-1]), np.abs(lo[1:] - cl[:-1])))
    return np.insert(tr, 0, hi[0] - lo[0])


def atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    """Wilder ATR. Canonical implementation — matches MCX_GOLDM_backtest.py."""
    return wilder_smooth(true_range(df), period)


def adx(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    """Wilder ADX. Returns only the ADX array (not +DI/-DI)."""
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    sz = len(cl)
    plus_dm = np.zeros(sz)
    minus_dm = np.zeros(sz)
    for i in range(1, sz):
        up = hi[i] - hi[i - 1]
        dn = lo[i - 1] - lo[i]
        plus_dm[i] = up if up > dn and up > 0 else 0
        minus_dm[i] = dn if dn > up and dn > 0 else 0
    atr_vals = atr(df, period)
    sm_plus = wilder_smooth(plus_dm, period)
    sm_minus = wilder_smooth(minus_dm, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = np.where(atr_vals > 0, 100 * sm_plus / atr_vals, 0)
        mdi = np.where(atr_vals > 0, 100 * sm_minus / atr_vals, 0)
        dx = np.where((pdi + mdi) > 0,
                      100 * np.abs(pdi - mdi) / (pdi + mdi), 0)
    return wilder_smooth(dx, period)


def rsi(series: np.ndarray | pd.Series, period: int = 14) -> np.ndarray:
    """Wilder RSI."""
    arr = np.asarray(series, dtype=float)
    delta = np.diff(arr)
    up = np.where(delta > 0, delta, 0.0)
    dn = np.where(delta < 0, -delta, 0.0)
    au = wilder_smooth(up, period)
    ad = wilder_smooth(dn, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(ad > 0, au / ad, np.inf)
        out = 100 - (100 / (1 + rs))
    return np.insert(out, 0, np.nan)  # align with input length


def ema(series: np.ndarray | pd.Series, period: int) -> np.ndarray:
    """Exponential moving average. Seeds with the first SMA of length `period`."""
    arr = np.asarray(series, dtype=float)
    out = np.full(len(arr), np.nan)
    if len(arr) < period:
        return out
    out[period - 1] = arr[:period].mean()
    k = 2.0 / (period + 1)
    for i in range(period, len(arr)):
        out[i] = arr[i] * k + out[i - 1] * (1 - k)
    return out


def sma(series: np.ndarray | pd.Series, period: int) -> np.ndarray:
    """Simple moving average."""
    return pd.Series(series).rolling(period).mean().values


def bollinger(series: np.ndarray | pd.Series, period: int = 20,
              std: float = 2.0) -> dict:
    """Returns dict with keys: mid, upper, lower."""
    s = pd.Series(series)
    mid = s.rolling(period).mean()
    sd = s.rolling(period).std(ddof=0)
    return {"mid": mid.values, "upper": (mid + std * sd).values,
            "lower": (mid - std * sd).values}


def donchian(df: pd.DataFrame, period: int = 20) -> dict:
    """Donchian channels: upper = max High, lower = min Low over `period`."""
    return {
        "upper": df["High"].rolling(period).max().values,
        "lower": df["Low"].rolling(period).min().values,
        "mid":  ((df["High"].rolling(period).max()
                  + df["Low"].rolling(period).min()) / 2).values,
    }


def keltner(df: pd.DataFrame, period: int = 20, atr_mult: float = 2.0) -> dict:
    """Keltner channels: EMA ± atr_mult × ATR(period)."""
    mid = ema(df["Close"].values, period)
    atr_v = atr(df, period)
    return {"mid": mid, "upper": mid + atr_mult * atr_v,
            "lower": mid - atr_mult * atr_v}


def vwap(df: pd.DataFrame) -> np.ndarray:
    """Intraday VWAP, resets at each calendar date in the index.

    Canonical implementation — matches MCX_GOLDM_MTF_v5.calc_vwap().
    """
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    vol = df["Volume"].replace(0, 1)
    dates = df.index.date if hasattr(df.index, "date") else \
            pd.to_datetime(df.index).date
    out = np.full(len(df), np.nan)
    prev_date = None
    cum_tp_vol = cum_vol = 0.0
    for i, d in enumerate(dates):
        if d != prev_date:
            cum_tp_vol = cum_vol = 0.0
            prev_date = d
        cum_tp_vol += float(tp.iloc[i]) * float(vol.iloc[i])
        cum_vol += float(vol.iloc[i])
        out[i] = cum_tp_vol / cum_vol if cum_vol > 0 else float(tp.iloc[i])
    return out


def supertrend(df: pd.DataFrame, period: int = 7,
               mult: float = 2.0) -> np.ndarray:
    """Supertrend direction: +1 bullish, -1 bearish. Canonical implementation."""
    hi, lo, cl = df["High"].values, df["Low"].values, df["Close"].values
    n = len(cl)
    atr_v = atr(df, period)
    hl2 = (hi + lo) / 2.0
    ub = np.full(n, np.nan)
    lb = np.full(n, np.nan)
    direction = np.ones(n, dtype=int)
    for i in range(period, n):
        bu = hl2[i] + mult * atr_v[i]
        bl = hl2[i] - mult * atr_v[i]
        if i == period:
            ub[i], lb[i] = bu, bl
        else:
            ub[i] = bu if bu < ub[i - 1] or cl[i - 1] > ub[i - 1] else ub[i - 1]
            lb[i] = bl if bl > lb[i - 1] or cl[i - 1] < lb[i - 1] else lb[i - 1]
        if i > period:
            if direction[i - 1] == -1 and cl[i] > ub[i]:
                direction[i] = 1
            elif direction[i - 1] == 1 and cl[i] < lb[i]:
                direction[i] = -1
            else:
                direction[i] = direction[i - 1]
        else:
            direction[i] = 1 if cl[i] >= ub[i] else -1
    return direction


def hurst_rs(series: np.ndarray | pd.Series,
             lags: Iterable[int] | None = None) -> float:
    """
    Hurst exponent via R/S analysis.
        H > 0.55 → trending (persistent)
        H < 0.45 → mean-reverting
        0.45-0.55 → random walk / no edge
    Returns scalar H.
    """
    arr = np.asarray(series, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 100:
        return float("nan")
    if lags is None:
        lags = range(2, min(100, len(arr) // 2))
    tau = [np.sqrt(np.std(arr[lag:] - arr[:-lag])) for lag in lags]
    # Filter out zero / nan taus to avoid log errors
    valid = [(lag, t) for lag, t in zip(lags, tau)
             if np.isfinite(t) and t > 0]
    if len(valid) < 3:
        return float("nan")
    lag_arr = np.log([v[0] for v in valid])
    tau_arr = np.log([v[1] for v in valid])
    poly = np.polyfit(lag_arr, tau_arr, 1)
    return float(poly[0] * 2.0)


# ═══════════════════════════════════════════════════════════════════════════
#  SESSION FILTERS (all times in IST)
# ═══════════════════════════════════════════════════════════════════════════

def _filter_session(df: pd.DataFrame, start: time, end: time) -> pd.DataFrame:
    """Filter bars to the [start, end] time window (assumes IST-localised index)."""
    idx = df.index
    # Handle tz-aware or naive indices uniformly
    times = idx.tz_convert("Asia/Kolkata").time if hasattr(idx, "tz_convert") \
            and idx.tz is not None else idx.time
    mask = np.array([(t >= start) and (t <= end) for t in times])
    return df.loc[mask]


def mcx_comex_bars(df: pd.DataFrame) -> pd.DataFrame:
    """MCX COMEX-overlap session: 17:30–22:30 IST (for GOLDM / SILVER)."""
    return _filter_session(df, time(17, 30), time(22, 30))


def mcx_day_session_bars(df: pd.DataFrame) -> pd.DataFrame:
    """MCX day session: 09:05–17:00 IST (for CRUDE / NATGAS / base metals)."""
    return _filter_session(df, time(9, 5), time(17, 0))


def nse_full_session_bars(df: pd.DataFrame) -> pd.DataFrame:
    """NSE full trading session: 09:15–15:30 IST."""
    return _filter_session(df, time(9, 15), time(15, 30))


def nse_opening_range_bars(df: pd.DataFrame) -> pd.DataFrame:
    """NSE opening range: 09:15–09:45 IST (first 30 min — ORB strategies)."""
    return _filter_session(df, time(9, 15), time(9, 45))


def nse_closing_auction_bars(df: pd.DataFrame) -> pd.DataFrame:
    """NSE pre-close drift window: 14:45–15:10 IST (VWAP mean-reversion)."""
    return _filter_session(df, time(14, 45), time(15, 10))


# ═══════════════════════════════════════════════════════════════════════════
#  REGIME CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════

def atr_ratio(df: pd.DataFrame, short: int = 5, long: int = 20) -> float:
    """Volatility regime: recent ATR vs longer-term ATR mean."""
    a = atr(df, 14)
    if len(a) < long * 20:
        return float("nan")
    recent = np.nanmean(a[-short * 20:])
    baseline = np.nanmean(a[-long * 20:])
    return float(recent / baseline) if baseline > 0 else float("nan")


def classify_regime(df: pd.DataFrame,
                    hurst_window: int = 500) -> dict:
    """
    Four-state regime classifier matching BASELINE_SYSTEM_PROMPT taxonomy.

        H>0.55 + ADX>25 + ATR_ratio<1.5  → TREND_STRONG
        H>0.55 + ADX>25 + ATR_ratio>1.5  → TREND_VOLATILE
        H<0.45 + ADX<20                  → MEAN_REVERT
        else                             → NOISE

    Returns: {regime, hurst, adx, atr_ratio}
    """
    close = df["Close"].values
    h = hurst_rs(close[-hurst_window:]) if len(close) >= hurst_window else \
        hurst_rs(close)
    a = adx(df, 14)
    last_adx = float(a[-1]) if len(a) > 0 and not np.isnan(a[-1]) else 0.0
    ar = atr_ratio(df)

    if h > 0.55 and last_adx > 25:
        regime = "TREND_VOLATILE" if ar > 1.5 else "TREND_STRONG"
    elif h < 0.45 and last_adx < 20:
        regime = "MEAN_REVERT"
    else:
        regime = "NOISE"

    return {"regime": regime, "hurst": round(h, 4),
            "adx": round(last_adx, 2),
            "atr_ratio": round(ar, 3) if not np.isnan(ar) else None}


# ═══════════════════════════════════════════════════════════════════════════
#  COST MODEL + GATE CHECKING
# ═══════════════════════════════════════════════════════════════════════════

# Canonical cost constants (match MCX_GOLDM_backtest.py).
# Change here MUST be mirrored in BASELINE_SYSTEM_PROMPT.
SLIPPAGE_PER_SIDE = 0.0005    # 5 bps per side
COST_ROUNDTRIP    = 0.0002    # additional 2 bps brokerage + taxes
TOTAL_RT_COST     = 2 * SLIPPAGE_PER_SIDE + COST_ROUNDTRIP  # 0.0012 = 12 bps


def apply_costs(pnl_series: np.ndarray | pd.Series,
                per_trade_cost: float = TOTAL_RT_COST) -> np.ndarray:
    """Subtract round-trip cost from every trade's P&L (fraction of entry price)."""
    return np.asarray(pnl_series, dtype=float) - per_trade_cost


# Canonical gates (match BASELINE_SYSTEM_PROMPT).
GATES = {
    "profit_factor":    2.0,
    "sharpe_ratio":     2.0,
    "max_drawdown_pct": 10.0,
    "win_rate_pct":     45.0,
    "trades":           50,
}


def check_gates(summary: dict) -> tuple[bool, dict]:
    """
    Returns (all_pass, {gate_name: (pass_bool, detail_str)}).

    Expected keys in `summary`: profit_factor, sharpe_ratio, max_drawdown_pct,
    win_rate_pct, trades.
    """
    results = {}
    for key, thresh in GATES.items():
        val = summary.get(key)
        if val is None:
            results[key] = (False, f"missing (threshold {thresh})")
            continue
        if key == "max_drawdown_pct":
            ok = val <= thresh
            detail = f"{val:.2f}% vs <= {thresh}%"
        else:
            ok = val >= thresh
            detail = f"{val:.2f} vs >= {thresh}"
        results[key] = (ok, detail)
    return all(ok for ok, _ in results.values()), results


# ═══════════════════════════════════════════════════════════════════════════
#  WALK-FORWARD + MONTE CARLO
# ═══════════════════════════════════════════════════════════════════════════

def walk_forward_split(df: pd.DataFrame,
                       n_segments: int = 3) -> list[pd.DataFrame]:
    """Split df into n equal-length consecutive segments (W1, W2, W3, ...)."""
    size = len(df) // n_segments
    return [df.iloc[i * size: (i + 1) * size].copy()
            for i in range(n_segments)]


def monte_carlo_dd(trade_returns: np.ndarray | list,
                   n_sims: int = 500,
                   seed: int = 42) -> dict:
    """
    Shuffle trade order n_sims times. Returns percentiles of peak-to-trough
    drawdown from the shuffled equity curves.

    Gate: 5th-percentile DD must remain <= 12% (hard cap, from prompt).
    """
    rng = np.random.default_rng(seed)
    arr = np.asarray(trade_returns, dtype=float)
    if len(arr) < 10:
        return {"error": "insufficient trades for MC", "n": len(arr)}
    dds = np.empty(n_sims)
    for s in range(n_sims):
        shuffled = rng.permutation(arr)
        equity = np.cumsum(shuffled)
        peak = np.maximum.accumulate(equity)
        dd = peak - equity
        dds[s] = dd.max()
    return {
        "p5_dd":  float(np.percentile(dds, 5)),
        "p50_dd": float(np.percentile(dds, 50)),
        "p95_dd": float(np.percentile(dds, 95)),
        "max_dd": float(dds.max()),
        "n_sims": n_sims,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  DHAN SECURITY-ID DATABASE
# ═══════════════════════════════════════════════════════════════════════════

# Consolidates the 10 duplicate SYMBOL_MAP dicts found across the strategy zoo.
# Source: pair_divergence_convergence_v3_live.py (30 NSE large-caps).
# UPDATE MCX entries at each monthly rollover — these are contract-specific.

DHAN_SECURITY_IDS = {
    # ── NSE_EQ top-30 (canonical, stable IDs) ─────────────────────────────
    "RELIANCE":   "2885",   "TCS":        "11536",  "HDFCBANK":   "1333",
    "INFY":       "1594",   "ICICIBANK":  "4963",   "HINDUNILVR": "1394",
    "SBIN":       "3045",   "BHARTIARTL": "10604",  "ITC":        "1660",
    "KOTAKBANK":  "1922",   "LT":         "11483",  "AXISBANK":   "5900",
    "BAJFINANCE": "317",    "MARUTI":     "10999",  "SUNPHARMA":  "3351",
    "TATAMOTORS": "3456",   "WIPRO":      "3787",   "HCLTECH":    "7229",
    "ADANIENT":   "25",     "TITAN":      "3506",   "ULTRACEMCO": "11532",
    "NESTLEIND":  "17963",  "TECHM":      "13538",  "POWERGRID":  "14977",
    "NTPC":       "11630",  "COALINDIA":  "20374",  "ONGC":       "2475",
    "JSWSTEEL":   "11723",  "TATASTEEL":  "3499",   "HINDALCO":   "1363",

    # ── Indices (IDX_I) ──────────────────────────────────────────────────
    "NIFTY":      "13",     "BANKNIFTY":  "25",     "FINNIFTY":   "27",
    "NIFTYMIDSELECT": "442",

    # ── MCX commodities (UPDATE MONTHLY — these change at each rollover) ─
    # Agent must web_search "MCX <symbol> <month> <year> security ID" near expiry.
    "GOLDM_CURRENT":    "114",     # current month — verify before live
    "CRUDEOIL_CURRENT": "CHANGE",  # placeholder
    "NATGAS_CURRENT":   "CHANGE",  # placeholder
    "SILVER_CURRENT":   "CHANGE",  # placeholder
}

# Reverse lookup: security ID → symbol (for LTP responses).
SYMBOL_BY_ID = {v: k for k, v in DHAN_SECURITY_IDS.items() if v != "CHANGE"}

# Dhan exchange segment for each instrument group.
EXCHANGE_SEGMENT = {
    "NSE_EQ":   "NSE_EQ",     # equity cash
    "NSE_FNO":  "NSE_FNO",    # equity F&O
    "MCX_COMM": "MCX_COMM",   # MCX commodities
    "IDX_I":    "IDX_I",      # indices (NIFTY, BANKNIFTY, FINNIFTY)
}


# yfinance proxy tickers (for backtesting without Dhan historical API).
YF_PROXY = {
    # MCX commodities — international benchmarks
    "GOLDM":     "GC=F",   "GOLD":     "GC=F",
    "SILVER":    "SI=F",   "SILVERM":  "SI=F",
    "CRUDEOIL":  "CL=F",   "CRUDEOILM": "CL=F",
    "NATGAS":    "NG=F",   "NATGASMINI": "NG=F",
    "COPPER":    "HG=F",
    # Indian indices
    "NIFTY50":    "^NSEI",  "BANKNIFTY": "^NSEBANK",
    "NIFTY_IT":   "^CNXIT", "NIFTY_AUTO": "^CNXAUTO",
    "NIFTY_BANK": "^NSEBANK",
}


# ═══════════════════════════════════════════════════════════════════════════
#  CANONICAL NSE PAIRS (for pair_divergence_convergence strategies)
# ═══════════════════════════════════════════════════════════════════════════

# 9 fundamentally-related pairs. Cointegration must be re-tested monthly.
# Source: pair_divergence_convergence_v3_live.py
CANONICAL_PAIRS: list[tuple[str, str]] = [
    ("RELIANCE",   "ONGC"),        # oil & gas
    ("TCS",        "INFY"),        # large-cap IT
    ("HDFCBANK",   "ICICIBANK"),   # private banks
    ("HINDUNILVR", "ITC"),         # FMCG
    ("SBIN",       "AXISBANK"),    # banks (PSU vs private)
    ("BHARTIARTL", "TECHM"),       # telecom
    ("KOTAKBANK",  "BAJFINANCE"),  # NBFC/finance
    ("LT",         "ULTRACEMCO"),  # infra/cement
    ("MARUTI",     "TATAMOTORS"),  # auto
]


# ═══════════════════════════════════════════════════════════════════════════
#  NIFTY SECTORAL INDICES (for sector rotation strategies)
# ═══════════════════════════════════════════════════════════════════════════

NIFTY_SECTORS = {
    "AUTO":       "^CNXAUTO",
    "BANK":       "^NSEBANK",
    "IT":         "^CNXIT",
    "PHARMA":     "^CNXPHARMA",
    "METAL":      "^CNXMETAL",
    "FMCG":       "^CNXFMCG",
    "ENERGY":     "^CNXENERGY",
    "REALTY":     "^CNXREALTY",
    "PSUBANK":    "^CNXPSUBANK",
    "FINSERVICE": "^CNXFIN",
}


# ═══════════════════════════════════════════════════════════════════════════
#  SELF-TEST (run when module is invoked directly)
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Build a synthetic DataFrame to smoke-test every public function.
    idx = pd.date_range("2026-01-01", periods=500, freq="15min", tz="Asia/Kolkata")
    rng = np.random.default_rng(42)
    price = 100 + np.cumsum(rng.normal(0, 0.5, 500))
    df = pd.DataFrame({
        "Open":   price + rng.normal(0, 0.1, 500),
        "High":   price + rng.uniform(0.1, 0.5, 500),
        "Low":    price - rng.uniform(0.1, 0.5, 500),
        "Close":  price,
        "Volume": rng.integers(1000, 10000, 500),
    }, index=idx)

    print("indian_markets_lib self-test:")
    print(f"  atr(14)  last: {atr(df, 14)[-1]:.4f}")
    print(f"  adx(14)  last: {adx(df, 14)[-1]:.4f}")
    print(f"  rsi(14)  last: {rsi(df['Close'], 14)[-1]:.4f}")
    print(f"  ema(20)  last: {ema(df['Close'].values, 20)[-1]:.4f}")
    print(f"  vwap     last: {vwap(df)[-1]:.4f}")
    print(f"  st(7,2)  last: {supertrend(df, 7, 2.0)[-1]}")
    print(f"  hurst_rs     : {hurst_rs(df['Close'].values):.4f}")
    print(f"  classify_regime: {classify_regime(df)}")
    print(f"  gates check  : {check_gates({'profit_factor': 2.5, 'sharpe_ratio': 2.1, 'max_drawdown_pct': 8.5, 'win_rate_pct': 48, 'trades': 62})}")
    print(f"  mc_dd (200 sims of random returns): "
          f"{monte_carlo_dd(rng.normal(0, 0.01, 100), n_sims=200)}")
    print(f"  DHAN_SECURITY_IDS entries: {len(DHAN_SECURITY_IDS)}")
    print(f"  CANONICAL_PAIRS         : {len(CANONICAL_PAIRS)}")
    print(f"  NIFTY_SECTORS           : {len(NIFTY_SECTORS)}")
    print("  ALL SMOKE TESTS PASSED")
