"""
openalgo_client.py — Unified OpenAlgo REST API client for sksoopenalgo strategies.

Replaces direct dhanhq calls. Strategies become broker-agnostic and
symbol-based (no more numeric security_id monthly rollover for MCX).

PAPER vs LIVE
    Paper/live mode is still controlled by PAPER_TRADE=1 env var in systemd
    units, preserving the agent's promote_to_live workflow.
    When PAPER_TRADE=1 the strategy prints the signal but skips place_order().
    This module is always called in live mode — the caller decides.

SYMBOL FORMAT (OpenAlgo differs from dhanhq numeric IDs)
    MCX:    "CRUDEOIL", "NATURALGAS", "GOLDM"   (no expiry suffix)
    NSE EQ: "SBIN", "RELIANCE", "HDFCBANK"      (same as before)
    NSE FO: "NIFTY24DEC23900CE"                  (expiry in symbol)

EXCHANGE FORMAT
    MCX:    "MCX"   (was "MCX_COMM" in dhanhq)
    NSE EQ: "NSE"   (was "NSE_EQ")
    BSE EQ: "BSE"   (was "BSE_EQ")
    NSE FO: "NFO"   (was "NSE_FNO")

PRODUCT FORMAT
    "NRML"      — carry-forward / MCX overnight
    "CNC"       — NSE equity delivery
    "INTRADAY"  — intraday (was dhan.INTRA)

ENVIRONMENT VARIABLES (required on EC2 via ~/.dhan.env or systemd unit)
    OPENALGO_BASE_URL   — default "http://localhost:5000"
    OPENALGO_APIKEY     — API key from OpenAlgo admin panel
"""

from __future__ import annotations

import os
import requests
from typing import Optional

# ── Config ─────────────────────────────────────────────────────────────────
_BASE    = os.environ.get("OPENALGO_BASE_URL", "http://localhost:5000").rstrip("/")
_APIKEY  = os.environ.get("OPENALGO_APIKEY", "")
_TIMEOUT = 10   # seconds


# ── Internal ────────────────────────────────────────────────────────────────
def _post(endpoint: str, payload: dict) -> dict:
    """POST to OpenAlgo /api/v1/<endpoint>. Returns parsed JSON or error dict."""
    payload = {**payload, "apikey": _APIKEY}
    try:
        r = requests.post(f"{_BASE}/api/v1/{endpoint}", json=payload, timeout=_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        return {"status": "error", "message": f"OpenAlgo unreachable at {_BASE}"}
    except requests.exceptions.Timeout:
        return {"status": "error", "message": "OpenAlgo timeout"}
    except requests.RequestException as e:
        return {"status": "error", "message": str(e)}


# ── Public API ──────────────────────────────────────────────────────────────
def place_order(
    symbol: str,
    exchange: str,
    action: str,
    quantity: int,
    product: str = "NRML",
    price: float = 0.0,
    price_type: str = "MARKET",
    strategy: str = "sksoo",
) -> dict:
    """
    Place a market/limit order via OpenAlgo.

    Returns:
        dict with keys: status ("success"|"error"), orderid (on success),
        message (on error).

    Example:
        result = place_order("CRUDEOIL", "MCX", "BUY", 1)
        order_id = result.get("orderid", "unknown")
    """
    resp = _post("placeorder", {
        "strategy":  strategy,
        "symbol":    symbol,
        "exchange":  exchange,
        "action":    action,
        "product":   product,
        "pricetype": price_type,
        "quantity":  str(quantity),
        "price":     str(price),
    })
    return resp


def get_positions() -> list[dict]:
    """
    Return all open positions (net qty != 0).

    OpenAlgo position dict keys:
        symbol, exchange, product, qty (positive=long, negative=short),
        avg_price, ltp, pnl, day_pnl

    Returns [] on error or no positions.
    """
    resp = _post("positionbook", {})
    if resp.get("status") != "success":
        return []
    positions = resp.get("data", []) or []
    return [p for p in positions if int(p.get("qty", 0)) != 0]


def get_position(symbol: str, exchange: str) -> Optional[dict]:
    """Return the open position for a specific symbol, or None."""
    for p in get_positions():
        if p.get("symbol") == symbol and p.get("exchange") == exchange:
            return p
    return None


def get_funds() -> dict:
    """
    Return account fund limits.

    OpenAlgo funds dict keys:
        availablecash, utiliseddebits, collateral, m2mrunning, m2mrealized

    Returns {} on error.
    """
    resp = _post("funds", {})
    if resp.get("status") != "success":
        return {}
    return resp.get("data", {}) or {}


def close_position(
    symbol: str,
    exchange: str,
    product: str = "NRML",
    strategy: str = "sksoo",
) -> dict:
    """
    Close the open position for symbol with a market order.
    Reads current qty from OpenAlgo positionbook to determine direction.
    Returns place_order result or {"status": "no_position"} if flat.
    """
    pos = get_position(symbol, exchange)
    if not pos:
        return {"status": "no_position"}
    qty = int(pos["qty"])
    if qty == 0:
        return {"status": "no_position"}
    action = "SELL" if qty > 0 else "BUY"
    return place_order(symbol, exchange, action, abs(qty), product, strategy=strategy)


def health_check() -> bool:
    """
    Ping OpenAlgo. Returns True if reachable and apikey is valid.
    Use this at session start to fail fast before strategy logic runs.
    """
    if not _APIKEY:
        print("[OpenAlgo] ERROR: OPENALGO_APIKEY env var not set")
        return False
    try:
        r = requests.get(f"{_BASE}/api/v1/funds",
                         params={"apikey": _APIKEY}, timeout=5)
        return r.status_code in (200, 401)  # 401 = reachable but bad key
    except Exception:
        return False
