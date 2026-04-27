from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from typing import Any

import requests

DHAN_API_BASE = os.environ.get("DHAN_API_BASE", "https://api.dhan.co/v2").rstrip("/")
DEFAULT_TIMEOUT = float(os.environ.get("DHAN_API_TIMEOUT", "10"))


def make_dhan_client(client_id: str, access_token: str):
    """Create a dhanhq client across the 2.x DhanContext transition."""
    try:
        from dhanhq import DhanContext, dhanhq

        try:
            return dhanhq(DhanContext(client_id, access_token))
        except TypeError:
            return dhanhq(DhanContext(client_id=client_id, access_token=access_token))
    except (ImportError, TypeError):
        from dhanhq import dhanhq

        return dhanhq(client_id, access_token)


def _headers(access_token: str) -> dict[str, str]:
    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "access-token": access_token,
    }


def _parse_response(resp: requests.Response) -> dict[str, Any]:
    try:
        payload: Any = resp.json()
    except ValueError:
        payload = {"raw": resp.text}
    if 200 <= resp.status_code < 300:
        return payload if isinstance(payload, dict) else {"data": payload}
    return {
        "status": "error",
        "http_status": resp.status_code,
        "detail": payload,
    }


def _normalise_product(product_type: str) -> str:
    mapping = {
        "INTRA": "INTRADAY",
        "MIS": "INTRADAY",
        "NRML": "MARGIN",
        "NORMAL": "MARGIN",
    }
    return mapping.get(str(product_type).upper(), str(product_type).upper())


def _clean_correlation_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9 _-]", "_", value)[:30]
    return cleaned or f"sksoo_{int(datetime.now().timestamp())}"


def validate_super_order_prices(
    transaction_type: str,
    target_price: float,
    stop_loss_price: float,
) -> None:
    side = transaction_type.upper()
    if target_price <= 0 or stop_loss_price <= 0:
        raise ValueError("target_price and stop_loss_price must be positive")
    if side == "BUY" and target_price <= stop_loss_price:
        raise ValueError("BUY super order requires target_price > stop_loss_price")
    if side == "SELL" and target_price >= stop_loss_price:
        raise ValueError("SELL super order requires target_price < stop_loss_price")
    if side not in {"BUY", "SELL"}:
        raise ValueError("transaction_type must be BUY or SELL")


def place_super_order(
    client_id: str,
    access_token: str,
    *,
    security_id: str,
    exchange_segment: str,
    transaction_type: str,
    quantity: int,
    product_type: str,
    target_price: float,
    stop_loss_price: float,
    order_type: str = "MARKET",
    price: float = 0.0,
    trailing_jump: float = 0.0,
    correlation_id: str | None = None,
) -> dict[str, Any]:
    """Place Dhan Super Order with entry, target, and stop-loss legs."""
    validate_super_order_prices(transaction_type, target_price, stop_loss_price)
    if quantity <= 0:
        raise ValueError("quantity must be positive")

    payload = {
        "dhanClientId": client_id,
        "correlationId": _clean_correlation_id(
            correlation_id or f"sksoo_{security_id}_{int(datetime.now().timestamp())}"
        ),
        "transactionType": transaction_type.upper(),
        "exchangeSegment": str(exchange_segment).upper(),
        "productType": _normalise_product(product_type),
        "orderType": order_type.upper(),
        "securityId": str(security_id),
        "quantity": int(quantity),
        "price": float(price),
        "targetPrice": round(float(target_price), 2),
        "stopLossPrice": round(float(stop_loss_price), 2),
        "trailingJump": round(float(trailing_jump), 2),
    }
    resp = requests.post(
        f"{DHAN_API_BASE}/super/orders",
        headers=_headers(access_token),
        json=payload,
        timeout=DEFAULT_TIMEOUT,
    )
    parsed = _parse_response(resp)
    if isinstance(parsed, dict):
        parsed.setdefault("request", payload)
    return parsed


def extract_order_id(response: dict[str, Any]) -> str:
    data = response.get("data")
    if isinstance(data, dict):
        return str(data.get("orderId") or data.get("order_id") or "unknown")
    return str(response.get("orderId") or response.get("order_id") or "unknown")


def ensure_success(response: dict[str, Any]) -> dict[str, Any]:
    if response.get("status") == "error" or response.get("errorCode") or response.get("errorType"):
        raise RuntimeError(json.dumps(response, default=str))
    return response


def get_static_ip(access_token: str) -> dict[str, Any]:
    resp = requests.get(
        f"{DHAN_API_BASE}/ip/getIP",
        headers=_headers(access_token),
        timeout=DEFAULT_TIMEOUT,
    )
    return _parse_response(resp)


def set_static_ip(client_id: str, access_token: str, ip: str, ip_flag: str) -> dict[str, Any]:
    payload = {"dhanClientId": client_id, "ip": ip, "ipFlag": ip_flag.upper()}
    resp = requests.post(
        f"{DHAN_API_BASE}/ip/setIP",
        headers=_headers(access_token),
        json=payload,
        timeout=DEFAULT_TIMEOUT,
    )
    return _parse_response(resp)


def modify_static_ip(client_id: str, access_token: str, ip: str, ip_flag: str) -> dict[str, Any]:
    payload = {"dhanClientId": client_id, "ip": ip, "ipFlag": ip_flag.upper()}
    resp = requests.put(
        f"{DHAN_API_BASE}/ip/modifyIP",
        headers=_headers(access_token),
        json=payload,
        timeout=DEFAULT_TIMEOUT,
    )
    return _parse_response(resp)


def sync_static_ip(
    client_id: str,
    access_token: str,
    expected_ip: str,
    *,
    ip_flag: str = "PRIMARY",
    apply: bool = False,
) -> dict[str, Any]:
    current = get_static_ip(access_token)
    if current.get("status") == "error":
        return current

    flag = ip_flag.upper()
    key = "primaryIP" if flag == "PRIMARY" else "secondaryIP"
    configured = str(current.get(key) or "").strip()
    if configured == expected_ip:
        return {"status": "ok", "action": "none", "configured": current}
    if not apply:
        return {
            "status": "needs_change",
            "action": "set" if not configured else "modify",
            "expected_ip": expected_ip,
            "current_ip": configured,
            "configured": current,
        }

    if configured:
        result = modify_static_ip(client_id, access_token, expected_ip, flag)
        action = "modify"
    else:
        result = set_static_ip(client_id, access_token, expected_ip, flag)
        action = "set"
    if isinstance(result, dict) and result.get("status") == "error":
        return {"status": "error", "action": action, "result": result, "previous": current}
    return {"status": "ok", "action": action, "result": result, "previous": current}


def _main() -> int:
    parser = argparse.ArgumentParser(description="Dhan v2.2 operations for sksoopenalgo")
    parser.add_argument("--sync-static-ip", metavar="IP")
    parser.add_argument("--ip-flag", default="PRIMARY", choices=["PRIMARY", "SECONDARY"])
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    client_id = os.environ.get("DHAN_CLIENT_ID", "").strip()
    access_token = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
    if not client_id or not access_token:
        print(json.dumps({"status": "error", "detail": "DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN missing"}))
        return 2

    if args.sync_static_ip:
        result = sync_static_ip(
            client_id,
            access_token,
            args.sync_static_ip,
            ip_flag=args.ip_flag,
            apply=args.apply,
        )
        print(json.dumps(result, default=str, indent=2))
        return 0 if result.get("status") == "ok" else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(_main())
