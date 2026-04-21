"""
collect_live_state.py — Runs on the EC2 box. Outputs JSON capturing the
current operational state of the sksoopenalgo trading stack so that the
Claude Managed Agent can reason over LIVE DATA, not just backtests.

Outputs (to stdout, JSON):
    - timestamp (IST)
    - static_ip (verified from ifconfig.me)
    - systemd_timers (list with next-fire, last-fire, state)
    - strategy_logs (last N lines per strategy, tail-of-day)
    - dhan_positions (open positions via dhanhq)
    - dhan_funds (fund limits)
    - kill_switch_active (bool)
    - drawdown_state (pct MTD + ladder tier reached)
    - session_state_md (contents of SESSION_STATE.md, bounded)

USAGE (on EC2):
    python3 /home/ec2-user/sksoopenalgo/scripts/live_state/collect_live_state.py \
        --log-lines 100 > /tmp/live_state.json

USAGE (from Mac, called by trade_manager_session.py bootstrap):
    ssh ec2-user@13.206.130.193 'python3 ~/sksoopenalgo/scripts/live_state/collect_live_state.py'
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
HOME = Path.home()
LOG_DIR = HOME / "sksoopenalgo" / "logs"
KILL_SWITCH = HOME / "sksoopenalgo" / "KILL_SWITCH"
SESSION_STATE_PATH = HOME / "sksoopenalgo" / "SESSION_STATE.md"
PNL_HISTORY = HOME / "sksoopenalgo" / "pnl_history.json"

STRATEGY_UNITS = [
    "mcx_crude_st", "mcx_natgas_st", "vwap_sbin", "vwap_reliance",
    "vwap_hdfcbank", "eq_04_juniorbees_v8", "mcx_goldm_mtf_v5",
]

DD_LADDER = {"warn": -5.0, "reduce": -7.0, "halt": -9.0}


def _safe_run(cmd: list[str], timeout: int = 10) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() or out.stderr.strip()
    except Exception as exc:
        return f"error: {exc}"


def collect_static_ip() -> str:
    """Verify the box's public IP via ifconfig.me. Confirms SEBI-whitelisted IP."""
    return _safe_run(["curl", "-s", "--max-time", "5", "https://ifconfig.me"])


def collect_timers() -> list[dict]:
    """systemctl list-timers for all strategy timers, parsed to dicts."""
    raw = _safe_run(["systemctl", "list-timers", "--all", "--no-pager"])
    results = []
    for unit in STRATEGY_UNITS:
        found = False
        for line in raw.splitlines():
            if f"{unit}.timer" in line and "ACTIVATES" not in line:
                parts = line.split()
                # Extract NEXT date/time (first 3 tokens) + LEFT + LAST date/time + PASSED
                # Format is space-separated, some fields can be "n/a"
                results.append({
                    "unit": f"{unit}.timer",
                    "raw_line": line.strip(),
                    "active": _safe_run(["systemctl", "is-active", f"{unit}.timer"]),
                    "enabled": _safe_run(["systemctl", "is-enabled", f"{unit}.timer"]),
                })
                found = True
                break
        if not found:
            results.append({
                "unit": f"{unit}.timer",
                "raw_line": "NOT FOUND",
                "active": "missing",
                "enabled": "missing",
            })
    return results


def collect_strategy_logs(lines: int = 100) -> dict[str, list[str]]:
    """Tail last N lines of each strategy log."""
    out = {}
    if not LOG_DIR.exists():
        return out
    for unit in STRATEGY_UNITS:
        log_path = LOG_DIR / f"{unit}.log"
        if not log_path.exists():
            out[unit] = ["(no log file yet)"]
            continue
        try:
            tail = _safe_run(["tail", "-n", str(lines), str(log_path)])
            out[unit] = tail.splitlines() if tail else ["(empty log)"]
        except Exception as exc:
            out[unit] = [f"error reading log: {exc}"]
    return out


def collect_dhan_state() -> dict:
    """Pull current positions + funds from Dhan API via the static IP."""
    env_path = HOME / ".dhan.env"
    if not env_path.exists():
        return {"error": "~/.dhan.env missing"}

    env: dict[str, str] = {}
    for line in env_path.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()

    client_id = env.get("DHAN_CLIENT_ID")
    token = env.get("DHAN_ACCESS_TOKEN")
    if not client_id or not token:
        return {"error": "DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN not in ~/.dhan.env"}

    try:
        # Use venv's python so dhanhq is importable
        venv_py = HOME / "sksoopenalgo" / "venv" / "bin" / "python3"
        if not venv_py.exists():
            return {"error": f"venv python not found at {venv_py}"}
        result = subprocess.run(
            [str(venv_py), "-c", f"""
import json, sys
from dhanhq import dhanhq
d = dhanhq('{client_id}', '{token}')
try:
    funds = d.get_fund_limits()
    positions = d.get_positions()
    holdings = d.get_holdings()
    print(json.dumps({{
        'funds': funds,
        'positions': positions,
        'holdings': holdings,
    }}, default=str))
except Exception as e:
    print(json.dumps({{'error': str(e)}}))
"""],
            capture_output=True, text=True, timeout=15
        )
        if result.returncode != 0:
            return {"error": f"dhanhq call failed: {result.stderr[:500]}"}
        return json.loads(result.stdout.strip())
    except subprocess.TimeoutExpired:
        return {"error": "dhanhq call timed out (15s)"}
    except Exception as exc:
        return {"error": str(exc)}


def compute_drawdown_state(dhan_state: dict) -> dict:
    """Compute rolling MTD drawdown tier from pnl_history.json + current state."""
    history: list[dict] = []
    if PNL_HISTORY.exists():
        try:
            history = json.loads(PNL_HISTORY.read_text())
        except Exception:
            history = []

    funds = dhan_state.get("funds") or {}
    current_balance = None
    # dhanhq returns nested structure; try common shapes
    if isinstance(funds, dict):
        data = funds.get("data") or funds
        if isinstance(data, dict):
            current_balance = data.get("availabelBalance") or data.get("availableBalance")

    # MTD reference = first record of current month
    today_ist = datetime.now(tz=IST)
    month_start = today_ist.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    mtd_records = [r for r in history if datetime.fromisoformat(r["ts"]) >= month_start]
    opening_balance = mtd_records[0]["balance"] if mtd_records else current_balance

    dd_pct = None
    tier = "normal"
    if opening_balance and current_balance:
        dd_pct = ((current_balance - opening_balance) / opening_balance) * 100
        if dd_pct <= DD_LADDER["halt"]:
            tier = "HALT"
        elif dd_pct <= DD_LADDER["reduce"]:
            tier = "REDUCE_50"
        elif dd_pct <= DD_LADDER["warn"]:
            tier = "WARN_CUT_25"

    return {
        "mtd_drawdown_pct": round(dd_pct, 3) if dd_pct is not None else None,
        "tier": tier,
        "ladder": DD_LADDER,
        "opening_mtd_balance": opening_balance,
        "current_balance": current_balance,
        "n_history_records": len(history),
    }


def collect_session_state_md(max_chars: int = 8000) -> str:
    """Read SESSION_STATE.md, cap length so we don't blow token budget."""
    if not SESSION_STATE_PATH.exists():
        return "(SESSION_STATE.md not present)"
    text = SESSION_STATE_PATH.read_text()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n\n[... truncated, {len(text) - max_chars} chars omitted]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-lines", type=int, default=80,
                    help="Lines to tail from each strategy log (default 80)")
    args = ap.parse_args()

    dhan_state = collect_dhan_state()
    state = {
        "timestamp_ist": datetime.now(tz=IST).isoformat(timespec="seconds"),
        "static_ip": collect_static_ip(),
        "expected_static_ip": "13.206.130.193",
        "kill_switch_active": KILL_SWITCH.exists(),
        "kill_switch_reason": KILL_SWITCH.read_text().strip() if KILL_SWITCH.exists() else None,
        "timers": collect_timers(),
        "strategy_logs": collect_strategy_logs(lines=args.log_lines),
        "dhan": dhan_state,
        "drawdown": compute_drawdown_state(dhan_state),
        "session_state_md": collect_session_state_md(),
    }
    json.dump(state, sys.stdout, indent=2, default=str)
    print()  # trailing newline


if __name__ == "__main__":
    main()
