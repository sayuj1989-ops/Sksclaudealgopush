"""
dd_monitor.py — Independent drawdown circuit breaker for sksoopenalgo.

Runs every 5 min via systemd timer. Polls Dhan fund_limits, computes
month-to-date drawdown, and enforces the ladder from trade_manager_principles.md:

    -5% MTD:  WARN. Logs + ntfy. Agent's WRITE tools will reject new
              deployments; existing timers continue but at 75% sizing.
    -7% MTD:  REDUCE. Writes /home/ec2-user/sksoopenalgo/SIZE_REDUCE_50
              file. Strategies read this and halve position sizes.
              MCP WRITE tools refuse new strategy deployments entirely.
    -9% MTD:  HALT. Writes /home/ec2-user/sksoopenalgo/KILL_SWITCH file
              with reason. MCP server refuses ALL writes. All systemd
              strategy timers are disabled. Requires human intervention
              to recover (approve_action.py --clear-kill-switch).

This runs INDEPENDENT of the MCP server / agent. Even if the agent
misbehaves, this will halt trading. This is the final safety net.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
HOME = Path.home()
PNL_HISTORY = HOME / "sksoopenalgo" / "pnl_history.json"
KILL_SWITCH = HOME / "sksoopenalgo" / "KILL_SWITCH"
SIZE_REDUCE_50 = HOME / "sksoopenalgo" / "SIZE_REDUCE_50"
SIZE_REDUCE_25 = HOME / "sksoopenalgo" / "SIZE_REDUCE_25"
AUDIT_LOG = HOME / "sksoopenalgo" / "agent_audit.log"
DD_LOG = HOME / "sksoopenalgo" / "dd_monitor.log"

LADDER = {"warn_cut_25": -5.0, "reduce_50": -7.0, "halt": -9.0}

STRATEGY_TIMERS = [
    "mcx_crude_st.timer", "mcx_natgas_st.timer",
    "vwap_sbin.timer", "vwap_reliance.timer", "vwap_hdfcbank.timer",
    "eq_04_juniorbees_v8.timer", "mcx_goldm_mtf_v5.timer",
]


def log(msg: str) -> None:
    """Append to DD log + stdout."""
    ts = datetime.now(tz=IST).isoformat(timespec="seconds")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        DD_LOG.parent.mkdir(parents=True, exist_ok=True)
        with DD_LOG.open("a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    # Mirror critical events to audit log so agent sees them via MCP
    if any(k in msg for k in ("HALT", "REDUCE", "WARN", "CIRCUIT")):
        try:
            with AUDIT_LOG.open("a") as f:
                f.write(f"[{ts}] [DD_MONITOR] {msg}\n")
        except Exception:
            pass


def read_credentials() -> tuple[str, str] | None:
    env_path = HOME / ".dhan.env"
    if not env_path.exists():
        log("ERROR: ~/.dhan.env missing")
        return None
    env = {}
    for line in env_path.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    cid = env.get("DHAN_CLIENT_ID")
    tok = env.get("DHAN_ACCESS_TOKEN")
    if not cid or not tok:
        log("ERROR: DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN missing in ~/.dhan.env")
        return None
    return cid, tok


def get_current_balance(client_id: str, token: str) -> float | None:
    """Poll Dhan fund_limits. Returns available balance or None on error."""
    venv_py = HOME / "sksoopenalgo" / "venv" / "bin" / "python3"
    try:
        result = subprocess.run(
            [str(venv_py), "-c", f"""
import json
from dhanhq import dhanhq
d = dhanhq('{client_id}', '{token}')
f = d.get_fund_limits()
data = f.get('data') if isinstance(f, dict) else None
balance = None
if isinstance(data, dict):
    balance = data.get('availabelBalance') or data.get('availableBalance')
print(json.dumps({{'balance': balance, 'raw': f}}))
"""],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            log(f"dhanhq call failed: {result.stderr[:200]}")
            return None
        data = json.loads(result.stdout.strip())
        return data.get("balance")
    except Exception as exc:
        log(f"get_current_balance error: {exc}")
        return None


def load_history() -> list[dict]:
    if not PNL_HISTORY.exists():
        return []
    try:
        return json.loads(PNL_HISTORY.read_text())
    except Exception:
        return []


def save_history(history: list[dict]) -> None:
    PNL_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    # Keep last 90 days to bound file size
    cutoff = datetime.now(tz=IST) - timedelta(days=90)
    trimmed = [r for r in history if datetime.fromisoformat(r["ts"]) >= cutoff]
    PNL_HISTORY.write_text(json.dumps(trimmed, indent=2, default=str))


def compute_mtd_drawdown(history: list[dict], current: float) -> tuple[float | None, float | None]:
    """Return (mtd_dd_pct, opening_balance)."""
    today_ist = datetime.now(tz=IST)
    month_start = today_ist.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    mtd = [r for r in history if datetime.fromisoformat(r["ts"]) >= month_start]
    if not mtd:
        return None, None
    opening = mtd[0]["balance"]
    if not opening:
        return None, None
    return ((current - opening) / opening) * 100.0, opening


def enforce_ladder(dd_pct: float) -> str:
    """Write appropriate ladder file based on dd_pct. Returns tier string."""
    if dd_pct <= LADDER["halt"]:
        if not KILL_SWITCH.exists():
            KILL_SWITCH.write_text(
                f"DD_MONITOR HALT at {datetime.now(tz=IST).isoformat()}\n"
                f"MTD drawdown {dd_pct:.2f}% <= {LADDER['halt']}% threshold.\n"
                f"All systemd strategy timers will be stopped.\n"
                f"To recover: fix the issue, then run\n"
                f"  ./approve_action.py --clear-kill-switch\n"
                f"from your Mac. This requires a signed clearance token.\n"
            )
            log(f"HALT TRIGGERED — KILL_SWITCH written. MTD={dd_pct:.2f}%")
            stop_all_strategy_timers()
        return "HALT"
    if dd_pct <= LADDER["reduce_50"]:
        if not SIZE_REDUCE_50.exists():
            SIZE_REDUCE_50.write_text(f"50 at {datetime.now(tz=IST).isoformat()}\n")
            log(f"REDUCE_50 — sizes halved. MTD={dd_pct:.2f}%")
        # Clear weaker flag
        if SIZE_REDUCE_25.exists():
            SIZE_REDUCE_25.unlink()
        return "REDUCE_50"
    if dd_pct <= LADDER["warn_cut_25"]:
        if not SIZE_REDUCE_25.exists():
            SIZE_REDUCE_25.write_text(f"25 at {datetime.now(tz=IST).isoformat()}\n")
            log(f"WARN_CUT_25 — sizes reduced 25%. MTD={dd_pct:.2f}%")
        return "WARN_CUT_25"
    # Recovery: if we're back above -5%, clear size-reduction flags
    # (but NEVER auto-clear KILL_SWITCH — human must do that)
    for f in (SIZE_REDUCE_25, SIZE_REDUCE_50):
        if f.exists():
            f.unlink()
            log(f"Recovery — cleared {f.name}. MTD={dd_pct:.2f}%")
    return "NORMAL"


def stop_all_strategy_timers() -> None:
    """On HALT, disable all strategy timers via systemctl."""
    for t in STRATEGY_TIMERS:
        try:
            subprocess.run(["sudo", "systemctl", "disable", "--now", t],
                           capture_output=True, timeout=5)
            log(f"Stopped {t}")
        except Exception as exc:
            log(f"Failed to stop {t}: {exc}")


def notify_ntfy(tier: str, dd_pct: float, balance: float) -> None:
    """Push notification to ntfy.sh topic (if configured)."""
    topic_path = HOME / ".ntfy_topic"
    if not topic_path.exists():
        return
    topic = topic_path.read_text().strip()
    if not topic:
        return
    try:
        priority = {"HALT": "5", "REDUCE_50": "4", "WARN_CUT_25": "3"}.get(tier, "3")
        subprocess.run(
            ["curl", "-s", "-X", "POST",
             "-H", f"Title: DD Monitor: {tier}",
             "-H", f"Priority: {priority}",
             "-H", "Tags: warning,chart_with_downwards_trend",
             "-d", f"MTD drawdown: {dd_pct:.2f}% | Balance: ₹{balance:,.0f}",
             f"https://ntfy.sh/{topic}"],
            capture_output=True, timeout=5
        )
    except Exception:
        pass


def main():
    creds = read_credentials()
    if creds is None:
        sys.exit(1)
    client_id, token = creds

    balance = get_current_balance(client_id, token)
    if balance is None:
        log("Could not fetch balance. Skipping this tick.")
        sys.exit(0)

    # Append to history
    history = load_history()
    history.append({
        "ts": datetime.now(tz=IST).isoformat(timespec="seconds"),
        "balance": balance,
    })
    save_history(history)

    dd_pct, opening = compute_mtd_drawdown(history, balance)
    if dd_pct is None:
        log(f"Balance ₹{balance:,.0f} — no MTD opening yet (first record of month).")
        return

    tier = enforce_ladder(dd_pct)
    log(f"Balance ₹{balance:,.0f} | MTD opening ₹{opening:,.0f} | DD {dd_pct:+.2f}% | Tier: {tier}")

    if tier != "NORMAL":
        notify_ntfy(tier, dd_pct, balance)


if __name__ == "__main__":
    main()
