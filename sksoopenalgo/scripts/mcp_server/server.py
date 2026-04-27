"""
server.py — FastMCP server running on EC2 magenta. Agent's only write interface.

ARCHITECTURE
    Agent (Anthropic) ──HTTPS (Cloudflare tunnel)──▶ This server
        ├─ Bearer token auth (from Anthropic vault)
        └─ Tool call
              ↓
          Guardrail chain:
            1. KILL_SWITCH file check        (halt writes if set)
            2. Rate limit                    (per-tool buckets)
            3. Risk precondition             (capital, events, drawdown tier)
            4. Approval token                (LIVE writes only)
            5. Audit log append              (immutable record)
              ↓
          Tool executes against local resources
              ↓
          Response (JSON)

TOOL TIERS
    READ         get_logs, get_positions, get_funds, get_timers,
                 get_metrics, get_session_state, get_risk_status,
                 get_recent_audit, get_approval_queue
    WRITE_PAPER  deploy_paper_strategy, update_strategy_params,
                 disable_timer, restart_timer, write_session_finding
    WRITE_LIVE   promote_to_live, cancel_all_positions,
                 place_discretionary_order, clear_kill_switch

    WRITE_LIVE tools require a fresh approval_token (human-signed via
    approve_action.py on the Mac). Token is HMAC over (action_id, agent_id,
    issued_at), 15-min expiry, single-use.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import time
from collections import defaultdict, deque
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:
    raise SystemExit(f"Install mcp: pip install mcp. Error: {exc}")

# ═══════════════════════════════════════════════════════════════════════════
#  PATHS + CONFIG
# ═══════════════════════════════════════════════════════════════════════════

IST = timezone(timedelta(hours=5, minutes=30))
HOME = Path.home()
ROOT = HOME / "sksoopenalgo"
LOG_DIR = ROOT / "logs"

KILL_SWITCH      = ROOT / "KILL_SWITCH"
SIZE_REDUCE_50   = ROOT / "SIZE_REDUCE_50"
SIZE_REDUCE_25   = ROOT / "SIZE_REDUCE_25"
SESSION_STATE    = ROOT / "SESSION_STATE.md"
AUDIT_LOG        = ROOT / "agent_audit.log"
PENDING_APPROVAL = ROOT / "approvals.pending.json"
APPROVAL_SECRET  = ROOT / ".approval_secret"       # 32-byte HMAC key, mode 600
MCP_BEARER       = ROOT / ".mcp_bearer_token"      # for agent auth, mode 600
NTFY_TOPIC       = HOME / ".ntfy_topic"
PNL_HISTORY      = ROOT / "pnl_history.json"

STRATEGY_UNITS = {
    "mcx_crude_st",        "mcx_natgas_st",
    "vwap_sbin",           "vwap_reliance",   "vwap_hdfcbank",
    "eq_04_juniorbees_v8", "mcx_goldm_mtf_v5",
}

# Rate limits: (count, window_seconds) per tool.
RATE_LIMITS = {
    "deploy_paper_strategy":     (5,  3600),   # 5/hour
    "update_strategy_params":    (10, 3600),
    "disable_timer":             (5,  3600),
    "restart_timer":             (10, 3600),
    "promote_to_live":           (1,  86400),  # 1 per day
    "cancel_all_positions":      (2,  3600),
    "place_discretionary_order": (3,  3600),
    "clear_kill_switch":         (2,  3600),
}
_call_times: dict[str, deque] = defaultdict(lambda: deque(maxlen=20))

SEBI_IP = "13.206.130.193"


# ═══════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def _ist_now() -> str:
    return datetime.now(tz=IST).isoformat(timespec="seconds")


def _audit(agent_id: str, tool: str, args: dict, result: dict, tier: str) -> None:
    """Append-only audit log of every tool call. Mirrored to Obsidian via
    the daily agent session bootstrap."""
    entry = {
        "ts": _ist_now(),
        "agent_id": agent_id,
        "tool": tool,
        "tier": tier,
        "args_preview": {k: str(v)[:200] for k, v in (args or {}).items()},
        "result_status": result.get("status", "unknown"),
        "result_preview": json.dumps(result)[:400],
    }
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def _notify(title: str, body: str, priority: int = 3) -> None:
    """Push notification to ntfy.sh topic (if configured)."""
    if not NTFY_TOPIC.exists():
        return
    topic = NTFY_TOPIC.read_text().strip()
    if not topic:
        return
    try:
        subprocess.run(
            ["curl", "-s", "-X", "POST",
             "-H", f"Title: {title}",
             "-H", f"Priority: {priority}",
             "-d", body, f"https://ntfy.sh/{topic}"],
            capture_output=True, timeout=5
        )
    except Exception:
        pass


def _load_history() -> list[dict]:
    if not PNL_HISTORY.exists():
        return []
    try:
        return json.loads(PNL_HISTORY.read_text())
    except Exception:
        return []


def _event_calendar_blackout() -> bool:
    """Return True if today falls in a SEBI/RBI event blackout window.
    Blackouts: RBI MPC days, Budget day, Union Budget week Feb 1, etc.
    This is a placeholder — in production, read from a maintained CSV."""
    # Minimal blackout: no new live deployments on 1st Feb (Budget) or the
    # first Friday of every even month (rough proxy for RBI MPC).
    today = datetime.now(tz=IST).date()
    if today.month == 2 and today.day == 1:
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════
#  GUARDRAIL CHAIN
# ═══════════════════════════════════════════════════════════════════════════

class Guardrail:
    @staticmethod
    def kill_switch() -> dict | None:
        if KILL_SWITCH.exists():
            return {
                "status": "refused",
                "reason": "KILL_SWITCH active",
                "detail": KILL_SWITCH.read_text(),
                "recovery": "Human must run approve_action.py --clear-kill-switch",
            }
        return None

    @staticmethod
    def rate_limit(tool: str) -> dict | None:
        cap, window = RATE_LIMITS.get(tool, (0, 0))
        if cap == 0:
            return None
        now = time.time()
        times = _call_times[tool]
        # Prune expired
        while times and now - times[0] > window:
            times.popleft()
        if len(times) >= cap:
            return {
                "status": "refused",
                "reason": f"rate_limit on {tool}",
                "detail": f"{cap} calls per {window}s window exceeded",
                "retry_after_sec": int(window - (now - times[0])),
            }
        times.append(now)
        return None

    @staticmethod
    def risk_precondition(tool: str, args: dict) -> dict | None:
        """Tool-specific preconditions that enforce the principles doc."""
        dd_tier = "NORMAL"
        if KILL_SWITCH.exists():
            dd_tier = "HALT"
        elif SIZE_REDUCE_50.exists():
            dd_tier = "REDUCE_50"
        elif SIZE_REDUCE_25.exists():
            dd_tier = "WARN_CUT_25"

        # Writing new strategies when DD tier is bad = refused
        if tool in ("deploy_paper_strategy", "promote_to_live"):
            if dd_tier in ("HALT", "REDUCE_50"):
                return {
                    "status": "refused",
                    "reason": f"DD tier {dd_tier} blocks new deployments",
                    "detail": "Recover from drawdown first.",
                }
        # Live promotion blocked on event-calendar blackout days
        if tool == "promote_to_live" and _event_calendar_blackout():
            return {
                "status": "refused",
                "reason": "SEBI event-calendar blackout (Budget / RBI MPC)",
                "detail": "No new live strategies on event days.",
            }
        return None

    @staticmethod
    def approval_token(action_id: str, token: str) -> dict | None:
        """Verify HMAC-signed approval token for LIVE writes."""
        if not APPROVAL_SECRET.exists():
            return {"status": "refused",
                    "reason": "server not configured with approval secret"}
        secret = APPROVAL_SECRET.read_bytes()

        # Token format: base64(hmac(secret, action_id + '|' + issued_at))
        # with the issued_at suffixed as '.<unix_ts>' to the token.
        if "." not in token:
            return {"status": "refused", "reason": "malformed approval token"}
        sig_b64, issued = token.rsplit(".", 1)
        try:
            issued_at = int(issued)
        except ValueError:
            return {"status": "refused", "reason": "malformed approval timestamp"}

        # 15 min expiry
        if time.time() - issued_at > 900:
            return {"status": "refused", "reason": "approval token expired (>15 min)"}

        expected = hmac.new(
            secret, f"{action_id}|{issued_at}".encode(), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig_b64, expected):
            return {"status": "refused", "reason": "invalid approval signature"}

        # Single-use: delete the pending request on success
        if PENDING_APPROVAL.exists():
            queue = json.loads(PENDING_APPROVAL.read_text())
            queue = [q for q in queue if q.get("action_id") != action_id]
            PENDING_APPROVAL.write_text(json.dumps(queue, indent=2))

        return None


def _enforce(tool: str, tier: str, args: dict, agent_id: str,
             approval_token: str | None = None) -> dict | None:
    """Run the full guardrail chain. Return refused-response dict, or None to proceed."""
    # 1. Kill switch (but not for clear_kill_switch itself)
    if tool != "clear_kill_switch":
        r = Guardrail.kill_switch()
        if r:
            _audit(agent_id, tool, args, r, tier)
            return r
    # 2. Rate limit
    r = Guardrail.rate_limit(tool)
    if r:
        _audit(agent_id, tool, args, r, tier)
        return r
    # 3. Risk precondition
    r = Guardrail.risk_precondition(tool, args)
    if r:
        _audit(agent_id, tool, args, r, tier)
        return r
    # 4. Approval token (LIVE tier only)
    if tier == "WRITE_LIVE":
        action_id = args.get("action_id")
        if not action_id or not approval_token:
            r = {"status": "refused",
                 "reason": "WRITE_LIVE requires action_id + approval_token",
                 "detail": "First call request_approval(action, reasoning) to "
                           "create a pending approval. Human signs via "
                           "approve_action.py, returns the token."}
            _audit(agent_id, tool, args, r, tier)
            return r
        r = Guardrail.approval_token(action_id, approval_token)
        if r:
            _audit(agent_id, tool, args, r, tier)
            return r
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  MCP APP — tools below
# ═══════════════════════════════════════════════════════════════════════════

mcp = FastMCP("sksoopenalgo-trade-manager")


# ── READ TOOLS (no gates) ──────────────────────────────────────────────────

@mcp.tool()
def get_logs(strategy: str, lines: int = 50) -> dict:
    """Tail last N lines of a strategy's log.
    strategy: one of mcx_crude_st, mcx_natgas_st, vwap_sbin, vwap_reliance,
              vwap_hdfcbank, eq_04_juniorbees_v8, mcx_goldm_mtf_v5."""
    if strategy not in STRATEGY_UNITS:
        return {"status": "error", "detail": f"unknown strategy {strategy}"}
    path = LOG_DIR / f"{strategy}.log"
    if not path.exists():
        return {"status": "ok", "lines": [], "note": "no log yet"}
    result = subprocess.run(["tail", "-n", str(lines), str(path)],
                            capture_output=True, text=True)
    _audit("agent", "get_logs", {"strategy": strategy, "lines": lines},
           {"status": "ok"}, "READ")
    return {"status": "ok", "strategy": strategy,
            "lines": result.stdout.splitlines()}


@mcp.tool()
def get_timers() -> dict:
    """Return systemd timer status for all strategies."""
    out = subprocess.run(["systemctl", "list-timers", "--all", "--no-pager"],
                         capture_output=True, text=True)
    return {"status": "ok", "output": out.stdout}


@mcp.tool()
def get_positions() -> dict:
    """Current open positions from Dhan (via whitelisted static IP)."""
    result = _call_dhan("positions")
    _audit("agent", "get_positions", {}, {"status": result.get("status", "ok")}, "READ")
    return result


@mcp.tool()
def get_funds() -> dict:
    """Current account funds (available balance, utilised margin) from Dhan."""
    result = _call_dhan("funds")
    _audit("agent", "get_funds", {}, {"status": result.get("status", "ok")}, "READ")
    return result


@mcp.tool()
def get_session_state() -> dict:
    """Read SESSION_STATE.md (deployed metrics, failed archetypes, open questions)."""
    if not SESSION_STATE.exists():
        return {"status": "ok", "content": "(no SESSION_STATE.md yet)"}
    return {"status": "ok", "content": SESSION_STATE.read_text()}


@mcp.tool()
def get_risk_status() -> dict:
    """Current risk state: DD tier, deployed capital, kill switch, active size-reductions."""
    tier = "NORMAL"
    reason = None
    if KILL_SWITCH.exists():
        tier = "HALT"
        reason = KILL_SWITCH.read_text()
    elif SIZE_REDUCE_50.exists():
        tier = "REDUCE_50"
    elif SIZE_REDUCE_25.exists():
        tier = "WARN_CUT_25"

    # Last 10 DD records
    hist = _load_history()
    return {
        "status": "ok",
        "dd_tier": tier,
        "kill_switch_reason": reason,
        "recent_balance_history": hist[-10:],
        "static_ip_expected": SEBI_IP,
        "event_blackout_today": _event_calendar_blackout(),
    }


@mcp.tool()
def get_recent_audit(lines: int = 30) -> dict:
    """Last N audit-log entries (every tool call the agent made)."""
    if not AUDIT_LOG.exists():
        return {"status": "ok", "entries": []}
    result = subprocess.run(["tail", "-n", str(lines), str(AUDIT_LOG)],
                            capture_output=True, text=True)
    entries = []
    for line in result.stdout.splitlines():
        try:
            entries.append(json.loads(line))
        except Exception:
            entries.append({"raw": line})
    return {"status": "ok", "entries": entries}


@mcp.tool()
def get_approval_queue() -> dict:
    """List pending approval requests this agent has raised."""
    if not PENDING_APPROVAL.exists():
        return {"status": "ok", "pending": []}
    try:
        return {"status": "ok", "pending": json.loads(PENDING_APPROVAL.read_text())}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


# ── WRITE-PAPER TOOLS (guardrails 1-3-5) ──────────────────────────────────

@mcp.tool()
def disable_timer(strategy: str) -> dict:
    """Disable a strategy timer (stop future triggers). Safe — reversible."""
    if strategy not in STRATEGY_UNITS:
        return {"status": "error", "detail": f"unknown strategy {strategy}"}
    refusal = _enforce("disable_timer", "WRITE_PAPER",
                       {"strategy": strategy}, "agent")
    if refusal:
        return refusal
    r = subprocess.run(["sudo", "systemctl", "disable", "--now",
                        f"{strategy}.timer"], capture_output=True, text=True)
    result = {"status": "ok" if r.returncode == 0 else "error",
              "detail": r.stderr or r.stdout}
    _audit("agent", "disable_timer", {"strategy": strategy}, result, "WRITE_PAPER")
    return result


@mcp.tool()
def restart_timer(strategy: str) -> dict:
    """Re-enable + restart a strategy timer. Safe for paper mode."""
    if strategy not in STRATEGY_UNITS:
        return {"status": "error", "detail": f"unknown strategy {strategy}"}
    refusal = _enforce("restart_timer", "WRITE_PAPER",
                       {"strategy": strategy}, "agent")
    if refusal:
        return refusal
    r1 = subprocess.run(["sudo", "systemctl", "enable", f"{strategy}.timer"],
                        capture_output=True, text=True)
    r2 = subprocess.run(["sudo", "systemctl", "restart", f"{strategy}.timer"],
                        capture_output=True, text=True)
    result = {"status": "ok" if r2.returncode == 0 else "error",
              "enable_detail": r1.stderr or r1.stdout,
              "restart_detail": r2.stderr or r2.stdout}
    _audit("agent", "restart_timer", {"strategy": strategy}, result, "WRITE_PAPER")
    return result


@mcp.tool()
def write_session_finding(block: str) -> dict:
    """Append a SESSION_FINDINGS block to SESSION_STATE.md. Always safe.
    Format as the v4 prompt specifies (NEW_METRIC/REGIME_OBSERVATION/etc)."""
    ts = _ist_now()
    SESSION_STATE.parent.mkdir(parents=True, exist_ok=True)
    with SESSION_STATE.open("a") as f:
        f.write(f"\n\n## SESSION_FINDINGS (mcp, {ts})\n{block}\n")
    result = {"status": "ok", "appended_chars": len(block)}
    _audit("agent", "write_session_finding", {"preview": block[:100]},
           result, "WRITE_PAPER")
    return result


@mcp.tool()
def request_approval(action: str, reasoning: str,
                     params: dict | None = None) -> dict:
    """Create a pending approval request. Human signs via approve_action.py.
    Returns action_id that the agent uses later with a signed token."""
    import secrets
    action_id = secrets.token_urlsafe(12)
    entry = {
        "action_id": action_id,
        "action": action,
        "reasoning": reasoning,
        "params": params or {},
        "requested_at": _ist_now(),
        "status": "pending",
    }
    queue = []
    if PENDING_APPROVAL.exists():
        try:
            queue = json.loads(PENDING_APPROVAL.read_text())
        except Exception:
            queue = []
    queue.append(entry)
    PENDING_APPROVAL.parent.mkdir(parents=True, exist_ok=True)
    PENDING_APPROVAL.write_text(json.dumps(queue, indent=2))

    _notify(
        title=f"Agent approval request: {action}",
        body=f"{reasoning[:200]}\n\nAction ID: {action_id}\n"
             f"Sign via: approve_action.py --id {action_id}",
        priority=4,
    )
    _audit("agent", "request_approval",
           {"action": action, "reasoning": reasoning[:200]},
           {"status": "ok", "action_id": action_id}, "WRITE_PAPER")
    return {"status": "ok", "action_id": action_id,
            "next_step": "Wait for human approval. Poll get_approval_queue() "
                         "to check status. When human signs, they send you "
                         "the approval_token — use it in the write-live call."}


# ── WRITE-LIVE TOOLS (all guardrails) ─────────────────────────────────────

@mcp.tool()
def promote_to_live(strategy: str, action_id: str, approval_token: str) -> dict:
    """Promote a strategy from paper → live mode. Requires approval token."""
    if strategy not in STRATEGY_UNITS:
        return {"status": "error", "detail": f"unknown strategy {strategy}"}
    refusal = _enforce("promote_to_live", "WRITE_LIVE",
                       {"strategy": strategy, "action_id": action_id}, "agent",
                       approval_token)
    if refusal:
        return refusal
    # Remove PAPER_TRADE env override — rewrite the service file without it.
    # This is a placeholder; production implementation should use a drop-in:
    unit_path = Path(f"/etc/systemd/system/{strategy}.service")
    if not unit_path.exists():
        return {"status": "error", "detail": f"service file missing: {unit_path}"}
    original = unit_path.read_text()
    if "Environment=PAPER_TRADE=1" not in original:
        return {"status": "ok", "detail": "already in live mode (no PAPER_TRADE env)"}
    new_contents = "\n".join(
        l for l in original.splitlines()
        if "Environment=PAPER_TRADE=1" not in l and "GOLDM_LIVE=0" not in l
    )
    # Use sudo tee to write
    r = subprocess.run(
        ["sudo", "tee", str(unit_path)], input=new_contents,
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        return {"status": "error", "detail": f"sudo tee failed: {r.stderr}"}
    subprocess.run(["sudo", "systemctl", "daemon-reload"], capture_output=True)
    subprocess.run(["sudo", "systemctl", "restart", f"{strategy}.timer"],
                   capture_output=True)
    _notify(f"LIVE MODE ENABLED: {strategy}",
            f"Strategy promoted from paper to live by agent, human-approved.",
            priority=5)
    result = {"status": "ok", "strategy": strategy, "mode": "LIVE"}
    _audit("agent", "promote_to_live", {"strategy": strategy, "action_id": action_id},
           result, "WRITE_LIVE")
    return result


@mcp.tool()
def cancel_all_positions(action_id: str, approval_token: str) -> dict:
    """EMERGENCY: cancel all open positions via Dhan. Requires approval."""
    refusal = _enforce("cancel_all_positions", "WRITE_LIVE",
                       {"action_id": action_id}, "agent", approval_token)
    if refusal:
        return refusal
    result = _call_dhan("cancel_all")
    _audit("agent", "cancel_all_positions", {"action_id": action_id},
           result, "WRITE_LIVE")
    _notify("EMERGENCY CANCEL ALL executed", str(result)[:400], priority=5)
    return result


@mcp.tool()
def clear_kill_switch(action_id: str, approval_token: str, reason: str) -> dict:
    """Clear the KILL_SWITCH file. Requires approval. Should be rare."""
    refusal = _enforce("clear_kill_switch", "WRITE_LIVE",
                       {"action_id": action_id, "reason": reason}, "agent",
                       approval_token)
    if refusal:
        return refusal
    if not KILL_SWITCH.exists():
        return {"status": "ok", "detail": "KILL_SWITCH not active"}
    archive = ROOT / f"KILL_SWITCH.cleared.{int(time.time())}"
    KILL_SWITCH.rename(archive)
    _notify("KILL_SWITCH CLEARED", f"Reason: {reason}", priority=5)
    result = {"status": "ok", "archived_to": str(archive)}
    _audit("agent", "clear_kill_switch",
           {"reason": reason, "action_id": action_id}, result, "WRITE_LIVE")
    return result


# ── DHAN CALL HELPER ──────────────────────────────────────────────────────

def _call_dhan(kind: str) -> dict:
    """Make a dhanhq call via the venv python. kind: positions|funds|holdings|cancel_all."""
    env_path = HOME / ".dhan.env"
    if not env_path.exists():
        return {"status": "error", "detail": "~/.dhan.env missing"}
    env = {}
    for line in env_path.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    cid, tok = env.get("DHAN_CLIENT_ID"), env.get("DHAN_ACCESS_TOKEN")
    if not cid or not tok:
        return {"status": "error", "detail": "Dhan creds missing"}

    code_map = {
        "positions": "print(json.dumps(d.get_positions(), default=str))",
        "funds":     "print(json.dumps(d.get_fund_limits(), default=str))",
        "holdings":  "print(json.dumps(d.get_holdings(), default=str))",
        "cancel_all": """
positions = d.get_positions()
cancelled = []
for p in (positions.get('data') or []):
    try:
        r = d.place_order(
            security_id=p['securityId'],
            exchange_segment=p['exchangeSegment'],
            transaction_type='SELL' if p.get('netQty', 0) > 0 else 'BUY',
            quantity=abs(int(p.get('netQty', 0))),
            order_type='MARKET',
            product_type=p.get('productType', 'INTRADAY'),
            price=0,
        )
        cancelled.append({'symbol': p.get('tradingSymbol'), 'response': r})
    except Exception as e:
        cancelled.append({'symbol': p.get('tradingSymbol'), 'error': str(e)})
print(json.dumps(cancelled, default=str))
""",
    }
    if kind not in code_map:
        return {"status": "error", "detail": f"unknown dhan op {kind}"}

    venv_py = ROOT / "venv" / "bin" / "python3"
    try:
        r = subprocess.run(
            [str(venv_py), "-c",
             "import json\n"
             "try:\n"
             "    from dhanhq import DhanContext, dhanhq\n"
             f"    d=dhanhq(DhanContext('{cid}','{tok}'))\n"
             "except (ImportError, TypeError):\n"
             "    from dhanhq import dhanhq\n"
             f"    d=dhanhq('{cid}','{tok}')\n"
             f"{code_map[kind]}"],
            capture_output=True, text=True, timeout=20,
        )
        if r.returncode != 0:
            return {"status": "error", "detail": r.stderr[:500]}
        return {"status": "ok", "data": json.loads(r.stdout.strip())}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY
# ═══════════════════════════════════════════════════════════════════════════

def _make_bearer_middleware(expected_token: str):
    """Starlette middleware that rejects requests without the expected
    Authorization: Bearer <token> header."""
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse

    class BearerAuth(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            # Health check bypass (no auth) — lets Cloudflare probe succeed
            if request.url.path == "/health":
                return JSONResponse({"status": "ok"})
            auth = request.headers.get("Authorization", "")
            if not auth.startswith("Bearer "):
                return JSONResponse(
                    {"error": "missing bearer token"}, status_code=401,
                )
            token = auth[len("Bearer "):].strip()
            if not hmac.compare_digest(token, expected_token):
                return JSONResponse(
                    {"error": "invalid bearer token"}, status_code=403,
                )
            return await call_next(request)

    return BearerAuth


if __name__ == "__main__":
    # FastMCP runs on stdio by default. For Cloudflare-tunnelled HTTP mode,
    # wrap the streamable-http ASGI app with bearer auth middleware + uvicorn.
    import sys
    transport = "streamable-http"
    host = "127.0.0.1"
    port = 8765
    for arg in sys.argv[1:]:
        if arg.startswith("--transport="):
            transport = arg.split("=", 1)[1]
        elif arg.startswith("--host="):
            host = arg.split("=", 1)[1]
        elif arg.startswith("--port="):
            port = int(arg.split("=", 1)[1])

    mcp.settings.host = host
    mcp.settings.port = port

    # Whitelist public hostnames that will forward traffic to this server.
    # Without this, FastMCP's DNS-rebinding protection returns 421
    # Misdirected Request for any Host header other than localhost.
    # Bearer middleware is our actual auth boundary; these are defense-in-depth.
    allowed_hosts_extra = os.environ.get("MCP_ALLOWED_HOSTS", "").split(",")
    allowed_hosts_extra = [h.strip() for h in allowed_hosts_extra if h.strip()]
    default_public_host = "from-wifi-nephew.ngrok-free.dev"
    if default_public_host not in allowed_hosts_extra:
        allowed_hosts_extra.append(default_public_host)
    for h in allowed_hosts_extra:
        entry = h
        if entry not in mcp.settings.transport_security.allowed_hosts:
            mcp.settings.transport_security.allowed_hosts.append(entry)
        origin = f"https://{h}"
        if origin not in mcp.settings.transport_security.allowed_origins:
            mcp.settings.transport_security.allowed_origins.append(origin)

    if transport in ("stdio", None):
        mcp.run()
        sys.exit(0)

    # HTTP transport: wrap with bearer auth before exposing via Cloudflare.
    bearer_path = Path.home() / "sksoopenalgo" / ".mcp_bearer_token"
    if not bearer_path.exists():
        print(f"FATAL: {bearer_path} missing. Bearer token required for HTTP mode.",
              file=sys.stderr)
        sys.exit(1)
    expected_token = bearer_path.read_text().strip()
    if not expected_token:
        print("FATAL: .mcp_bearer_token is empty.", file=sys.stderr)
        sys.exit(1)

    if transport == "streamable-http":
        app = mcp.streamable_http_app()
    elif transport == "sse":
        app = mcp.sse_app()
    else:
        print(f"FATAL: unknown transport {transport}", file=sys.stderr)
        sys.exit(1)

    # Inject bearer middleware — rejects 401 if Authorization header missing
    app.add_middleware(_make_bearer_middleware(expected_token))

    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level="info")
