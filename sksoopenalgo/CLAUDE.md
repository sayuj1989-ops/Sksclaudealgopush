# CLAUDE.md — sksoopenalgo

## System Constraints (always enforced)

- **Max drawdown < 10%** of capital per strategy per session
- **Position sizing** capped at 1% risk per trade (ATR-based)
- **Fixed slippage + brokerage** included in all P&L calculations (0.12% round-trip)
- **Backtest gate** before any promotion: PF ≥ 2.0, Sharpe ≥ 2.0, DD ≤ 10%, WR ≥ 45%, trades ≥ 50

## Architecture — Tier 3 Agent-Operated Stack (as of 2026-04-15)

OpenAlgo was **removed** (2026-04-13). Dhan Cloud Beta was **replaced** (2026-04-15).
Execution now runs on **EC2 magenta** with SEBI-whitelisted static IP; the
**Claude Managed Agent** has read + approved-write access via a custom MCP server.

### Three-layer architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│  L1 RESEARCH — Claude Managed Agent (Anthropic cloud)                │
│    agent_011Ca3y5nKCbwCWLFEwssJUw  v7                                │
│    Model: claude-opus-4-6 (fast mode)                                │
│    Calls MCP tools over HTTPS. Never touches Dhan API directly.      │
└──────────────────────────────────────────────────────────────────────┘
                             │ HTTPS + Bearer (Anthropic vault)
                             ▼
┌──────────────────────────────────────────────────────────────────────┐
│  MCP server (FastMCP, streamable-http, port 8765)                    │
│    bearer auth middleware → guardrail chain → tool dispatch          │
│    15 tools split into READ / WRITE-PAPER / WRITE-LIVE tiers         │
│    WRITE-LIVE requires HMAC-signed approval token from human         │
└──────────────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────────┐
│  L3 EXECUTION — EC2 t3.micro `magenta` (ap-south-1, Mumbai)          │
│    Elastic IP 13.206.130.193  (SEBI-whitelisted on Dhan)             │
│    systemd timers run 9 strategies every 1–5 min Mon–Fri             │
│    dd_monitor.timer enforces -5/-7/-9 drawdown ladder                │
│    Free tier (t3.micro) — ₹0/mo until Feb 2027                       │
└──────────────────────────────────────────────────────────────────────┘
                             │ HTTPS from static IP → SEBI compliant
                             ▼
                         Dhan Order API
```

### Identifiers (source of truth — update when changed)

| Resource | ID / Value |
|---|---|
| Agent | `agent_011Ca3y5nKCbwCWLFEwssJUw` v7 |
| Environment | `env_01NU3zD4h5U6SkuhW3PeZDfi` |
| Vault (MCP bearer) | `vlt_011Ca4F7NbbaFTFZTuhrozuL` |
| Vault credential | `vcrd_013CQ9YCZLSDXFxsnxHmrpEe` (`static_bearer` scoped to MCP URL) |
| MCP URL | `https://from-wifi-nephew.ngrok-free.dev/mcp` (no trailing slash) |
| MCP server name | `sksoo_trade_manager` |
| EC2 instance | `i-0dc184f6e0d61e1cc` (magenta, t3.micro, ap-south-1) |
| Elastic IP | **`13.206.130.193`** ← the SEBI-whitelisted IP |
| ngrok static domain | `from-wifi-nephew.ngrok-free.dev` |
| Bearer token (for MCP) | `~/sksoopenalgo/.mcp_bearer_token` on EC2 (mode 600) |
| HMAC approval secret | `~/.sksoo_approval_secret` (Mac) ↔ `~/sksoopenalgo/.approval_secret` (EC2), mode 600 |
| ntfy topic | `https://ntfy.sh/sksoo-alerts-2jdOIHYTHRI` (phone push for approvals + DD) |

### Capital

Current account balance (as of 2026-04-15): **₹20,88,107** (~₹20.88L).
Principles document references ₹19,14,472 — updated baseline is higher.

## MCP Server Tools (all callable from the agent via namespaced names)

All tools use naming convention `mcp__sksoo_trade_manager__<tool>`.

### READ tier (always callable, no gates)
| Tool | Returns |
|---|---|
| `get_logs(strategy, lines)` | Tail of a strategy's log file |
| `get_timers()` | `systemctl list-timers` output |
| `get_positions()` | Live Dhan open positions |
| `get_funds()` | Live Dhan fund limits |
| `get_session_state()` | Contents of SESSION_STATE.md |
| `get_risk_status()` | DD tier, kill-switch state, recent balance history |
| `get_recent_audit(lines)` | Last N audit-log entries |
| `get_approval_queue()` | Pending agent approval requests |

### WRITE-PAPER tier (guardrails 1-2-3-5)
Writes are allowed when kill switch clear + DD tier OK + within rate limits.
| Tool | Action |
|---|---|
| `disable_timer(strategy)` | Stop future triggers for a strategy |
| `restart_timer(strategy)` | Re-enable + restart a timer |
| `write_session_finding(block)` | Append SESSION_FINDINGS to SESSION_STATE.md |
| `request_approval(action, reasoning, params)` | Queue a pending-approval for WRITE-LIVE action |

### WRITE-LIVE tier (requires human-signed HMAC approval token, 15-min expiry)
| Tool | Action |
|---|---|
| `promote_to_live(strategy, action_id, approval_token)` | Remove `PAPER_TRADE=1` env → flip strategy to live mode |
| `cancel_all_positions(action_id, approval_token)` | Market-order close every open Dhan position |
| `clear_kill_switch(action_id, approval_token, reason)` | Reset the KILL_SWITCH file |

## Guardrail chain (every tool call passes through)

1. **Kill-switch** (`~/sksoopenalgo/KILL_SWITCH` file) — if present, refuses all writes
2. **Rate limit** — per-tool token bucket (e.g. 1 `promote_to_live` per day)
3. **Risk precondition** — checks DD tier, event-calendar blackout, deployed capital cap
4. **Approval token** — HMAC-SHA256(secret, `action_id|issued_at`), 15-min expiry, single-use
5. **Audit log** — append-only to `~/sksoopenalgo/agent_audit.log` + mirrored to Obsidian

## Drawdown Circuit Breaker (independent of MCP / agent)

`dd_monitor.service` polls Dhan fund_limits every 5 min (24/7), computes MTD drawdown, enforces:

| Tier | Threshold | Action |
|---|---|---|
| WARN_CUT_25 | -5% MTD | Strategies read `SIZE_REDUCE_25` file → trade 75% size |
| REDUCE_50 | -7% MTD | `SIZE_REDUCE_50` file → 50% size + MCP refuses new deploys |
| HALT | -9% MTD | `KILL_SWITCH` file → all writes blocked + all timers disabled |

Recovery above -5% auto-clears size-reduce flags. KILL_SWITCH requires human:
```
cd ~/sksoopenalgo && ./scripts/approve_action.py --clear-kill-switch --reason "investigated X"
```

## Deployed Strategies

All 9 running in PAPER mode by default via systemd timers on EC2 (IST timezone).

| Strategy | Archetype | Instrument | Schedule | Mode |
|---|---|---|---|---|
| `MCX_CRUDE_ST.py` | Supertrend(7,3) | CRUDEOIL | Mon–Fri every 5 min | PAPER |
| `MCX_NATGAS_ST.py` | Supertrend(7,3) | NATGAS | Mon–Fri every 5 min | PAPER |
| `VWAP_SBIN.py` | VWAP crossover | SBIN | Mon–Fri every 5 min | PAPER |
| `VWAP_RELIANCE.py` | VWAP crossover | RELIANCE | Mon–Fri every 5 min | PAPER |
| `VWAP_HDFCBANK.py` | VWAP crossover | HDFCBANK | Mon–Fri every 5 min | PAPER |
| `EQ_04_JUNIORBEES_V8.py` | EMA(21/89)+ADX+RSI | JUNIORBEES | Mon–Fri hourly :20 | PAPER |
| `MCX_GOLDM_MTF_v5.py` | 15m ST + 5m VWAP MTF | GOLDM | Mon–Fri every 5 min | PAPER |
| `scalp_futures_bn_live.py` | OR breakout + momentum burst | BANKNIFTY, NIFTY futures | Mon–Fri every 1 min | PAPER |
| `scalp_equity_vwap_live.py` | VWAP band fade + vol delta follow | Top-10 NSE equities | Mon–Fri every 5 min | PAPER |

Each strategy checks its own session window (e.g. 09:20-15:15 for NSE equity) and exits early if outside. `PAPER_TRADE=1` env var forces paper mode.

### Promoting to live (the SEBI-safe path)

1. Run 30 paper sessions; confirm PF > 1.5 in logs.
2. Agent calls `request_approval("promote_to_live", reasoning, {strategy, ...})`.
3. ntfy push lands on your phone with the action_id.
4. On Mac: `cd ~/sksoopenalgo && ./scripts/approve_action.py --id <ID>`. Review reasoning, type `y`.
5. Script prints an HMAC token (valid 15 min).
6. Paste `action_id` + `token` back to the agent session.
7. Agent calls `promote_to_live(strategy, action_id, token)` → MCP verifies HMAC → removes `PAPER_TRADE=1` → systemd daemon-reload + timer restart → strategy is now live.

## Session Runner Features

`trade_manager_session.py` auto-injects at session start:
- `indian_markets_lib.py` (500-line canonical indicators library with 38 Dhan security IDs)
- `SESSION_STATE.md` (persistent agent memory between sessions)
- **Live operational state** (pulled from EC2 via SSH): systemd timers, strategy log tails, Dhan positions+funds, drawdown tier
- Vault bound to session via `vault_ids=[mcp_vault_id]` for MCP auth

Obsidian integration: every session saves to `~/Documents/Obsidian Vault/Trade Manager/Sessions/YYYY-MM-DD <template>.md` with frontmatter + tags. `SESSION_FINDINGS` blocks auto-fan-out to Regime Log, Research Questions, Macro Snapshots, Failed Archetypes.

## Critical file locations

| Purpose | Path |
|---|---|
| Agent config (ids, versions) | `dhan_cloud_strategies/trade_manager_agent_config.json` |
| Agent system prompt (v7) | `dhan_cloud_strategies/trade_manager_setup.py` `BASELINE_SYSTEM_PROMPT` |
| Personal trading principles | `dhan_cloud_strategies/trade_manager_principles.md` |
| Session runner | `dhan_cloud_strategies/trade_manager_session.py` |
| Session memory | `dhan_cloud_strategies/SESSION_STATE.md` |
| Canonical indicators library | `dhan_cloud_strategies/indian_markets_lib.py` |
| EC2 strategy deploy | `scripts/deploy_to_ec2.sh` |
| MCP server code | `scripts/mcp_server/server.py` |
| MCP deploy to EC2 | `scripts/deploy_mcp_to_ec2.sh` |
| Drawdown monitor | `scripts/dd_monitor/dd_monitor.py` |
| Approval signing CLI | `scripts/approve_action.py` |
| Live-state collector | `scripts/live_state/collect_live_state.py` |
| Agent wiring | `scripts/wire_mcp_to_agent.py` |
| Patch scripts | `scripts/fix_mcp_url.py`, `scripts/fix_mcp_permission_policy.py`, `scripts/attach_bearer_to_vault.py` |

## Operational Commands

### Regular operations
```bash
# Run an agent session (auto-injects live state + vault)
cd ~/sksoopenalgo/dhan_cloud_strategies
python3 trade_manager_session.py --template goldm_review

# Deploy strategy changes to EC2
cd ~/sksoopenalgo
./scripts/deploy_to_ec2.sh --host 13.206.130.193 --key ~/.ssh/openalgo-ec2-20260402-215320.pem

# First deploy after a Dhan static-IP reset: verify EC2 egress, then set/modify
# the Dhan PRIMARY IP slot through the Dhan v2 IP API.
./scripts/deploy_to_ec2.sh --host 13.206.130.193 --key ~/.ssh/openalgo-ec2-20260402-215320.pem --sync-dhan-ip

# Update MCP server / dd_monitor on EC2
./scripts/deploy_mcp_to_ec2.sh --host 13.206.130.193 --key ~/.ssh/openalgo-ec2-20260402-215320.pem --ntfy-topic sksoo-alerts-2jdOIHYTHRI
```

### DhanHQ v2.2 execution rules

- EC2 venv pins `dhanhq==2.2.0`.
- Normal deploys verify the Dhan static IP slot matches `13.206.130.193`; `--sync-dhan-ip` is required to set/modify it because Dhan can lock IP edits for 7 days.
- Fresh live entries that have computable stop/target use Dhan Super Orders so entry, stop-loss, and target are submitted atomically. Manual square-off/reversal exits remain ordinary market orders.

### Approval workflow
```bash
# Check pending approvals raised by the agent
./scripts/approve_action.py --list

# Sign an approval + get the token to hand back to agent
./scripts/approve_action.py --id <action_id> --copy

# Emergency: clear KILL_SWITCH
./scripts/approve_action.py --clear-kill-switch --reason "fixed root cause X"
```

### Agent management
```bash
# Update system prompt (pushes a new agent version)
python3 dhan_cloud_strategies/trade_manager_setup.py

# See all past agent versions
python3 dhan_cloud_strategies/trade_manager_setup.py --list-versions

# Archive the agent when superseded
python3 dhan_cloud_strategies/trade_manager_setup.py --archive
```

### Debugging
```bash
# SSH to EC2 and tail a log
ssh -i ~/.ssh/openalgo-ec2-20260402-215320.pem ec2-user@13.206.130.193 \
  'tail -f ~/sksoopenalgo/logs/mcx_crude_st.log'

# Watch agent audit log in real time
ssh -i ~/.ssh/openalgo-ec2-20260402-215320.pem ec2-user@13.206.130.193 \
  'tail -f ~/sksoopenalgo/agent_audit.log'

# Verify box IP (must equal 13.206.130.193)
ssh -i ~/.ssh/openalgo-ec2-20260402-215320.pem ec2-user@13.206.130.193 \
  'curl -s https://ifconfig.me'

# Verify all systemd services healthy
ssh -i ~/.ssh/openalgo-ec2-20260402-215320.pem ec2-user@13.206.130.193 \
  'systemctl is-active mcp_server.service ngrok.service dd_monitor.timer'
```

## Backtest Promotion Gates (unchanged)

| Gate | Threshold |
|---|---|
| Profit Factor | ≥ 2.0 |
| Sharpe Ratio | ≥ 2.0 |
| Win Rate | ≥ 45% |
| Max Drawdown | ≤ 10% |
| Min Trades | ≥ 50 |

Plus paper-first (≥ 30 paper sessions), walk-forward W1/W2/W3 individually ≥ 1.5, Monte Carlo p5 DD ≤ 12%.

## Dhan API Notes (unchanged)

- Exchange segments: `NSE_EQ`, `NSE_FNO`, `MCX_COMM`, `BSE_EQ`, `BSE_FNO`, `IDX_I`
- Key security IDs: NIFTY=13 (IDX_I), BANKNIFTY=25 (IDX_I), SBIN=11536 (NSE_EQ)
- MCX security IDs change at each monthly rollover — update in strategy file
- `get_ltp()` takes Dhan numeric `security_ids`, not ticker symbols
- Dhan token: **manually renewed daily** via Dhan portal; pushed to `~/.dhan.env` on EC2 (mode 600)
