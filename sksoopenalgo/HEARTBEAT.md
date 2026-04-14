# HEARTBEAT — sksoopenalgo

**Last checked**: 2026-04-15 01:55 IST
**Status**: OPERATIONAL — Tier 3 agent + MCP fully wired and proven end-to-end

## System Health

| Component | Status | Evidence |
|---|---|---|
| EC2 magenta (ap-south-1) | ✅ active | `curl ifconfig.me` → `13.206.130.193` |
| Elastic IP whitelisted on Dhan | ✅ active | `13.206.130.193` in Dhan Static IP Setting |
| mcp_server.service | ✅ active | `POST /mcp 200 OK` + `CallToolRequest` processed |
| ngrok.service | ✅ active | `https://from-wifi-nephew.ngrok-free.dev` reachable |
| dd_monitor.timer | ✅ active | 10 balance records, consistent ₹20.88L |
| 7 strategy timers | ✅ active | All `Mon..Fri *:0/5` (one hourly at `*:20`) |
| Bearer auth on MCP | ✅ | 401/403/307 paths tested via curl |
| Anthropic vault + credential | ✅ | `vlt_011Ca4F7NbbaFTFZTuhrozuL` + `vcrd_013CQ9YCZLSDXFxsnxHmrpEe` |
| Agent v7 with always_allow MCP policy | ✅ | First MCP call returned live JSON |
| ntfy push channel | ✅ | Topic `sksoo-alerts-2jdOIHYTHRI` |
| HMAC approval secret (Mac ↔ EC2) | ✅ | 32-byte shared secret, mode 600 |
| KILL_SWITCH | ✅ clear | No file present |
| DD tier | NORMAL | -0% MTD |

## Current Account State (from live MCP probe)

| Metric | Value |
|---|---|
| Available balance | **₹20,88,107.50** |
| DD tier | NORMAL |
| Event blackout today | No |
| Open positions | TBD (run `get_positions` to snapshot) |
| Expected static IP | `13.206.130.193` ✓ matches |

## Deployed Strategies (all PAPER mode by default)

| Strategy | Last Known Status | Mode |
|---|---|---|
| `MCX_CRUDE_ST.py` | Active, every 5 min | PAPER |
| `MCX_NATGAS_ST.py` | Active, every 5 min | PAPER |
| `VWAP_SBIN.py` | Active, every 5 min | PAPER |
| `VWAP_RELIANCE.py` | Active, every 5 min | PAPER |
| `VWAP_HDFCBANK.py` | Active, every 5 min | PAPER |
| `EQ_04_JUNIORBEES_V8.py` | Active, hourly :20 | PAPER |
| `MCX_GOLDM_MTF_v5.py` | Active, every 5 min | PAPER (0/20 paper sessions) |

## Latest Agent Session

| Field | Value |
|---|---|
| Session ID | `sesn_011Ca4HQXRP6FRKrBAFUbiD9` |
| Time | 2026-04-15 01:51 IST |
| Task | "Invoke get_risk_status and print JSON verbatim" |
| Result | ✅ Full round-trip success — live Dhan balance returned via MCP |
| Obsidian note | `~/Documents/Obsidian Vault/Trade Manager/Sessions/2026-04-15 manual FUbiD9.md` |

## Agent Version History

| Version | Date | Changes |
|---|---|---|
| v1 | 2026-04-14 | Initial agent w/ baseline system prompt |
| v2 | 2026-04-14 | Added tools guidance (web_search, bash discipline) |
| v3 | 2026-04-14 | India-first macro scan, institutional methodology, Obsidian output |
| v4 | 2026-04-14 | Strategy zoo awareness, shared library pointer, India market structure |
| v5 | 2026-04-15 | MCP tool list + SEBI compliance rules, approval flow |
| v6 | 2026-04-15 | MCP URL corrected (no trailing slash) |
| v7 | 2026-04-15 | MCP `default_config.permission_policy = always_allow` |

## Known Issues / TODOs

- [ ] **Rotate secrets that appeared in chat** (Anthropic key, ngrok authtoken, MCP bearer) — low-priority but good hygiene
- [ ] MCX_GOLDM_MTF_v5 needs 30 paper sessions before live promotion (currently 0/30)
- [ ] Hurst pre-filter for GOLDM v6 (only activate when rolling H>0.55) — open research question
- [ ] CRUDEOIL / NATGAS / SILVER MCX security IDs marked `CHANGE` in `indian_markets_lib.py` — update at monthly rollover
- [ ] Terminate old us-east-2 EC2 instance `i-0e7f59bcd8d3c7499` — saves ~$17/mo
- [ ] SESSION_STATE.md merge workflow — agent's SESSION_FINDINGS land in Obsidian; need periodic merge back to source file
- [ ] Dhan access token — still manually renewed daily; consider automating (via Dhan's refresh flow if available)

## Emergency Playbook

**Drawdown halt triggered (KILL_SWITCH file present)**
```bash
ssh -i ~/.ssh/openalgo-ec2-20260402-215320.pem ec2-user@13.206.130.193 \
  'cat ~/sksoopenalgo/KILL_SWITCH; tail -50 ~/sksoopenalgo/logs/dd_monitor.log'
# Investigate the cause, then clear:
cd ~/sksoopenalgo && ./scripts/approve_action.py --clear-kill-switch --reason "..."
```

**Agent misbehaving / runaway tool calls**
```bash
# 1. Stop the MCP server immediately — agent loses write access
ssh -i ~/.ssh/openalgo-ec2-20260402-215320.pem ec2-user@13.206.130.193 \
  'sudo systemctl stop mcp_server.service'
# 2. Inspect audit log to see what it did
ssh ... 'tail -100 ~/sksoopenalgo/agent_audit.log'
# 3. Rotate MCP bearer + HMAC secret + ngrok authtoken to lock out the agent
```

**Box reachability lost (ngrok URL offline)**
```bash
# 1. SSH to box
ssh -i ~/.ssh/openalgo-ec2-20260402-215320.pem ec2-user@13.206.130.193
# 2. Check services
sudo systemctl status ngrok.service mcp_server.service
# 3. Restart if needed
sudo systemctl restart ngrok.service mcp_server.service
# 4. If ngrok URL changed, update agent config:
#    python3 ~/sksoopenalgo/scripts/fix_mcp_url.py
```

**EC2 box full failure**
1. Terminate `i-0dc184f6e0d61e1cc`, launch fresh t3.micro in ap-south-1 (AMI: Amazon Linux 2023)
2. Release the **Elastic IP** `13.206.130.193` — re-associate to the new instance (do NOT release, just reassociate!)
3. Re-run `./scripts/deploy_to_ec2.sh` → all strategies back up
4. Re-run `./scripts/deploy_mcp_to_ec2.sh` → MCP + ngrok + dd_monitor back up
5. Re-run `./scripts/fix_mcp_url.py` if ngrok domain changed (it won't if using reserved domain)
