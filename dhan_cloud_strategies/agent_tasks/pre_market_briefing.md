# Pre-Market Briefing — Agent Task Spec

**Schedule**: 08:30 IST, Mon–Fri (on EC2 via systemd timer calling `managed_agent_trigger.py`)
**Agent model**: claude-opus-4-6 fast
**Budget**: ≤ 10K tokens per run (Tier-1 safe)
**Output**: `~/Documents/Obsidian Vault/Trade Manager/Briefings/YYYY-MM-DD pre-market.md`
**Side effect**: writes `/home/ec2-user/sksoopenalgo/RISK_MODE` on EC2 (values: `normal` | `reduced_50` | `reduced_75` | `halt`)

## What the agent does

```
1. web_search 4 queries (budget ~3K tokens):
   - "VIX India today" → current VIX level vs 14/21/30 thresholds
   - "RBI policy decision today" → any scheduled rate announcements
   - "Fed policy decision today" → FOMC events during IST market hours
   - "Nifty earnings calendar today" → Nifty-50 companies reporting pre/post close

2. MCP calls (budget ~2K tokens):
   - get_funds() → current account balance
   - get_positions() → any overnight positions to flag
   - get_risk_status() → drawdown tier

3. Decision logic (baked into system prompt):
   - VIX > 30 OR Fed/RBI event in session → RISK_MODE = reduced_50
   - VIX > 21 OR >= 3 Nifty earnings today → RISK_MODE = reduced_75
   - else → RISK_MODE = normal

4. Write the briefing to Obsidian with sections:
   - Regime (bull/range/bear)
   - Key events (with time + expected impact)
   - Economic calendar
   - Overnight news summary (3-5 bullets)
   - Recommended RISK_MODE + reasoning

5. Set /home/ec2-user/sksoopenalgo/RISK_MODE via MCP write tool (NEW — see below)
```

## MCP tools needed (currently missing, to add)

| Tool | Tier | Purpose |
|---|---|---|
| `set_risk_mode(mode, reason)` | WRITE-PAPER | Updates the RISK_MODE file |
| `write_briefing(date, content)` | WRITE-PAPER | Saves to Obsidian-mirrored path |

Strategy code gains a helper:
```python
def get_risk_multiplier():
    mode = pathlib.Path("/home/ec2-user/sksoopenalgo/RISK_MODE").read_text().strip()
    return {"normal": 1.0, "reduced_75": 0.75, "reduced_50": 0.50, "halt": 0.0}.get(mode, 1.0)
```
Each strategy's `QUANTITY` is multiplied by the returned factor. `halt` = strategy exits before placing any order.

## Why this matters (and why the agent is right for it)

- Deterministic Python strategies CAN'T weigh 5 macro variables and make a nuanced risk call. An LLM can.
- The decision is made ONCE per day, not 12 times per hour — latency is irrelevant.
- The output is a structured file that strategies read — no LLM in the hot path.
- If the agent fails (rate limit, network), last-known RISK_MODE persists — graceful degradation.

## Deployment steps (when you're ready)

1. Extend MCP server to add `set_risk_mode` + `write_briefing` tools (~30 lines)
2. Add `pre_market_briefing` template to `trade_manager_session.py`
3. Create `/etc/systemd/system/agent_briefing.service` + `.timer` on EC2
4. Enable: `systemctl enable --now agent_briefing.timer`
5. Add RISK_MODE check to all 12 strategies (one-line sed patch)
