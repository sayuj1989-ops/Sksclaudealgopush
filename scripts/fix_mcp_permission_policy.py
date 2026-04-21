"""
fix_mcp_permission_policy.py — Set the MCP toolset's permission_policy to
`always_allow` so the agent can call tools without per-call user approval.
(We already have bearer auth + our own approval-token flow for write-live tools.)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "dhan_cloud_strategies" / "trade_manager_agent_config.json"

if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY not set")

import anthropic
client = anthropic.Anthropic()

cfg = json.loads(CONFIG_PATH.read_text())
agent_id = cfg["agent_id"]
version  = cfg["agent_version"]

agent = client.beta.agents.retrieve(agent_id)
tools = [t.model_dump() if hasattr(t, "model_dump") else dict(t)
         for t in (agent.tools or [])]

# Find the mcp_toolset entry and set default_config.permission_policy: always_allow
# (docs pattern: default_config nests permission_policy inside it, per
# the agent_toolset_20260401 examples)
changed = False
for t in tools:
    if t.get("type") == "mcp_toolset":
        # Clean up the bad attempt from the previous run
        t.pop("permission_policy", None)
        if t.get("default_config", {}).get("permission_policy", {}).get("type") != "always_allow":
            t.setdefault("default_config", {})
            t["default_config"]["permission_policy"] = {"type": "always_allow"}
            changed = True
            print(f"  patched mcp_toolset for {t.get('mcp_server_name')}")
            print(f"    payload: {json.dumps(t)[:200]}")

if not changed:
    print("  (no mcp_toolset found or already always_allow — nothing to do)")
    sys.exit(0)

print(f"Updating agent v{version} with always_allow policy...")
res = client.beta.agents.update(
    agent_id,
    version=version,
    tools=tools,
)
new_version = res.version
print(f"  ✓ agent v{version} → v{new_version}")

cfg["agent_version"] = new_version
CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
print("  config saved")
