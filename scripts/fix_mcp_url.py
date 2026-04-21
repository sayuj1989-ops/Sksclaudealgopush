"""
fix_mcp_url.py — update the agent's mcp_servers URL from /mcp/ to /mcp
(no trailing slash) to match the vault credential's scoped URL. This fixes
a 307 redirect loop that was causing MCP connection failures.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "dhan_cloud_strategies" / "trade_manager_agent_config.json"
NEW_URL = "https://from-wifi-nephew.ngrok-free.dev/mcp"  # NO trailing slash

if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY not set")

import anthropic
client = anthropic.Anthropic()

cfg = json.loads(CONFIG_PATH.read_text())
agent_id = cfg["agent_id"]
version  = cfg["agent_version"]

# Retrieve current config, rewrite mcp_servers + keep tools
agent = client.beta.agents.retrieve(agent_id)
tools = [t.model_dump() if hasattr(t, "model_dump") else dict(t)
         for t in (agent.tools or [])]

new_mcp_servers = [
    {"type": "url", "name": "sksoo_trade_manager", "url": NEW_URL}
]

print(f"Updating agent {agent_id} v{version} → ?")
print(f"  new mcp URL: {NEW_URL}")
print(f"  tools preserved: {len(tools)}")

res = client.beta.agents.update(
    agent_id,
    version=version,
    mcp_servers=new_mcp_servers,
    tools=tools,
)
new_version = res.version
print(f"  ✓ updated: v{version} → v{new_version}")

cfg["agent_version"] = new_version
cfg["mcp_server_url"] = NEW_URL
CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
print(f"  config saved: {CONFIG_PATH.name}")
