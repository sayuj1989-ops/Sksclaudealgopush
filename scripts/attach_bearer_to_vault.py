"""
attach_bearer_to_vault.py — Attach the MCP bearer to the vault using the
`static_bearer` auth type (discovered via 400-error message in the previous run).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

VAULT_ID = "vlt_011Ca4F7NbbaFTFZTuhrozuL"
BEARER   = "StDMsT6xBOXX4OG8MzQDsRG1_HMY0K2uW-tGtD9A_1iK6izeNFRaZtcrfr5SseSC"

if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY not set")

import anthropic
client = anthropic.Anthropic()

MCP_URL = "https://from-wifi-nephew.ngrok-free.dev/mcp/"

# static_bearer is scoped to a specific MCP server URL
shapes = [
    {"type": "static_bearer", "token": BEARER, "mcp_server_url": MCP_URL},
]

for i, auth in enumerate(shapes, 1):
    red = {**auth}
    for k in ("token", "bearer_token", "value"):
        if k in red:
            red[k] = "<BEARER>"
    print(f"attempt {i}: auth={red}")
    try:
        res = client.beta.vaults.credentials.create(
            vault_id=VAULT_ID,
            display_name="mcp_bearer",
            auth=auth,
        )
        print(f"✓ SUCCESS — credential id: {res.id}")
        print(f"  full: {json.dumps(res.model_dump() if hasattr(res,'model_dump') else dict(res), default=str)[:500]}")
        sys.exit(0)
    except Exception as exc:
        msg = str(exc)
        print(f"  failed: {msg[:300]}")
        # Parse the 400 error body for hints about required fields
        if "Failed to parse" in msg:
            print()

sys.exit("all static_bearer shapes failed; review the last error for required fields")
