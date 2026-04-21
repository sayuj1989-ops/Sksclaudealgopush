"""
wire_mcp_to_agent.py — One-shot: discover vault API → create vault with the
MCP bearer token → update the trade-manager agent with the MCP server config
→ bump to v6.

USAGE
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 scripts/wire_mcp_to_agent.py

    # Dry run (prints what it WOULD do, no changes):
    python3 scripts/wire_mcp_to_agent.py --dry
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CONFIG_PATH = REPO / "dhan_cloud_strategies" / "trade_manager_agent_config.json"

NGROK_URL = "https://from-wifi-nephew.ngrok-free.dev/mcp/"
MCP_SERVER_NAME = "sksoo_trade_manager"
BEARER_TOKEN = "StDMsT6xBOXX4OG8MzQDsRG1_HMY0K2uW-tGtD9A_1iK6izeNFRaZtcrfr5SseSC"


def pick_vault_namespace(client):
    """Anthropic SDKs sometimes nest vaults under different paths. Try a few."""
    candidates = [
        ("client.beta.vaults",           getattr(client.beta, "vaults", None)),
        ("client.beta.agents.vaults",    getattr(getattr(client.beta, "agents", None), "vaults", None)),
        ("client.beta.managed_agents.vaults",
            getattr(getattr(client.beta, "managed_agents", None), "vaults", None)),
    ]
    for name, obj in candidates:
        if obj is not None:
            print(f"  found vault namespace: {name}")
            return name, obj
    print("  ✗ no vault namespace found on client.beta. Available on client.beta:")
    for a in sorted(dir(client.beta)):
        if not a.startswith("_"):
            print(f"      {a}")
    return None, None


def introspect_namespace(obj, name: str, depth: int = 0):
    """Recursive short introspection of an SDK namespace."""
    indent = "  " * (depth + 1)
    attrs = [a for a in dir(obj) if not a.startswith("_")]
    print(f"{indent}{name} attrs: {attrs}")
    # Probe likely sub-namespaces
    for sub in ("credentials", "credential", "secrets", "entries"):
        if sub in attrs:
            child = getattr(obj, sub)
            if hasattr(child, "create"):
                print(f"{indent}  → found sub-namespace `{name}.{sub}` with create()")
                doc = (child.create.__doc__ or "").strip()
                for line in doc.splitlines()[:25]:
                    print(f"{indent}    {line}")


def introspect_create_signature(vault_ns):
    create = getattr(vault_ns, "create", None)
    if create is None:
        return None
    doc = (create.__doc__ or "").strip()
    if doc:
        print("  vaults.create() docstring preview:")
        for line in doc.splitlines()[:25]:
            print(f"    {line}")
    introspect_namespace(vault_ns, "vault_ns")
    return create


def list_existing_vaults(vault_ns):
    try:
        res = vault_ns.list()
        items = getattr(res, "data", None) or list(res)
        return items
    except Exception as exc:
        print(f"  list() failed: {exc}")
        return []


def dump_vault(v):
    """Return dict form of a vault object for logging."""
    if hasattr(v, "model_dump"):
        return v.model_dump()
    if isinstance(v, dict):
        return v
    return {a: getattr(v, a, None) for a in dir(v) if not a.startswith("_")}


def try_create_vault(vault_ns, display_name: str, bearer: str, dry: bool):
    existing = list_existing_vaults(vault_ns)
    for v in existing:
        d = dump_vault(v)
        if d.get("display_name") == display_name or d.get("name") == display_name:
            vid = d.get("id")
            print(f"  vault already exists: {vid}  (name={display_name})")
            # Check if it has a credential already
            creds = d.get("credentials") or d.get("entries") or []
            print(f"    existing credentials: {len(creds)}")
            return vid, True  # True = pre-existing, needs cred attached separately

    if dry:
        print(f"  DRY RUN: would call client.beta.vaults.create(display_name='{display_name}')")
        return "vault_DRY_RUN", False

    try:
        res = vault_ns.create(display_name=display_name)
        vid = res.id if hasattr(res, "id") else res.get("id")
        print(f"  ✓ created empty vault: {vid}")
        print(f"    {json.dumps(dump_vault(res), default=str)[:400]}")
        return vid, False
    except Exception as exc:
        print(f"  ✗ vaults.create failed: {exc}")
        return None, False


def attach_credential(client, vault_id: str, bearer: str, dry: bool):
    """Attach a static Authorization header credential to the vault via
    client.beta.vaults.credentials.create(vault_id, auth=..., display_name=...)."""
    cred_ns = client.beta.vaults.credentials

    # Try a few `auth` shapes — we know the top-level param name is `auth`
    # (from the credentials.create docstring). We don't know the nested shape.
    auth_shapes = [
        {"type": "static_http_header",
         "header_name": "Authorization",
         "header_value": f"Bearer {bearer}"},
        {"type": "http_header",
         "name": "Authorization",
         "value": f"Bearer {bearer}"},
        {"type": "bearer_token", "token": bearer},
        {"type": "static_http_headers",
         "headers": {"Authorization": f"Bearer {bearer}"}},
    ]
    if dry:
        print(f"  DRY: credentials.create(vault_id='{vault_id}', display_name='mcp_bearer',")
        print(f"                          auth=<one of these shapes>)")
        for s in auth_shapes:
            redacted = json.dumps(s).replace(bearer, "<BEARER>")
            print(f"    {redacted[:180]}")
        return "cred_DRY_RUN"

    last_err = None
    for i, auth in enumerate(auth_shapes):
        try:
            redacted = json.dumps(auth).replace(bearer, "<BEARER>")
            print(f"  attempt {i+1}: auth={redacted[:120]}...")
            res = cred_ns.create(
                vault_id=vault_id,
                display_name="mcp_bearer",
                auth=auth,
            )
            cid = getattr(res, "id", None)
            print(f"  ✓ credential attached: {cid}")
            print(f"    {json.dumps(dump_vault(res), default=str)[:300]}")
            return cid
        except Exception as exc:
            last_err = exc
            print(f"    failed: {str(exc)[:200]}")

    print(f"\n  all auth shapes failed. last error: {last_err}")
    print("  Fall back: attach the credential via Anthropic Console UI:")
    print(f"    https://console.anthropic.com → Vaults → {vault_id} → Add credential")
    print(f"    Authorization: Bearer {bearer}")
    return None


def update_agent_with_mcp(client, agent_id: str, agent_version: int,
                          vault_id: str, dry: bool):
    """Add mcp_servers + mcp_toolset tool to the agent. Bumps version."""
    agent = client.beta.agents.retrieve(agent_id)
    # Preserve current tools; append mcp_toolset
    existing_tools = [t.model_dump() if hasattr(t, "model_dump") else dict(t)
                      for t in (agent.tools or [])]
    # Remove any stale sksoo_trade_manager MCP entries from prior attempts
    existing_tools = [t for t in existing_tools
                      if t.get("mcp_server_name") != MCP_SERVER_NAME]
    existing_tools.append({
        "type": "mcp_toolset",
        "mcp_server_name": MCP_SERVER_NAME,
    })

    payload = {
        "version": agent_version,
        "mcp_servers": [
            {
                "type": "url",
                "name": MCP_SERVER_NAME,
                "url": NGROK_URL,
            }
        ],
        "tools": existing_tools,
    }
    print("\nUpdating agent with MCP config:")
    print(f"  agent_id       : {agent_id}")
    print(f"  current version: {agent_version}")
    print(f"  mcp URL        : {NGROK_URL}")
    print(f"  new tools count: {len(existing_tools)}")

    if dry:
        print("  DRY RUN: would call client.beta.agents.update(agent_id, **payload)")
        return None

    try:
        updated = client.beta.agents.update(agent_id, **payload)
        new_version = getattr(updated, "version", "?")
        print(f"  ✓ agent updated: v{agent_version} → v{new_version}")
        return new_version
    except Exception as exc:
        print(f"  ✗ update failed: {exc}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="Show actions without executing.")
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ERROR: ANTHROPIC_API_KEY not set in this shell.")

    import anthropic
    client = anthropic.Anthropic()

    print("STEP 1 — Discovering vault API namespace")
    ns_name, vault_ns = pick_vault_namespace(client)
    if vault_ns is None:
        sys.exit("\nFATAL: Anthropic SDK in this env does not expose a vault namespace.\n"
                 "Check anthropic SDK version and Managed Agents beta access:\n"
                 "  pip show anthropic\n"
                 "You may need to create the vault via the Anthropic Console UI instead.")
    introspect_create_signature(vault_ns)

    print("\nSTEP 2 — Creating (or finding) vault for MCP bearer")
    vault_id, preexisting = try_create_vault(vault_ns,
                                             display_name="sksoo_mcp_bearer",
                                             bearer=BEARER_TOKEN, dry=args.dry)
    if vault_id is None:
        sys.exit("\nFATAL: could not create vault. See errors above.")

    print("\nSTEP 2b — Attaching bearer credential to vault")
    cred_id = attach_credential(client, vault_id, BEARER_TOKEN, dry=args.dry)
    if cred_id is None and not preexisting:
        print("  WARNING: credential attachment failed. The vault exists but has no")
        print("  credential — MCP calls will 401. You may need to attach via the")
        print("  Anthropic Console UI.")

    if not CONFIG_PATH.exists():
        sys.exit(f"\nERROR: agent config not found at {CONFIG_PATH}")
    cfg = json.loads(CONFIG_PATH.read_text())
    agent_id = cfg["agent_id"]
    current_version = cfg["agent_version"]

    print(f"\nSTEP 3 — Updating agent {agent_id} (v{current_version}) with MCP config")
    new_version = update_agent_with_mcp(client, agent_id, current_version, vault_id,
                                        dry=args.dry)

    if new_version is None and args.dry:
        print("\n(dry run complete)")
        return
    if new_version is None:
        sys.exit("\nFATAL: agent update failed.")

    # Persist new state
    cfg["agent_version"] = new_version
    cfg["mcp_vault_id"] = vault_id
    cfg["mcp_server_url"] = NGROK_URL
    cfg["mcp_server_name"] = MCP_SERVER_NAME
    cfg["updated_at"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))

    print(f"\nSTEP 4 — Config persisted to {CONFIG_PATH.name}")
    print(f"  agent_version   : v{new_version}")
    print(f"  mcp_vault_id    : {vault_id}")
    print(f"  mcp_server_url  : {NGROK_URL}")

    print("\n" + "=" * 70)
    print("DONE — Agent is now wired to the MCP server.")
    print("=" * 70)
    print("\nNext:")
    print("  • Update trade_manager_session.py to pass vault_ids on session create")
    print("  • Run a session and watch the agent call MCP tools via:")
    print(f"    ssh ec2-user@13.206.130.193 'tail -f ~/sksoopenalgo/agent_audit.log'")


if __name__ == "__main__":
    main()
