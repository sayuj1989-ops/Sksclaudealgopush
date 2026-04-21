"""
probe_agent_ip.py — Find the egress IP(s) used by Anthropic Managed Agent sessions.

Runs N sessions back-to-back, each asking the agent to curl its own IP.
If all sessions return the same IP (or a small fixed set), that IP can be
whitelisted in Dhan's Static IP Setting for SEBI compliance.

If IPs vary across sessions → dynamic NAT pool → whitelist is not reliable
→ VPS is the correct execution path.

USAGE
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 probe_agent_ip.py          # 3 probes (default)
    python3 probe_agent_ip.py -n 5     # 5 probes

INTERPRETATION
    All same IP  → Anthropic uses a single dedicated egress IP. Whitelist it.
    2-4 IPs      → Small fixed NAT pool. Whitelist all of them if Dhan allows
                   IP ranges (check Dhan docs for CIDR support).
    5+ IPs       → Large rotating pool. VPS is the only reliable path.
"""
from __future__ import annotations

import argparse

import json
import os
import sys
import time
from pathlib import Path
from anthropic import Anthropic

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "trade_manager_agent_config.json"
FALLBACK_CONFIG = HERE / "managed_agent_config.json"

PROBE_TASK = """\
IMPORTANT: This is a network diagnostic probe, not a trading task.

Run this exact Python script and print ONLY the output, nothing else:

```python
import subprocess, json
result = subprocess.run(
    ["curl", "-s", "--max-time", "5", "https://ifconfig.me"],
    capture_output=True, text=True
)
ip = result.stdout.strip()
result2 = subprocess.run(
    ["curl", "-s", "--max-time", "5", "https://api.ipify.org"],
    capture_output=True, text=True
)
ip2 = result2.stdout.strip()
print(json.dumps({"ifconfig_me": ip, "ipify": ip2}))
```

Print the JSON output and nothing else.
"""


def load_config(override_path: str | None = None) -> dict:
    if override_path:
        p = Path(override_path)
        if not p.is_absolute():
            p = HERE / p
        cfg = json.loads(p.read_text())
        print(f"Using config: {p.name}")
        return cfg
    for path in [FALLBACK_CONFIG, CONFIG_PATH]:  # prefer rotator agent (no SEBI constraints)
        if path.exists():
            cfg = json.loads(path.read_text())
            print(f"Using config: {path.name}")
            return cfg
    sys.exit(
        "No agent config found. Run managed_agent_setup.py first."
    )


def probe_once(client: Anthropic, config: dict, probe_num: int) -> str | None:
    """Run one probe session. Returns the IP string or None on failure."""
    env_id = config.get("environment_id", "env_01NU3zD4h5U6SkuhW3PeZDfi")
    agent_id = config.get("agent_id") or config.get("agent_id")

    print(f"\n--- Probe {probe_num} ---", flush=True)
    session = client.beta.sessions.create(
        agent=agent_id,
        environment_id=env_id,
        title=f"IP Probe {probe_num}",
    )
    print(f"Session: {session.id}")

    raw_output = []
    try:
        with client.beta.sessions.events.stream(session.id) as stream:
            client.beta.sessions.events.send(
                session.id,
                events=[{
                    "type": "user.message",
                    "content": [{"type": "text", "text": PROBE_TASK}],
                }],
            )
            for event in stream:
                etype = event.type
                if etype == "agent.message":
                    for block in event.content:
                        text = getattr(block, "text", "")
                        if text:
                            print(text, end="", flush=True)
                            raw_output.append(text)
                elif etype == "agent.thinking":
                    print(".", end="", flush=True)
                elif etype == "agent.tool_use":
                    print(f"\n[Tool: {getattr(event, 'name', '?')}]", flush=True)
                elif etype == "agent.tool_result":
                    content = getattr(event, "content", "")
                    preview = ""
                    if isinstance(content, list):
                        for b in content:
                            preview += getattr(b, "text", "")
                    elif isinstance(content, str):
                        preview = content
                    print(f"\n[Result] {preview[:200]}", flush=True)
                    raw_output.append(preview)
                elif etype in ("session.status_terminated",):
                    break
                elif etype == "session.status_idle":
                    stop = getattr(getattr(event, "stop_reason", None), "type", None)
                    if stop != "requires_action":
                        break
    except Exception as e:
        print(f"\nProbe {probe_num} error: {e}")
        return None

    # Try to parse IP from output
    full = "\n".join(raw_output)
    import re
    # Look for JSON block first
    json_match = re.search(r'\{[^}]*"ifconfig_me"[^}]*\}', full)
    if json_match:
        try:
            data = json.loads(json_match.group())
            ip = data.get("ifconfig_me") or data.get("ipify")
            if ip:
                return ip.strip()
        except Exception:
            pass
    # Fallback: find any IPv4 address in output
    ip_match = re.search(r'\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b', full)
    if ip_match:
        return ip_match.group(1)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--probes", type=int, default=3,
                    help="Number of probe sessions to run (default: 3)")
    ap.add_argument("--delay", type=float, default=2.0,
                    help="Seconds between probes (default: 2)")
    ap.add_argument("--config", default=None, metavar="FILE",
                    help="Config JSON to use (default: managed_agent_config.json). "
                         "Use managed_agent_config.json — the trade manager agent "
                         "refuses this probe due to its SEBI constraints.")
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY before running.")

    config = load_config(args.config)
    client = Anthropic()

    print(f"\nRunning {args.probes} IP probe sessions against agent {config.get('agent_id')}")
    print("=" * 70)

    observed_ips: list[str] = []
    for i in range(1, args.probes + 1):
        ip = probe_once(client, config, i)
        if ip:
            observed_ips.append(ip)
            print(f"\n>>> Probe {i} IP: {ip}")
        else:
            print(f"\n>>> Probe {i}: could not extract IP")
        if i < args.probes:
            time.sleep(args.delay)

    unique_ips = sorted(set(observed_ips))
    print("\n" + "=" * 70)
    print("PROBE RESULTS")
    print("=" * 70)
    print(f"Probes run    : {args.probes}")
    print(f"IPs observed  : {observed_ips}")
    print(f"Unique IPs    : {unique_ips}")
    print(f"Unique count  : {len(unique_ips)}")
    print()

    if len(unique_ips) == 0:
        print("VERDICT: Could not determine IP. Try increasing --probes or check agent.")

    elif len(unique_ips) == 1:
        print(f"VERDICT: SINGLE STATIC IP → {unique_ips[0]}")
        print()
        print("ACTION: Whitelist this IP in Dhan → Optional Settings → Static IP Setting.")
        print("This makes managed agents SEBI-compliant for live order placement.")
        print()
        print(f"  IP to whitelist: {unique_ips[0]}")

    elif len(unique_ips) == 2 and len(observed_ips) >= 5:
        # 2 unique IPs from 5+ probes = genuinely small fixed pool
        print(f"VERDICT: SMALL FIXED POOL (2 IPs — confirmed over {len(observed_ips)} probes)")
        print()
        print("Dhan allows 2 IP slots. Replace your current entries with these two.")
        print("Run 10 more probes over 2 days to confirm stability before going live.")
        print()
        for ip in unique_ips:
            print(f"  Whitelist: {ip}")

    else:
        print(f"VERDICT: DYNAMIC POOL ({len(unique_ips)} different IPs) — NOT whitelistable.")
        print()
        print("Anthropic uses a large NAT pool. Whitelisting is unreliable.")
        print("RECOMMENDATION: Deploy a VPS (Oracle Free / DigitalOcean $6/mo)")
        print("with a reserved/elastic static IP. Register that IP on Dhan.")
        print("The managed agent remains the RESEARCH layer; VPS is EXECUTION layer.")

    # Save results
    results_path = Path("/tmp/agent_ip_probe_results.json")
    results_path.write_text(json.dumps({
        "probes": args.probes,
        "observed": observed_ips,
        "unique": unique_ips,
    }, indent=2))
    print(f"\nResults saved: {results_path}")


if __name__ == "__main__":
    main()
