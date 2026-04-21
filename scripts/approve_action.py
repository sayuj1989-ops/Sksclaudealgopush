"""
approve_action.py — Local CLI for signing agent approval tokens.

The Claude Managed Agent cannot execute WRITE_LIVE tools (promote_to_live,
cancel_all_positions, clear_kill_switch) without a fresh, human-signed
HMAC token. This script:

    1. Fetches pending approvals from the EC2 server (via SSH)
    2. Shows the agent's reasoning for each
    3. On your approval, signs an HMAC token and prints it
    4. You paste the token into the agent session so the agent can retry

SECURITY
    - The HMAC secret lives ONLY at ~/sksoopenalgo/.approval_secret on EC2
      (mode 600) AND on your Mac at ~/.sksoo_approval_secret (mode 600).
    - Tokens expire in 15 min + are single-use (server deletes the pending
      request on first successful verify).
    - If the secret is leaked, regenerate on both ends; all outstanding
      tokens become invalid immediately.

USAGE
    # List pending approvals
    ./approve_action.py --list

    # Approve a specific action by ID
    ./approve_action.py --id abc123XYZ

    # Approve + copy token to clipboard (macOS pbcopy)
    ./approve_action.py --id abc123XYZ --copy

    # Clear KILL_SWITCH (emergency recovery)
    ./approve_action.py --clear-kill-switch --reason "human investigated; cause was X"

    # Regenerate HMAC secret on both Mac and EC2 (revokes all outstanding tokens)
    ./approve_action.py --rotate-secret
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
LOCAL_SECRET = Path.home() / ".sksoo_approval_secret"

# Set via env or defaults
EC2_HOST = os.environ.get("SKSOO_EC2_HOST", "13.206.130.193")
EC2_USER = os.environ.get("SKSOO_EC2_USER", "ec2-user")
SSH_KEY  = os.environ.get("SKSOO_SSH_KEY",
                          str(Path.home() / ".ssh" / "openalgo-ec2-20260402-215320.pem"))

SSH = ["ssh", "-n", "-i", SSH_KEY, f"{EC2_USER}@{EC2_HOST}"]


def _ensure_local_secret() -> bytes:
    if not LOCAL_SECRET.exists():
        sys.exit(
            f"\nERROR: {LOCAL_SECRET} missing.\n"
            "Run `./approve_action.py --rotate-secret` first (generates + syncs to EC2).\n"
        )
    raw = LOCAL_SECRET.read_bytes()
    if len(raw) != 32:
        sys.exit(f"ERROR: {LOCAL_SECRET} has wrong length {len(raw)}; expected 32.")
    return raw


def cmd_list() -> None:
    r = subprocess.run(
        SSH + ["cat ~/sksoopenalgo/approvals.pending.json 2>/dev/null || echo '[]'"],
        capture_output=True, text=True, timeout=10
    )
    try:
        queue = json.loads(r.stdout.strip())
    except Exception:
        print(f"ERROR parsing pending queue:\n{r.stdout}\n{r.stderr}")
        sys.exit(1)
    if not queue:
        print("No pending approvals.")
        return
    print(f"\nPending approvals ({len(queue)}):\n")
    for q in queue:
        print(f"  ID: {q['action_id']}")
        print(f"    Action:      {q['action']}")
        print(f"    Reasoning:   {q.get('reasoning', '')[:200]}")
        print(f"    Params:      {json.dumps(q.get('params', {}))[:200]}")
        print(f"    Requested:   {q.get('requested_at')}")
        print()


def cmd_approve(action_id: str, copy_to_clipboard: bool = False) -> None:
    # Fetch full request from box to show what we're signing
    r = subprocess.run(
        SSH + ["cat ~/sksoopenalgo/approvals.pending.json 2>/dev/null || echo '[]'"],
        capture_output=True, text=True, timeout=10
    )
    queue = json.loads(r.stdout.strip())
    req = next((q for q in queue if q["action_id"] == action_id), None)
    if not req:
        sys.exit(f"No pending approval with id {action_id}")

    print("\n" + "=" * 70)
    print(f"APPROVAL REQUEST — ID {action_id}")
    print("=" * 70)
    print(f"  Action:    {req['action']}")
    print(f"  Reasoning: {req.get('reasoning', '')}")
    print(f"  Params:    {json.dumps(req.get('params', {}), indent=2)}")
    print(f"  Requested: {req.get('requested_at')}")
    print("=" * 70)
    ans = input("\n  Sign this approval? [y/N]: ").strip().lower()
    if ans != "y":
        print("Aborted. No token generated.")
        return

    secret = _ensure_local_secret()
    issued_at = int(time.time())
    sig = hmac.new(
        secret, f"{action_id}|{issued_at}".encode(), hashlib.sha256
    ).hexdigest()
    token = f"{sig}.{issued_at}"

    print("\n" + "=" * 70)
    print("APPROVAL TOKEN (valid 15 min, single-use):")
    print("=" * 70)
    print(f"\n  action_id      = {action_id}")
    print(f"  approval_token = {token}")
    print("\nPaste both into the agent session, e.g.:")
    print(f'  "Retry promote_to_live with action_id={action_id}, approval_token={token}"')
    print("=" * 70 + "\n")

    if copy_to_clipboard and sys.platform == "darwin":
        try:
            subprocess.run(["pbcopy"], input=token.encode(), check=True)
            print("(token copied to clipboard)")
        except Exception:
            pass


def cmd_rotate_secret() -> None:
    """Generate a new 32-byte HMAC secret locally, push to EC2."""
    new_secret = secrets.token_bytes(32)
    LOCAL_SECRET.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_SECRET.write_bytes(new_secret)
    os.chmod(LOCAL_SECRET, 0o600)
    print(f"Wrote local secret to {LOCAL_SECRET}")

    # Push to EC2
    b64 = __import__("base64").b64encode(new_secret).decode()
    r = subprocess.run(
        SSH + [
            f"mkdir -p ~/sksoopenalgo && "
            f"echo -n '{b64}' | base64 -d > ~/sksoopenalgo/.approval_secret && "
            f"chmod 600 ~/sksoopenalgo/.approval_secret && "
            f"echo 'EC2 secret updated'"
        ],
        capture_output=True, text=True, timeout=10
    )
    if r.returncode == 0:
        print(f"EC2 side: {r.stdout.strip()}")
        print("\nAll outstanding tokens are now invalid. Agent must request fresh approvals.")
    else:
        print(f"EC2 update FAILED: {r.stderr}")


def cmd_clear_kill_switch(reason: str) -> None:
    """Generate a signed token specifically for clear_kill_switch."""
    if not reason or len(reason) < 10:
        sys.exit("ERROR: --reason must be at least 10 characters explaining why.")

    # Kill-switch clearance uses a synthetic action_id (human-initiated, not from agent)
    action_id = f"manual_clear_{int(time.time())}"

    # Write a pending approval matching the action so the server's single-use
    # consumption works the same way. Push it to the box first.
    entry = {
        "action_id": action_id,
        "action": "clear_kill_switch",
        "reasoning": f"Manual clearance: {reason}",
        "params": {"reason": reason},
        "requested_at": datetime.now(tz=IST).isoformat(timespec="seconds"),
        "status": "pending",
    }
    r = subprocess.run(
        SSH + [
            f"python3 -c \"import json; from pathlib import Path; "
            f"p = Path.home() / 'sksoopenalgo' / 'approvals.pending.json'; "
            f"q = json.loads(p.read_text()) if p.exists() else []; "
            f"q.append({json.dumps(entry)}); "
            f"p.write_text(json.dumps(q, indent=2))\""
        ],
        capture_output=True, text=True, timeout=10
    )
    if r.returncode != 0:
        sys.exit(f"Failed to queue kill-switch clearance: {r.stderr}")

    # Now sign it locally
    secret = _ensure_local_secret()
    issued_at = int(time.time())
    sig = hmac.new(
        secret, f"{action_id}|{issued_at}".encode(), hashlib.sha256
    ).hexdigest()
    token = f"{sig}.{issued_at}"

    print("\n" + "=" * 70)
    print("KILL SWITCH CLEARANCE TOKEN (valid 15 min):")
    print("=" * 70)
    print(f"  action_id      = {action_id}")
    print(f"  approval_token = {token}")
    print(f"  reason         = {reason}")
    print("\nSend this to the agent so it can call:")
    print(f'  clear_kill_switch(action_id="{action_id}",')
    print(f'                    approval_token="{token}",')
    print(f'                    reason="{reason}")')
    print("=" * 70 + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="List pending approvals")
    ap.add_argument("--id", help="Action ID to approve")
    ap.add_argument("--copy", action="store_true",
                    help="Copy the signed token to clipboard (macOS)")
    ap.add_argument("--rotate-secret", action="store_true",
                    help="Rotate HMAC secret on both Mac + EC2")
    ap.add_argument("--clear-kill-switch", action="store_true",
                    help="Emergency: sign a clear_kill_switch approval")
    ap.add_argument("--reason", help="Reason required for --clear-kill-switch")
    args = ap.parse_args()

    if args.rotate_secret:
        cmd_rotate_secret()
    elif args.clear_kill_switch:
        cmd_clear_kill_switch(args.reason or "")
    elif args.id:
        cmd_approve(args.id, copy_to_clipboard=args.copy)
    elif args.list:
        cmd_list()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
