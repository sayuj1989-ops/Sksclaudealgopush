#!/usr/bin/env bash
# Rotate the MCP bearer token end-to-end, via AWS SSM (no SSH).
#
# What it does:
#   1. SSM Run Command: generate new 32-byte bearer on EC2 → write to
#      ~ec2-user/sksoopenalgo/.mcp_bearer_token → restart mcp_server.service
#   2. Read new bearer back from SSM command output
#   3. Archive current vault credential → create new one with the rotated bearer
#   4. Verify agent.mcp_url == vault_credential.url
#   5. Live-probe the MCP endpoint with the new bearer to confirm 200
#
# Requires:
#   - aws login session active (aws sts get-caller-identity works)
#   - ANTHROPIC_API_KEY in env (source ~/.zshrc if running in a stale shell)
#   - Instance i-0dc184f6e0d61e1cc registered with SSM (PingStatus Online)
#
# Usage:
#   ~/sksoopenalgo/scripts/rotate_mcp_bearer_ssm.sh

set -euo pipefail

INSTANCE="${INSTANCE:-i-0dc184f6e0d61e1cc}"
REGION="${REGION:-ap-south-1}"
VAULT_ID="${VAULT_ID:-vlt_011Ca4F7NbbaFTFZTuhrozuL}"
AGENT_ID="${AGENT_ID:-agent_011Ca3y5nKCbwCWLFEwssJUw}"
MCP_URL="${MCP_URL:-https://from-wifi-nephew.ngrok-free.dev/mcp}"

# --- preflight ---------------------------------------------------------------
: "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY not set. Run: source ~/.zshrc}"
aws sts get-caller-identity --query Arn --output text >/dev/null 2>&1 || {
  echo "✗ AWS session expired. Run: aws login" >&2
  exit 1
}

echo "=== 1. Rotating bearer on EC2 via SSM ==="
CMD_ID=$(aws ssm send-command --region "$REGION" \
  --instance-ids "$INSTANCE" \
  --document-name "AWS-RunShellScript" \
  --comment "Rotate MCP bearer (rotate_mcp_bearer_ssm.sh)" \
  --parameters 'commands=[
    "set -e",
    "TOKEN_FILE=/home/ec2-user/sksoopenalgo/.mcp_bearer_token",
    "runuser -l ec2-user -c \"openssl rand -hex 32 > $TOKEN_FILE && chmod 600 $TOKEN_FILE\"",
    "systemctl restart mcp_server.service",
    "sleep 3",
    "systemctl is-active mcp_server.service",
    "echo ===BEARER_BEGIN===",
    "cat $TOKEN_FILE",
    "echo ===BEARER_END==="
  ]' \
  --query "Command.CommandId" --output text)

aws ssm wait command-executed --region "$REGION" --command-id "$CMD_ID" --instance-id "$INSTANCE"
OUTPUT=$(aws ssm get-command-invocation --region "$REGION" \
  --command-id "$CMD_ID" --instance-id "$INSTANCE" \
  --query "StandardOutputContent" --output text)

NEW_BEARER=$(echo "$OUTPUT" | awk '/===BEARER_BEGIN===/{f=1;next}/===BEARER_END===/{f=0}f')
if [[ ${#NEW_BEARER} -ne 64 ]]; then
  echo "✗ Unexpected bearer length (${#NEW_BEARER}). Raw output:" >&2
  echo "$OUTPUT" | sed 's/^/    /' >&2
  exit 1
fi
echo "  ✓ new bearer (len 64, prefix ${NEW_BEARER:0:8}...), mcp service active"

echo "=== 2. Pushing new bearer to Anthropic vault ==="
export NEW_BEARER VAULT_ID AGENT_ID MCP_URL
python3 - <<'PYEOF'
import os, anthropic
c = anthropic.Anthropic()
V, URL, NB = os.environ["VAULT_ID"], os.environ["MCP_URL"], os.environ["NEW_BEARER"]
for cr in c.beta.vaults.credentials.list(vault_id=V).data:
    if not cr.archived_at and cr.auth.mcp_server_url == URL:
        print(f"  archiving stale credential: {cr.id}")
        c.beta.vaults.credentials.delete(credential_id=cr.id, vault_id=V)
new_cred = c.beta.vaults.credentials.create(
    vault_id=V,
    display_name="mcp_bearer_ssm_rotated",
    auth={"type": "static_bearer", "mcp_server_url": URL, "token": NB},
)
print(f"  ✓ new credential: {new_cred.id}")
PYEOF

echo "=== 3. Verifying agent + vault alignment ==="
python3 - <<'PYEOF'
import os, sys, anthropic
c = anthropic.Anthropic()
V, A = os.environ["VAULT_ID"], os.environ["AGENT_ID"]
ag = c.beta.agents.retrieve(A)
agent_url = ag.mcp_servers[0].url
live_creds = [x for x in c.beta.vaults.credentials.list(vault_id=V).data if not x.archived_at]
print(f"  Agent v{ag.version}  URL: {agent_url}")
matches = 0
for cr in live_creds:
    m = cr.auth.mcp_server_url == agent_url
    matches += m
    print(f"  Cred  {cr.id}  URL: {cr.auth.mcp_server_url}  match: {m}")
if matches != 1:
    print(f"  ✗ expected exactly 1 matching credential, got {matches}", file=sys.stderr)
    sys.exit(1)
PYEOF

echo "=== 4. Live MCP probe with new bearer ==="
HTTP=$(curl -sS -o /dev/null -w "%{http_code}" \
  "$MCP_URL" \
  -H "Authorization: Bearer $NEW_BEARER" \
  -H "Accept: application/json, text/event-stream" \
  -H "Content-Type: application/json" \
  -X POST -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"rotate","version":"1"}}}')
if [[ "$HTTP" == "200" ]]; then
  echo "  ✓ MCP returned HTTP 200 with new bearer"
else
  echo "  ✗ MCP returned HTTP $HTTP — rotation broke something" >&2
  exit 1
fi

echo
echo "✅ Rotation complete. Agent v$(python3 -c "import anthropic,os;print(anthropic.Anthropic().beta.agents.retrieve(os.environ['AGENT_ID']).version)")"
