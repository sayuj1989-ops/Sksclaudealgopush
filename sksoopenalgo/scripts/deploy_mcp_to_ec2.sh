#!/usr/bin/env bash
# deploy_mcp_to_ec2.sh — Install MCP server + drawdown monitor + Cloudflare
# tunnel on the EC2 box. Makes the agent's write interface available to
# Anthropic's managed agents over HTTPS via a *.trycloudflare.com URL.
#
# PREREQUISITE: ./deploy_to_ec2.sh must have run successfully first (venv +
# .dhan.env must exist on the box).
#
# USAGE
#   ./scripts/deploy_mcp_to_ec2.sh \
#       --host 13.206.130.193 \
#       --key ~/.ssh/openalgo-ec2-20260402-215320.pem \
#       --ntfy-topic sksoo-alerts-xyz123 \
#       [--cloudflare-token $CF_TUNNEL_TOKEN]
#
# If --cloudflare-token is omitted, the script will run `cloudflared tunnel`
# in quick-tunnel mode (*.trycloudflare.com — URL changes on each restart).
# For a stable URL, create a named tunnel and pass its token.

set -euo pipefail

HOST=""; KEY=""; NTFY=""; CF_TOKEN=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --host)              HOST="$2"; shift 2 ;;
    --key)               KEY="$2"; shift 2 ;;
    --ntfy-topic)        NTFY="$2"; shift 2 ;;
    --cloudflare-token)  CF_TOKEN="$2"; shift 2 ;;
    *) echo "unknown flag: $1" >&2; exit 2 ;;
  esac
done
[[ -z "$HOST" || -z "$KEY" ]] && {
  echo "usage: $0 --host <elastic-ip> --key <pem> [--ntfy-topic X] [--cloudflare-token X]" >&2
  exit 2
}

SSH="ssh -n -i $KEY -o StrictHostKeyChecking=accept-new ec2-user@${HOST}"
RSYNC="rsync -avz -e \"ssh -i $KEY -o StrictHostKeyChecking=accept-new\""
say() { printf "\n\033[1;36m==> %s\033[0m\n" "$*"; }

# ── 1. Pre-flight ──────────────────────────────────────────────────────────
say "Pre-flight: verifying box is on whitelisted static IP"
remote_ip=$($SSH 'curl -s --max-time 5 https://ifconfig.me')
[[ "$remote_ip" == "$HOST" ]] || {
  echo "ERROR: box reports IP $remote_ip, expected $HOST"; exit 3; }
echo "  ✓ $remote_ip matches deploy target"

# ── 2. Rsync MCP server + dd_monitor + collector code ──────────────────────
say "Rsyncing mcp_server/, dd_monitor/, live_state/, approve_action.py"
# macOS ships an old rsync without --mkpath; ensure remote dirs exist first
$SSH 'mkdir -p ~/sksoopenalgo/scripts/mcp_server \
                ~/sksoopenalgo/scripts/dd_monitor \
                ~/sksoopenalgo/scripts/live_state'
eval "$RSYNC \
    '$HOME/sksoopenalgo/scripts/mcp_server/' ec2-user@${HOST}:~/sksoopenalgo/scripts/mcp_server/"
eval "$RSYNC \
    '$HOME/sksoopenalgo/scripts/dd_monitor/' ec2-user@${HOST}:~/sksoopenalgo/scripts/dd_monitor/"
eval "$RSYNC \
    '$HOME/sksoopenalgo/scripts/live_state/' ec2-user@${HOST}:~/sksoopenalgo/scripts/live_state/"

# ── 3. Python deps for MCP ─────────────────────────────────────────────────
say "Installing MCP + Dhan v2.2 deps into the venv"
$SSH 'cd ~/sksoopenalgo && venv/bin/pip install --quiet --upgrade mcp httpx requests dhanhq==2.2.0'

# ── 4. ntfy topic config ───────────────────────────────────────────────────
if [[ -n "$NTFY" ]]; then
  say "Writing ntfy topic to ~/.ntfy_topic on box"
  $SSH "echo '$NTFY' > ~/.ntfy_topic && chmod 600 ~/.ntfy_topic"
fi

# ── 5. Approval HMAC secret (generate on Mac, push to both sides) ──────────
say "Ensuring HMAC approval secret exists on both Mac and EC2"
if [[ ! -f "$HOME/.sksoo_approval_secret" ]]; then
  python3 -c "import secrets, os; from pathlib import Path; \
p = Path.home() / '.sksoo_approval_secret'; \
p.write_bytes(secrets.token_bytes(32)); os.chmod(p, 0o600); \
print('generated local secret')"
fi
B64=$(python3 -c "import base64, pathlib; \
print(base64.b64encode(pathlib.Path.home().joinpath('.sksoo_approval_secret').read_bytes()).decode())")
$SSH "mkdir -p ~/sksoopenalgo && \
      echo -n '$B64' | base64 -d > ~/sksoopenalgo/.approval_secret && \
      chmod 600 ~/sksoopenalgo/.approval_secret && echo '  ✓ EC2 secret installed'"

# ── 6. MCP server bearer token (for agent → server auth) ──────────────────
say "Generating MCP bearer token (agent will carry this in Authorization header)"
BEARER=$(python3 -c "import secrets; print(secrets.token_urlsafe(48))")
$SSH "echo -n '$BEARER' > ~/sksoopenalgo/.mcp_bearer_token && \
      chmod 600 ~/sksoopenalgo/.mcp_bearer_token"
echo "  Bearer token (save this — you'll add to Anthropic vault):"
echo "    $BEARER"

# ── 7. systemd units: mcp_server + dd_monitor ──────────────────────────────
say "Installing systemd units"

$SSH "sudo tee /etc/systemd/system/mcp_server.service >/dev/null <<'UNIT'
[Unit]
Description=sksoopenalgo MCP server (agent write interface)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ec2-user
WorkingDirectory=/home/ec2-user/sksoopenalgo
EnvironmentFile=/home/ec2-user/.dhan.env
Environment=PYTHONPATH=/home/ec2-user/sksoopenalgo
ExecStart=/home/ec2-user/sksoopenalgo/venv/bin/python3 \
          /home/ec2-user/sksoopenalgo/scripts/mcp_server/server.py \
          --transport=streamable-http --host=127.0.0.1 --port=8765
Restart=on-failure
RestartSec=5s
StandardOutput=append:/home/ec2-user/sksoopenalgo/logs/mcp_server.log
StandardError=append:/home/ec2-user/sksoopenalgo/logs/mcp_server.log

[Install]
WantedBy=multi-user.target
UNIT"

# Install dd_monitor systemd pair (already in ~/sksoopenalgo/scripts/dd_monitor/
# from the rsync above — move into place with sudo)
$SSH 'sudo cp ~/sksoopenalgo/scripts/dd_monitor/dd_monitor.service \
             /etc/systemd/system/dd_monitor.service && \
      sudo cp ~/sksoopenalgo/scripts/dd_monitor/dd_monitor.timer \
             /etc/systemd/system/dd_monitor.timer'

$SSH 'sudo systemctl daemon-reload && \
      sudo systemctl enable --now mcp_server.service && \
      sudo systemctl enable --now dd_monitor.timer'

# ── 8. Cloudflared install + tunnel ────────────────────────────────────────
say "Installing cloudflared (for secure public URL without opening EC2 ports)"
$SSH 'if ! command -v cloudflared >/dev/null; then \
        curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
          -o /tmp/cloudflared && \
        sudo mv /tmp/cloudflared /usr/local/bin/cloudflared && \
        sudo chmod +x /usr/local/bin/cloudflared; \
      fi && cloudflared --version'

if [[ -n "$CF_TOKEN" ]]; then
  say "Setting up NAMED Cloudflare tunnel (stable URL)"
  $SSH "sudo tee /etc/systemd/system/cloudflared.service >/dev/null <<'UNIT'
[Unit]
Description=Cloudflare tunnel for sksoopenalgo MCP
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=/usr/local/bin/cloudflared tunnel --no-autoupdate run --token $CF_TOKEN
Restart=on-failure

[Install]
WantedBy=multi-user.target
UNIT"
  $SSH 'sudo systemctl daemon-reload && sudo systemctl enable --now cloudflared.service'
  echo "  ✓ Named tunnel started. URL: whatever you configured in Cloudflare Dashboard."
else
  say "Starting QUICK tunnel (ephemeral *.trycloudflare.com URL)"
  $SSH "sudo tee /etc/systemd/system/cloudflared.service >/dev/null <<'UNIT'
[Unit]
Description=Cloudflare quick-tunnel for sksoopenalgo MCP
After=network-online.target mcp_server.service
Wants=network-online.target

[Service]
Type=simple
ExecStart=/usr/local/bin/cloudflared tunnel --url http://localhost:8765 --no-autoupdate
Restart=on-failure
StandardOutput=append:/home/ec2-user/sksoopenalgo/logs/cloudflared.log
StandardError=append:/home/ec2-user/sksoopenalgo/logs/cloudflared.log

[Install]
WantedBy=multi-user.target
UNIT"
  $SSH 'sudo systemctl daemon-reload && sudo systemctl enable --now cloudflared.service'
  sleep 4
  echo
  echo "  ✓ Quick tunnel running. URL printed below (will be *.trycloudflare.com):"
  echo
  $SSH 'grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" ~/sksoopenalgo/logs/cloudflared.log | tail -1'
  echo
  echo "  NOTE: This URL changes every time cloudflared restarts."
  echo "  For production, create a named tunnel at https://dash.cloudflare.com"
  echo "  (Zero Trust → Access → Tunnels) and rerun this script with --cloudflare-token."
fi

# ── 9. Smoke test the MCP ──────────────────────────────────────────────────
say "Smoke test: MCP server status + DD monitor + tail logs"
$SSH 'systemctl is-active mcp_server.service; \
      systemctl is-active dd_monitor.timer; \
      systemctl is-active cloudflared.service'
$SSH 'tail -n 10 ~/sksoopenalgo/logs/mcp_server.log 2>/dev/null || echo "(no MCP log yet)"'

say "Done."
cat <<EOM

NEXT STEPS:

1. Your MCP bearer token (for agent config):
       $BEARER

2. Cloudflare tunnel URL: see output from step 8 above.

3. Create an Anthropic Managed Agents vault containing this bearer token,
   then update the agent's mcp_servers config to point at the tunnel URL.
   (I'll add this to trade_manager_setup.py v5 prompt push.)

4. ntfy.sh: you set topic to "$NTFY". Open this in browser OR install
   ntfy mobile app + subscribe to:
       https://ntfy.sh/$NTFY

5. On your Mac, test the approval CLI:
       cd ~/sksoopenalgo
       ./scripts/approve_action.py --list
       (should say "No pending approvals" if MCP server is running cleanly)

6. Follow-up: set SSH ControlMaster in ~/.ssh/config to speed up
   multiple rapid ssh calls from the approval CLI.
EOM
