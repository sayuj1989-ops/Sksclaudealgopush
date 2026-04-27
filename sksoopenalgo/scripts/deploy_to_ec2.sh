#!/usr/bin/env bash
# deploy_to_ec2.sh — one-shot deploy of sksoopenalgo strategy stack to an
# Amazon Linux 2023 EC2 box with a registered static Elastic IP.
#
# Idempotent: run repeatedly to sync new strategy pushes. Timers are rewritten,
# deps re-installed only if missing, credentials NEVER uploaded (you must place
# ~/.dhan.env on the box manually once).
#
# USAGE
#   ./scripts/deploy_to_ec2.sh \
#       --host 13.206.130.193 \
#       --key ~/.ssh/openalgo-ec2-20260402-215320.pem
#
# FLAGS
#   --host   Elastic IP (required) — the SEBI-whitelisted static IP
#   --key    Path to the SSH private key (required)
#   --user   SSH user (default: ec2-user for Amazon Linux 2023)
#   --dry    Print actions without executing (useful first run)
#   --paper  Force PAPER_TRADE=1 on every strategy (default ON for safety).
#            Pass --live only after you've verified 30 paper sessions.
#   --live   Enable live trading (clears PAPER_TRADE override)
#   --sync-dhan-ip
#            Set/modify Dhan static IP to --host after verifying EC2 egress.
#            Omit this for verification-only deploys.
#   --ip-flag PRIMARY|SECONDARY
#            Which Dhan static IP slot to manage (default PRIMARY).

set -euo pipefail

HOST=""
KEY=""
USER_="ec2-user"
DRY=0
PAPER=1
SYNC_DHAN_IP=0
IP_FLAG="PRIMARY"

while [[ $# -gt 0 ]]; do
  case $1 in
    --host)  HOST="$2";  shift 2 ;;
    --key)   KEY="$2";   shift 2 ;;
    --user)  USER_="$2"; shift 2 ;;
    --dry)   DRY=1;      shift ;;
    --paper) PAPER=1;    shift ;;
    --live)  PAPER=0;    shift ;;
    --sync-dhan-ip) SYNC_DHAN_IP=1; shift ;;
    --ip-flag) IP_FLAG="$2"; shift 2 ;;
    *) echo "unknown flag: $1" >&2; exit 2 ;;
  esac
done

[[ -z "$HOST" || -z "$KEY" ]] && {
  echo "usage: $0 --host <elastic-ip> --key <ssh-key-path> [--dry] [--live]" >&2
  exit 2
}

SSH="ssh -n -i $KEY -o StrictHostKeyChecking=accept-new ${USER_}@${HOST}"
RSYNC="rsync -avz --delete -e \"ssh -i $KEY -o StrictHostKeyChecking=accept-new\""

# Strategies to deploy. Format: "unit_name|py_file|OnCalendar"
# OnCalendar uses IST (the VM is set to Asia/Kolkata).
#
# Scheduling philosophy:
#   All strategies run every 5 min Mon-Fri. Each strategy has an INTERNAL
#   session-window check (ENTRY_START/ENTRY_END constants) and exits within
#   ~1 second if outside its window. This matches how Dhan Cloud Beta schedules
#   them, and is far more robust than complex OnCalendar ranges (systemd
#   refuses `HH:MM..HH:MM:SS/step` as ambiguous).
#
# JUNIORBEES runs hourly at :20 because that's its explicit schedule; its
# internal check filters to the 10:20-15:15 NSE-session window.
read -r -d '' STRATEGIES <<'EOF' || true
mcx_crude_st|MCX_CRUDE_ST.py|Mon..Fri *:0/5
mcx_natgas_st|MCX_NATGAS_ST.py|Mon..Fri *:0/5
vwap_sbin|VWAP_SBIN.py|Mon..Fri *:0/5
vwap_reliance|VWAP_RELIANCE.py|Mon..Fri *:0/5
vwap_hdfcbank|VWAP_HDFCBANK.py|Mon..Fri *:0/5
eq_04_juniorbees_v8|EQ_04_JUNIORBEES_V8.py|Mon..Fri *:20
mcx_goldm_mtf_v5|MCX_GOLDM_MTF_v5.py|Mon..Fri *:0/5
scalp_futures_bn|scalp_futures_bn_live.py|Mon..Fri *:0/1
scalp_equity_vwap|scalp_equity_vwap_live.py|Mon..Fri *:0/5
EOF

run() {
  if [[ $DRY -eq 1 ]]; then
    echo "[dry] $*"
  else
    eval "$*"
  fi
}

say() { printf "\n\033[1;36m==> %s\033[0m\n" "$*"; }

# ── Pre-flight ─────────────────────────────────────────────────────────────
say "Pre-flight: verify Elastic IP + SSH reachability"
run "$SSH 'echo connected as \$(whoami) on \$(hostname); curl -s https://ifconfig.me'"
[[ $DRY -eq 1 ]] || {
  remote_ip=$($SSH "curl -s https://ifconfig.me")
  if [[ "$remote_ip" != "$HOST" ]]; then
    echo "ERROR: box reports public IP $remote_ip, but deploy target is $HOST" >&2
    echo "Elastic IP not attached? Aborting before any changes." >&2
    exit 3
  fi
  echo "  ✓ box is on $HOST — matches deploy target"
}

# ── Install system deps if missing ─────────────────────────────────────────
say "Installing system deps (dnf, idempotent)"
run "$SSH 'sudo dnf install -q -y python3.11 python3.11-pip python3.11-devel git tmux gcc >/dev/null && \
            sudo timedatectl set-timezone Asia/Kolkata && \
            mkdir -p ~/sksoopenalgo/logs'"

# ── Sync code (strategies + library + session state) ───────────────────────
say "Syncing dhan_cloud_strategies/ + indian_markets_lib.py + SESSION_STATE.md"
SRC="$HOME/sksoopenalgo/dhan_cloud_strategies"
[[ -d "$SRC" ]] || { echo "ERROR: $SRC not found"; exit 4; }

run "$RSYNC \
    --exclude '.venv' --exclude 'venv' --exclude '__pycache__' \
    --exclude 'agent_logs' --exclude '.git' --exclude '*.log' \
    --exclude 'logs/' \
    '$SRC/' ${USER_}@${HOST}:~/sksoopenalgo/"

# Ensure logs/ exists (rsync --exclude means we don't touch it, so create it
# on the box if it's the first deploy or a prior run wiped it).
run "$SSH 'mkdir -p ~/sksoopenalgo/logs'"

# ── Python venv + deps ─────────────────────────────────────────────────────
say "Creating / updating Python venv"
run "$SSH 'cd ~/sksoopenalgo && \
            [ -d venv ] || python3.11 -m venv venv && \
            venv/bin/pip install --quiet --upgrade pip wheel && \
            venv/bin/pip install --quiet dhanhq==2.2.0 requests yfinance pandas numpy'"

# ── Guard: credentials file must exist on box ──────────────────────────────
say "Checking credentials file exists (~/.dhan.env)"
if [[ $DRY -eq 0 ]]; then
  if ! $SSH "test -f ~/.dhan.env && test -r ~/.dhan.env"; then
    cat >&2 <<EOW

ERROR: ~/.dhan.env missing on the box. Create it once manually:

    $SSH
    cat > ~/.dhan.env <<'EOV'
    DHAN_CLIENT_ID=sksoopenalgo
    DHAN_ACCESS_TOKEN=<your-token>
    EOV
    chmod 600 ~/.dhan.env
    exit

Then re-run this script. Credentials are NEVER uploaded by the deploy script.
EOW
    exit 5
  fi
  echo "  ✓ ~/.dhan.env present"
fi

# ── Dhan Static IP verification / optional sync ────────────────────────────
say "Checking Dhan static IP configuration"
if [[ $DRY -eq 0 ]]; then
  IP_CMD="cd ~/sksoopenalgo && set -a && source ~/.dhan.env && set +a && venv/bin/python3 dhan_v22.py --sync-static-ip '$HOST' --ip-flag '$IP_FLAG'"
  if [[ $SYNC_DHAN_IP -eq 1 ]]; then
    $SSH "$IP_CMD --apply"
  else
    if ! $SSH "$IP_CMD"; then
      cat >&2 <<EOW

ERROR: Dhan static IP does not match $HOST in the $IP_FLAG slot.
Re-run with --sync-dhan-ip to set/modify it through Dhan's API after reviewing
the response. Dhan may block modifications for 7 days after an IP change.
EOW
      exit 6
    fi
  fi
else
  echo "[dry] verify Dhan static IP $IP_FLAG equals $HOST"
fi

# ── Write systemd service + timer pairs ────────────────────────────────────
say "Generating systemd units for ${PAPER_MSG:-}(PAPER=$PAPER) strategies"

while IFS='|' read -r unit py cal; do
  [[ -z "$unit" ]] && continue

  SVC=$(cat <<SVC
[Unit]
Description=$py strategy (sksoopenalgo)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=${USER_}
WorkingDirectory=/home/${USER_}/sksoopenalgo
EnvironmentFile=/home/${USER_}/.dhan.env
$( [[ $PAPER -eq 1 ]] && echo "Environment=PAPER_TRADE=1 GOLDM_LIVE=0" )
ExecStart=/home/${USER_}/sksoopenalgo/venv/bin/python3 \
          /home/${USER_}/sksoopenalgo/${py}
StandardOutput=append:/home/${USER_}/sksoopenalgo/logs/${unit}.log
StandardError=append:/home/${USER_}/sksoopenalgo/logs/${unit}.log
TimeoutStartSec=120
SVC
)

  TMR=$(cat <<TMR
[Unit]
Description=Schedule: ${py}
Requires=${unit}.service

[Timer]
OnCalendar=${cal}
Persistent=false
RandomizedDelaySec=10
Unit=${unit}.service

[Install]
WantedBy=timers.target
TMR
)

  run "$SSH \"sudo tee /etc/systemd/system/${unit}.service >/dev/null <<'UNIT'
${SVC}
UNIT\""
  run "$SSH \"sudo tee /etc/systemd/system/${unit}.timer >/dev/null <<'UNIT'
${TMR}
UNIT\""

done <<< "$STRATEGIES"

# ── Enable + start timers ──────────────────────────────────────────────────
say "Reloading systemd and enabling timers"
TIMERS=$(awk -F'|' '{print $1".timer"}' <<< "$STRATEGIES" | tr '\n' ' ')
run "$SSH 'sudo systemctl daemon-reload && \
            sudo systemctl enable $TIMERS && \
            sudo systemctl restart $TIMERS'"

# ── Sync mechanism is this script itself ───────────────────────────────────
# No cron / no git-pull on the box. Every time you want new strategies live,
# re-run this script from your Mac. rsync handles the diff efficiently.

# ── Verify ─────────────────────────────────────────────────────────────────
say "Deployed. Next-fire times:"
run "$SSH 'systemctl list-timers \"*.timer\" --no-pager | head -20'"

say "Smoke test: MCX_GOLDM_MTF_v5 one-shot in PAPER mode"
run "$SSH 'sudo systemctl start mcx_goldm_mtf_v5.service && \
            sleep 3 && \
            tail -n 30 ~/sksoopenalgo/logs/mcx_goldm_mtf_v5.log'"

say "Done. Deployed from your static IP: $HOST"
cat <<EOM

Next steps:
  • Watch live logs:     $SSH 'tail -f ~/sksoopenalgo/logs/mcx_crude_st.log'
  • Disable one:         $SSH 'sudo systemctl disable --now mcx_goldm_mtf_v5.timer'
  • Flip to live:        ./deploy_to_ec2.sh --host $HOST --key $KEY --live
  • Check all timers:    $SSH 'systemctl list-timers'

Every new strategy push: re-run this script. rsync only transfers the diff.
EOM
