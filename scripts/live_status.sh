#!/usr/bin/env bash
# One-shot live status of the 7-strategy stack via AWS SSM (no SSH).
# Usage:  ~/sksoopenalgo/scripts/live_status.sh

set -euo pipefail
INSTANCE="${INSTANCE:-i-0dc184f6e0d61e1cc}"
REGION="${REGION:-ap-south-1}"

aws sts get-caller-identity --query Arn --output text >/dev/null 2>&1 || {
  echo "✗ AWS session expired. Run: aws login"; exit 1; }

CMD_ID=$(aws ssm send-command --region "$REGION" \
  --instance-ids "$INSTANCE" \
  --document-name "AWS-RunShellScript" \
  --parameters commands='[
    "echo === mode per strategy ===",
    "for u in mcx_crude_st mcx_natgas_st vwap_sbin vwap_reliance vwap_hdfcbank eq_04_juniorbees_v8 mcx_goldm_mtf_v5; do mode=$(systemctl show $u.service -p Environment --value | grep -oE \"PAPER_TRADE=[01]\"); printf \"  %-22s %s\\n\" \"$u\" \"$mode\"; done",
    "echo",
    "echo === last line per strategy log ===",
    "for u in mcx_crude_st mcx_natgas_st vwap_sbin vwap_reliance vwap_hdfcbank eq_04_juniorbees_v8 mcx_goldm_mtf_v5; do line=$(tail -3 /home/ec2-user/sksoopenalgo/logs/$u.log 2>/dev/null | tail -1); printf \"  %-22s %s\\n\" \"$u\" \"$line\"; done",
    "echo",
    "echo === any order/fill lines in last 30 min? ===",
    "find /home/ec2-user/sksoopenalgo/logs -name \"*.log\" -mmin -30 -exec grep -HE \"ORDER|PLACED|FILLED|Filled|BUY|SELL|entry|exit\" {} \\; 2>/dev/null | grep -vE \"no new entries|Outside entry\" | tail -20 || echo \"  no orders or signals yet\"",
    "echo",
    "echo === DD state ===",
    "/usr/bin/python3 /home/ec2-user/sksoopenalgo/scripts/dd_summary.py 2>/dev/null || echo \"  pnl_history.json unreadable\"",
    "echo",
    "echo === kill switch ===",
    "ls /home/ec2-user/sksoopenalgo/KILL_SWITCH 2>/dev/null && echo \"  ⚠️  KILL_SWITCH ACTIVE\" || echo \"  clear\"",
    "echo",
    "echo === next 8 timer firings ===",
    "systemctl list-timers --all | head -10"
  ]' \
  --query "Command.CommandId" --output text)

aws ssm wait command-executed --region "$REGION" --command-id "$CMD_ID" --instance-id "$INSTANCE" 2>/dev/null || true
aws ssm get-command-invocation --region "$REGION" --command-id "$CMD_ID" --instance-id "$INSTANCE" \
  --query "StandardOutputContent" --output text
