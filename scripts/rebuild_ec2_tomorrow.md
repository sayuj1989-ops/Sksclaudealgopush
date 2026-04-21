# EC2 Rebuild Plan — execute before 2026-04-16 09:00 IST

## Why
Current `magenta` (i-0dc184f6e0d61e1cc) has OS-level corruption:
- sshd hangs at banner exchange (port 22 reachable, banner never sends)
- SSM Run Command commands queue in Pending forever
- SSM Session Manager EOFs at start
- ngrok.service died and we can't restart it
- Survives reboots AND stop+start cycles

systemd timers + dd_monitor + strategies likely still firing (they don't depend
on the broken services), but we have zero observability and can't deploy new
work.

## Plan — full instance rebuild, preserve EBS data

```bash
INSTANCE=i-0dc184f6e0d61e1cc
REGION=ap-south-1
EIP=eipalloc-XXXXXX   # find via: aws ec2 describe-addresses --query 'Addresses[?PublicIp==`13.206.130.193`].AllocationId'

# 1. Snapshot current EBS (insurance + recovery target)
VOL=$(aws ec2 describe-instances --instance-ids $INSTANCE --region $REGION \
  --query 'Reservations[0].Instances[0].BlockDeviceMappings[0].Ebs.VolumeId' --output text)
SNAP=$(aws ec2 create-snapshot --volume-id $VOL --description "magenta pre-rebuild $(date +%Y%m%d)" \
  --region $REGION --query SnapshotId --output text)
aws ec2 wait snapshot-completed --snapshot-ids $SNAP --region $REGION
echo "Snapshot: $SNAP"

# 2. Stop instance, detach volume
aws ec2 stop-instances --instance-ids $INSTANCE --region $REGION
aws ec2 wait instance-stopped --instance-ids $INSTANCE --region $REGION
aws ec2 detach-volume --volume-id $VOL --region $REGION
aws ec2 wait volume-available --volume-ids $VOL --region $REGION

# 3. Launch fresh EC2 from current Amazon Linux 2023 AMI (same VPC, same subnet, same SG, same IAM profile)
SUBNET=$(aws ec2 describe-instances --instance-ids $INSTANCE --region $REGION \
  --query 'Reservations[0].Instances[0].SubnetId' --output text)
SG=$(aws ec2 describe-instances --instance-ids $INSTANCE --region $REGION \
  --query 'Reservations[0].Instances[0].SecurityGroups[0].GroupId' --output text)
KEY=openalgo-ec2-20260402-215320  # adjust to your KeyName

NEW=$(aws ec2 run-instances --region $REGION \
  --image-id resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
  --instance-type t3.micro \
  --subnet-id $SUBNET --security-group-ids $SG \
  --iam-instance-profile Name=SksooEC2SSMProfile \
  --key-name $KEY \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=magenta-v2}]' \
  --query 'Instances[0].InstanceId' --output text)
aws ec2 wait instance-running --instance-ids $NEW --region $REGION

# 4. Mount old EBS as secondary on new instance
aws ec2 attach-volume --volume-id $VOL --instance-id $NEW --device /dev/sdf --region $REGION

# Wait for SSM, then mount, copy data, install services, swap to root
sleep 90
# (use SSM Run Command on NEW instance — should work since it's clean)
aws ssm send-command --region $REGION --instance-ids $NEW --document-name AWS-RunShellScript \
  --parameters 'commands=[
    "sudo mkdir /mnt/old",
    "sudo mount /dev/nvme1n1p1 /mnt/old || sudo mount /dev/xvdf1 /mnt/old",
    "sudo cp -a /mnt/old/home/ec2-user/sksoopenalgo /home/ec2-user/",
    "sudo cp -a /mnt/old/home/ec2-user/.dhan.env /home/ec2-user/",
    "sudo cp -a /mnt/old/etc/systemd/system/*.service /etc/systemd/system/",
    "sudo cp -a /mnt/old/etc/systemd/system/*.timer /etc/systemd/system/",
    "sudo chown -R ec2-user:ec2-user /home/ec2-user/sksoopenalgo /home/ec2-user/.dhan.env",
    "sudo dnf install -y python3-pip",
    "cd /home/ec2-user/sksoopenalgo && sudo -u ec2-user python3 -m venv venv && sudo -u ec2-user ./venv/bin/pip install dhanhq yfinance pandas numpy fastmcp uvicorn",
    "sudo systemctl daemon-reload",
    "sudo systemctl enable --now mcp_server.service ngrok.service dd_monitor.timer",
    "for u in mcx_crude_st mcx_natgas_st vwap_sbin vwap_reliance vwap_hdfcbank eq_04_juniorbees_v8 mcx_goldm_mtf_v5 cpr_orb_retest donchian_adx momentum_pullback squeeze_release stoch_obv_divergence; do sudo systemctl enable --now ${u}.timer; done"
  ]'

# 5. Reassociate Elastic IP
aws ec2 associate-address --allocation-id $EIP --instance-id $NEW --region $REGION

# 6. Old broken instance: terminate or keep stopped
# aws ec2 terminate-instances --instance-ids $INSTANCE --region $REGION
```

## Estimated time: 25–35 min total

- Snapshot: 5–10 min
- Detach + new launch: 5 min
- Data copy + setup: 10–15 min
- DNS warmup + verify: 5 min

## Risk

- ngrok auth token tied to old instance? Probably not — token in env, not bound to MAC.
- IP rotates briefly during EIP swap — agent MCP call may fail for ~30 sec. Acceptable.

## Schedule

Run between 06:30–08:00 IST tomorrow. Strategies start firing 09:15. Have 1+ hr buffer.

## Fallback

If rebuild fails: stay on broken instance, manually run dd_monitor + critical strategies as cron jobs from local Mac via SSH (when sshd recovers, which happens after long enough idle).
