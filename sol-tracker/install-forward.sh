#!/usr/bin/env bash
# Install the standalone evaluator for the stock, default-config v5 deployment.
set -euo pipefail
[[ $EUID == 0 ]] || { echo "Run as root" >&2; exit 1; }
app=/opt/sol-tracker
live=/var/lib/sol-tracker
unit=sol-tracker-forward
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
id soltracker >/dev/null
test -x "$app/venv/bin/python"
runuser -u soltracker -- test -r "$live/signals_log_v5.csv"
echo "66e4cb4330c56d2277e8b643234dc06868810ecafb532dcd310e9d7a15fb9ef1  $app/sol_tracker_v5.py" | sha256sum -c -
curl -fsSL --retry 2 --max-time 60 https://raw.githubusercontent.com/Vitkopet/ProfitPilot/c834681d38eafc48e635e7d4a65257b2ebf260b6/sol-tracker/eval_forward.py -o "$stage/eval_forward.py"
echo "1f271a601c7e61833bec8ce2fcd17aa7f51cbde7c29e8b81cccd760519c2f9d8  $stage/eval_forward.py" | sha256sum -c -
cat > "$stage/$unit.service" <<'UNIT'
[Unit]
Description=Forward evaluation of SOL Tracker v5 paper signals
After=network-online.target
[Service]
Type=oneshot
User=soltracker
Group=soltracker
StateDirectory=sol-tracker-forward
StateDirectoryMode=0700
WorkingDirectory=/var/lib/sol-tracker-forward
Environment=OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
UMask=0077
Nice=15
CPUQuota=20%
MemoryMax=384M
TimeoutStartSec=20min
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
NoNewPrivileges=yes
ExecStartPre=/usr/bin/cp /var/lib/sol-tracker/signals_log_v5.csv signals.snapshot.csv
ExecStart=/bin/sh -ec '/opt/sol-tracker/venv/bin/python -B /opt/sol-tracker/eval_forward.py --log signals.snapshot.csv > latest.txt.tmp && mv -f latest.txt.tmp latest.txt'
UNIT
cat > "$stage/$unit.timer" <<'UNIT'
[Unit]
Description=Evaluate SOL paper signals daily at 04:35 UTC
[Timer]
OnCalendar=*-*-* 04:35:00 UTC
Persistent=false
[Install]
WantedBy=timers.target
UNIT
for p in "$app/eval_forward.py" "/etc/systemd/system/$unit.service" "/etc/systemd/system/$unit.timer"; do
  if [[ -e $p || -L $p ]]; then
    cmp -s "$stage/${p##*/}" "$p" || { echo "Conflicting file: $p" >&2; exit 1; }
  fi
done
install -o root -g root -m 0644 "$stage/eval_forward.py" "$app/eval_forward.py"
systemd-analyze verify "$stage/$unit.service" "$stage/$unit.timer"
install -o root -g root -m 0644 "$stage/$unit.service" "$stage/$unit.timer" /etc/systemd/system/
systemctl daemon-reload
systemctl start "$unit.service" || { journalctl -u "$unit.service" -n 25 --no-pager; exit 1; }
cat /var/lib/sol-tracker-forward/latest.txt
systemctl enable --now "$unit.timer"
systemctl list-timers --all "$unit.timer" --no-pager
