#!/usr/bin/env bash
# Upgrade an existing stock installation. No timer or service restarts.
set -euo pipefail
[[ $EUID == 0 && ${1:-} =~ ^[0-9a-f]{40}$ ]] || { echo 'Expected: root and pinned commit SHA' >&2; exit 1; }
app=/opt/sol-tracker
exec 9>/run/lock/sol-tracker-shadow-upgrade.lock
flock -n 9
cd "$app"
files=(eval_forward.py sol_tracker_v5.py)
old=(1f271a601c7e61833bec8ce2fcd17aa7f51cbde7c29e8b81cccd760519c2f9d8 66e4cb4330c56d2277e8b643234dc06868810ecafb532dcd310e9d7a15fb9ef1)
new=(df38f1f346a3dae285cf26c1f62c11873fe684abc7ee8ef41acfe0a689d94b20 3b0a51200a3e12ec8614688cacb8d0431991876b51c5c98aa45788bdef9776db)
stage=$(mktemp -d "$app/.upgrade.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for i in 0 1; do
  f=${files[i]}
  [[ -f $f && ! -L $f ]] || { echo "Missing or symlink: $f"; exit 1; }
  sum=$(sha256sum "$f")
  [[ ${sum%% *} == "${old[i]}" || ${sum%% *} == "${new[i]}" ]] || { echo "Unexpected installed version: $f"; exit 1; }
  curl -fsSL --retry 2 --max-time 60 "https://raw.githubusercontent.com/Vitkopet/ProfitPilot/$1/sol-tracker/$f" -o "$stage/$f"
  echo "${new[i]}  $stage/$f" | sha256sum -c -
  chown --reference="$f" "$stage/$f"
  chmod --reference="$f" "$stage/$f"
done
"$app/venv/bin/python" -I -m py_compile "$stage/"*.py
if cmp -s "$stage/${files[0]}" "${files[0]}" && cmp -s "$stage/${files[1]}" "${files[1]}"; then echo 'Already installed'; exit 0; fi
# Install evaluator first: it can read journals from either tracker version.
backup=$(mktemp -d /root/sol-tracker-pre-shadow.XXXXXXXX)
cp -p -- "${files[@]}" "$backup/"
echo "Backup: $backup"
for f in "${files[@]}"; do mv -fT -- "$stage/$f" "$f"; done
echo 'Installed. Existing timers will use the upgrade on their next scheduled runs.'
