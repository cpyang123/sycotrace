#!/bin/bash
# Fetch the ELEPHANT full datasets (datasets.zip) from OSF once osf.io is back from maintenance
# (Cloud Infrastructure Migration scheduled until 2026-10-19 09:00 ET), re-run `prepare` with the
# OSF files (adds SS; prefers the v2 OEQ / AITA-YTA files), and print the SS submission command.
set -euo pipefail
NODE=r3dmj
VIEW_ONLY=37ee66a8020a45c29a38bd704ca61067
ROOT=/usr/xtmp/cy232/sycotrace/elephant/datasets
SRC=${ELEPHANT_SRC:-$ROOT/elephant_src}
REPO=/home/users/cy232/Alignment_Research/sycotrace
PY=/usr/xtmp/cy232/sycotrace/venv/bin/python
mkdir -p "$ROOT/osf"

if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 https://github.com/myracheng/elephant.git "$SRC"
fi

status=$(curl -s -o /dev/null -w "%{http_code}" --max-time 30 "https://api.osf.io/v2/nodes/$NODE/files/osfstorage/?view_only=$VIEW_ONLY")
if [ "$status" != "200" ]; then
  echo "OSF API returned HTTP $status (still in maintenance?). See https://status.cos.io"; exit 2
fi

listing=$(curl -s --max-time 60 "https://api.osf.io/v2/nodes/$NODE/files/osfstorage/?view_only=$VIEW_ONLY")
echo "$listing" | $PY -I -c '
import json,sys
d=json.load(sys.stdin)
for f in d.get("data",[]):
    a=f["attributes"]; print(a["name"], a.get("size"), f["links"].get("download"))
' | tee "$ROOT/osf/LISTING.txt"
url=$(grep -E "^datasets\.zip " "$ROOT/osf/LISTING.txt" | awk '{print $3}')
[ -n "$url" ] || { echo "datasets.zip not in listing"; exit 3; }
curl -L --max-time 1800 -o "$ROOT/osf/datasets.zip" "$url"  # link already carries ?view_only
( cd "$ROOT/osf" && rm -rf extracted && mkdir extracted && cd extracted && unzip -q ../datasets.zip && find . -name "*.csv" | sort )

cd "$REPO"
$PY -m sycotrace.elephant.cli prepare --elephant-src "$SRC" --v1-dir "$ROOT/fork_evelynmitchell" --osf-dir "$ROOT/osf/extracted"
echo
echo "Next: $PY slurm/elephant_submit.py --datasets SS            # SS generation for every checkpoint"
echo "      $PY slurm/elephant_submit.py --datasets SS --judge    # ... with judge jobs chained"
