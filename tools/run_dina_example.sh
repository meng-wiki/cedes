#!/bin/bash
# Launcher for the 15MA_40ka example. Switches are environment variables.
# The wrapper that applies them is tools/run_dina_example.py; each run copies
# it into its own case directory and executes that copy.
# $1 = case name. UNTIL_MS is required. Optional: DINA_TT_DW, KMC_IP_SIGN,
# KMC_TPL_DIR, KMC_PF_SCALE, KMC_VMULT, KMC_IO_LOG.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=/home/nkuai/data/workarea/dina-flattop-handoff
CORE=$W/dina-build/python/core
CEDES=$W/cedes-7623
PY=/home/nkuai/.venv-dina/bin/python
VV=/home/nkuai/data/workarea/DINA-IMAS-iter/imas/astra_transp/vv_100.dat
name=${1:?case name}
until_ms=${UNTIL_MS:?}
d=$W/runs/example/$name
rm -rf "$d/work" "$d/out"
mkdir -p "$d/work" "$d/out"
cp "$VV" "$d/work/vv_100.dat"
rm -f "$d/work/equil.txt"
cp "$HERE/run_dina_example.py" "$d/run_example.py"
if [ -n "${KMC_IO_LOG:-}" ]; then
  mkdir -p "$(dirname "$KMC_IO_LOG")"
  : > "$KMC_IO_LOG"
fi
cd "$d" || exit 1
export OMP_NUM_THREADS=1 DINA_CORE=$CORE CEDES_ROOT=$CEDES
export DINA_TT_DW=${DINA_TT_DW:-0} KMC_IP_SIGN=${KMC_IP_SIGN:-1}
if [ -n "${KMC_TPL_DIR:-}" ]; then export KMC_TPL_DIR; fi
if [ -n "${KMC_PF_SCALE:-}" ]; then export KMC_PF_SCALE; fi
if [ -n "${KMC_VMULT:-}" ]; then export KMC_VMULT; fi
if [ -n "${KMC_IO_LOG:-}" ]; then export KMC_IO_LOG; fi
{
  echo "case=$name"
  echo "until_ms=$until_ms"
  echo "DINA_TT_DW=$DINA_TT_DW"
  echo "KMC_IP_SIGN=$KMC_IP_SIGN"
  echo "KMC_TPL_DIR=${KMC_TPL_DIR:-}"
  echo "KMC_PF_SCALE=${KMC_PF_SCALE:-}"
  echo "KMC_VMULT=${KMC_VMULT:-}"
  echo "KMC_IO_LOG=${KMC_IO_LOG:-}"
  echo "wrapper=$d/run_example.py"
} > "$d/env.txt"
timeout --signal=INT 1200 "$PY" "$d/run_example.py" \
    --until-ms "$until_ms" --mark-ms --work "$d/work" --out "$d/out" \
    --python-core "$CORE" --v-max 0 --print-every 250 \
    > "$d/run.log" 2>&1
rc=$?
echo "exit=$rc" >> "$d/run.log"
echo "exit=$rc" >> "$d/env.txt"
exit "$rc"
