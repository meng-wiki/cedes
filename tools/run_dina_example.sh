#!/bin/bash
# Record of the launcher used for the 15MA_40ka example. Switches are
# environment variables. The wrapper that applies them is run_dina_example.py
# in this directory; the runs called the copy under
# dina-flattop-handoff/runs/example/run_example.py.
# $1 = case name. UNTIL_MS, DINA_TT_DW, KMC_IP_SIGN, and optionally
# KMC_TPL_DIR / KMC_PF_LOG come from the environment.
set -u
W=/home/nkuai/data/workarea/dina-flattop-handoff
CORE=$W/dina-build/python/core
CEDES=$W/cedes-7623
PY=/home/nkuai/.venv-dina/bin/python
VV=/home/nkuai/data/workarea/DINA-IMAS-iter/imas/astra_transp/vv_100.dat
name=$1
until_ms=${UNTIL_MS:?}
d=$W/runs/example/$name
rm -rf "$d/work" "$d/out"
mkdir -p "$d/work" "$d/out"
cp "$VV" "$d/work/vv_100.dat"
rm -f "$d/work/equil.txt"
cd "$d" || exit 1
export OMP_NUM_THREADS=1 DINA_CORE=$CORE CEDES_ROOT=$CEDES
export DINA_TT_DW=${DINA_TT_DW:-0} KMC_IP_SIGN=${KMC_IP_SIGN:-1}
if [ -n "${KMC_TPL_DIR:-}" ]; then export KMC_TPL_DIR; fi
if [ -n "${KMC_PF_LOG:-}" ]; then export KMC_PF_LOG; fi
timeout --signal=INT 1200 "$PY" "$W/runs/example/run_example.py" \
    --until-ms "$until_ms" --mark-ms --work "$d/work" --out "$d/out" \
    --python-core "$CORE" --v-max 0 --print-every 250 \
    > "$d/run.log" 2>&1
echo "exit=$?" >> "$d/run.log"
