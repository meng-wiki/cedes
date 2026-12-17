#!/bin/bash
# nkuai run script for CEDES full-discharge (scp'd, avoids local quote nesting)
cd /home/nkuai/data/workarea/cedes-iter-ecrh-15s || exit 1
export PY=/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python
export PYTHONPATH=/home/nkuai/data/workarea/cedes-iter-ecrh-15s:/home/nkuai/data/workarea/cedes-iter-ecrh-15s/.pydeps
export CEDES_CS1_BURN_START_S=300

OUT="${1:-runs/diag_fd_nbi11}"
T_END="${2:-100000}"
IP_STOP="${3:-0.5}"
CKPT="${4:-0}"
RESUME="${5:-runs/ecrh-75-80/state_t75000.pkl}"

rm -f "$OUT.log" "$OUT/te_rho.csv" 2>/dev/null
mkdir -p "$OUT"
nohup "$PY" tools/run_full_discharge.py "$OUT" "$T_END" "$IP_STOP" "$CKPT" "$RESUME" > "$OUT.log" 2>&1 </dev/null &
echo "started pid=$!"
