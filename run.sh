#!/usr/bin/env bash
# Simulate one window and write the compare figure.
# Usage: ./run.sh SHOT T0_MS DURATION_MS
# Example: ./run.sh 14795 800 100
#   reads configs/14795.yaml, resumes its stored equilibrium,
#   advances until T0+DURATION, then writes runs/14795_800_900/compare.png.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${CEDES_PYTHON:-/home/mengwq/workarea/cedes_gs/.venv/bin/python}"

if [ "$#" -ne 3 ]; then
    echo "用法: $0 SHOT T0_MS DURATION_MS" >&2
    echo "示例: $0 14795 800 100" >&2
    exit 1
fi

SHOT="$1"
T0="$2"
DUR="$3"
CFG="$ROOT/configs/${SHOT}.yaml"

if [ ! -f "$CFG" ]; then
    echo "配置不存在: $CFG" >&2
    exit 1
fi
if ! [[ "$T0" =~ ^[0-9]+([.][0-9]+)?$ && "$DUR" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "T0 和时长必须是正数，得到 T0=$T0 DUR=$DUR" >&2
    exit 1
fi

TEND="$(python3 -c "t=float('$T0')+float('$DUR'); print(int(t) if t==int(t) else t)")"
OUT="$ROOT/runs/${SHOT}_${T0}_${TEND}"

export JAX_PLATFORMS=cpu
cd "$ROOT"
echo "shot=$SHOT  window=${T0}–${TEND} ms  config=$CFG"
"$PY" -m cedes.run "$CFG" --t-end "$TEND" --out "$OUT"
"$PY" -m cedes.compare "$OUT" --config "$CFG"
echo "诊断图: $OUT/compare.png"
