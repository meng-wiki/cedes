#!/usr/bin/env bash
# FNO Te(ρ) 样本一键脚本（ITER 15 MA 平顶 75→75.8 s，400 步 × 2 ms）。
# 用法: ./run.sh <输出目录> [--center C] [--radius R] [--power MW]
#   例: ./run.sh runs/fno-te/s0001_c0.40_r0.20_p8 --center 0.4 --radius 0.2 --power 8
#
# 可选环境变量:
#   CEDES_PYTHON    python 解释器，默认 python3
#   CEDES_PYDEEPS   追加到 PYTHONPATH 的依赖目录（numba/numpy 版本对齐用），默认空
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${CEDES_PYTHON:-python3}"
PYDEEPS="${CEDES_PYDEEPS:-}"

# PYTHONPATH: 仓库根（供 import cedes）+ 可选依赖目录。线程数、CS1 燃尽时间
# 都由 run_fno_te.py 在 import 前设好，这里不用重复。
export PYTHONPATH="$ROOT${PYDEEPS:+:$PYDEEPS}"

cd "$ROOT"
exec "$PY" run_fno_te.py "$@"
