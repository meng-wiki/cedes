#!/bin/bash
# nkuai: run a diagnostic script (scp'd) with the correct env
cd /home/nkuai/data/workarea/cedes-iter-ecrh-15s || exit 1
export PY=/home/nkuai/data/workarea/cedes-iter-parity-f6d4/.venv/bin/python
export PYTHONPATH=/home/nkuai/data/workarea/cedes-iter-ecrh-15s:/home/nkuai/data/workarea/cedes-iter-ecrh-15s/.pydeps
export CEDES_CS1_BURN_START_S=300
exec "$PY" "$@"
