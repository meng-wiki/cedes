"""Acceptance table for an evolved-temperature discharge.

    python -m tools.te_acceptance RUN_DIR --chord data/exl50u/exp/ts_profiles/ts_14795_0_1s.csv

``tools`` is not a package; run it as a script from the repository root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cedes.transport.te_compare import acceptance_table


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--chord", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    got = acceptance_table(args.run_dir, args.chord)
    text = json.dumps(got, indent=2)
    print(text)
    if args.json is not None:
        args.json.write_text(text + "\n")


if __name__ == "__main__":
    main()
