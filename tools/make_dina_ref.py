"""Write ``cedes/dmod/data/dina_ref_50s.json.gz`` from the reference DINA run.

    python tools/make_dina_ref.py [--t-end 50000]

Reads ``output/evolution_history.json`` of the reference run once (for plots
and the early-stop check of ``tools/dmod_run.py``); the closed loop never
reads DINA output.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os

RUN = ("/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow/python/runs/"
       "d15ma_flattop660_vsg025_zhold_vs1_ipint")
KEYS = ("time_ms", "ip_A", "z_cur_m", "elong", "klim", "xleft_m", "xright_m", "rsep_m", "zsep",
        "ncam", "ntay", "gaps_m", "pf_currents_A", "zmag_m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-end", type=float, default=50000.0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "cedes", "dmod", "data",
                                                  "dina_ref_50s.json.gz"))
    args = ap.parse_args()
    with open(os.path.join(RUN, "output", "evolution_history.json")) as fh:
        hist = json.load(fh)
    rows = [r for r in hist if r["time_ms"] <= args.t_end + 1e-9]
    out = {k: [r[k] for r in rows] for k in KEYS}
    with gzip.open(args.out, "wt") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(args.out, len(rows), rows[-1]["time_ms"])


if __name__ == "__main__":
    main()
