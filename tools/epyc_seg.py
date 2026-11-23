"""Two-pass phase timing. Keeps both passes; the second excludes numba's first compile.

    python epyc_seg.py <tree> <out.json> <ckpt|start> <t_end_ms> '<phases json>'
Phases are [name, t0, t1] on the step start time ge2.tt (ms).
"""
import json
import os
import pickle
import sys
import time

tree = sys.argv[1]
sys.path.insert(0, tree)
sys.path.insert(0, os.path.join(tree, "tools"))
import dmod_run as D  # noqa: E402
from cedes.dmod import m9_driver as m9  # noqa: E402

assert os.path.realpath(m9.__file__).startswith(os.path.realpath(tree)), m9.__file__


def load(ckpt):
    if ckpt == "start":
        return D.start_state(), D.init_static(), [], None
    with open(ckpt, "rb") as fh:
        ck = pickle.load(fh)
    st = D.init_static()
    st["ves3"] = ck["ves3"]
    st.memo.update(ck["memo"])
    return ck["S"], st, ck["ctrl_hist"], ck["last"]


def one(ckpt, t_end, phases):
    S, st, ctrl_hist, last = load(ckpt)
    timer = m9.Timer()
    R = m9.registry(st, timer)
    ctrl = D.make_controller(S)
    for h in ctrl_hist:
        ctrl.get_voltages(h, {})
    rows = {p[0]: [] for p in phases}
    while float(S.ge2.tt) < t_end - 1e-9:
        tt = float(S.ge2.tt)
        ph = next((p[0] for p in phases if p[1] <= tt < p[2]), None)
        t0 = time.perf_counter()
        v = None if int(S.c_ien_dina2.i_en) < 2 else ctrl.get_voltages(D.controller_state(last, S), {})
        t1 = time.perf_counter()
        n0 = timer.n.get("ptoke1", 0)
        last = m9.dina2(S, st, R, pf_voltages=v)
        t2 = time.perf_counter()
        if ph:
            rows[ph].append((tt, t1 - t0, t2 - t1, timer.n.get("ptoke1", 0) - n0))
    res = {}
    for ph, r in rows.items():
        if not r:
            continue
        dn = sorted(x[2] for x in r)
        mean = sum(x[2] for x in r) / len(r)
        var = sum((x[2] - mean) ** 2 for x in r) / len(r)
        res[ph] = dict(
            n=len(r), t0=r[0][0], t1=r[-1][0],
            ctrl_ms=1e3 * sum(x[1] for x in r) / len(r),
            dina2_ms=1e3 * mean,
            dina2_med_ms=1e3 * dn[len(dn) // 2],
            dina2_std_ms=1e3 * var ** 0.5,
            ptoke1_per_step=sum(x[3] for x in r) / len(r),
        )
    return res


def main():
    out, ckpt, t_end = sys.argv[2], sys.argv[3], float(sys.argv[4])
    phases = json.loads(sys.argv[5])
    passes = [one(ckpt, t_end, phases) for _ in range(2)]
    blob = {"pass1": passes[0], "pass2": passes[1]}
    with open(out, "w") as fh:
        json.dump(blob, fh, indent=1)
    print(json.dumps(passes[1]))


if __name__ == "__main__":
    main()
