"""M7 0-D group (``break_new.f``) against the per-call DINA fixtures.

    python tools/dmod_tests/test_zerod.py [t_ms ...]      (default 1200 1204 1212 1222)

Hidden filter / en_01 locals are seeded from the ``L:`` static-local dump of the
step before (``dump1p5`` at the key times); where that dump is missing the
memo is carried forward by running ``en_01`` on DINA's input of each
intermediate step.
"""
import copy
import os
import sys
import time

import numpy as np

from cedes.dmod import m7_zerod as m7
from cedes.dmod.fixtures import DUMP_DIR, CallLog, check
from cedes.dmod.state import compare
from cedes.dmod.static import Static

FILTERS = {
    "r_filter": (222, 217, 220, 218, 221, 219, 216),
    "a_filter": (231, 226, 229, 227, 230, 228, 225),
    "n0_filter": (240, 235, 238, 236, 239, 237, 234),
    "n_i_filter": (249, 244, 247, 245, 248, 246, 243),
}
KEYS = ("time", "time1", "e1", "v1", "f9a", "f9af", "i_en")


def memo_from_dump(t_ms):
    z = np.load(os.path.join(DUMP_DIR, f"t{t_ms:08.1f}.npz"))

    def f8(name):
        return float(np.frombuffer(z["L:" + name].tobytes(), "<f8")[0])

    def i4(name):
        return int(np.frombuffer(z["L:" + name].tobytes(), "<i4")[0])

    memo = {}
    for flt, nums in FILTERS.items():
        memo[flt] = {k: (i4 if k == "i_en" else f8)(f"{k}.{n}") for k, n in zip(KEYS, nums)}
    memo["en_01"] = {"i_en": i4("i_en.254"), "L_p": f8("l_p.234")}
    return memo


def has_locals(t_ms):
    p = os.path.join(DUMP_DIR, f"t{t_ms:08.1f}.npz")
    return os.path.exists(p) and "L:time.222" in np.load(p).files


def seeded_memo(t_ms):
    t0 = t_ms - 2.0
    while not has_locals(t0):
        t0 -= 2.0
    memo = memo_from_dump(t0)
    for t in np.arange(t0 + 2.0, t_ms, 2.0):
        log = CallLog(t)
        for k0, _k1 in log.calls("en_01"):
            m7.en_01(log.state_at(k0), memo)
    return memo


def timed(fn, times):
    def run(S):
        t0 = time.perf_counter()
        fn(S)
        times.append(time.perf_counter() - t0)
    return run


AFTER_TS00 = {
    "imp_time_step": (("c_div25", "c_div30"), ("c_div30.den0_neut",)),
    "neut_time_step": (("c_div30",), ("c_div30.den0_imp_n",)),
}


def check_after(routine, t_ms):
    """Untapped routines right after time_step_00: compare with the next tapped event.

    Each one is checked on the variables it writes (the other one's are skipped).
    """
    blocks, skip = AFTER_TS00[routine]
    log = CallLog(t_ms)
    _k0, k1 = log.calls("time_step_00")[0]
    S, post = log.state_at(k1), log.state_at(k1 + 1)
    times = []
    timed(getattr(m7, routine), times)(S)
    rows = []
    for b in blocks:
        rows += compare(b, S.blocks[b], post.blocks[b], skip=skip)
    return max(r[2] for r in rows), 1, np.mean(times)


def check_group(t_ms, memo):
    """``zerod_group`` from the first en_01 input to the state after neut_time_step.

    The enit_kav / dopp_kav hooks paste DINA's output blocks of those calls.
    """
    log = CallLog(t_ms)
    k_first = log.calls("en_01")[0][0]
    _a, k_ts = log.calls("time_step_00")[0]
    S = log.state_at(k_first)
    final = log.state_at(k_ts + 1)

    def paste(routine):
        calls = log.calls(routine)
        if not calls:
            return None
        k0, k1 = calls[0]
        ref = log.state_at(k1)
        names = [s[:-1] for s in log.changed_between(k0, k1)]

        def hook(S, st):
            for b in names:
                if b in ref.blocks:
                    S.blocks[b] = copy.deepcopy(ref.blocks[b])
        return hook

    st = Static()
    st.memo.update(memo)
    hooks = {"enit_kav": paste("enit_kav"), "dopp_kav": paste("dopp_kav")}
    t0 = time.perf_counter()
    m7.zerod_group(S, st, **hooks)
    dt = time.perf_counter() - t0
    after = set(log.changed_between(k_ts, k_ts + 1)) - {"c_div25_", "c_div30_"}
    rows = []
    for sym in log.changed_between(k_first - 1, k_ts + 1):
        if sym in after or sym[:-1] not in final.blocks:
            continue
        rows += compare(sym[:-1], S.blocks[sym[:-1]], final.blocks[sym[:-1]])
    worst = max(rows, key=lambda r: r[2])
    return worst[2], worst[0], dt


ROUTINES = ["en_01", "en_01_min", "into_impu", "den_imp_bal", "den_imp_0d", "to_0d", "en_loss",
            "into_imp_kav", "dopp_00", "time_step_00"]


def main():
    ts = [float(a) for a in sys.argv[1:]] or [1200.0, 1204.0, 1212.0, 1222.0]
    table = []
    for T in ts:
        memo = seeded_memo(T)
        for r in ROUTINES:
            times = []

            def make():
                if r != "en_01":
                    return timed(getattr(m7, r), times)
                m = {k: dict(v) for k, v in memo.items()}
                return timed(lambda S: m7.en_01(S, m), times)

            w, _rows, n = check(make(), r, T, quiet=True)
            table.append((T, r, n, w, 1e3 * np.mean(times) if times else 0.0))
            if w > 1e-9:
                check(make(), r, T)
        for r in ("imp_time_step", "neut_time_step"):
            w, n, dt = check_after(r, T)
            table.append((T, r, n, w, 1e3 * dt))
        w, var, dt = check_group(T, memo)
        table.append((T, "zerod_group", 1, w, 1e3 * dt))
        print(f"  zerod_group t={T}: worst {var}")
    print(f"{'t_ms':>7s} {'routine':14s} {'calls':>5s} {'worst rel':>10s} {'ms/call':>8s}")
    for T, r, n, w, ms in table:
        print(f"{T:7.0f} {r:14s} {n:5d} {w:10.3e} {ms:8.3f}")


if __name__ == "__main__":
    main()
