"""M3a test: ``ptoke0`` per call, own crossing helpers per DINA gap, and the
``equil_c`` phase drivers as whole steps.

Registry for the drivers (TEST ONLY): every routine not ported in M3a replays
DINA's recorded blocks of that call (``replay``); with ``--ported`` the modules
already in ``cedes.dmod`` (ptoke1, gen, time_gen, shape_pfres, time_step) run
instead. Usage: ``python tools/dmod_tests/test_m3a_ptoke0.py [--ported]``.
"""
import os
import sys
import time

import numpy as np

from cedes.dmod import m3a_ptoke0 as m
from cedes.dmod.fixtures import RUNS, CallLog, check
from cedes.dmod.state import DState, compare
from cedes.dmod.static import Static

PRE_DIR = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_tap_pre", "calls")
DUMP = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_dump1p5", "dump")
SCRATCH = ("fluxc3.work",)
OWN = {"ptoke0", "imp_time_step", "neut_time_step", "time_out", "dopp_in", "bc_state_dump",
       "ppx_pffx_tab", "lim_mesh", "ves_pind", "map_tor", "eq_res_ps", "separ_coor"}
rows_out = []


def report(name, worst, n, ms):
    rows_out.append((name, n, worst, ms))
    print(f"== {name:34s} calls={n:3d} worst rel={worst:.3e} {ms:9.2f} ms/call")


def apply_events(S, log, k0, k1, only=None, drop=()):
    for _seq, _name, _ph, changed in log.events[k0 + 1:k1 + 1]:
        for blk, key in changed.items():
            if (only is None or blk in only) and blk not in drop:
                S.set_raw(blk, log.z[key])


def diff_state(mine, ref, blocks, skip=SCRATCH):
    rows = []
    for sym in blocks:
        nm = sym[:-1]
        if nm in ref.blocks:
            rows += compare(nm, mine.blocks[nm], ref.blocks[nm], skip=skip)
        elif not np.array_equal(mine.raw[sym], ref.raw[sym]):
            a = mine.raw[sym]
            b = ref.raw[sym]
            if a.size % 8 == 0:
                d = np.abs(a.view("<f8") - b.view("<f8"))
                s = np.max(np.abs(b.view("<f8")))
                rows.append((nm + ".<raw>", float(np.max(d)), float(np.max(d) / s) if s else np.inf))
            else:
                rows.append((nm + ".<raw>", np.inf, np.inf))
    return rows


def show(rows, k=8):
    for nm, dm, rel in sorted(rows, key=lambda r: -r[2])[:k]:
        print(f"     {nm:30s} max|d|={dm:.3e} rel={rel:.3e}")
    return max((r[2] for r in rows), default=0.0)


# ---------------------------------------------------------------- ptoke0 per call
def test_ptoke0(st):
    times = []

    def fn(S):
        t0 = time.perf_counter()
        m.ptoke0(S, st)
        times.append(time.perf_counter() - t0)

    worst, n = 0.0, 0
    for T in (1198.0, 1200.0):
        w, _r, k = check(fn, "ptoke0", T, skip=SCRATCH, quiet=True)
        worst, n = max(worst, w), n + k
    report("ptoke0 (CallLog 1198,1200)", worst, n, 1e3 * np.mean(times))
    # Per-step dumps: input = dump(t-2) with the ramp tpl of step t; ptoke0 is
    # the only writer of eq1.psi/pspl, eq1g, eq12 in a ptoke0-phase step.
    worst, times = 0.0, []
    steps = (1104.0, 1150.0, 1196.0)
    for T in steps:
        pre = snapshot(T - 2.0)
        post = snapshot(T)
        S = pre.copy()
        S.ge1e.tpl = post.ge1e.tpl
        fn(S)
        rows = []
        for b in ("eq1", "eq1g", "eq12", "pf7", "ves1", "loop6", "probe5"):
            skip = ("eq1.x", "eq1.y") if b == "eq1" else ()
            keep = {"pf7": ("plasma",), "ves1": ("psp",)}.get(b)
            ref = post.blocks[b] if keep is None else {k: post.blocks[b][k] for k in keep}
            rows += compare(b, S.blocks[b], ref, skip=skip)
        worst = max(worst, show(rows, 0))
    report("ptoke0 (dumps 1104,1150,1196)", worst, len(steps), 1e3 * np.mean(times))


def snapshot(t):
    z = np.load(os.path.join(DUMP, f"t{t:08.1f}.npz"))
    return DState({k: z[k] for k in z.files if not k.startswith("L:")})


# ---------------------------------------------------------------- own helpers per DINA gap
def gap_test(name, log, k0, k1, fn, extra_skip=()):
    S = log.state_at(k0)
    ref = log.state_at(k1)
    t0 = time.perf_counter()
    fn(S)
    ms = 1e3 * (time.perf_counter() - t0)
    rows = diff_state(S, ref, log.changed_between(k0, k1), skip=SCRATCH + extra_skip)
    return show(rows, 6), ms


def test_crossing_helpers(st):
    log = CallLog(1202.0)
    ev = log.events
    k_v = max(k for k, e in enumerate(ev[:40]) if e[1] == "v_sec_" and e[2] == 1)
    k_p1 = log.calls("ptoke1")[0][0]

    def head(S):
        mm = st.memo.setdefault("equil_c", {})
        mm.update(ksteps=50, nsteps=50)
        S.c_eq_phasec_i.i_imp = 0
        S.c_eq_state.key_equil = 0
        S.c_eq_state.i_en2 = 1
        S.con1.kzref = 1
        S.con2.krref = 1
        mm["ksteps"] += 1
        S.ge1e.tpl = float(S.c_eq_block1.tpl_init) + float(S.halo3.d_tpl) * (mm["ksteps"] - 1)
        m.bc_state_dump(S)
        m.ppx_pffx_tab(S)
        S.efit5.it1 = 1
        m.lim_mesh(S)
        m.ves_pind(S)
        S.halo10.self_v = 0.2 * float(S.halo9.fluxt0)
        S.con2.rref = S.cont13e.rmag
        S.con1.zref = S.cont13.zmag
        S.c_eq_phasec_i.next2 = S.c_eq_block1.next_in

    w, ms = gap_test("head", log, k_v, k_p1, head)
    report("crossing head (ves_pind, lim_mesh ..)", w, 1, ms)

    bta = log.calls("bta")
    p1 = log.calls("ptoke1")
    post_loop1 = [k1 for k0, k1 in p1 if k1 < bta[0][0]][-1]
    post_loop2 = [k1 for k0, k1 in p1 if k1 < bta[1][0]][-1]
    worst, mss = 0.0, []

    def mt(S):
        m.map_tor(S, st)
        m.eq_res_ps(S)

    for a, b in ((post_loop1, bta[0][0]), (post_loop2, bta[1][0])):
        w, ms = gap_test("map_tor", log, a, b, mt)
        worst = max(worst, w)
        mss.append(ms)
    report("map_tor + eq_res_ps (1202, 2 calls)", worst, 2, float(np.mean(mss)))

    corr2 = log.calls("ppx_pffx_corr2")[0][1]
    nxt = [k0 for k0, k1 in p1 if k0 > corr2][0]

    def tab(S):
        m.ppx_pffx_tab(S)
        S.efit5.it1 = 1

    w, ms = gap_test("tab", log, corr2, nxt, tab)
    report("ppx_pffx_tab (2nd call)", w, 1, ms)

    k_ts = log.calls("time_step")[-1][1]
    k_ix = log.calls("index_calc")[0][0]

    def tail(S):
        r = S.c_eq_phasec_r
        r.psi_eav0 = m.PSI_EAV
        r.eps20 = S.ge4.eps2
        r.rmag_in = S.cont13e.rmag
        r.zmag_in = S.cont13.zmag
        S.halo2e.next0 = S.keys5.next
        S.halo2.k_q = S.halo2.k_d = S.halo2.kaxis = 0
        r.eu_in = S.ge7.eu
        S.keys7.i_c = m.I_C0
        r.um_help = S.pol4.um
        r.vm_help = S.pol4.vm
        S.c_add1.omg_ppx = 1.0
        m.separ_coor(S)

    w, ms = gap_test("tail", log, k_ts, k_ix, tail)
    report("crossing tail (separ_coor ..)", w, 1, ms)


# ---------------------------------------------------------------- whole steps
class Replay(dict):
    """Registry that replays DINA's recorded blocks of each call in order."""

    def __init__(self, log, wrapped_names):
        super().__init__()
        self.log = log
        self.cursor = {}
        for r in wrapped_names:
            self[r] = self._wrapped(r)

    def _wrapped(self, r):
        pairs = self.log.calls(r)

        def fn(S, st):
            i = self.cursor.get(r, 0)
            self.cursor[r] = i + 1
            k0, k1 = pairs[i]
            apply_events(S, self.log, k0, k1)
        return fn

    def gap(self, after, idx=0, drop=()):
        """Blocks recorded at the pre event of ``after``'s call ``idx`` (an unwrapped routine)."""
        k0 = self.log.calls(after)[idx][0]

        def fn(S, st):
            apply_events(S, self.log, k0 - 1, k0, drop=drop)
        return fn


WRAPPED = ("ptoke1", "gen", "en_01", "en_01_min", "into_impu", "den_imp_bal", "den_imp_0d", "to_0d",
           "en_loss", "into_imp_kav", "dopp_00", "dopp_kav", "time_step_00", "shape_pfres", "loopflux",
           "probefield", "time_gen", "time_step", "v_sec", "bta", "pp_calc", "pff_calc", "ppx_pffx",
           "ppx_pffx_corr2", "trian", "q_calc", "index_calc", "enit_kav")


def seed_memo(st, S):
    st.memo.clear()
    blk = S.c_eq_block1
    tay = float(S.ge2.tay)
    mm = st.memo.setdefault("equil_c", {})
    mm["nsteps"] = int(float(blk.tt_br) / tay)
    d = float(S.halo3.d_tpl)
    mm["ksteps"] = int(round((float(S.ge1e.tpl) - float(blk.tpl_init)) / d)) + 1
    tab = st["c_pfres"]
    n_t = int(tab["n_t_c1"])
    st.memo["shape_pfres"] = {"i_sh": 1, "t_t": tab["t_t_c1"][:n_t] * 1000.0, "pf_t": tab["pf_t_c1"][:, :n_t]}


def run_step(T, tap_dir, st, ported):
    log = CallLog(T, tap_dir)
    names = {e[1] for e in log.events}
    R = Replay(log, [r for r in WRAPPED if r + "_" in names])
    if "en_01_" in names:
        R["imp_neut_calc"] = R.gap("en_01", 0)
        for r in m._READS[1:]:
            R[r] = m._noop
    if "ptoke0_" not in names and "ptoke1_" not in names:
        R["write_data_in_time"] = R.gap("shape_pfres", 0, drop=("c_eq_state_", "vic_003_", "vic_psi_av_"))
    if ported:
        R.update(m.default_registry(st))
    k_start = 1
    k_end = max(k for k, e in enumerate(log.events) if e[1] == "equil_" and e[2] == 1)
    S = log.state_at(k_start)
    ref = log.state_at(k_end)
    seed_memo(st, S)
    t0 = time.perf_counter()
    m.equil_c_step(S, st, R)
    ms = 1e3 * (time.perf_counter() - t0)
    for r in WRAPPED:
        if r + "_" in names and not (ported and r in m.default_registry(st)):
            got, want = R.cursor.get(r, 0), len(log.calls(r))
            assert got == want, f"t={T}: {r} called {got}x, DINA {want}x"
    rows = diff_state(S, ref, log.changed_between(k_start, k_end))
    print(f"   step t={T}: {len(log.calls('ptoke1'))} ptoke1 calls in DINA")
    return show(rows, 6), ms


def test_steps(st, ported):
    tag = "ported" if ported else "replay"
    pre = [(t, PRE_DIR) for t in (1090.0, 1092.0, 1094.0, 1096.0, 1098.0, 1100.0)]
    worst, mss = 0.0, []
    for T, d in pre:
        w, ms = run_step(T, d, st, ported)
        worst, mss = max(worst, w), mss + [ms]
    report(f"ptoke0_step tt<=tt_end 1090..1100 [{tag}]", worst, len(pre), float(np.mean(mss)))
    from cedes.dmod.fixtures import TAP_DIR
    worst, mss = 0.0, []
    for T in (1198.0, 1200.0):
        w, ms = run_step(T, TAP_DIR, st, ported)
        worst, mss = max(worst, w), mss + [ms]
    report(f"ptoke0_step ramp 1198,1200 [{tag}]", worst, 2, float(np.mean(mss)))
    w, ms = run_step(1202.0, TAP_DIR, st, ported)
    report(f"ptoke0_step+crossing_step 1202 [{tag}]", w, 1, ms)


if __name__ == "__main__":
    st = Static()
    test_ptoke0(st)
    test_crossing_helpers(st)
    test_steps(st, ported=False)
    if "--ported" in sys.argv[1:]:
        test_steps(st, ported=True)
    print("\n| routine | calls | worst rel | ms/call |\n|---|---|---|---|")
    for name, n, w, ms in rows_out:
        print(f"| {name} | {n} | {w:.2e} | {ms:.1f} |")
