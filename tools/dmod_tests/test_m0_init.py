"""M0 (init block + vacuum step) against the early tap run, t = 2..14 ms.

Usage: python tools/dmod_tests/test_m0_init.py

* whole ``dina2`` steps: each step starts from DINA's pre-step state (event
  phase -1) and must reproduce DINA's end-of-step state (phase 2) in every
  COMMON block, plus ``ves3.b`` (``cam_t``) against the start-up dump. DINA's
  hidden ``save`` locals are carried by our own run from the first step.
  ``v_sec`` (not ported here) is replayed from DINA's recorded output.
* single routines (wrapped in the tap) and the code between wrapped calls
  (unwrapped routines) on every call in the window.
"""
from __future__ import annotations

import copy
import os
import time

import numpy as np

from cedes.dmod import m0_init as m0
from cedes.dmod import static as static_mod
from cedes.dmod.commons import decode
from cedes.dmod.fixtures import RUNS, CallLog
from cedes.dmod.state import Block, compare
from cedes.dmod.static import Static

TAP = os.path.join(RUNS, "d15ma_flattop660_vsg025_zhold_vs1_ipint_tap_early", "calls")
STEPS = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
GATE = 1.0e-9
LOGS = {t: CallLog(t, tap_dir=TAP) for t in STEPS}


def init_static():
    """Big blocks as right after ``dina_init``; ``ves3`` is the only one the warm-up changes."""
    st = Static()
    st["ves3"] = Block(decode("ves3_", static_mod._npz()["init:ves3_"]))
    return st


def _differs(a, b):
    if isinstance(a, (bytes, bytearray)):
        return bytes(a) != bytes(b)
    return not np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def changed_blocks(s0, s1):
    out = set()
    for name, blk in s1.blocks.items():
        ref = s0.blocks.get(name)
        if ref is None or any(_differs(v, ref[k]) for k, v in blk.items()):
            out.add(name)
    return out


def compare_state(mine, pre, post, names=None):
    """Worst relative error over blocks changed by DINA or by us; NaN mismatch counts as inf."""
    if names is None:
        names = changed_blocks(pre, post) | changed_blocks(pre, mine)
    rows = []
    for name in sorted(names):
        rows += compare(name, mine.blocks[name], post.blocks[name])
        for k, v in post.blocks[name].items():
            if isinstance(v, (bytes, bytearray)):
                continue
            if np.any(np.isnan(np.asarray(mine.blocks[name][k], float)) != np.isnan(np.asarray(v, float))):
                rows.append((f"{name}.{k}", np.inf, np.inf))
    worst = max((r[2] for r in rows), default=0.0)
    return worst, rows


def replay(log, routine, i):
    """Callable that writes DINA's post-call blocks of call ``i`` of ``routine``."""
    k0, k1 = log.calls(routine)[i]
    post = log.state_at(k1)
    names = [s[:-1] for s in log.changed_between(k0, k1) if s[:-1] in post.blocks]

    def fn(S, st):
        for n in names:
            S.blocks[n] = copy.deepcopy(post.blocks[n])
    return fn


def controller_input(log):
    """``c_input2`` that makes ``get_contr_signals`` give DINA's ``vchopper`` (inverse of its formula)."""
    s = log.state_at(log.calls("equil")[0][0])
    npf = int(s.pf1.npf)
    return s.cont1.vchopper[:npf] * s.v_turn.pf_turns[:npf] / float(s.c_interface1.tpl_dir)


def gen_dina_order(S, st):
    """Diagnostic only: ``m2_circuit.gen`` with gen.f's sequential sums instead of BLAS."""
    from cedes.dmod import m2_circuit as m2

    if int(S.c_ien_gen.i_en) == 0:
        return m2.gen(S)
    ncam, npf, n = int(S.ves2.ncam), int(S.pf1.npf), int(S.gen1.n_gen)
    S.gen4.psp_gen[:ncam] = S.ves1.psp[:ncam]
    S.gen4.psp_gen[ncam:ncam + npf] = S.pf7.plasma[:npf]
    S.c_ien_gen.i_en = int(S.c_ien_gen.i_en) + 1
    tay = float(S.ge2.tay)
    fu = m0._accumulate(np.zeros(n), S.gen3.a_gen[:n, :n], S.gen5.t_gen0[:n])
    fu = fu - 1.0 * (S.gen4.psp_gen[:n] - S.gen4.psp_gen0[:n])
    fu[ncam:] = fu[ncam:] + S.cont1.vchopper[:npf] * 100.0 * tay
    t = m0._accumulate(np.zeros(n), S.gen2.a1_gen[:n, :n], fu)
    S.gen5.t_gen[:n] = t
    S.ves1.tcam[:ncam] = t[:ncam]
    tok = 0.0
    for v in t[:ncam]:
        tok += v
    S.ves9.tokc = tok
    S.pf1.pf[:npf] = t[ncam:]


TIMES = {}


def timed(name, fn):
    def run(*a, **k):
        t0 = time.perf_counter()
        out = fn(*a, **k)
        TIMES.setdefault(name, []).append(time.perf_counter() - t0)
        return out
    return run


def main():
    ves3_warm = static_mod.block("ves3", "warm")["b"].copy()
    table = []
    memo_at = {}
    st = run_steps(table, memo_at, ves3_warm)
    diag = []
    run_steps(diag, {}, ves3_warm, extra={"gen": gen_dina_order}, quiet=True)
    chained = []
    run_steps(chained, {}, ves3_warm, quiet=True, chain=True)
    diag += [(f"chained {r[0]}",) + r[1:] for r in chained]
    _main_rest(st, table, memo_at, diag)


def run_steps(table, memo_at, ves3_warm, extra=None, quiet=False, chain=False):
    """Whole ``dina2`` steps from DINA's pre-step state (or our previous step with ``chain``);
    hidden locals always from our own previous steps."""
    st = init_static()
    S = None
    for t in STEPS:
        log = LOGS[t]
        memo_at[t] = copy.deepcopy(st.memo)
        pre = log.state_at(0)
        post = log.state_at(len(log.events) - 1)
        S = S if (chain and S is not None) else pre.copy()
        R = m0.registry({"v_sec": replay(log, "v_sec", 0), **(extra or {})})
        R = {k: (timed(k, v) if k != "equil" else v) for k, v in R.items()}
        R["equil"] = lambda S_, st_, R_=R: m0.equil_early(S_, st_, R_)
        vin = controller_input(log) if int(pre.c_ien_dina2.i_en) >= 2 else None
        t0 = time.perf_counter()
        out = m0.dina2(S, st, R, vchopper_V=vin)
        dt = time.perf_counter() - t0
        w, rows = compare_state(S, pre, post)
        if t == 2.0:
            d = np.abs(st["ves3"]["b"] - ves3_warm)
            rel_b = float(d.max() / np.abs(ves3_warm).max())
            rows.append(("ves3.b (cam_t vs start-up dump)", float(d.max()), rel_b))
            w = max(w, rel_b)
        for name, dm, rel in sorted(rows, key=lambda r: -r[2])[:3]:
            if rel > 0 and not quiet:
                print(f"  step t={t}: {name:34s} max|d|={dm:.3e} rel={rel:.3e}")
        nxt = LOGS.get(t + 2.0)
        if nxt is not None:
            w2, _ = compare_state(S, pre, nxt.state_at(0))
            w = max(w, w2)
        assert out["ntay"] == int(post.ge2.ntay)
        worst_var = max(rows, key=lambda r: r[2])[0] if rows else "-"
        table.append((f"dina2 step t={t:g} (worst {worst_var})", 1, w, dt * 1e3))
    return st


def _main_rest(st, table, memo_at, diag):
    R0 = m0.registry()
    # ---------------- wrapped routines, every call
    def run_calls(name, fn, ts=STEPS):
        worst, n, times = 0.0, 0, []
        for t in ts:
            log = LOGS[t]
            st.memo = copy.deepcopy(memo_at[t])
            for k0, k1 in log.calls(name):
                pre, post = log.state_at(k0), log.state_at(k1)
                S = pre.copy()
                t0 = time.perf_counter()
                fn(S, st)
                times.append(time.perf_counter() - t0)
                w, _ = compare_state(S, pre, post)
                worst, n = max(worst, w), n + 1
        table.append((name, n, worst, 1e3 * float(np.mean(times))))

    run_calls("cur_prof", m0.cur_prof)
    run_calls("loopflux", m0.loopflux)
    run_calls("probefield", m0.probefield)

    # ---------------- unwrapped code between tapped events
    def segment(label, t, ev0, ev1, fn):
        log = LOGS[t]
        k0 = [k for k, e in enumerate(log.events) if (e[1], e[2]) == ev0][0]
        k1 = [k for k, e in enumerate(log.events) if (e[1], e[2]) == ev1 and k > k0][0]
        pre, post = log.state_at(k0), log.state_at(k1)
        st.memo = copy.deepcopy(memo_at[t])
        S = pre.copy()
        t0 = time.perf_counter()
        fn(S, st)
        dt = time.perf_counter() - t0
        w, rows = compare_state(S, pre, post)
        for name, dm, rel in sorted(rows, key=lambda r: -r[2])[:2]:
            if rel > 0:
                print(f"  {label} t={t}: {name:30s} max|d|={dm:.3e} rel={rel:.3e}")
        return w, dt

    def seg_table(label, cases):
        res = [segment(label, *c) for c in cases]
        table.append((label, len(res), max(r[0] for r in res), 1e3 * float(np.mean([r[1] for r in res]))))

    def head_grid(S, st_):
        m0.equil_head(S)
        m0.phase_times(S)
        m0.anglep_kav(S)
        m0.angl_p(S)
        m0.one2(S)

    def bound_tok(S, st_):
        m0.pl_bound(S)
        m0.volume_init(S, st_)
        m0.tok_new(S)
        m0.cam_t(S, st_)

    def dina2_pre(t):
        vin = controller_input(LOGS[t]) if t >= 6.0 else None

        def fn(S, st_):
            c = S.c_ien_dina2
            c.i_en = int(c.i_en) + 1
            if int(c.i_init_done) == 0:
                m0.dina2_first_call(S, st_)
            m0.apply_pf_turns(S)
            if int(c.i_en) > 2:
                m0.get_contr_signals(S, vin)
            S.eq12.omega = 1.0
        return fn

    def dina2_post(S, st_):
        S.ge2.ntay = int(S.ge2.ntay) + 1
        S.ge2.tt = float(S.ge2.tt) + float(S.ge2.tay)
        m0.apply_pf_turns(S)
        m0.put_dina_signals(S)

    seg_table("dina2 head: first call, pf_turns, get_contr_signals",
              [(t, ("equil_", -1), ("equil_", 0), dina2_pre(t)) for t in STEPS])
    seg_table("equil_c head + phase times + anglep_kav/angl_p/ONE2",
              [(2.0, ("equil_", 0), ("cur_prof_", 0), head_grid)])
    seg_table("pl_bound + vi/vn + tok_new + cam_t",
              [(2.0, ("cur_prof_", 1), ("shape_pfres_", 0), bound_tok)])
    seg_table("dopp_in (init block)", [(2.0, ("gen_", 1), ("time_gen_", 0), lambda S, s: m0.dopp_in(S, s, R0))])
    seg_table("equil_c head + dopp_in (vacuum)",
              [(t, ("equil_", 0), ("shape_pfres_", 0),
                lambda S, s: (m0.equil_head(S), m0.dopp_in(S, s, R0))) for t in STEPS[1:]])
    seg_table("ntay/tt + put_dina_signals", [(t, ("equil_", 1), ("equil_", 2), dina2_post) for t in STEPS])

    print(f"\n{'routine':58s} {'calls':>5s} {'worst rel':>10s} {'ms/call':>8s}")
    for name, n, w, ms in table:
        flag = "" if w <= GATE else "  FAIL"
        print(f"{name:58s} {n:5d} {w:10.3e} {ms:8.2f}{flag}")
    print("\ndiagnostic: (a) same steps with gen.f's summation order in place of m2_circuit.gen;"
          "\n            (b) chained: our state carried from t=2 (module gen), v_sec replayed")
    for name, n, w, ms in diag:
        print(f"  {name:56s} {w:10.3e}")
    print("\nper-routine wall time inside the whole steps (ms/call):")
    for k in ("anglep_kav", "angl_p", "one2", "cur_prof", "pl_bound", "tok_new", "cam_t", "dopp_in",
              "loopflux", "probefield", "shape_pfres", "inv_gen", "gen", "time_gen", "time_step"):
        if k in TIMES:
            print(f"  {k:12s} n={len(TIMES[k]):2d} {1e3 * np.mean(TIMES[k]):8.3f}")
    bad = [r for r in table if r[2] > GATE]
    print("\nALL PASS" if not bad else f"\n{len(bad)} FAIL")


if __name__ == "__main__":
    main()
