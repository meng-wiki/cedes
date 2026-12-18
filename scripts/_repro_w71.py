"""W71 复现：满密度 1e20 + live 耦合（evolve_density=True）跑 6s。

验证：① sqrt 负数（nue/nui/vi0/ve0 floor）根除；② Ti 是否仍失控（6s <2× 而非 100×）。
对照 nkuai：Ti 6.4keV@75s -> 626keV@81.2s（~100×），伴随 coefficients.py sqrt invalid value。
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
import warnings

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8")
        except Exception:
            pass

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)
if "cedes" not in sys.modules:
    _c = types.ModuleType("cedes")
    _c.__path__ = [os.path.join(repo_root, "cedes")]
    sys.modules["cedes"] = _c

_spec = importlib.util.spec_from_file_location(
    "source_ledger", os.path.join(repo_root, "scripts", "source_ledger.py"))
source_ledger = importlib.util.module_from_spec(_spec)
sys.modules["source_ledger"] = source_ledger
_spec.loader.exec_module(source_ledger)

# 复用 _test_m3_transport.py 的 CONFIG（module 顶层执行但不跑 main）
_t3_spec = importlib.util.spec_from_file_location(
    "_t3", os.path.join(repo_root, "scripts", "_test_m3_transport.py"))
_t3 = importlib.util.module_from_spec(_t3_spec)
sys.modules["_t3"] = _t3
_t3_spec.loader.exec_module(_t3)
CONFIG = _t3.CONFIG

from cedes.tp1d.stage import read_view, read_geom, build_coeff_input  # noqa: E402
from cedes.tp1d.state import TransportState  # noqa: E402
from cedes.tp1d import solver  # noqa: E402
from cedes.tp1d.sources import load_source_configs  # noqa: E402

ckpt = os.path.join(repo_root, "runs", "ecrh-75-80", "state_t75000.pkl")
S, _ = source_ledger.load_state(ckpt)

# 满密度：checkpoint 4.34e19 -> 1.0e20 m⁻³（×2.304）
ne0 = float(S.en1.pne[0]) * 1.0e19
scale = 1.0e20 / ne0
for _f in ("pne", "pd0", "pt0", "ph0"):
    setattr(S.en1, _f, np.asarray(getattr(S.en1, _f), float) * scale)
print(f"[repro_w71] ne0(checkpoint)={ne0:.4g} m⁻³  scale={scale:.4f}  -> ne0={float(S.en1.pne[0])*1e19:.4g} m⁻³")

view = read_view(S)
geom = read_geom(S)
st = TransportState(
    geom=geom, rho=view.rho.copy(), ne=view.ne.copy(), nd=view.nd.copy(),
    nt=view.nt.copy(), te=view.te.copy(), ti=view.ti.copy(),
    zeff=view.zeff.copy(), t_s=75.0)

configs = load_source_configs(CONFIG)
coeff_input = build_coeff_input(S)
recompute = solver.make_recompute(coeff_input, configs, view, source="enit", t_s=75.0)

N_STEPS = 3000   # 6s @ 2ms
print(f"[repro_w71] Ti0={view.ti[0]:.4g} Te0={view.te[0]:.4g}  N_STEPS={N_STEPS}  evolve_density=True")

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    hist, _ = solver.solve(st, recompute, dt=2.0e-3, n_steps=N_STEPS,
                           fixed_dt=True, evolve_density=True)

sqrt_warns = [w for w in caught if "invalid value" in str(w.message)]
n_sqrt = len(sqrt_warns)
for step in (0, 500, 1000, 2000, 3000):
    ti = float(hist["ti"][min(step, N_STEPS - 1)][0])
    te = float(hist["te"][min(step, N_STEPS - 1)][0])
    ne = float(hist["ne"][min(step, N_STEPS - 1)][0]) if "ne" in hist else float("nan")
    print(f"  step={step:4d}  Ti_ax={ti:.5g} eV  Te_ax={te:.5g} eV  ne_ax={ne:.4g}")

ti0 = float(view.ti[0])
ti_end = float(hist["ti"][-1][0])
te_end = float(hist["te"][-1][0])
ratio = ti_end / max(ti0, 1.0)
ok_finite = np.isfinite(ti_end) and np.isfinite(te_end)
print(f"[repro_w71] Ti {ti0:.4g} -> {ti_end:.4g} eV (×{ratio:.3f})  "
      f"sqrt invalid warnings={n_sqrt}  finite={ok_finite}")
print(f"[repro_w71] 判据：无 sqrt 负数（n_sqrt==0）={'PASS' if n_sqrt == 0 else 'FAIL'}  "
      f"Ti 6s 内 <2×（ratio<2）={'PASS' if ratio < 2 else 'FAIL（Ti 失控，物理问题）'}")
