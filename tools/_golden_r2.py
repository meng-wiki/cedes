"""One JAX step at the round-2 code, saved for the off-switch bitwise check."""

from pathlib import Path

import numpy as np

from cedes.config import Config
from cedes.coupling.state import State
from cedes.coupling.step import advance
from cedes.startup.rampup import host_context
from cedes.startup.replay import phase_config

root = Path(__file__).resolve().parents[1]
src = Path(r"C:\Users\mengwq\Desktop\cedes\runs")
cfg = Config.load(root / "configs/14794.yaml")
ctx = host_context(cfg)
state = State.load(src / "r2_h14794" / "state_600.65")
scfg = phase_config(cfg, "step")
raw = dict(scfg.raw)
solver = dict(raw.get("solver") or {})
solver["engine"] = "jax"
solver["orth"] = "cgs2"
raw["solver"] = solver
jcfg = Config(raw=raw, root=scfg.root)
st, rec = advance(state, ctx["tj"], ctx["solver"], ctx["experiment"], ctx["ts"], jcfg, ctx["R_phys"], 1.0)
out = root / "runs" / "golden_r2_jax_600.npz"
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(
    out,
    psi=np.asarray(st.psi_pl), Ie=np.asarray(st.I_e), ff=np.asarray(st.ffprime),
    u=np.asarray(st.u), Ip=rec.Ip, lam=rec.lam, RA=rec.R_A, ZA=rec.Z_A,
    Rin=rec.R_in, Rout=rec.R_out, n_outer=rec.n_outer, n_newton=rec.n_newton_tot,
    n_gmres=rec.n_gmres_tot, n_eval=rec.n_eval_tot, outer_res=rec.outer_res,
)
print("GOLDEN", rec.Ip, rec.n_outer, rec.n_newton_tot, rec.lam)
