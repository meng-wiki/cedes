"""Scheduling and configuration of the linearised flat-top steps."""

from __future__ import annotations

import numpy as np
import pytest

from cedes.config import Config
from cedes.coupling import fast_forward as FF


def _cfg(tmp_path, solver):
    import yaml
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"solver": solver}))
    return Config.load(path)


def test_heating_switches_from_ecrh_channels(tmp_path):
    t = np.arange(0.0, 1.0, 0.001)
    on = ((t > 0.4025) & (t < 0.7015)).astype(float) * 20.0
    csv = tmp_path / "e.csv"
    csv.write_text("time,ECRH0_UA,IP_EXP\n" + "\n".join(f"{a},{b},{1.0}" for a, b in zip(t, on)))
    sw = FF.heating_switch_ms(csv, 500.0)
    assert len(sw) == 2
    assert abs(sw[0] - 903.0) < 1.01 and abs(sw[1] - 1202.0) < 1.01


def test_off_by_default_and_option_check(tmp_path):
    assert not FF.enabled(_cfg(tmp_path, {}))
    assert FF.enabled(_cfg(tmp_path, {"fast_forward": "on"}))
    with pytest.raises(ValueError):
        FF.enabled(_cfg(tmp_path, {"fast_forward": "sometimes"}))
    with pytest.raises(ValueError):
        FF.limits(_cfg(tmp_path, {"fast_forward_opts": {"every": 3}}))
    lim = FF.limits(_cfg(tmp_path, {"fast_forward_opts": {"every_ms": 5, "corrector": 1}}))
    assert lim["every_ms"] == 5.0 and lim["corrector"] == 1 and lim["newton_iter"] == FF.DEFAULTS["newton_iter"]


def test_scheduler_window_and_events(tmp_path):
    cfg = _cfg(tmp_path, {"fast_forward": "on",
                          "fast_forward_opts": {"every_ms": 4, "events_ms": [820.0], "heating_events": False}})
    s = FF.Scheduler(cfg)
    assert not s.wants_fast(800.0, 1.0)

    class Rec:
        t_ms, R_A, Z_A, Ip, lam, saw, rho_mix, Phi_b = 800.0, 0.84, 0.0, 5e5, 1.0, True, 0.3, 1.2

    s.set_reference({}, Rec, 1.19, 1.0)
    assert abs(s.ref["dphi_dt"] - 0.01) < 1e-12
    assert s.wants_fast(800.0, 1.0) and s.wants_fast(803.0, 1.0)
    assert not s.wants_fast(804.0, 1.0)
    Rec.t_ms = 815.0
    s.set_reference({}, Rec, 1.2, 1.0)
    assert s.wants_fast(815.0, 1.0)
    assert not s.wants_fast(816.0, 1.0)  # 817 is within 3 ms of the event at 820
    s.rejected("lambda changed 1.2e-3")
    s.rejected("lambda changed 4e-3")
    assert s.summary()["reasons"] == {"lambda changed": 2}
