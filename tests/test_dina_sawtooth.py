"""The ITER dina configs do not request a sawtooth. EXL files are not in this test."""

from pathlib import Path

from cedes.config import Config

ROOT = Path(__file__).resolve().parents[1]


def test_iter_dina_configs_leave_sawtooth_off():
    names = (
        "iter_15MA_40ka.yaml",
        "iter_15MA_40ka_kmc.yaml",
        "iter_15MA_40ka_flattop.yaml",
    )
    for name in names:
        cfg = Config.load(ROOT / "configs" / name)
        assert str(cfg.get("scenario", "ramp_model")) == "dina"
        assert cfg.get("sawtooth", "mode", default="off") in (None, "off", False)
