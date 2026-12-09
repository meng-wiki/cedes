"""The breakdown-circle radius is an argument. The default stays 0.50."""

from cedes.dina import a_dina


def test_ptoke0_eu_defaults_to_half_metre(monkeypatch):
    seen = {}

    def fake_run(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs

    monkeypatch.setattr(a_dina, "run", fake_run)
    a_dina.main(["--end", "0"])
    assert seen["kwargs"]["ptoke0_eu_m"] == 0.50


def test_ptoke0_eu_flag(monkeypatch):
    seen = {}

    def fake_run(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs

    monkeypatch.setattr(a_dina, "run", fake_run)
    a_dina.main(["--end", "0", "--ptoke0-eu", "1.6"])
    assert seen["kwargs"]["ptoke0_eu_m"] == 1.6
