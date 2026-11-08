"""Stop time and Ip rms from a three-row history."""

from cedes.io.adapters.dina_scenario import load_scenario
from tools.ramp_rounds_table import rounds_table, select_round

SCENARIO = "/home/nkuai/data/workarea/DINA-IMAS-iter/machines/iter/15MA_40ka"


def _write(path, times, ip_A):
    lines = ["t_s,Ip_A,Rmin_m"]
    for t, ip in zip(times, ip_A):
        lines.append(f"{t},{ip},4.2")
    path.write_text("\n".join(lines) + "\n")


def test_stop_and_ip_rms(tmp_path):
    sc = load_scenario(SCENARIO)
    times = [3.5, 7.0, 11.2]
    exact = tmp_path / "exact.csv"
    _write(exact, times, [sc.ip_A(t) for t in times])
    off = tmp_path / "off.csv"
    _write(off, times, [sc.ip_A(t) + 1.0e6 for t in times])
    rows = rounds_table([("exact", exact), ("off", off)], SCENARIO)
    assert rows[0]["t_stop"] == 11.2
    assert rows[0]["ip_rms_3p5_11p2"] == 0.0
    assert rows[0]["ip_rms_3p5_stop"] == 0.0
    assert rows[0]["ip_13"] == ""
    assert rows[0]["rmin_g6_20"] == "未到"
    assert abs(rows[1]["ip_rms_3p5_11p2"] - 1.0) <= 1.0e-12
    assert abs(rows[1]["ip_rms_3p5_stop"] - 1.0) <= 1.0e-12


def test_select_uses_rms_inside_one_second():
    early = {"label": "a", "t_stop": 18.9, "ip_rms_3p5_stop": 0.2}
    late = {"label": "b", "t_stop": 19.5, "ip_rms_3p5_stop": 0.8}
    far = {"label": "c", "t_stop": 30.0, "ip_rms_3p5_stop": 2.0}
    assert select_round([early, late], {"a", "b"})["label"] == "a"
    assert select_round([early, far], {"a", "c"})["label"] == "c"
