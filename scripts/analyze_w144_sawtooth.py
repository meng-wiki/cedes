"""W144 sawtooth period + thermal-balance comparison (W137 pre-fix vs W144 post-fix).

Reads runs/<tag>/history.json (hist rows: time_ms/ti0_eV/te0_eV/...) and the
[sawtooth] event lines in runs/<tag>/run.log, then prints period + Ti/Te stats.
"""
import json
import re
import statistics as st


def load_hist(tag):
    d = json.load(open(f"runs/{tag}/history.json"))
    rows = d["hist"]
    t = [float(r["time_ms"]) for r in rows]
    ti = [float(r["ti0_eV"]) for r in rows]
    te = [float(r["te0_eV"]) for r in rows]
    return t, ti, te


def sawtooth_events(tag):
    evs = []
    for line in open(f"runs/{tag}/run.log", encoding="utf-8"):
        m = re.search(r"\[sawtooth\] event @t=([\d.]+) ms .*?q0=([\d.]+)->([\d.]+)", line)
        if m:
            evs.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return evs


def periods(evs):
    ts = [e[0] for e in evs]
    return [round(ts[i + 1] - ts[i], 1) for i in range(len(ts) - 1)]


def stats(v):
    return {
        "mean": round(sum(v) / len(v), 1),
        "peak": round(max(v), 1),
        "min": round(min(v), 1),
    }


for tag in ["w137_75_85", "w144_75_85"]:
    t, ti, te = load_hist(tag)
    evs = sawtooth_events(tag)
    ps = periods(evs)
    print(f"== {tag} ==")
    print(f"  n_steps={len(t)}  t=[{t[0]:.0f},{t[-1]:.0f}] ms")
    print(f"  Ti0 eV: {stats(ti)}")
    print(f"  Te0 eV: {stats(te)}")
    print(f"  Ti0@85s={ti[-1]:.0f} eV  Te0@85s={te[-1]:.0f} eV")
    print(f"  sawtooth events={len(evs)}")
    for e in evs:
        print(f"    @t={e[0]:.0f} ms q0={e[1]:.6f}->{e[2]:.6f}")
    if ps:
        print(f"  periods ms = {ps}  mean={round(sum(ps)/len(ps),1)} "
              f"min={min(ps)} max={max(ps)}")
    print()
