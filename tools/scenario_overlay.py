"""Build a CEDES scenario directory for Scenario_1a from two DINA trees.

Files that 1a has come from ``--target``. Files the scenario reader needs and
1a does not have come from ``--base`` (7.5MA_30ka_ohmic). ``general_data.dat``
is not copied. ``turn.dat`` is the base file only after the 17 turn counts
match. ``codeparam_dina.xml`` and ``codeparam_kmc.xml`` are the base files
with the 1a timing and current limits written into the listed tags.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

_FROM_TARGET = (
    "scr_data.dat",
    "control_data.dat",
    "control_data2.dat",
    "tt_kavin.dat",
    "tt_kavin2.dat",
    "g1.dat",
    "g2.dat",
    "g3.dat",
    "g4.dat",
    "g5.dat",
    "g6.dat",
    "g1_term.dat",
    "g2_term.dat",
    "g3_term.dat",
    "g4_term.dat",
    "g5_term.dat",
    "g6_term.dat",
    "elong_ref.dat",
    "dt_term.dat",
    "volt.dat",
)
_FROM_BASE = (
    "for002_kav",
    "bohm_gbohm.dat",
    "transp_ext.dat",
    "pfres.dat",
    "n_d.dat",
    "dens.dat",
    "emo.dat",
    "ech.dat",
    "gaps_data_ramp",
    "init.dat",
    "dw.dat",
    "kpr.dat",
)
_DINA_TAGS = ("tt_kavin", "Ics1_eob")
_KMC_TAGS = (
    "t_tran2D",
    "tt_rampup",
    "Ics1_eob",
    "Ip_div",
    "ref_ramp",
    "tcont2",
    "dtcont2",
    "max_VS_lim",
    "c_a_tpl1",
    "time_stop",
)


def _find(root: Path, name: str) -> Path | None:
    """``dat/`` layout or a flattened scenario directory."""
    for candidate in (root / "dat" / name, root / name):
        if candidate.is_file():
            return candidate
    return None


def _need(root: Path, name: str) -> Path:
    found = _find(root, name)
    if found is None:
        raise ValueError(f"{name} not found under {root}")
    return found


def numeric_rows(path: Path) -> list[list[float]]:
    """Same selection as ``read_numeric_rows``: a line of real numbers, '!' dropped."""
    rows = []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("!")[0]
        if not line.strip():
            continue
        toks = line.split()
        try:
            rows.append([float(t) for t in toks])
        except ValueError:
            continue
    return rows


def turn_values(path: Path) -> list[float]:
    """Every numeric token, in file order. 1a is 5 + 12, the base is one row of 17."""
    return [value for row in numeric_rows(path) for value in row]


def require_same_turns(target_turn: Path, base_turn: Path) -> None:
    got = turn_values(target_turn)
    base = turn_values(base_turn)
    if len(got) != 17 or len(base) != 17 or any(a != b for a, b in zip(got, base)):
        raise ValueError(
            f"turn.dat counts differ ({len(got)} vs {len(base)}); "
            "refusing to substitute the base file"
        )


def _tables(path: Path) -> dict[str, float]:
    """Header line, then the numeric line under it. A '(unit)' suffix is stripped."""
    pending: list[str] | None = None
    out: dict[str, float] = {}
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        body = raw.split("!")[0].strip()
        if not body:
            continue
        toks = body.split()
        try:
            nums = [float(tok) for tok in toks]
        except ValueError:
            pending = toks
            continue
        if not pending:
            continue
        for name, value in zip(pending, nums):
            out[name.split("(")[0]] = value
        pending = None
    return out


def _lookup(table: dict[str, float], name: str) -> float:
    for key, value in table.items():
        if key.lower() == name.lower():
            return float(value)
    raise KeyError(f"{name} not in {sorted(table)}")


def _fmt(value: float) -> str:
    return format(float(value), ".16g")


def rewrite_tags(text: str, updates: dict[str, float]) -> str:
    """Replace the text of each named leaf tag. Other tags, including gap points, stay."""
    for tag, value in updates.items():
        pattern = re.compile(rf"(<{re.escape(tag)}>)([^<]*)(</{re.escape(tag)}>)")
        text, n = pattern.subn(lambda m, v=value: f"{m.group(1)}{_fmt(v)}{m.group(3)}", text)
        if n < 1:
            raise ValueError(f"tag {tag} not found")
    return text


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _record(rel: str, source: Path, dest: Path, origin: str) -> dict:
    return {"path": rel, "source": str(source), "md5": _md5(dest), "origin": origin}


def _copy(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def control_updates(target: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Xml numbers taken from the target ``tt_kavin*.dat`` and ``control_data2.dat``."""
    tt = _tables(_need(target, "tt_kavin.dat"))
    tt2 = _tables(_need(target, "tt_kavin2.dat"))
    ctrl = _tables(_need(target, "control_data2.dat"))
    t_tran_s = _lookup(tt, "t_tran2D") / 1000.0
    ics1_A = abs(_lookup(tt2, "Ics1_eob")) * 1000.0
    dina = {"tt_kavin": t_tran_s, "Ics1_eob": ics1_A}
    kmc = {
        "t_tran2D": t_tran_s,
        "tt_rampup": _lookup(tt2, "tt_rampup") / 1000.0,
        "Ics1_eob": ics1_A,
        "Ip_div": -abs(_lookup(ctrl, "Ip_div")) * 1.0e6,
        "ref_ramp": _lookup(ctrl, "ref_ramp"),
        "tcont2": _lookup(ctrl, "tcont2"),
        "dtcont2": _lookup(ctrl, "dtcont2"),
        "max_VS_lim": _lookup(ctrl, "max_VS_lim"),
        "c_a_tpl1": _lookup(ctrl, "c_a_tpl1"),
        "time_stop": _lookup(ctrl, "Time_stop"),
    }
    return dina, kmc


def _gamma_files(base: Path) -> list[Path]:
    dat = base / "dat"
    folder = dat if dat.is_dir() else base
    found = sorted(p for p in folder.glob("gamma_z*.dat") if p.is_file())
    if not found:
        raise ValueError(f"no gamma_z*.dat under {base}")
    return found


def build(target: str | Path, base: str | Path, out: str | Path) -> dict:
    target = Path(target)
    base = Path(base)
    out = Path(out)
    target_turn = _need(target, "turn.dat")
    base_turn = _need(base, "turn.dat")
    require_same_turns(target_turn, base_turn)
    dina_updates, kmc_updates = control_updates(target)
    missing = [name for name in _DINA_TAGS if name not in dina_updates]
    missing += [name for name in _KMC_TAGS if name not in kmc_updates]
    if missing:
        raise ValueError(f"control updates missing {missing}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "dat").mkdir(parents=True, exist_ok=True)
    for stale in (
        out / "general_data.dat",
        out / "dat" / "general_data.dat",
        out / "dina_data.dat",
        out / "dat" / "dina_data.dat",
    ):
        if stale.is_file():
            stale.unlink()

    files: list[dict] = []

    def take(source: Path, rel: str, origin: str) -> None:
        dest = out / rel
        _copy(source, dest)
        files.append(_record(rel, source, dest, origin))

    for name in _FROM_TARGET:
        take(_need(target, name), f"dat/{name}", "取自 1a")
    for name in _FROM_BASE:
        take(_need(base, name), f"dat/{name}", "取自 base")
    for path in _gamma_files(base):
        take(path, f"dat/{path.name}", "取自 base")
    take(base_turn, "dat/turn.dat", "取自 base")
    take(_need(base, "wfconfig.xml"), "wfconfig.xml", "取自 base")

    for name, updates in (
        ("codeparam_dina.xml", {k: dina_updates[k] for k in _DINA_TAGS}),
        ("codeparam_kmc.xml", {k: kmc_updates[k] for k in _KMC_TAGS}),
    ):
        source = _need(base, name)
        dest = out / name
        dest.write_text(rewrite_tags(source.read_text(encoding="utf-8"), updates), encoding="utf-8")
        files.append(_record(name, source, dest, "改写过"))

    notes = [
        "general_data.dat was not copied",
        "dina_data.dat was not used; the machine file stays tokamak_config.dat, the same file as the 15MA and ohmic runs",
        "turn.dat: the 17 target counts matched the base row, so the base file was written",
    ]
    manifest = {
        "target": str(target),
        "base": str(base),
        "files": files,
        "notes": notes,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--target", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    manifest = build(args.target, args.base, args.out)
    origins = {}
    for row in manifest["files"]:
        origins[row["origin"]] = origins.get(row["origin"], 0) + 1
    print(f"wrote {args.out}  files={len(manifest['files'])}  {origins}", flush=True)


if __name__ == "__main__":
    main()
