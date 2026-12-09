"""Read KMC matrices out of the generated t15_2 C sources. No compiler.

The struct field order in ``t15_2.h`` cuts the positional initializer in
``t15_2_data.c``. VS.contr is then expanded to dense A, B, C, D with the
sparsity written out in ``t15_2.c`` (output around line 3622, update around
line 7655).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

_NUM = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_FIELD = re.compile(r"real_T\s+([A-Za-z_][A-Za-z0-9_]*)(?:\[(\d+)\])?\s*;")


def struct_fields(header: str) -> list[tuple[str, int]]:
    start = header.find("struct Parameters_t15_2_")
    if start < 0:
        raise ValueError("Parameters_t15_2_ not found")
    end = header.find("struct tag_RTM_t15_2", start)
    body = header[start:end]
    fields = [(m.group(1), int(m.group(2) or 1)) for m in _FIELD.finditer(body)]
    if not fields:
        raise ValueError("no real_T fields in Parameters_t15_2_")
    return fields


def _initializer_body(source: str) -> str:
    key = "t15_2_P ="
    start = source.find(key)
    if start < 0:
        raise ValueError("t15_2_P initializer not found")
    i = source.find("{", start)
    depth = 0
    for k in range(i, len(source)):
        if source[k] == "{":
            depth += 1
        elif source[k] == "}":
            depth -= 1
            if depth == 0:
                return source[i + 1:k]
    raise ValueError("unclosed t15_2_P initializer")


def _values(body: str) -> list[float | list[float]]:
    i = 0
    n = len(body)
    out: list[float | list[float]] = []

    def skip() -> None:
        nonlocal i
        while i < n and body[i] in " \t\r\n,":
            i += 1

    def number() -> float:
        nonlocal i
        skip()
        m = _NUM.match(body, i)
        if not m:
            raise ValueError(f"expected a number at {body[i:i+40]!r}")
        i = m.end()
        return float(m.group(0))

    while True:
        skip()
        if i >= n:
            break
        if body[i] == "{":
            i += 1
            group = []
            while True:
                skip()
                if i < n and body[i] == "}":
                    i += 1
                    break
                group.append(number())
            out.append(group)
        else:
            out.append(number())
    return out


def split_parameters(header_text: str, data_text: str) -> dict[str, np.ndarray]:
    fields = struct_fields(header_text)
    chunks = _values(_initializer_body(data_text))
    if len(chunks) != len(fields):
        raise ValueError(f"{len(chunks)} initializer items for {len(fields)} fields")
    named = {}
    for (name, size), chunk in zip(fields, chunks):
        if size == 1:
            if isinstance(chunk, list):
                raise ValueError(f"{name} is a scalar but the initializer is a group")
            named[name] = np.asarray([chunk], dtype=np.float64)
        else:
            if not isinstance(chunk, list) or len(chunk) != size:
                got = len(chunk) if isinstance(chunk, list) else 1
                raise ValueError(f"{name} wants {size} numbers, got {got}")
            named[name] = np.asarray(chunk, dtype=np.float64)
    return named


def _put(mat: np.ndarray, row: int, cols: list[int], coef: np.ndarray) -> None:
    if len(cols) != coef.size:
        raise ValueError(f"row {row}: {len(cols)} columns and {coef.size} coefficients")
    for c, a in zip(cols, coef):
        mat[row, int(c)] = float(a)


def vs_dense(coef: dict[str, np.ndarray], prefix: str = "VScontr") -> dict[str, np.ndarray]:
    """Dense state-space matrices for VS.contr (9 states) or the pattern shared with it.

    A has 34 stored numbers. Rows 0–2 touch states 0, 1, 2, 7. Rows 3–6 touch
    states 3–7. Row 7 touches state 7. Row 8 touches state 8. B is 9×2 with
    the last two rows each missing one input. C rows use the column lists in
    the generated output code.
    """
    Acoef = coef[f"{prefix}_A"]
    Bcoef = coef[f"{prefix}_B"]
    Ccoef = coef[f"{prefix}_C"]
    Dcoef = coef[f"{prefix}_D"]
    n = 9 if prefix == "VScontr" else 8
    A = np.zeros((n, n), dtype=np.float64)
    B = np.zeros((n, 2), dtype=np.float64)
    # Rows 0, 1, 2: four A coefficients, states 0, 1, 2, 7, then two B.
    for r in range(3):
        _put(A, r, [0, 1, 2, 7], Acoef[4 * r:4 * r + 4])
        B[r, 0] = Bcoef[2 * r]
        B[r, 1] = Bcoef[2 * r + 1]
    # Rows 3..6: five A coefficients on states 3, 4, 5, 6, 7.
    for k, r in enumerate(range(3, 7)):
        _put(A, r, [3, 4, 5, 6, 7], Acoef[12 + 5 * k:12 + 5 * k + 5])
        B[r, 0] = Bcoef[6 + 2 * k]
        B[r, 1] = Bcoef[7 + 2 * k]
    if prefix == "VScontr":
        A[7, 7] = Acoef[32]
        A[8, 8] = Acoef[33]
        B[7, 0] = Bcoef[14]
        B[8, 1] = Bcoef[15]
        C = np.zeros((2, 9), dtype=np.float64)
        _put(C, 0, [3, 4, 5, 6, 7], Ccoef[0:5])
        _put(C, 1, [0, 1, 2, 7, 8], Ccoef[5:10])
    else:
        A[7, 7] = Acoef[32]
        B[7, 0] = Bcoef[14]
        C = np.zeros((2, 8), dtype=np.float64)
        _put(C, 0, [3, 4, 5, 6, 7], Ccoef[0:5])
        _put(C, 1, [0, 1, 2, 7], Ccoef[5:9])
    D = np.asarray(Dcoef, dtype=np.float64).reshape(2, 2)
    return {"A": A, "B": B, "C": C, "D": D}


def _sparse_rows(source: str, letter: str, token: str) -> list[tuple[int, list[int], int]]:
    """(row, columns, coefficient offset) for one factor.

    The offset is the ``&t15_2_P.<token>[offset]`` written next to the column
    list. A term that is not inside a column list is applied later by index.
    """
    found = []
    pattern = re.compile(
        rf"static const int_T col{letter}idxRow(\d+)\[\d+\] = \{{([^}}]+)\}};"
    )
    offset_re = re.compile(rf"t15_2_P\.{re.escape(token)}(?:\[(\d+)\])?")
    for match in pattern.finditer(source):
        window = source[match.end():match.end() + 700]
        off = offset_re.search(window)
        if off is None:
            continue
        # The first mention can be a later row if the window is too wide. Require
        # the pointer before the next column list.
        cut = window.find("static const int_T")
        if cut > 0:
            window = window[:cut]
            off = offset_re.search(window)
            if off is None:
                continue
        cols = [int(x) for x in match.group(2).replace("\n", " ").split(",") if x.strip()]
        found.append((int(match.group(1)), cols, int(off.group(1) or 0)))
    found.sort()
    if not found:
        raise ValueError(f"no {letter} rows for {token}")
    return found


def _dense_from_rows(coef: np.ndarray, rows: list[tuple[int, list[int]]], n_col: int, source: str, token: str, n_row: int) -> np.ndarray:
    mat = np.zeros((n_row, n_col), dtype=np.float64)
    used = set()
    for r, cols, offset in rows:
        take = coef[offset:offset + len(cols)]
        if take.size != len(cols):
            raise ValueError(f"{token} row {r} wants {len(cols)} values at {offset}")
        for c, value in zip(cols, take):
            mat[r, int(c)] += float(value)
        used.update(range(offset, offset + len(cols)))
    explicit = re.compile(
        rf"(?:xnew|t15_2_B\.\w+)\[(\d+)\]\s*\+?=\s*\(t15_2_P\.{re.escape(token)}\[(\d+)\]\)\s*\*\s*[\w.]+\[(\d+)\]"
    )
    for row_s, idx_s, col_s in explicit.findall(source):
        idx = int(idx_s)
        if idx in used:
            continue
        row, col = int(row_s), int(col_s)
        if row >= mat.shape[0] or col >= n_col:
            raise ValueError(f"{token} explicit term ({row},{col}) outside {mat.shape}")
        mat[row, col] += float(coef[idx])
        used.add(idx)
    missing = [i for i in range(coef.size) if i not in used]
    if missing:
        raise ValueError(f"{token} left coefficients {missing[:8]} unused ({len(missing)})")
    return mat


def ss_dense(source: str, named: dict[str, np.ndarray], prefix: str, n_state: int, n_in: int, n_out: int):
    """Rebuild A, B, C, D from the column lists in ``t15_2.c``."""
    A = _dense_from_rows(named[f"{prefix}_A"], _sparse_rows(source, "A", f"{prefix}_A"), n_state, source, f"{prefix}_A", n_state)
    B = _dense_from_rows(named[f"{prefix}_B"], _sparse_rows(source, "B", f"{prefix}_B"), n_in, source, f"{prefix}_B", n_state)
    C = _dense_from_rows(named[f"{prefix}_C"], _sparse_rows(source, "C", f"{prefix}_C"), n_state, source, f"{prefix}_C", n_out)
    if f"{prefix}_D" in named and named[f"{prefix}_D"].size:
        D = _dense_from_rows(named[f"{prefix}_D"], _sparse_rows(source, "D", f"{prefix}_D"), n_in, source, f"{prefix}_D", n_out)
    else:
        D = np.zeros((n_out, n_in), dtype=np.float64)
    if A.shape != (n_state, n_state) or C.shape[0] != n_out:
        raise ValueError(f"{prefix} shapes A {A.shape} C {C.shape} B {B.shape} D {D.shape}")
    return A, B, C, D


def extract(dina_root: str | Path) -> dict[str, np.ndarray]:
    root = Path(dina_root)
    header = (root / "src/controllers/kmc/t15_2.h").read_text(encoding="utf-8", errors="replace")
    data = (root / "src/controllers/kmc/t15_2_data.c").read_text(encoding="utf-8", errors="replace")
    source = (root / "src/controllers/kmc/t15_2.c").read_text(encoding="utf-8", errors="replace")
    named = split_parameters(header, data)
    out = {}
    for key in (
        "Divcontr_A", "Divcontr_B", "Divcontr_C", "Divcontr_D",
        "Limcontr_A", "Limcontr_B", "Limcontr_C", "Limcontr_D",
        "Currcontr_A", "Currcontr_B", "Currcontr_C",
        "VScontr_A", "VScontr_B", "VScontr_C", "VScontr_D",
        "VScontrhl_A", "VScontrhl_B", "VScontrhl_C", "VScontrhl_D",
        "Div_rdcontr_A", "Div_rdcontr_B", "Div_rdcontr_C", "Div_rdcontr_D",
        "Currtermcontr_A", "Currtermcontr_B", "Currtermcontr_C",
        "wz1_Value",
    ):
        out[key] = named[key]
    vs = vs_dense(named, "VScontr")
    hl = vs_dense(named, "VScontrhl")
    out["VS_A"], out["VS_B"], out["VS_C"], out["VS_D"] = vs["A"], vs["B"], vs["C"], vs["D"]
    out["VShl_A"], out["VShl_B"], out["VShl_C"], out["VShl_D"] = hl["A"], hl["B"], hl["C"], hl["D"]
    blocks = {
        "Lim": ("Limcontr", 46, 20, 11),
        "Div": ("Divcontr", 32, 20, 11),
        "Curr": ("Currcontr", 11, 11, 11),
    }
    for key, (prefix, ns, nin, nout) in blocks.items():
        A, B, C, D = ss_dense(source, named, prefix, ns, nin, nout)
        out[f"{key}_A"], out[f"{key}_B"], out[f"{key}_C"], out[f"{key}_D"] = A, B, C, D
    out["Constant_Value"] = named["Constant_Value"]
    return out


def check(mats: dict[str, np.ndarray]) -> None:
    expect = {
        "Divcontr_A": 572, "Divcontr_B": 352, "Divcontr_C": 205, "Divcontr_D": 171,
        "VScontr_A": 34, "VScontr_B": 16, "VScontr_C": 10, "VScontr_D": 4,
        "Limcontr_A": 2116, "Currcontr_A": 121, "Currcontr_C": 121,
    }
    for name, n in expect.items():
        if mats[name].size != n:
            raise AssertionError(f"{name} has {mats[name].size} numbers, expected {n}")
    if abs(float(mats["Divcontr_A"][0]) - 0.83613775) > 1e-8:
        raise AssertionError(f"Divcontr_A[0]={mats['Divcontr_A'][0]}")
    D = mats["VS_D"]
    ref = np.array([[0.0003330783, -50371.85], [-85.87954, 1197.782]])
    if not np.allclose(D, ref, rtol=0, atol=1e-4):
        raise AssertionError(f"VS D is {D}")
    Dhl = mats["VShl_D"]
    refhl = np.array([[0.0001256986, -27597.38], [-57.13797, 547.7637]])
    if not np.allclose(Dhl, refhl, rtol=0, atol=1e-4):
        raise AssertionError(f"VS hl D is {Dhl}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Extract KMC matrices from t15_2 C sources.")
    p.add_argument("--dina", default="/home/nkuai/data/workarea/DINA-IMAS-iter")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    mats = extract(args.dina)
    check(mats)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **mats)
    print(f"wrote {path}  VS_D={mats['VS_D'].ravel()}")


if __name__ == "__main__":
    main()
