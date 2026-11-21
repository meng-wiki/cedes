"""DINA COMMON blocks: static layout scan and snapshot decoding.

The state contract between modules is DINA's own COMMON storage. This file
reads the Fortran sources once, finds every ``common /blk/ ...`` declaration
together with the type and dimension statements of the same program unit,
and lays the block out the way gfortran does (``-freal-4-real-8``, integers
4 bytes, ``-falign-commons``). A layout is accepted only if its byte size
equals the size of the exported symbol in ``libdina.base.so``; blocks that
are declared differently in different units keep the first matching one.

Snapshots written by ``tools/dina_dump_run.py`` store each block as raw
bytes. ``Snapshot`` decodes a block into named NumPy arrays (Fortran
column-major order, 1-based ranges kept in the shape only).
"""
from __future__ import annotations

import functools
import json
import os
import re
from dataclasses import dataclass

import numpy as np

DINA = "/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow"
SRC_DIRS = (
    os.path.join(DINA, "src", "scenario"),
    os.path.join(DINA, "src", "include"),
    os.path.join(DINA, "python", "core"),
)
INC_DIR = os.path.join(DINA, "src", "include")
BASE_LIB = os.path.join(DINA, "python", "core", "libdina.base.so")
LAYOUT_CACHE = os.path.join(os.path.dirname(__file__), "dina_commons.json")

_TYPE_RE = re.compile(
    r"^(integer\*8|integer\*4|integer|real\*8|real\*4|real|double\s*precision|logical\*4|logical|"
    r"complex\*16|complex|character\*\(\*\)|character\*\d+|character|dimension)\b\s*(.*)$",
    re.I,
)


def _logical_lines(path):
    """Fixed-form source to statements; includes are expanded."""
    out = []
    try:
        with open(path, errors="replace") as fh:
            raw = fh.read().splitlines()
    except OSError:
        return out
    free = path.endswith((".f90", ".F90"))
    cur = None
    for line in raw:
        if not line.strip():
            continue
        if free:
            s = line.split("!")[0].rstrip()
            if not s.strip():
                continue
            if cur is not None and cur.endswith("&"):
                cur = cur[:-1] + " " + s.strip().lstrip("&")
            else:
                if cur is not None:
                    out.append(cur)
                cur = s.strip()
            continue
        c0 = line[0]
        if c0 in "cC*!dD":
            continue
        if line.lstrip().startswith("!"):
            continue
        if c0 == "\t":
            body = line[1:]
            if body[:1].isdigit() and body[:1] != "0":
                cur = (cur or "") + " " + body[1:]
                continue
            stmt = body
        else:
            lab = line[:5]
            cont = line[5:6]
            if cont and cont not in " 0":
                cur = (cur or "") + " " + line[6:]
                continue
            stmt = line[6:] if len(line) > 6 else ""
            if not lab.strip() and not line[:6].strip() and len(line) <= 6:
                continue
        if cur is not None:
            out.append(cur)
        cur = stmt
    if cur is not None:
        out.append(cur)
    res = []
    for s in out:
        s = s.split("!")[0].strip()
        if not s:
            continue
        m = re.match(r"include\s+['\"]([^'\"]+)['\"]", s, re.I)
        if m:
            res.extend(_logical_lines(os.path.join(INC_DIR, m.group(1))))
            continue
        res.append(s)
    return res


def _split_top(s):
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def _eval(expr, params):
    e = expr.strip().lower()
    if ":" in e:
        lo, hi = e.split(":", 1)
        return _eval(hi, params) - _eval(lo, params) + 1
    e = re.sub(r"[a-z_][a-z0-9_]*", lambda m: str(params.get(m.group(0), m.group(0))), e)
    if re.search(r"[a-z_]", e):
        raise ValueError(expr)
    return int(eval(e, {"__builtins__": {}}))  # noqa: S307


def _var(decl):
    m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*(\((.*)\))?\s*$", decl)
    if not m:
        return None, None
    return m.group(1).lower(), m.group(3)


def _unit_layouts(lines):
    """Yield (block, [(name, kind, dims)]) for each program unit."""
    params, types, dims, commons = {}, {}, {}, []

    def flush():
        for blk, names in commons:
            vars_ = []
            for nm in names:
                t = types.get(nm)
                if t is None:
                    t = "i4" if nm[0] in "ijklmn" else "f8"
                vars_.append((nm, t, dims.get(nm)))
            yield blk, vars_, dict(params)

    for s in lines:
        low = s.lower()
        if re.match(r"^(\w+\s+)*(subroutine|function|program|block\s*data|module)\b", low) and not low.startswith("end"):
            yield from flush()
            params, types, dims, commons = {}, {}, {}, []
            continue
        m = re.match(r"parameter\s*\((.*)\)\s*$", low)
        if m:
            for item in _split_top(m.group(1)):
                if "=" in item:
                    k, v = item.split("=", 1)
                    try:
                        params[k.strip()] = _eval(v, params)
                    except Exception:
                        pass
            continue
        if low.startswith("common"):
            body = s[6:].strip()
            if not body.startswith("/"):
                body = "// " + body
            for blk, lst in re.findall(r"/\s*([A-Za-z0-9_]*)\s*/([^/]*)", body):
                names = []
                for item in _split_top(lst):
                    nm, dd = _var(item)
                    if nm is None:
                        continue
                    if dd:
                        dims[nm] = dd
                    names.append(nm)
                commons.append((blk.lower(), names))
            continue
        m = _TYPE_RE.match(s.strip())
        if m and not re.match(r"^(real|integer|logical|double\s*precision)\s*(\*\s*\d+)?\s*function\b", low):
            kw = m.group(1).lower().replace(" ", "")
            kind = None
            if kw.startswith("integer*8"):
                kind = "i8"
            elif kw.startswith("integer"):
                kind = "i4"
            elif kw.startswith(("real", "double")):
                kind = "f8"
            elif kw.startswith("logical"):
                kind = "l4"
            elif kw.startswith("complex"):
                kind = "c16"
            elif kw.startswith("character"):
                mm = re.search(r"\*(\d+)", kw)
                kind = f"S{mm.group(1) if mm else 1}"
            rest = m.group(2)
            rest = re.sub(r"^\s*::\s*", "", rest)
            for item in _split_top(rest):
                item = item.split("=")[0]
                nm, dd = _var(item)
                if nm is None:
                    continue
                if kind is not None:
                    types[nm] = kind
                if dd:
                    dims[nm] = dd
    yield from flush()


_SIZE = {"i4": 4, "i8": 8, "f8": 8, "l4": 4, "c16": 16}


def _layout(vars_, params):
    off, rows = 0, []
    for nm, kind, dd in vars_:
        if kind.startswith("S"):
            size, align = int(kind[1:]), 1
        else:
            size = align = _SIZE[kind]
            align = min(align, 8)
        shape = ()
        if dd:
            shape = tuple(_eval(x, params) for x in _split_top(dd))
        n = int(np.prod(shape)) if shape else 1
        if off % align:
            off += align - off % align
        rows.append((nm, kind, list(shape), off))
        off += size * n
    end = off
    if end % 8:
        end += 8 - end % 8
    return rows, off, end


def _symbol_sizes():
    import subprocess

    out = subprocess.run(["nm", "-S", "-D", "--defined-only", BASE_LIB], capture_output=True, text=True).stdout
    sizes = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) == 4 and p[2] in "BD":
            sizes[p[3]] = int(p[1], 16)
    return sizes


def scan(write=True):
    sizes = _symbol_sizes()
    found = {}
    files = []
    for d in SRC_DIRS:
        for fn in sorted(os.listdir(d)):
            if fn.endswith((".f", ".for", ".f90", ".inc")):
                files.append(os.path.join(d, fn))
    for path in files:
        for blk, vars_, params in _unit_layouts(_logical_lines(path)):
            sym = (blk + "_") if blk else "__BLNK__"
            if sym in found or sym not in sizes:
                continue
            try:
                rows, raw, end = _layout(vars_, params)
            except Exception:
                continue
            if sizes[sym] in (raw, end):
                found[sym] = {"vars": rows, "size": sizes[sym], "src": os.path.relpath(path, DINA)}
    if write:
        with open(LAYOUT_CACHE, "w") as fh:
            json.dump(found, fh, indent=0)
    return found, sizes


@functools.lru_cache(maxsize=1)
def layouts():
    if not os.path.exists(LAYOUT_CACHE):
        scan()
    with open(LAYOUT_CACHE) as fh:
        return json.load(fh)


_NP = {"i4": "<i4", "i8": "<i8", "f8": "<f8", "l4": "<i4", "c16": "<c16"}


def decode(sym, raw):
    lay = layouts().get(sym)
    if lay is None:
        raise KeyError(sym)
    buf = np.asarray(raw, dtype=np.uint8).tobytes()
    out = {}
    for nm, kind, shape, off in lay["vars"]:
        if kind.startswith("S"):
            n = int(kind[1:]) * (int(np.prod(shape)) if shape else 1)
            out[nm] = buf[off:off + n]
            continue
        n = int(np.prod(shape)) if shape else 1
        a = np.frombuffer(buf, dtype=_NP[kind], count=n, offset=off)
        out[nm] = a.reshape(shape, order="F").copy() if shape else a[0].item()
    return out


@dataclass
class Snapshot:
    path: str

    def __post_init__(self):
        self._z = np.load(self.path)
        self._cache = {}
        m = re.search(r"t(\d+\.\d+)\.npz$", self.path)
        self.t_ms = float(m.group(1)) if m else float("nan")

    def block(self, name):
        sym = name if name.endswith("_") else name + "_"
        if sym not in self._cache:
            self._cache[sym] = decode(sym, self._z[sym])
        return self._cache[sym]

    def __getitem__(self, key):
        """``snap['eq1.pspl']`` or ``snap['pspl']`` (first block that has it)."""
        if "." in key:
            b, v = key.split(".", 1)
            return self.block(b)[v]
        hits = var_index().get(key.lower())
        if not hits:
            raise KeyError(key)
        return self.block(hits[0])[key.lower()]

    def raw(self, name):
        return self._z[name]


@functools.lru_cache(maxsize=1)
def var_index():
    idx = {}
    for sym, lay in layouts().items():
        for nm, *_ in lay["vars"]:
            idx.setdefault(nm, []).append(sym)
    return idx


def snapshots(run_dir):
    d = os.path.join(run_dir, "dump")
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".npz"))


if __name__ == "__main__":
    found, sizes = scan()
    small = {k: v for k, v in sizes.items() if v < 1_000_000}
    print(f"decoded {len(found)} of {len(sizes)} blocks ({len([k for k in found if k in small])} of {len(small)} small)")
