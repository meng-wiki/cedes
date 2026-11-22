"""Translate DINA's KMC controller ``t15_2`` (Simulink Coder 8.5 C) to Python.

Reads ``src/controllers/kmc/{t15_2.c,t15_2.h,t15_2_data.c}`` of the DINA
repository and writes

* ``cedes/dmod/kmc_t15_2.py``: ``step`` (``t15_2_step``) and ``init_states``
  (the state part of ``t15_2_initialize``), statement by statement, same
  operation order;
* ``cedes/dmod/data/kmc/t15_2_params.npz``: ``t15_2_P`` and the struct layouts.

``--rev WORKTREE`` (default) takes ``t15_2.c`` from the working tree: the v8
controller (``kmc_*`` globals: limiter kappa gain, divertor VS gain, VS3 z
gain, Ip integrator) that the reference run's ``libs/v8/libdina.so`` was built
from, without the two "40 s" edits made after that run (``drop_after_reference``).
``--rev HEAD`` gives the original model (``libdina.base.so``).

Only needed when the C changes; the run uses the generated files.

    python tools/kmc_c2py.py [--dina /path/to/DINA-IMAS-standalone-workflow] [--rev WORKTREE]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PY = os.path.join(ROOT, "cedes", "dmod", "kmc_t15_2.py")
OUT_NPZ = os.path.join(ROOT, "cedes", "dmod", "data", "kmc", "t15_2_params.npz")
KMC = "src/controllers/kmc"

STRUCTS = {"BlockIO_t15_2": "B", "D_Work_t15_2": "DW", "ExternalInputs_t15_2": "U",
           "ExternalOutputs_t15_2": "Y", "Parameters_t15_2": "P"}
GLOBALS = {"t15_2_B": "B", "t15_2_DWork": "DW", "t15_2_U": "U", "t15_2_Y": "Y", "t15_2_P": "P"}
INT_TYPES = {"boolean_T", "uint8_T", "uint32_T", "int32_T", "int_T"}


def git_show(dina, rev, rel):
    if rev == "WORKTREE":
        with open(os.path.join(dina, rel)) as fh:
            return fh.read()
    return subprocess.run(["git", "-C", dina, "show", f"{rev}:{rel}"], capture_output=True,
                          text=True, check=True).stdout


def parse_kmc_globals(src):
    """File-scope ``kmc_*`` variables of the v8 ``t15_2.c`` -> ``{name: initial value}``."""
    out = {}
    for m in re.finditer(r"^(?:static\s+)?(?:const\s+)?(real_T|int|FILE\s*\*)\s*(kmc_\w+)(\[\d+\])?\s*=\s*(.*?);",
                         src, flags=re.M | re.S):
        typ, name, dim, val = m.groups()
        if typ.startswith("FILE"):
            out[name] = None
        elif dim:
            out[name] = [float(x) for x in re.split(r"[\s,{}]+", val) if x]
        else:
            out[name] = float(val) if typ == "real_T" else int(val)
    return out


def strip_comments(src):
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def parse_structs(h):
    h = strip_comments(h)
    out = {}
    blocks = [(m.group(2), m.group(1)) for m in re.finditer(r"typedef struct \{(.*?)\}\s*(\w+);", h, flags=re.S)]
    blocks += [(m.group(1), m.group(2)) for m in re.finditer(r"struct (Parameters_t15_2)_ \{(.*?)\};", h, flags=re.S)]
    for name, members in blocks:
        if name not in STRUCTS:
            continue
        fields = []
        for d in members.split(";"):
            d = d.strip()
            if not d:
                continue
            mm = re.fullmatch(r"(\w+)\s+(\w+)((?:\[\d+\])*)", d)
            if not mm:
                raise ValueError(f"{name}: cannot parse member {d!r}")
            dims = [int(x) for x in re.findall(r"\[(\d+)\]", mm.group(3))]
            fields.append((mm.group(2), mm.group(1), int(np.prod(dims)) if dims else 0))
        out[STRUCTS[name]] = fields
    return out


def parse_params(data_c, fields):
    body = strip_comments(data_c)
    body = body[body.index("t15_2_P = {") + len("t15_2_P = {"):]
    body = body[:body.index("};")]
    toks = [t for t in re.split(r"[\s,{}]+", body) if t]
    vals = [float(re.sub(r"[UuFfLl]+$", "", t)) for t in toks]
    params, k = {}, 0
    for name, typ, n in fields:
        if n == 0:
            params[name] = vals[k]
            k += 1
        else:
            params[name] = np.array(vals[k:k + n], dtype=np.float64)
            k += n
    if k != len(vals):
        raise ValueError(f"t15_2_P: {len(vals)} values for {k} slots")
    return params


# ------------------------------------------------------------------ C -> Python
class Translator:
    def __init__(self, layout):
        self.types = {}
        for s, fields in layout.items():
            for name, typ, n in fields:
                self.types[(s, name)] = typ
        self.out = []
        self.ind = 1
        self.consts = []
        self.ptrs = [{}]
        self.locals_arr = set()

    # ---------------------------------------------------------- tokenizing
    @staticmethod
    def items(src):
        """Statements, '{' and '}' in order; parentheses and initializer braces kept."""
        i, n, buf, par = 0, len(src), [], 0
        out = []
        while i < n:
            c = src[i]
            if c == "(":
                par += 1
            elif c == ")":
                par -= 1
            if par == 0 and c == "=" and src[i + 1:i + 2] != "=" and src[i - 1] not in "=!<>+-*/":
                j = i + 1
                while src[j].isspace():
                    j += 1
                if src[j] == "{":
                    k = src.index("}", j)
                    buf.append(src[i:k + 1])
                    i = k + 1
                    continue
            if par == 0 and c in "{};":
                s = "".join(buf).strip()
                if c == ";":
                    out.append(("s", s))
                else:
                    if s:
                        out.append(("h", s))
                    out.append((c, None))
                buf = []
            else:
                buf.append(c)
            i += 1
        if "".join(buf).strip():
            raise ValueError("trailing text")
        return out

    # ---------------------------------------------------------- expressions
    def expr(self, e):
        e = e.strip()
        for g, a in GLOBALS.items():
            e = re.sub(r"\b%s\." % g, a + ".", e)
        e = re.sub(r"(?<![\w.])(kmc_\w+)", r"K.\1", e)
        e = re.sub(r"\bNULL\b", "None", e)
        e = re.sub(r"\b(K\.kmc_\w+)\s*==\s*None", r"\1 is None", e)
        e = re.sub(r"\b(K\.kmc_\w+)\s*!=\s*None", r"\1 is not None", e)
        e = re.sub(r"\b(\d+)[Uu]\b", r"\1", e)
        e = re.sub(r"rt_urand_Upu32_Yd_f_pw_snf\s*\(\s*&\s*DW\.RandSeed\s*\)", "_urand(DW)", e)
        for typ, fn in (("real_T", "_f"), ("uint8_T|int32_T|int_T|uint32_T|boolean_T", "_i")):
            e = re.sub(r"\((?:%s)\)\s*\(" % typ, fn + "(", e)
            e = re.sub(r"\((?:%s)\)\s*([\w.]+(?:\[[^\[\]]*\])?)" % typ, fn + r"(\1)", e)
        e = e.replace("&&", " and ").replace("||", " or ")
        e = re.sub(r"!(?!=)", " not ", e)
        e = re.sub(r"\bfabs\(", "abs(", e)
        e = re.sub(r"\bsqrt\(", "_sqrt(", e)
        e = re.sub(r"\bfloor\(", "_floor(", e)
        if "?" in e or "++" in e or "--" in e or re.search(r"(?<![\w\]\)])\*", e):
            e = self.ptr_expr(e)
        e = self.ptr_index(e)
        return e

    def ptr_index(self, e):
        for p, (arr, off) in self.cur_ptrs().items():
            e = re.sub(r"(?<![\w.])%s\[" % p, f"{arr}[{off} + ", e)
        return e

    def cur_ptrs(self):
        d = {}
        for x in self.ptrs:
            d.update(x)
        return d

    def ptr_expr(self, e):
        """``(*p++)`` -> ``A[p_o]`` with ``p_o += 1`` after the statement."""
        post = []

        def deref_inc(m):
            p = m.group(1)
            arr, off = self.cur_ptrs()[p]
            post.append(off)
            return f"{arr}[{off}]"

        e = re.sub(r"\(\*(\w+)\+\+\)", deref_inc, e)
        e = re.sub(r"(?<![\w\])])\*(\w+)\+\+", deref_inc, e)
        if "?" in e or "++" in e or "--" in e:
            raise ValueError(f"unsupported expression: {e}")
        self._post.extend(post)
        return e

    # ---------------------------------------------------------- statements
    def emit(self, line):
        self.out.append("    " * self.ind + line)

    def target_type(self, lhs):
        m = re.match(r"(B|DW|U|Y|P)\.(\w+)", lhs)
        return self.types.get((m.group(1), m.group(2))) if m else None

    def stmt(self, s):
        self._post = []
        s = re.sub(r"\s+", " ", s).strip()
        if s == "rand_start()":
            self.emit("_rand_start(DW, P)")
            return
        m = re.fullmatch(r"sfun\((\d+)\)", s)
        if m:
            self.emit(f"sfun({m.group(1)})")
            return
        if not s or s.startswith("(void) memset((void *) &t15_2_M") or "printf" in s:
            return
        if s.startswith("t15_2_M->Timing.t[0]") or re.fullmatch(r"fclose\(f2?\)", s):
            return
        # kmc_ipint.csv log: only whether it is open matters (it gates the log clock)
        m = re.fullmatch(r"(kmc_\w+)\s*=\s*fopen\(.*\)", s)
        if m:
            self.emit(f"K.{m.group(1)} = 1")
            return
        if re.fullmatch(r"(fflush|fclose)\(kmc_\w+\)", s):
            if s.startswith("fclose"):
                self.emit(f"K.{s[7:-1]} = None")
            return
        if re.match(r"(f|f2)\s*=\s*fopen", s) or s.startswith("rtmSetStopRequested"):
            if s.startswith("rtmSetStopRequested"):
                self.emit("stop[0] = 1")
            return
        m = re.fullmatch(r"static const int_T (\w+)\[(\d+)\] = \{(.*)\}", s, flags=re.S)
        if m:
            name = f"_C{len(self.consts)}"
            vals = [int(x) for x in m.group(3).replace("\n", " ").split(",")]
            self.consts.append((name, vals))
            self.ptrs[-1][m.group(1)] = (name, "0")
            self._alias = getattr(self, "_alias", {})
            return
        m = re.fullmatch(r"(?:const )?(?:real_T|int_T)\s*\*\s*(?:const )?(\w+)\s*=\s*(&)?\s*([\w.]+)(?:\[(\w+)\])?", s)
        if m:
            p, amp, arr, idx = m.groups()
            arr = self.expr(arr)
            if arr in self.cur_ptrs():
                arr, base = self.cur_ptrs()[arr][0], self.cur_ptrs()[arr][1]
            var = f"_o_{p}"
            self.ptrs[-1][p] = (arr, var)
            self.emit(f"{var} = {self.expr(idx) if idx else '0'}")
            return
        m = re.fullmatch(r"(?:real_T|int_T|int32_T|uint32_T)\s+(\w+)\[(\d+)\]", s)
        if m:
            self.emit(f"{m.group(1)} = [0.0] * {m.group(2)}")
            return
        m = re.fullmatch(r"(?:int_T|int32_T|uint32_T|int)\s+(\w+)\s*=\s*(.+)", s)
        if m:
            self.emit(f"{m.group(1)} = {self.expr(m.group(2))}")
            return
        m = re.fullmatch(r"real_T\s+(\w+)\s*=\s*(.+)", s)
        if m:
            self.emit(f"{m.group(1)} = _f({self.expr(m.group(2))})")
            return
        if re.fullmatch(r"(?:real_T|int_T|int32_T|uint32_T|boolean_T|int)\s+\w+", s):
            return
        m = re.fullmatch(r"(?:\(void\)\s*)?memcpy\(\s*&?([\w.]+)(?:\[(.+?)\])?\s*,\s*&?([\w.]+)(?:\[(.+?)\])?\s*,\s*(.+)\)", s, flags=re.S)
        if m:
            d, di, src, si, size = m.groups()
            size = re.sub(r"\s+", "", size)
            mm = re.fullmatch(r"(?:(\d+)U?\*sizeof\(real_T\)|sizeof\(real_T\)\*(\d+)U?)", size)
            n = int(mm.group(1) or mm.group(2))
            d, src = self.expr(d), self.expr(src)
            di = self.expr(di) if di else "0"
            si = self.expr(si) if si else "0"
            self.emit(f"{d}[{di}:{di} + {n}] = {src}[{si}:{si} + {n}]")
            return
        m = re.fullmatch(r"LookUp_real_T_real_T\(\s*&\s*\(?([^,]+?)\)?\s*,\s*&?([\w.]+)(?:\[(.+?)\])?\s*,\s*(.+?)\s*,\s*&?([\w.]+)(?:\[(.+?)\])?\s*,\s*(\d+)U\)", s, flags=re.S)
        if m:
            out, ya, yi, u, xa, xi, n = m.groups()
            self.emit(f"{self.expr(out)} = _lookup({self.expr(ya)}, {self.expr(yi) if yi else '0'}, "
                      f"{self.expr(u)}, {self.expr(xa)}, {self.expr(xi) if xi else '0'}, {n})")
            return
        m = re.fullmatch(r"(.+?)\s*(\+=|=)\s*(.+)", s, flags=re.S)
        if m and not re.match(r".*[=!<>]$", m.group(1)):
            lhs, op, rhs = m.groups()
            lhs = lhs.strip()
            if lhs.startswith("*"):
                p = lhs[1:]
                arr, off = self.cur_ptrs()[p]
                lhs_py = f"{arr}[{off}]"
            else:
                lhs_py = self.expr(lhs)
            rhs_py = self.expr(rhs)
            typ = self.target_type(lhs_py)
            if op == "=" and typ == "boolean_T":
                rhs_py = f"_b({rhs_py})"
            elif op == "=" and typ in ("uint8_T", "uint32_T", "int32_T"):
                rhs_py = f"_i({rhs_py})"
            self.emit(f"{lhs_py} {op} {rhs_py}")
            for off in self._post:
                self.emit(f"{off} += 1")
            return
        raise ValueError(f"unsupported statement: {s}")

    def header(self, h):
        h = re.sub(r"\s+", " ", h).strip()
        m = re.fullmatch(r"for \((\w+)\s*=\s*(\w+);\s*\1\s*<\s*(\w+);\s*\1\+\+\)", h)
        if m:
            return f"for {m.group(1)} in range({m.group(2)}, {m.group(3)}):"
        m = re.fullmatch(r"while \((\w+)--\)", h)
        if m:
            return f"for _ in range({m.group(1)}):"
        m = re.fullmatch(r"(?:\}\s*)?else if \((.*)\)", h, flags=re.S)
        if m:
            return f"elif {self.expr(m.group(1))}:"
        m = re.fullmatch(r"if \((.*)\)", h, flags=re.S)
        if m:
            return f"if {self.expr(m.group(1))}:"
        if h == "else":
            return "else:"
        raise ValueError(f"unsupported header: {h}")

    def body(self, src):
        its = self.items(src)
        pending = None
        start_len = []
        k = 0
        while k < len(its):
            kind, s = its[k]
            if kind == "h":
                pending = self.header(s)
            elif kind == "{":
                if pending is None:
                    start_len.append(("bare", len(self.out)))
                    self.ptrs.append({})
                else:
                    if pending.startswith(("elif", "else")) and self.out and self.out[-1].strip() == "":
                        pass
                    self.emit(pending)
                    self.ind += 1
                    start_len.append(("blk", len(self.out)))
                    self.ptrs.append({})
                    pending = None
            elif kind == "}":
                typ, n0 = start_len.pop()
                self.ptrs.pop()
                if typ == "blk":
                    if len(self.out) == n0:
                        self.emit("pass")
                    self.ind -= 1
            else:
                if pending is not None:
                    raise ValueError(f"header without brace: {pending} / {s}")
                self.stmt(s)
            k += 1


def drop_after_reference(c, head):
    """Undo the two "40 s" edits made to ``t15_2.c`` after the reference run.

    The reference run ended 2026-11-19 20:54 and ``t15_2.c`` was edited at
    21:33: from 40 s the Ip reference stopped latching at CS1 end of burn
    (S19) and the S15 ``c_eob`` gain was held at 1. The reference run shows the
    latch (Ip ramps down after the CS1 end of burn at 47.192 s), so S19 is
    taken from ``head`` and the S15 hold is dropped. Every other v8 edit stays.
    """
    s19 = head[head.index("  /* Switch: '<S19>/c_eob' */"):head.index("  /* Sum: '<S14>/Add1' */")]
    a = c.index("  /* Before 40 s, S19 is unchanged")
    b = c.index("  /* Sum: '<S14>/Add1' */", a)
    c = c[:a] + s19 + c[b:]
    a = c.index("  /* After 40 s, the u_e<1 branch")
    b = c.index("  /* Product: '<S15>/Divide2' */", a)
    return c[:a] + c[b:]


def fix_else(src):
    """Generated C puts ``else`` / ``else if`` after ``}``; make them headers."""
    return re.sub(r"\}\s*else", "} else", src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dina", default="/home/ubuntu/mengwq/DINA-IMAS-standalone-workflow")
    ap.add_argument("--rev", default="WORKTREE")
    args = ap.parse_args()

    c = git_show(args.dina, args.rev, f"{KMC}/t15_2.c")
    if args.rev == "WORKTREE":
        c = drop_after_reference(c, git_show(args.dina, "HEAD", f"{KMC}/t15_2.c"))
    h = git_show(args.dina, args.rev, f"{KMC}/t15_2.h")
    data = git_show(args.dina, args.rev, f"{KMC}/t15_2_data.c")
    layout = parse_structs(h)
    params = parse_params(data, layout["P"])

    src = strip_comments(c)
    kmc_globals = parse_kmc_globals(src)
    step = src[src.index("void t15_2_step(void)"):src.index("void t15_2_initialize(void)")]
    step = step[step.index("{") + 1:step.rindex("}")]
    step = re.sub(r"\{\s*SimStruct \*rts = t15_2_M->childSfunctions\[(\d+)\];\s*sfcnOutputs\(rts, 0\);\s*\}",
                  r"_sfun(\1);", step)
    init = src[src.index("void t15_2_initialize(void)"):src.index("void t15_2_terminate(void)")]
    i0 = re.search(r"\{\s*uint32_T tseed;", init).start()
    init = init[i0:init.rindex("}")]
    r0 = init.index("tmin = floor(t15_2_P.UniformRandomNumber_Seed);")
    r1 = init.index("t15_2_DWork.RandSeed = tseed;")
    r1 = init.index(";", init.index("rt_urand_Upu32_Yd_f_pw_snf", r1)) + 1
    init = init[:r0] + "rand_start();" + init[r1:]

    tr = Translator(layout)
    tr.ind = 1
    tr.body(fix_else(step).replace("_sfun(", "sfun("))
    step_py = tr.out
    tr.out = []
    tr.ind = 1
    tr.body(fix_else(init))
    init_py = tr.out

    sfuns = []
    full_init = strip_comments(c)
    full_init = full_init[full_init.index("void t15_2_initialize(void)"):full_init.index("void t15_2_terminate(void)")]
    marks = [m for m in re.finditer(r"SimStruct \*rts = t15_2_M->childSfunctions\[(\d+)\];", full_init)]
    names = [f[0] for f in layout["P"]]
    for k, m in enumerate(marks):
        chunk = full_init[m.end():marks[k + 1].start() if k + 1 < len(marks) else len(full_init)]
        fn = re.search(r"(\w+)\(rts\);\s*sfcnInitializeSizes", chunk).group(1)
        path = re.search(r'ssSetPath\(rts,\s*"([^"]+)"\)', chunk).group(1)
        pm = re.search(r"ssSetSFcnParam\(rts, 0, \(mxArray\*\)t15_2_P\.(\w+)\)", chunk)
        param = names[names.index(pm.group(1)) + 1] if pm else None
        out = re.search(r"ssSetOutputPortSignal\(rts, 0, \(\(real_T \*\) t15_2_B\.(\w+)\)\)", chunk).group(1)
        sfuns.append({"index": int(m.group(1)), "function": fn, "path": path, "param": param, "output": out})

    hdr = [
        '"""DINA KMC controller ``t15_2`` (model 1.1161, Simulink Coder 8.5), translated from C.',
        "",
        f"Generated by ``tools/kmc_c2py.py`` from ``src/controllers/kmc/t15_2.c`` ({'working tree, v8' if args.rev == 'WORKTREE' else args.rev}).",
        "Do not edit by hand. Statement order and",
        "arithmetic order follow the C; ``B``/``DW``/``P``/``U``/``Y`` are ``t15_2_B``,",
        "``t15_2_DWork``, ``t15_2_P``, ``t15_2_U``, ``t15_2_Y``; ``K`` holds the file-scope",
        "``kmc_*`` variables (initial values in ``KMC_GLOBALS``).",
        '"""',
        "# flake8: noqa",
        "import math",
        "",
        "_sqrt = math.sqrt",
        "",
        "",
        "def _floor(x):",
        "    return float(math.floor(x))",
        "",
        "",
        "def _f(x):",
        "    return float(x)",
        "",
        "",
        "def _i(x):",
        "    return int(x)",
        "",
        "",
        "def _b(x):",
        "    return 1 if x else 0",
        "",
        "",
        "def _urand(DW):",
        "    \"\"\"``rt_urand_Upu32_Yd_f_pw_snf`` on ``DW.RandSeed`` (uint32 arithmetic).\"\"\"",
        "    u = DW.RandSeed",
        "    lo = (u % 127773 * 16807) & 0xFFFFFFFF",
        "    hi = (u // 127773 * 2836) & 0xFFFFFFFF",
        "    if lo < hi:",
        "        u = (2147483647 - (hi - lo)) & 0xFFFFFFFF",
        "    else:",
        "        u = (lo - hi) & 0xFFFFFFFF",
        "    DW.RandSeed = u",
        "    return float(u) * 4.6566128752457969E-10",
        "",
        "",
        "def _rand_start(DW, P):",
        "    \"\"\"Start for UniformRandomNumber ``<S65>``: seed from ``P.UniformRandomNumber_Seed``.\"\"\"",
        "    tmin = float(math.floor(P.UniformRandomNumber_Seed))",
        "    if math.isnan(tmin) or math.isinf(tmin):",
        "        tmin = 0.0",
        "    else:",
        "        tmin = math.fmod(tmin, 4.294967296E+9)",
        "    if tmin < 0.0:",
        "        tseed = (-((int(-tmin) & 0xFFFFFFFF))) & 0xFFFFFFFF",
        "    else:",
        "        tseed = int(tmin) & 0xFFFFFFFF",
        "    r = tseed >> 16",
        "    t = tseed & 32768",
        "    tseed = (((((tseed - (r << 16)) + t) << 16) + t) + r) & 0xFFFFFFFF",
        "    if tseed < 1:",
        "        tseed = 1144108930",
        "    elif tseed > 2147483646:",
        "        tseed = 2147483646",
        "    DW.RandSeed = tseed",
        "    tmin = P.UniformRandomNumber_Minimum",
        "    DW.UniformRandomNumber_NextOutput = (P.UniformRandomNumber_Maximum - tmin) * _urand(DW) + tmin",
        "",
        "",
        "def _lookup(yd, yo, u, xd, xo, ihi):",
        "    \"\"\"``LookUp_real_T_real_T`` with ``BINARYSEARCH_real_T``.\"\"\"",
        "    if u <= xd[xo]:",
        "        il, ir = 0, 0",
        "    elif u >= xd[xo + ihi]:",
        "        il, ir = ihi, ihi",
        "    else:",
        "        il, ir = 0, ihi",
        "        while ir - il > 1:",
        "            i = (il + ir) >> 1",
        "            if u < xd[xo + i]:",
        "                ir = i",
        "            else:",
        "                il = i",
        "    if xd[xo + ir] > xd[xo + il]:",
        "        den = xd[xo + ir]",
        "        den = den - xd[xo + il]",
        "        num = u",
        "        num = num - xd[xo + il]",
        "        lam = num / den",
        "    else:",
        "        lam = 0.0",
        "    yl = yd[yo + il]",
        "    yr = yd[yo + ir]",
        "    yl += lam * (yr - yl)",
        "    return yl",
        "",
        "",
    ]
    for name, vals in tr.consts:
        hdr.append(f"{name} = {tuple(vals)!r}")
    hdr.append(f"SFUNCTIONS = {sfuns!r}")
    hdr.append(f"KMC_GLOBALS = {kmc_globals!r}")
    hdr += ["", "", "def step(B, DW, P, U, Y, sfun, stop, K=None):",
            "    tmin = u = u_0 = 0.0", "    i = i_0 = 0"]
    lines = hdr + step_py + ["", "", "def init_states(B, DW, P):", "    i = r = 0"] + init_py + [""]
    with open(OUT_PY, "w") as fh:
        fh.write("\n".join(lines))
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez_compressed(OUT_NPZ, layout=json.dumps(layout),
                        **{f"P.{k}": np.asarray(v, dtype=np.float64) for k, v in params.items()})
    print(f"wrote {OUT_PY} ({len(lines)} lines), {OUT_NPZ}; {len(sfuns)} S-functions; "
          f"{len(tr.consts)} index tables")


if __name__ == "__main__":
    main()
