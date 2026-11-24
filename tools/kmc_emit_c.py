"""Emit a C translation of ``kmc_t15_2.step``.

Statement order follows the Python port. Floating-point operations stay
separate (no contraction). Index tuples and reductions are the original loops.
"""
from __future__ import annotations

import ast
import json
import os

import numpy as np

SRC = os.path.join(os.path.dirname(__file__), "..", "cedes", "dmod", "kmc_t15_2.py")
NPZ = os.path.join(os.path.dirname(__file__), "..", "cedes", "dmod", "data", "kmc", "t15_2_params.npz")
OUT_C = os.path.join(os.path.dirname(__file__), "..", "cedes", "dmod", "_kmc_step.c")
OUT_IDX = os.path.join(os.path.dirname(__file__), "..", "cedes", "dmod", "_kmc_step_index.json")

BLOCKS = ("B", "DW", "P", "U", "Y")


def layout_maps():
    z = np.load(NPZ)
    layout = json.loads(str(z["layout"]))
    scalars, arrays = {}, {}
    for blk in BLOCKS:
        sc, ar = [], []
        for name, typ, n in layout[blk]:
            if name == "RandSeed":
                continue
            if n == 0:
                sc.append(name)
            else:
                ar.append(name)
        scalars[blk] = sc
        arrays[blk] = ar
    # Added by the Python port; not a field of the generated C struct.
    if "t_shape" not in scalars["B"]:
        scalars["B"].append("t_shape")
    return scalars, arrays


class Emit:
    def __init__(self, src, scalars, arrays):
        self.src = src
        self.sc_i = {b: {n: i for i, n in enumerate(names)} for b, names in scalars.items()}
        self.ar_i = {b: {n: i for i, n in enumerate(names)} for b, names in arrays.items()}
        self.lines = []
        self.ind = "    "
        self.loop = []
        self.locals = []
        self.seen = set()

    def add_local(self, name):
        if name in self.seen or name == "xnew":
            return
        self.seen.add(name)
        self.locals.append(name)

    def w(self, text):
        self.lines.append(self.ind + text)

    def expr(self, node):
        if isinstance(node, ast.Constant):
            return self.const(node.value)
        if isinstance(node, ast.Name):
            if self.in_loop(node.id):
                return f"v_{node.id}", "int"
            return f"v_{node.id}", "dbl"
        if isinstance(node, ast.Attribute):
            return self.attr(node)
        if isinstance(node, ast.Subscript):
            return self.sub_load(node)
        if isinstance(node, ast.BinOp):
            return self.binop(node)
        if isinstance(node, ast.UnaryOp):
            return self.unary(node)
        if isinstance(node, ast.Compare):
            return self.cmp(node)
        if isinstance(node, ast.BoolOp):
            return self.boolop(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        raise SystemExit(f"expr {type(node).__name__} at {getattr(node, 'lineno', '?')}: {ast.get_source_segment(self.src, node)}")

    def const(self, v):
        if v is None:
            raise SystemExit("bare None")
        if isinstance(v, bool):
            return ("1" if v else "0"), "int"
        if isinstance(v, int):
            return str(v), "int"
        if isinstance(v, float):
            return repr(v), "dbl"
        raise SystemExit(f"const {v!r}")

    def as_dbl(self, node):
        text, kind = self.expr(node)
        if kind == "dbl":
            return text
        if kind == "int":
            return f"(double)({text})"
        raise SystemExit(f"cannot cast {kind}")

    def as_int(self, node):
        text, kind = self.expr(node)
        if kind == "int":
            return text
        return f"(int)({text})"

    def in_loop(self, name):
        return any(name in s for s in self.loop)

    def attr(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "_scenario_time":
            return {
                "REFERENCE_BURN_S": ("ref_burn", "dbl"),
                "KAPPA_TRIM": ("kappa_trim", "dbl"),
                "ELONG_REF_FLAT": ("elong_flat", "dbl"),
            }[node.attr]
        if not isinstance(node.value, ast.Name) or node.value.id not in ("B", "DW", "P", "U", "Y", "K"):
            raise SystemExit(f"attr {ast.get_source_segment(self.src, node)} line {node.lineno}")
        blk, name = node.value.id, node.attr
        if blk == "K":
            if name == "kmc_ipint_gdc":
                return "Kgdc", "ptr"
            if name == "kmc_ipint_log":
                return "Ksc_ipint_log", "dbl"
            return f"Ksc[{self.k_index(name)}]", "dbl"
        if blk == "DW" and name == "RandSeed":
            return "((double)(*randseed))", "dbl"
        if name in self.ar_i[blk]:
            return f"{blk}arr[{self.ar_i[blk][name]}]", "ptr"
        return f"{blk}sc[{self.sc_i[blk][name]}]", "dbl"

    def k_index(self, name):
        if not hasattr(self, "k_names"):
            raise SystemExit("k names missing")
        return self.k_names[name]

    def sub_load(self, node):
        if isinstance(node.slice, ast.Slice):
            raise SystemExit(f"slice load at {node.lineno}")
        base, kind = self.array_ptr(node.value)
        if kind == "iptr":
            return f"(double){base}[{self.as_int(node.slice)}]", "dbl"
        if kind != "ptr":
            raise SystemExit(f"sub base {kind} line {node.lineno}")
        return f"{base}[{self.as_int(node.slice)}]", "dbl"

    def array_ptr(self, node):
        if isinstance(node, ast.Name) and node.id == "xnew":
            return "v_xnew", "ptr"
        if isinstance(node, ast.Name) and node.id == "stop":
            return "stopv", "iptr"
        if isinstance(node, ast.Name) and node.id in self.c_tables:
            return node.id, "iptr"
        if isinstance(node, ast.Attribute):
            return self.attr(node)
        raise SystemExit(f"array {ast.get_source_segment(self.src, node)} line {getattr(node, 'lineno', '?')}")

    def binop(self, node):
        op = node.op
        if isinstance(op, ast.Div):
            return f"({self.as_dbl(node.left)} / {self.as_dbl(node.right)})", "dbl"
        lt, lk = self.expr(node.left)
        rt, rk = self.expr(node.right)
        if isinstance(op, ast.LShift):
            return f"({self.as_int_text(lt, lk)} << {self.as_int_text(rt, rk)})", "int"
        sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(op)]
        if lk == "int" and rk == "int" and not isinstance(op, ast.Div):
            return f"({lt} {sym} {rt})", "int"
        return f"({self.as_dbl_text(lt, lk)} {sym} {self.as_dbl_text(rt, rk)})", "dbl"

    def as_int_text(self, text, kind):
        return text if kind == "int" else f"(int)({text})"

    def as_dbl_text(self, text, kind):
        return text if kind == "dbl" else f"(double)({text})"

    def unary(self, node):
        if not isinstance(node.op, ast.Not):
            raise SystemExit(f"unary line {node.lineno}")
        text, kind = self.expr(node.operand)
        cond = text if kind == "int" else f"({text} != 0.0)"
        return f"(!{cond} ? 1.0 : 0.0)", "dbl"

    def cmp(self, node):
        if len(node.ops) != 1:
            raise SystemExit(f"chained cmp line {node.lineno}")
        op = node.ops[0]
        if isinstance(op, (ast.Is, ast.IsNot)):
            if not (isinstance(node.left, ast.Attribute) and node.left.attr == "kmc_ipint_log"):
                raise SystemExit(f"is line {node.lineno}")
            flag = "(*ipint_log_none)" if isinstance(op, ast.Is) else "(!*ipint_log_none)"
            return f"(double)({flag})", "dbl"
        sym = {ast.GtE: ">=", ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.NotEq: "!=", ast.Eq: "=="}[type(op)]
        return f"(({self.as_dbl(node.left)} {sym} {self.as_dbl(node.comparators[0])}) ? 1.0 : 0.0)", "dbl"

    def boolop(self, node):
        joiner = " && " if isinstance(node.op, ast.And) else " || "
        parts = []
        for v in node.values:
            text, kind = self.expr(v)
            parts.append(text if kind == "int" else f"({text} != 0.0)")
        return f"(({joiner.join(parts)}) ? 1.0 : 0.0)", "dbl"

    def call(self, node):
        f = node.func
        if isinstance(f, ast.Name):
            name = f.id
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "_scenario_time":
            name = f.attr
        else:
            raise SystemExit(f"call line {node.lineno}")
        a = node.args
        if name == "sfun":
            return f"(sfun_cb({self.as_int(a[0])}), 0.0)", "dbl"
        if name == "_b":
            text, kind = self.expr(a[0])
            cond = text if kind == "int" else f"({text} != 0.0)"
            return f"({cond} ? 1.0 : 0.0)", "dbl"
        if name == "_i":
            return f"(double)((int)({self.as_dbl(a[0])}))", "dbl"
        if name == "_f" or name == "float":
            return self.as_dbl(a[0]), "dbl"
        if name == "abs":
            return f"fabs({self.as_dbl(a[0])})", "dbl"
        if name == "_sqrt":
            return f"sqrt({self.as_dbl(a[0])})", "dbl"
        if name == "_urand":
            return "urand(randseed)", "dbl"
        if name == "_lookup":
            yd, yk = self.array_ptr(a[0])
            xd, xk = self.array_ptr(a[3])
            if yk != "ptr" or xk != "ptr":
                raise SystemExit(f"lookup line {node.lineno}")
            return (
                f"lookup({yd}, {self.as_int(a[1])}, {self.as_dbl(a[2])}, {xd}, {self.as_int(a[4])}, {self.as_int(a[5])})",
                "dbl",
            )
        if name == "_gmul":
            raise SystemExit("gmul as expr")
        if name == "burn_scheduled":
            return "(double)burn", "dbl"
        if name == "gate_cs1_current_latch":
            return f"gate_cs1({self.as_dbl(a[0])}, {self.as_dbl(a[1])}, burn, burn_s)", "dbl"
        if name == "held_g4_cm":
            return f"held_g4({self.as_dbl(a[0])}, {self.as_dbl(a[1])}, burn, ref_burn, g4_hold)", "dbl"
        raise SystemExit(f"call {name} line {node.lineno}")

    def stmt(self, node):
        if isinstance(node, ast.Pass):
            self.w(";")
            return
        if isinstance(node, ast.If):
            text, kind = self.expr(node.test)
            cond = text if kind == "int" else f"({text} != 0.0)"
            self.w(f"if ({cond}) {{")
            self.block(node.body)
            if node.orelse:
                self.w("} else {")
                self.block(node.orelse)
            self.w("}")
            return
        if isinstance(node, ast.For):
            self.for_(node)
            return
        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Call) and self.call_name(node.value) == "_gmul":
                self.gmul(node.value)
                return
            if isinstance(node.value, ast.Call) and self.call_name(node.value) == "sfun":
                self.w(f"sfun_cb({self.as_int(node.value.args[0])});")
                return
            text, _ = self.expr(node.value)
            self.w(text + ";")
            return
        if isinstance(node, ast.Assign):
            self.assign(node)
            return
        if isinstance(node, ast.AugAssign):
            self.aug(node)
            return
        raise SystemExit(f"stmt {type(node).__name__} line {getattr(node, 'lineno', '?')}")

    def call_name(self, node):
        f = node.func
        if isinstance(f, ast.Name):
            return f.id
        if isinstance(f, ast.Attribute):
            return f.attr
        return ""

    def block(self, body):
        prev = self.ind
        self.ind = prev + "    "
        for st in body:
            self.stmt(st)
        self.ind = prev

    def for_(self, node):
        if not isinstance(node.target, ast.Name):
            raise SystemExit(f"for target line {node.lineno}")
        it = node.iter
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"):
            raise SystemExit(f"for iter line {node.lineno}")
        if len(it.args) == 1:
            lo, hi, step = "0", self.as_int(it.args[0]), "1"
        elif len(it.args) == 2:
            lo, hi, step = self.as_int(it.args[0]), self.as_int(it.args[1]), "1"
        else:
            lo, hi, step = self.as_int(it.args[0]), self.as_int(it.args[1]), self.as_int(it.args[2])
        name = node.target.id
        self.w("{")
        self.ind += "    "
        self.w(f"int lo = {lo}, hi = {hi}, st = {step};")
        self.w(f"for (int v_{name} = lo; st > 0 ? v_{name} < hi : v_{name} > hi; v_{name} += st) {{")
        self.loop.append({name})
        self.block(node.body)
        self.loop.pop()
        self.w("}")
        self.ind = self.ind[:-4]
        self.w("}")

    def gmul(self, node):
        dst, dk = self.array_ptr(node.args[0])
        src, sk = self.array_ptr(node.args[2])
        if dk != "ptr" or sk != "ptr":
            raise SystemExit("gmul")
        gain = self.as_dbl(node.args[1])
        self.w(f"for (int g = 0; g < 500; g++) {dst}[g] = {gain} * {src}[g];")

    def is_xnew(self, node):
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mult)
            and isinstance(node.left, ast.List)
            and len(node.left.elts) == 1
            and isinstance(node.left.elts[0], ast.Constant)
            and node.left.elts[0].value == 0.0
        )

    def assign(self, node):
        if len(node.targets) != 1:
            rhs = self.as_dbl(node.value)
            for tgt in node.targets:
                if not isinstance(tgt, ast.Name):
                    raise SystemExit(f"multi assign line {node.lineno}")
                self.w(f"v_{tgt.id} = {rhs};")
            return
        tgt = node.targets[0]
        if isinstance(tgt, ast.Name) and self.is_xnew(node.value):
            n = node.value.right.value
            self.w(f"memset(v_xnew, 0, sizeof(double) * {n});")
            return
        if isinstance(tgt, ast.Name):
            self.w(f"v_{tgt.id} = {self.as_dbl(node.value)};")
            return
        if isinstance(tgt, ast.Subscript) and isinstance(tgt.slice, ast.Slice):
            self.slice_copy(tgt, node.value)
            return
        if isinstance(tgt, ast.Subscript):
            base, kind = self.array_ptr(tgt.value)
            if kind == "iptr":
                self.w(f"{base}[{self.as_int(tgt.slice)}] = (int)({self.as_dbl(node.value)});")
                return
            if kind != "ptr":
                raise SystemExit(f"store base line {node.lineno}")
            self.w(f"{base}[{self.as_int(tgt.slice)}] = {self.as_dbl(node.value)};")
            return
        if isinstance(tgt, ast.Attribute):
            self.store_attr(tgt, self.as_dbl(node.value))
            return
        raise SystemExit(f"assign line {node.lineno}")

    def store_attr(self, tgt, rhs):
        if isinstance(tgt.value, ast.Name) and tgt.value.id == "DW" and tgt.attr == "RandSeed":
            self.w(f"*randseed = (uint32_t)({rhs});")
            return
        if isinstance(tgt.value, ast.Name) and tgt.value.id == "K" and tgt.attr == "kmc_ipint_log":
            self.w(f"Ksc_ipint_log = {rhs};")
            self.w("*ipint_log_none = 0;")
            return
        text, kind = self.attr(tgt)
        if kind != "dbl":
            raise SystemExit(f"store {tgt.attr}")
        if text == "Ksc_ipint_log":
            self.w(f"Ksc_ipint_log = {rhs};")
            return
        self.w(f"{text} = {rhs};")

    def slice_bounds(self, sl):
        lo = self.as_int(sl.lower)
        hi = self.as_int(sl.upper)
        step = "1" if sl.step is None else self.as_int(sl.step)
        return lo, hi, step

    def slice_copy(self, dst, src):
        if not (isinstance(src, ast.Subscript) and isinstance(src.slice, ast.Slice)):
            raise SystemExit(f"slice rhs line {dst.lineno}: {ast.get_source_segment(self.src, src)}")
        db, dk = self.array_ptr(dst.value)
        sb, sk = self.array_ptr(src.value)
        if dk != "ptr" or sk != "ptr":
            raise SystemExit(f"slice ptr line {dst.lineno}")
        d0, d1, ds = self.slice_bounds(dst.slice)
        s0, s1, ss = self.slice_bounds(src.slice)
        self.w("{")
        self.ind += "    "
        self.w(f"int i0 = {d0}, e0 = {d1}, s0 = {ds};")
        self.w(f"int i1 = {s0}, s1 = {ss};")
        self.w("for (; s0 > 0 ? i0 < e0 : i0 > e0; i0 += s0, i1 += s1)")
        self.w(f"    {db}[i0] = {sb}[i1];")
        self.ind = self.ind[:-4]
        self.w("}")

    def aug(self, node):
        sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(node.op)]
        rhs = self.as_dbl(node.value)
        if isinstance(node.target, ast.Name):
            self.w(f"v_{node.target.id} = v_{node.target.id} {sym} {rhs};")
            return
        if isinstance(node.target, ast.Subscript) and not isinstance(node.target.slice, ast.Slice):
            base, kind = self.array_ptr(node.target.value)
            if kind != "ptr":
                raise SystemExit(f"aug base line {node.lineno}")
            ix = self.as_int(node.target.slice)
            self.w("{")
            self.ind += "    "
            self.w(f"int ix = {ix};")
            self.w(f"{base}[ix] = {base}[ix] {sym} {rhs};")
            self.ind = self.ind[:-4]
            self.w("}")
            return
        if isinstance(node.target, ast.Attribute):
            text, kind = self.attr(node.target)
            if kind != "dbl":
                raise SystemExit(f"aug attr line {node.lineno}")
            self.w(f"{text} = {text} {sym} {rhs};")
            return
        raise SystemExit(f"aug line {node.lineno}")

    def collect(self, node):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and not self.is_xnew(node.value):
                    self.add_local(tgt.id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            self.add_local(node.target.id)
        for ch in ast.iter_child_nodes(node):
            if isinstance(node, ast.For) and ch is node.target:
                continue
            self.collect(ch)


HEADER = r"""/* Generated from kmc_t15_2.step. Do not edit. */
#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <string.h>

static double lookup(const double *yd, int yo, double u, const double *xd, int xo, int ihi) {
    int il, ir, i;
    double den, num, lam, yl, yr;
    if (u <= xd[xo]) {
        il = 0;
        ir = 0;
    } else if (u >= xd[xo + ihi]) {
        il = ihi;
        ir = ihi;
    } else {
        il = 0;
        ir = ihi;
        while (ir - il > 1) {
            i = (il + ir) >> 1;
            if (u < xd[xo + i]) ir = i;
            else il = i;
        }
    }
    if (xd[xo + ir] > xd[xo + il]) {
        den = xd[xo + ir];
        den = den - xd[xo + il];
        num = u;
        num = num - xd[xo + il];
        lam = num / den;
    } else {
        lam = 0.0;
    }
    yl = yd[yo + il];
    yr = yd[yo + ir];
    yl += lam * (yr - yl);
    return yl;
}

static double urand(uint32_t *seed) {
    uint32_t u = *seed;
    uint32_t lo = (uint32_t)((u % 127773u) * 16807u);
    uint32_t hi = (uint32_t)((u / 127773u) * 2836u);
    if (lo < hi) u = (uint32_t)(2147483647u - (hi - lo));
    else u = lo - hi;
    *seed = u;
    return (double)u * 4.6566128752457969E-10;
}

static double gate_cs1(double times, double below, int burn, double burn_s) {
    if (!burn) return below;
    if (times * 1000.0 < burn_s * 1000.0 - 0.5) return 0.0;
    return 1.0;
}

static double held_g4(double times, double value, int burn, double ref_burn, double g4_hold) {
    if (!burn || times <= ref_burn + 1.0e-4) return value;
    return g4_hold;
}

void kmc_step(
    double *Bsc, double **Barr,
    double *DWsc, double **DWarr,
    double *Psc, double **Parr,
    double *Usc, double **Uarr,
    double *Ysc, double **Yarr,
    double *Ksc, double *Kgdc,
    uint32_t *randseed,
    int *ipint_log_none,
    double *ipint_log,
    int burn,
    double burn_s,
    double ref_burn,
    double kappa_trim,
    double elong_flat,
    double g4_hold,
    int *stopv,
    void (*sfun_cb)(int)
) {
    double Ksc_ipint_log = *ipint_log;
    double v_xnew[64];
"""


def main():
    src_path = os.path.abspath(SRC)
    src = open(src_path).read()
    mod = ast.parse(src)
    step = next(n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == "step")
    scalars, arrays = layout_maps()
    # K scalar order, excluding the array and the None flag's storage name.
    k_globals = ast.literal_eval(
        next(n for n in mod.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "KMC_GLOBALS").value
    )
    k_names = [k for k in k_globals if k not in ("kmc_ipint_gdc", "kmc_ipint_log")]
    em = Emit(src, scalars, arrays)
    em.k_names = {n: i for i, n in enumerate(k_names)}
    c_tables = {}
    for node in mod.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        tgt = node.targets[0]
        if isinstance(tgt, ast.Name) and tgt.id.startswith("_C") and isinstance(node.value, ast.Tuple):
            c_tables[tgt.id] = [elt.value for elt in node.value.elts]
    em.c_tables = c_tables
    em.collect(step)
    body = []
    em.lines = body
    for st in step.body:
        em.stmt(st)
    parts = [HEADER]
    for name in em.locals:
        parts.append(f"    double v_{name} = 0.0;\n")
    parts.append("    (void)Ysc; (void)Usc; (void)Psc;\n")
    tables = []
    for name, vals in c_tables.items():
        body_vals = ", ".join(str(int(v)) for v in vals)
        tables.append(f"static const int {name}[] = {{{body_vals}}};\n")
    text = parts[0].replace("void kmc_step(", "".join(tables) + "void kmc_step(", 1)
    text += "".join(parts[1:])
    text += "".join(line + "\n" for line in body)
    text += "    *ipint_log = Ksc_ipint_log;\n}\n"
    os.makedirs(os.path.dirname(os.path.abspath(OUT_C)), exist_ok=True)
    open(OUT_C, "w").write(text)
    idx = {
        "scalars": scalars,
        "arrays": arrays,
        "k_scalars": k_names,
    }
    json.dump(idx, open(OUT_IDX, "w"), indent=1)
    print(f"wrote {OUT_C} locals {len(em.locals)} lines {text.count(chr(10))}")


if __name__ == "__main__":
    main()
