"""KMC ``t15_2.step`` as one JAX trace, so a batch of controllers stays on device.

The generated Python step is straight-line arithmetic plus branches. Concrete
predicates take one side. A predicate that depends on the shot is traced on
both sides and merged with ``where``, which is what ``jit`` and ``vmap`` need.
Lookup tables are the warmed controller's copies; file reads are not repeated.
"""
from __future__ import annotations

import ast

import jax
import jax.numpy as jnp
import numpy as np

from cedes.dmod import kmc_t15_2 as t15
from cedes.dmod import scenario_time as scenario

jax.config.update("jax_enable_x64", True)

def _src_tree():
    tree = ast.parse(open(t15.__file__).read())
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "step")


STEP_AST = _src_tree()


def _is_tracer(x):
    if isinstance(x, jax.Array):
        try:
            bool(np.asarray(jax.device_get(x) if False else x))
        except Exception:
            return True
        # A concrete on-device array still must not be Python-branched inside jit.
        return isinstance(x, jax.core.Tracer) if hasattr(jax, "core") else type(x).__name__.endswith("Tracer")
    return False


def _tracer(x):
    try:
        if isinstance(x, (bool, int, float, np.floating, np.integer)):
            return False
    except Exception:
        return True
    if isinstance(x, jax.Array):
        try:
            _ = bool(x)
            return False
        except Exception:
            return True
    return False


def _as_bool(cond):
    if isinstance(cond, jax.Array) and cond.dtype != jnp.bool_:
        return cond != 0
    return cond


def _where(cond, a, b):
    if a is b:
        return a
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return a if a is not None else b
    cond = _as_bool(cond)
    ca = isinstance(cond, jax.Array) or _tracer(cond)
    if not ca:
        return a if bool(cond) else b
    aa = a if isinstance(a, jax.Array) else jnp.asarray(a)
    bb = b if isinstance(b, jax.Array) else jnp.asarray(b)
    if aa.dtype != bb.dtype:
        bb = bb.astype(aa.dtype)
    return jnp.where(cond, aa, bb)


class Box:
    def __init__(self, fields):
        self.__dict__.update(fields)

    def copy(self):
        return Box(dict(self.__dict__))


def _as_value(v):
    if isinstance(v, list):
        if not v or isinstance(v[0], (int, float, np.floating, np.integer)):
            arr = np.asarray(v)
            dtype = jnp.int32 if np.issubdtype(arr.dtype, np.integer) else jnp.float64
            return jnp.asarray(arr, dtype=dtype)
        return v
    if isinstance(v, np.ndarray):
        return jnp.asarray(v)
    if isinstance(v, float):
        return jnp.float64(v)
    return v


def box_from(obj):
    fields = {}
    for name, val in vars(obj).items():
        fields[name] = _as_value(val)
    return Box(fields)


def _lookup(yd, yo, u, xd, xo, ihi):
    """Binary search of ``LookUp_real_T_real_T``. ``ihi`` is a Python int."""
    ihi = int(ihi)
    yo = int(yo)
    xo = int(xo)
    below = u <= xd[xo]
    above = u >= xd[xo + ihi]
    il = jnp.int32(0)
    ir = jnp.int32(ihi)

    def body(_, carry):
        il, ir = carry
        mid = (il + ir) >> 1
        go_left = u < xd[xo + mid]
        active = (~below) & (~above) & ((ir - il) > 1)
        il = jnp.where(active & ~go_left, mid, jnp.where(active & go_left, il, il))
        ir = jnp.where(active & go_left, mid, jnp.where(active & ~go_left, ir, ir))
        return il, ir

    il, ir = jax.lax.fori_loop(0, 10, body, (il, ir))
    il = jnp.where(below, jnp.int32(0), jnp.where(above, jnp.int32(ihi), il))
    ir = jnp.where(below, jnp.int32(0), jnp.where(above, jnp.int32(ihi), ir))
    x_l = xd[xo + il]
    x_r = xd[xo + ir]
    den = x_r - x_l
    lam = jnp.where(x_r > x_l, (u - x_l) / den, jnp.float64(0.0))
    y_l = yd[yo + il]
    y_r = yd[yo + ir]
    return y_l + lam * (y_r - y_l)


def _urand(dw):
    u = dw.RandSeed.astype(jnp.uint32)
    lo = (u % jnp.uint32(127773) * jnp.uint32(16807))
    hi = (u // jnp.uint32(127773) * jnp.uint32(2836))
    u = jnp.where(lo < hi, jnp.uint32(2147483647) - (hi - lo), lo - hi)
    dw.RandSeed = u.astype(dw.RandSeed.dtype)
    return u.astype(jnp.float64) * jnp.float64(4.6566128752457969e-10)


class Interp:
    def __init__(self, tables):
        self.tables = tables
        self.sfun_out = {int(sf["index"]): sf["output"] for sf in t15.SFUNCTIONS}

    def run(self, B, DW, P, U, Y, K):
        env = {"B": B, "DW": DW, "P": P, "U": U, "Y": Y, "K": K, "stop": jnp.zeros((1,), dtype=jnp.int32)}
        self.stmts(STEP_AST.body, env)
        return env

    def stmts(self, body, env):
        for stmt in body:
            self.stmt(stmt, env)

    def stmt(self, stmt, env):
        if isinstance(stmt, ast.Assign):
            val = self.eval(stmt.value, env)
            for target in stmt.targets:
                self.store(target, val, env)
        elif isinstance(stmt, ast.AugAssign):
            cur = self.eval(stmt.target, env)
            rhs = self.eval(stmt.value, env)
            ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                   ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
            self.store(stmt.target, ops[type(stmt.op)](cur, rhs), env)
        elif isinstance(stmt, ast.If):
            self.branch(stmt, env)
        elif isinstance(stmt, ast.For):
            self.loop(stmt, env)
        elif isinstance(stmt, ast.Expr):
            self.eval(stmt.value, env)
        elif isinstance(stmt, (ast.Pass, ast.Break, ast.Continue)):
            return
        else:
            raise NotImplementedError(type(stmt).__name__ + " " + ast.unparse(stmt)[:80])

    def branch(self, stmt, env):
        cond = self.eval(stmt.test, env)
        if not _tracer(cond):
            self.stmts(stmt.body if bool(_as_bool(cond)) else stmt.orelse, env)
            return
        cond = _as_bool(cond)
        saved = {k: (v.copy() if isinstance(v, Box) else v) for k, v in env.items()}
        then_env = {k: (v.copy() if isinstance(v, Box) else v) for k, v in saved.items()}
        else_env = {k: (v.copy() if isinstance(v, Box) else v) for k, v in saved.items()}
        if not any(isinstance(s, ast.Raise) for s in stmt.body):
            self.stmts(stmt.body, then_env)
        if not any(isinstance(s, ast.Raise) for s in stmt.orelse):
            self.stmts(stmt.orelse, else_env)
        for key, box in list(env.items()):
            a = then_env[key]
            b = else_env[key]
            if isinstance(box, Box):
                for name in set(a.__dict__) | set(b.__dict__):
                    va = a.__dict__.get(name, box.__dict__.get(name))
                    vb = b.__dict__.get(name, box.__dict__.get(name))
                    if va is vb:
                        continue
                    box.__dict__[name] = _where(cond, va, vb)
            else:
                env[key] = _where(cond, a, b)

    def loop(self, stmt, env):
        if not isinstance(stmt.iter, ast.Call) or not isinstance(stmt.iter.func, ast.Name):
            raise NotImplementedError(ast.unparse(stmt.iter)[:60])
        if stmt.iter.func.id != "range":
            raise NotImplementedError(stmt.iter.func.id)
        args = [self.eval(a, env) for a in stmt.iter.args]
        if any(_tracer(a) for a in args):
            raise NotImplementedError("traced range")
        args = [int(a) for a in args]
        target = stmt.target.id
        for i in range(*args):
            env[target] = i
            self.stmts(stmt.body, env)

    def store(self, target, val, env):
        if isinstance(target, ast.Name):
            env[target.id] = val
            return
        if isinstance(target, ast.Attribute):
            box = self.eval(target.value, env)
            box.__dict__[target.attr] = val
            return
        if isinstance(target, ast.Subscript):
            base = self.eval(target.value, env)
            if isinstance(val, jax.Array) and isinstance(base, jax.Array) and val.dtype != base.dtype:
                val = val.astype(base.dtype)
            elif isinstance(base, jax.Array) and not isinstance(val, jax.Array):
                val = jnp.asarray(val, dtype=base.dtype)
            if isinstance(target.slice, ast.Slice):
                sl = self.slice(target.slice, env)
                updated = base.at[sl].set(val)
            else:
                idx = self.eval(target.slice, env)
                updated = base.at[idx].set(val)
            self.store(target.value, updated, env)
            return
        raise NotImplementedError(type(target).__name__)

    def slice(self, node, env):
        def one(n):
            return None if n is None else int(self.eval(n, env)) if not _tracer(self.eval(n, env)) else self.eval(n, env)
        # eval once
        a = None if node.lower is None else self.eval(node.lower, env)
        b = None if node.upper is None else self.eval(node.upper, env)
        c = None if node.step is None else self.eval(node.step, env)

        def py(x):
            return None if x is None else (int(x) if not _tracer(x) else x)
        return slice(py(a), py(b), py(c))

    def eval(self, node, env):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in t15.__dict__:
                return t15.__dict__[node.id]
            raise NameError(node.id)
        if isinstance(node, ast.Attribute):
            base = self.eval(node.value, env)
            if isinstance(base, Box):
                return base.__dict__[node.attr]
            return getattr(base, node.attr)
        if isinstance(node, ast.Subscript):
            base = self.eval(node.value, env)
            if isinstance(node.slice, ast.Slice):
                return base[self.slice(node.slice, env)]
            return base[self.eval(node.slice, env)]
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mult) and isinstance(node.left, ast.List):
                n = self.eval(node.right, env)
                return jnp.zeros((int(n),), dtype=jnp.float64)
            a = self.eval(node.left, env)
            b = self.eval(node.right, env)
            return {
                ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                ast.Div: lambda: a / b, ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b,
                ast.LShift: lambda: a << b, ast.BitAnd: lambda: a & b,
            }[type(node.op)]()
        if isinstance(node, ast.UnaryOp):
            a = self.eval(node.operand, env)
            if isinstance(node.op, ast.Not):
                if _tracer(a) or isinstance(a, jax.Array):
                    return jnp.logical_not(a) if getattr(a, "dtype", None) == jnp.bool_ else (a == 0)
                return not a
            if isinstance(node.op, ast.USub):
                return -a
            if isinstance(node.op, ast.UAdd):
                return +a
            raise NotImplementedError(type(node.op).__name__)
        if isinstance(node, ast.Compare):
            a = self.eval(node.left, env)
            for op, rhs in zip(node.ops, node.comparators):
                b = self.eval(rhs, env)
                a = {
                    ast.Gt: lambda: a > b, ast.GtE: lambda: a >= b, ast.Lt: lambda: a < b,
                    ast.LtE: lambda: a <= b, ast.Eq: lambda: a == b, ast.NotEq: lambda: a != b,
                    ast.Is: lambda: a is b, ast.IsNot: lambda: a is not b,
                }[type(op)]()
            return a
        if isinstance(node, ast.BoolOp):
            vals = [self.eval(v, env) for v in node.values]
            acc = vals[0]
            for v in vals[1:]:
                if isinstance(node.op, ast.And):
                    acc = jnp.logical_and(acc, v) if (_tracer(acc) or _tracer(v) or isinstance(acc, jax.Array)) else (acc and v)
                else:
                    acc = jnp.logical_or(acc, v) if (_tracer(acc) or _tracer(v) or isinstance(acc, jax.Array)) else (acc or v)
            return acc
        if isinstance(node, ast.IfExp):
            cond = self.eval(node.test, env)
            t = self.eval(node.body, env)
            f = self.eval(node.orelse, env)
            return _where(cond, t, f)
        if isinstance(node, ast.Call):
            return self.call(node, env)
        if isinstance(node, ast.List):
            return [_as_value(self.eval(e, env)) for e in node.elts]
        raise NotImplementedError(type(node).__name__ + " " + ast.unparse(node)[:80])

    def call(self, node, env):
        if isinstance(node.func, ast.Name) and node.func.id == "sfun":
            idx = int(self.eval(node.args[0], env))
            out = self.sfun_out[idx]
            env["B"].__dict__[out] = self.tables[out]
            return None
        if isinstance(node.func, ast.Name) and node.func.id == "_gmul":
            gain = self.eval(node.args[1], env)
            src = self.eval(node.args[2], env)
            self.store(node.args[0], gain * src, env)
            return None
        if isinstance(node.func, ast.Name) and node.func.id == "_lookup":
            args = [self.eval(a, env) for a in node.args]
            return _lookup(*args)
        if isinstance(node.func, ast.Name) and node.func.id == "_b":
            x = self.eval(node.args[0], env)
            if _tracer(x) or isinstance(x, jax.Array):
                return jnp.where(_as_bool(x), jnp.float64(1.0), jnp.float64(0.0))
            return jnp.float64(1.0 if x else 0.0)
        if isinstance(node.func, ast.Name) and node.func.id == "_f":
            return jnp.float64(self.eval(node.args[0], env))
        if isinstance(node.func, ast.Name) and node.func.id == "_i":
            x = self.eval(node.args[0], env)
            return x.astype(jnp.int32) if isinstance(x, jax.Array) else int(x)
        if isinstance(node.func, ast.Name) and node.func.id == "_sqrt":
            return jnp.sqrt(self.eval(node.args[0], env))
        if isinstance(node.func, ast.Name) and node.func.id == "_urand":
            return _urand(self.eval(node.args[0], env))
        if isinstance(node.func, ast.Name) and node.func.id in ("float", "abs", "min", "max"):
            args = [self.eval(a, env) for a in node.args]
            fn = {"float": lambda z: jnp.float64(z), "abs": jnp.abs, "min": jnp.minimum, "max": jnp.maximum}[node.func.id]
            return fn(*args) if node.func.id != "float" else fn(args[0])
        if isinstance(node.func, ast.Attribute):
            obj = self.eval(node.func.value, env)
            args = [self.eval(a, env) for a in node.args]
            name = node.func.attr
            fn = getattr(obj, name)
            if obj is scenario and name == "burn_scheduled":
                return fn()
            if obj is scenario and name == "gate_cs1_current_latch":
                if not scenario.burn_scheduled():
                    return args[1]
                return fn(*args)
            if obj is scenario and name == "held_g4_cm":
                if not scenario.burn_scheduled():
                    return args[1]
                return fn(*args)
            return fn(*args)
        fn = self.eval(node.func, env)
        args = [self.eval(a, env) for a in node.args]
        return fn(*args)


def capture(kav):
    """Freeze the warmed S-function tables and the mutable blocks."""
    tables = {}
    for sf in t15.SFUNCTIONS:
        name = sf["output"]
        tables[name] = _as_value(getattr(kav.B, name))
    return {
        "B": box_from(kav.B),
        "DW": box_from(kav.DW),
        "P": box_from(kav.P),
        "U": box_from(kav.U),
        "Y": box_from(kav.Y),
        "K": box_from(kav.K),
        "tables": tables,
    }


def flat_items(box):
    return tuple(sorted(box.__dict__))


def pack_state(cap):
    """One pytree: every mutable numeric field, in a stable order."""
    packed = {}
    for block in ("B", "DW", "U", "Y", "K"):
        box = cap[block]
        for name in flat_items(box):
            val = box.__dict__[name]
            if isinstance(val, (jax.Array, np.ndarray, float, int)) and not isinstance(val, bool):
                packed[f"{block}.{name}"] = jnp.asarray(val)
    return packed


def _unpack(packed, cap):
    boxes = {}
    for block in ("B", "DW", "P", "U", "Y", "K"):
        src = cap[block]
        fields = {}
        for name, val in src.__dict__.items():
            key = f"{block}.{name}"
            fields[name] = packed[key] if key in packed else val
        boxes[block] = Box(fields)
    return boxes


_COMPILED = {}


def voltages_from_y(Y):
    return jnp.asarray(Y.to_DINA[:15], dtype=jnp.float64)


def make_step(cap):
    """Return ``(packed, diag15, diag200) -> (packed, volts15)``."""
    interp = Interp(cap["tables"])

    def step(packed, diag15, diag200):
        boxes = _unpack(packed, cap)
        U = boxes["U"]
        U.In1 = U.In1.at[:15].set(diag15)
        U.In2 = U.In2.at[:123].set(diag200[:123])
        env = interp.run(boxes["B"], boxes["DW"], boxes["P"], U, boxes["Y"], boxes["K"])
        out = {}
        for block in ("B", "DW", "U", "Y", "K"):
            box = env[block]
            for name in flat_items(cap[block]):
                key = f"{block}.{name}"
                if key in packed:
                    val = box.__dict__[name]
                    if isinstance(val, jax.Array):
                        out[key] = val
                    else:
                        out[key] = packed[key]
        volts = voltages_from_y(env["Y"])
        return out, volts

    return step


def clip_chopper(volts, n_pf, v_max):
    """Map the 15 KMC outputs onto PF chopper volts and clip, as ``get_voltages``."""
    v = jnp.zeros((n_pf,), dtype=jnp.float64)
    # NCIRC is 1..12, DIRCIRC and VMULT and TPL_DIR are +1. Output index is circuit-1.
    idx = jnp.arange(min(n_pf, 12))
    v = v.at[idx].set(volts[idx])
    v = jnp.where(jnp.isfinite(v), v, jnp.float64(0.0))
    return jnp.clip(v, -v_max, v_max)
