# -*- coding: utf-8 -*-
"""provider 注册回归测试 —— 仅 import stage（不显式 import providers）即注册全部 provider。

生产路径（m10_equil2.py → `from cedes.tp1d.stage import TransportStage`）从不显式
import providers 包；providers/*.py 靠 `@register(kind)` 装饰器在 import 时填充
`sources.REGISTRY`。若 stage.py 不触发 providers 包导入，`assemble` 会对首个 kind
抛 `KeyError`（fail-fast），首步即崩。

本脚本自身只 import stage + sources.REGISTRY，**从不直接 import providers**——故
REGISTRY 里的全部 kind 只能来自 stage.py 的副作用导入 `import cedes.tp1d.providers`。
若有人误删该副作用导入，本测试立即 FAIL（REGISTRY 为空）。
"""
from __future__ import annotations

import os
import sys
import types

import numpy as np  # noqa: F401  （确认 numpy-only 环境可加载）

# 控制台 GBK 下强制 UTF-8 输出
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)

# 本地 python 无 jax：手动构造 cedes 命名空间包，绕过 cedes/__init__.py（import jax）。
# 与 _test_m3_transport.py 同法。
if "cedes" not in sys.modules:
    _cedes = types.ModuleType("cedes")
    _cedes.__path__ = [os.path.join(repo_root, "cedes")]
    sys.modules["cedes"] = _cedes

# 生产路径：只 import stage，不显式 import providers。
from cedes.tp1d.stage import TransportStage  # noqa: E402,F401
from cedes.tp1d.sources import REGISTRY  # noqa: E402

# 期望清单 = sources.py load_source_configs 里全部 SourceConfig.kind（15 个）。
EXPECTED = sorted([
    "alpha", "aux", "brems", "cyclotron", "eccd", "ech",
    "emo_e", "emo_i", "exchange", "gas", "line", "nbi",
    "ohmic", "pellet", "qpr",
])


def main() -> int:
    got = sorted(REGISTRY)
    missing = [k for k in EXPECTED if k not in got]
    extra = [k for k in got if k not in EXPECTED]
    print(f"REGISTRY 已注册 {len(got)} 个 kind：{', '.join(got) if got else '（空）'}")
    print(f"期望 {len(EXPECTED)} 个；缺：{missing or '无'}；多：{extra or '无'}")
    ok = not missing and not extra
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
