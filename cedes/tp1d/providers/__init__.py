"""tp1d.providers — 每个源一个 provider 文件（架构 §2.2 / §6.3）。

导入本包即把全部 provider 注册进 ``tp1d.sources.REGISTRY``。分类：
- 物理 provider（复用纯函数）：nbi / alpha / eccd / pellet / gas
- 包裹 provider（dmod COMMON → SI，不重算公式）：ohmic / brems / cyclotron /
  qpr / line / exchange / ech / aux / emo_e / emo_i

numpy-only，禁 import cedes.dmod。
"""
from __future__ import annotations

from cedes.tp1d.providers import (  # noqa: F401
    alpha,
    auxiliary,
    ech,
    eccd,
    exchange,
    gas,
    nbi,
    ohmic,
    pellet,
    radiation,
)

__all__ = [
    "alpha", "auxiliary", "ech", "eccd", "exchange", "gas",
    "nbi", "ohmic", "pellet", "radiation",
]
