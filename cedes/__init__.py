"""cedes: current-driven free-boundary discharge simulator."""

from __future__ import annotations

import os
from pathlib import Path

# Leave the platform to JAX so a GPU is used when the process can see one.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
for _k, _v in (
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
):
    os.environ.setdefault(_k, _v)

_xla = os.environ.get("XLA_FLAGS", "")
if "xla_gpu_autotune_level" not in _xla:
    os.environ["XLA_FLAGS"] = f"{_xla} --xla_gpu_autotune_level=0".strip()

_CACHE_DIR = Path.home() / ".cache" / "cedes" / "jax_cache"
try:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
except OSError:  # pragma: no cover
    _CACHE_DIR = None

import jax

jax.config.update("jax_enable_x64", True)
# The persistent compilation cache is on unless CEDES_JAX_CACHE=0: the step
# functions take several seconds to compile, which is a large share of a
# 100 ms window.
if os.environ.get("CEDES_JAX_CACHE", "1").strip() not in ("0", "false", "no") and _CACHE_DIR is not None:
    jax.config.update("jax_compilation_cache_dir", str(_CACHE_DIR))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.1)
else:
    try:
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0e9)
    except Exception:
        pass

__version__ = "0.2.0"
