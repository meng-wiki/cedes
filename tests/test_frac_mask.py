"""Fractional coverage. Deep inside the surface χ is 1, the hard mask's value."""

from __future__ import annotations

import cedes  # before jax: Windows XLA import order

import jax.numpy as jnp
import pytest

from cedes.equilibrium.residual import coverage_chi

del cedes


def test_coverage_is_one_deep_inside():
    chi = coverage_chi(jnp.float64(0.0), jnp.float64(0.0), jnp.float64(0.0), jnp.float64(1.0))
    assert float(chi) == pytest.approx(1.0)


def test_coverage_is_zero_well_outside():
    chi = coverage_chi(jnp.float64(2.0), jnp.float64(0.0), jnp.float64(0.0), jnp.float64(1.0))
    assert float(chi) == pytest.approx(0.0)
