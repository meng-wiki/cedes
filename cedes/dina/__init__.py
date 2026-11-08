"""Pure-Python ITER discharge path, ordered like DINA.

The time loop is ``a_dina``: vacuum, ``break_new``, then ``equil2``.
``equil2`` calls ``ptoke1``, programmed density, quasineutrality, ``ENERGY``
(Bohm/gyro-Bohm in L-mode, Coppi–Tang in H-mode) and a voltage-driven circuit.
Conductivity is neoclassical with scale 1. There is no ECCD current and the
coil currents are not replaced by ``scr_data.dat``.
"""

__all__ = ["run"]


def run(*args, **kwargs):
    from cedes.dina.a_dina import run as _run
    return _run(*args, **kwargs)
