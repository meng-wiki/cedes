"""Start-up phases before the free-boundary equilibrium exists.

Phase A (CEDES 0 ms to ECRH turn-on): coil charging with no plasma. The coil
and VS currents are measured inputs; circuit 13 and the passive conductors are
solved from the circuit equations. ``vacuum`` holds the circuit and the vacuum
field diagnostics, ``sensors`` the synthetic Ip sensor and ``breakdown`` the
0D breakdown criteria.
"""
