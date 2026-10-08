"""Pure-JAX discharge step: ``state_next, record = step(params, state, inputs)``.

Everything inside one step is traced: mask and geometry, kinetic profiles,
current diffusion, the coupled Newton, the outer Anderson iteration, the
sawtooth, and the step-halving retries. Host code only builds the input
tables for a window and converts states at the boundaries
(``cedes.pure.driver``). ``solver.engine: host`` keeps the original loop.
"""
