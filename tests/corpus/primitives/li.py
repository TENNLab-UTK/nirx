"""Leaky integrator: the simplest stateful non-spiking primitive.

Differs from the built-in `nirx.semantics.nir.LI`, which uses forward Euler with a
``v_leak`` parameter: this one uses exponential Euler (``exp(-1/tau)*v + r*i``) and has
no ``v_leak``. Both must be handled alike, and this one keeps ``exp`` on a stateful
primitive in the corpus.

``output`` depends on this timestep's ``i``, so an ``LI`` in a cycle does not break it.
"""

from __future__ import annotations

import nirx


class LI(nirx.NonSpikingPrimitive):
    v = nirx.State(init=0.0)

    tau = nirx.Param()
    r = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.exp(-1 / self.tau) * self.v + self.r * self.i
        self.output = self.v
