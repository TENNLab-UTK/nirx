"""LIF with an absolute refractory period, counted in timesteps.

While the counter ``r`` is nonzero the membrane does not integrate and the neuron cannot
fire, like Brian 2's ``(unless refractory)``. The counter is `int` state, which is
cheaper than a real.

The condition is ``self.r == 0`` rather than ``if self.r``: the DSL has no truthiness,
because ``if`` is predication.
"""

from __future__ import annotations

import nirx


class RefractoryLIF(
    nirx.SpikingPrimitive, primitive_name="nirx.refractory_lif"
):
    v = nirx.State(init=0.0)
    r = nirx.State(dtype=int, init=0)

    tau = nirx.Param()
    v_th = nirx.Param()
    r_ref = nirx.Param(dtype=int)

    i = nirx.InputPort()

    def step(self) -> None:
        if self.r == 0:
            self.v = nirx.exp(-1 / self.tau) * self.v + self.i

        self.fired = self.v >= self.v_th and self.r == 0

        if self.fired:
            # Tuple assignment is parallel: every right-hand side is evaluated before
            # anything is bound.
            self.v, self.r = 0.0, self.r_ref
        elif self.r > 0:
            self.r = self.r - 1
