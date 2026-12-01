"""Test fixture: integer LIF whose leak shift is a runtime amount.

`IntegerLIF` shifts by a `Param`, a constant (a wire); this one shifts by an amount
derived from state (a barrel shifter). A target with a fixed shifter but no barrel
shifter must accept the first and reject the second, and ``cost_of`` must return
`CHEAP` here. The dynamics are a caricature: a neuron that leaks harder the further it
is from rest.
"""

from __future__ import annotations

import nirx


class BarrelLIF(nirx.SpikingPrimitive):
    v = nirx.State(dtype=int, init=0)

    v_th = nirx.Param(dtype=int)
    max_shift = nirx.Param(dtype=int)

    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        # A state-dependent shift amount, unknown before the network runs.
        amount = nirx.min(nirx.abs(self.v) >> 4, self.max_shift)
        self.v = (self.v >> amount) + self.i

        self.fired = self.v >= self.v_th

        if self.fired:
            self.v = 0
