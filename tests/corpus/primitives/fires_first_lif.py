"""Test fixture: a primitive whose output depends on no input port.

The Lava/Loihi ordering: the spike decision reads the stored membrane before this
timestep's input is integrated. It resets to zero rather than subtracting, unlike
Spyx, since only the ordering matters here.

Two of these in series are a counterexample for recurrence levelling: neither one's
output depends on its input, yet the second one's state update needs the first one's
output from the same timestep, so they cannot share level 0.
"""

from __future__ import annotations

import nirx


class FiresFirstLIF(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)

    tau = nirx.Param()
    r = nirx.Param()
    v_th = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        # Fire decision first, from the stored v, so `output` (== `fired`) depends on
        # no input port.
        self.fired = self.v > self.v_th
        if self.fired:
            self.v = 0.0
        self.v = self.v + (1 / self.tau) * (self.r * self.input - self.v)
