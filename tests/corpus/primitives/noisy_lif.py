"""Test fixture: LIF with a noisy input current and a jittering threshold.

Each ``uniform()`` occurrence becomes a distinct implicit input. Two draws, in two
different phases, so tap numbering is tested.
"""

from __future__ import annotations

import nirx


class NoisyLIF(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)

    tau = nirx.Param()
    v_th = nirx.Param()
    noise = nirx.Param()
    jitter = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        current = self.i + self.noise * nirx.uniform()
        self.v = nirx.exp(-1 / self.tau) * self.v + current

        self.fired = self.v >= self.v_th + self.jitter * nirx.uniform()

        if self.fired:
            self.v = 0.0
