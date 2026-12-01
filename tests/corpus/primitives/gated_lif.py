"""Test fixture: LIF whose adaptive-threshold feature is switched on by a parameter.

One definition covers three constant-folding cases:

- ``gate = 1``: the condition folds to true and ``1 / adapt`` is a live call site;
- ``gate = 0``: the condition folds to false and the arm, with its division, disappears;
- ``gate = 0, adapt = 0``: the division by zero sits in a deleted branch and must not
  be reported, while ``gate = 1, adapt = 0`` must raise ``error[division-by-zero]``.

The definition itself is valid; whether it compiles depends on the binding.
"""

from __future__ import annotations

import nirx


class GatedLIF(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    a = nirx.State(init=0.0)

    tau = nirx.Param()
    v_th = nirx.Param()
    gate = nirx.Param(dtype=int)
    adapt = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.exp(-1 / self.tau) * self.v + self.i

        if self.gate > 0:
            self.a = self.a + (1 / self.adapt) * self.v
        else:
            self.a = 0.0

        self.fired = self.v >= self.v_th + self.a

        if self.fired:
            self.v = 0.0
