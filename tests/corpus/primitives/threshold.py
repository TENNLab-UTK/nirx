"""Stateless spiking primitive, showing `State` is optional.

Fires on ``>=``, where `nirx.semantics.nir.Threshold` fires on ``>``, so the pair pins
the boundary case ``i == threshold`` in both directions.

It also exercises the default output: a `SpikingPrimitive` that never assigns
``self.output`` emits a binary spike.
"""

from __future__ import annotations

import nirx


class Threshold(nirx.SpikingPrimitive):
    threshold = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.fired = self.i >= self.threshold
