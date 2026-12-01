"""Spyx's ALIF (`spyx.nn.ALIF`, Bellec-style adaptive LIF).

As implemented by `spyx.nn.ALIF.__call__`:

    thresh = threshold + T
    spikes = step(V - thresh)             # fires on the stored V and T
    V = beta * V + x - spikes * thresh    # subtractive reset by the dynamic threshold
    T = gamma * T + (1 - gamma) * spikes  # moving average toward `spikes`

It differs from `nirx.alif` in three ways:

- Step order: `nirx.alif` decays first, then fires on the decayed state. Spyx fires on
  the stored state and computes the update from that decision.
- Reset: `nirx.alif` subtracts a fixed `v_th`; Spyx subtracts the dynamic threshold
  ``threshold + T``.
- Adaptation: `nirx.alif` decays `a` and adds 1 on a spike; Spyx moves `T` toward 1 on
  a spike and toward 0 otherwise, with `gamma` as both decay and blend weight.

`beta` and `gamma` are raw decay multipliers, not ``1/tau``. Both states start at 0,
as in Spyx. Fires on strict ``>``, matching Spyx's Heaviside.
"""

from __future__ import annotations

import nirx


class SpyxALIF(nirx.SpikingPrimitive, primitive_name="nirx.spyx_alif"):
    v = nirx.State(init=0.0)
    a = nirx.State(init=0.0)

    beta = nirx.Param()
    gamma = nirx.Param()
    threshold = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        thresh = self.threshold + self.a
        self.fired = self.v > thresh
        base = self.beta * self.v + self.i

        if self.fired:
            self.v = base - thresh
            self.a = self.gamma * self.a + (1 - self.gamma)
        else:
            self.v = base
            self.a = self.gamma * self.a
