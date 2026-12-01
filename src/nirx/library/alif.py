"""Adaptive-threshold LIF (spike-frequency adaptation).

Each spike raises an adaptation variable ``a``, which decays with its own time constant
and adds ``beta * a`` to the firing threshold, so the neuron fires less readily the more
it has just fired. Standard NIR's ``LIF`` has a fixed threshold and cannot express this.

Decay is forward Euler (``v += (1/tau) * (...)``), matching `nir.lif` and
`nir.cuba_lif` in `nirx.semantics`, not ``exp(-1/tau)``. With ``tau = 2**k`` the decay
factor is exactly ``1 - 2**-k``, which hardware can implement as shift-and-subtract;
an exponential decay never lands on that form.
"""

from __future__ import annotations

import nirx


class ALIF(nirx.SpikingPrimitive, primitive_name="nirx.alif"):
    v = nirx.State(init=0.0)
    a = nirx.State(init=0.0)

    tau = nirx.Param()
    tau_a = nirx.Param()
    v_th = nirx.Param()
    beta = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + (1 / self.tau) * (-self.v + self.i)
        self.a = self.a - (1 / self.tau_a) * self.a

        self.fired = self.v >= self.v_th + self.beta * self.a

        # Predication, not a branch: both arms lower to a select.
        if self.fired:
            self.v = self.v - self.v_th
            self.a = self.a + 1
