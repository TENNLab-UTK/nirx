"""Conductance-based LIF with a refractory period, as in the Vogels-Abbott COBA
benchmark (Brette et al. 2007, Benchmark 1).

No vanilla NIR neuron has separate excitatory and inhibitory synaptic channels or a
refractory period. Here two conductances (`g_exc`, `g_inh`), each with its own reversal
potential and time constant, drive the membrane equation
``C_m dv/dt = -g_L(v-E_L) - g_exc(v-E_exc) - g_inh(v-E_inh)``. `exc_in` and `inh_in`
are separate input ports, so excitatory and inhibitory populations connect through
separate weight blocks.

Forward Euler with ``dt = 1`` timestep per model millisecond. The conductances decay
and accumulate every timestep; only membrane integration is held while the refractory
counter `r` counts down, as in the benchmark.
"""

from __future__ import annotations

import nirx


class CobaLIF(nirx.SpikingPrimitive, primitive_name="nirx.coba_lif"):
    v = nirx.State(init=0.0)
    g_exc = nirx.State(init=0.0)
    g_inh = nirx.State(init=0.0)
    r = nirx.State(dtype=int, init=0)

    c_m = nirx.Param()
    g_l = nirx.Param()
    e_l = nirx.Param()
    e_exc = nirx.Param()
    e_inh = nirx.Param()
    v_th = nirx.Param()
    v_reset = nirx.Param()
    tau_exc = nirx.Param()
    tau_inh = nirx.Param()
    r_ref = nirx.Param(dtype=int)

    exc_in = nirx.InputPort()
    inh_in = nirx.InputPort()

    def step(self) -> None:
        # Refractoriness holds the membrane, not the synapses.
        self.g_exc = self.g_exc + (1 / self.tau_exc) * (-self.g_exc) + self.exc_in
        self.g_inh = self.g_inh + (1 / self.tau_inh) * (-self.g_inh) + self.inh_in

        if self.r == 0:
            self.v = self.v + (1 / self.c_m) * (
                -self.g_l * (self.v - self.e_l)
                - self.g_exc * (self.v - self.e_exc)
                - self.g_inh * (self.v - self.e_inh)
            )

        # Strict `>` as in `nir.cuba_lif`, gated as in `RefractoryLIF`.
        self.fired = self.v > self.v_th and self.r == 0

        if self.fired:
            # Tuple assignment is parallel: every right-hand side is evaluated first.
            self.v, self.r = self.v_reset, self.r_ref
        elif self.r > 0:
            self.r = self.r - 1
