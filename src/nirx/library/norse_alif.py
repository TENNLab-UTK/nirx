"""Norse's LSNN (`norse.torch.functional.lsnn.lsnn_feed_forward_step`, Bellec-style).

As implemented by the `norse` package:

    v_decayed = v + dt/tau_mem * (v_leak - v + i)
    i_decayed = i - dt/tau_syn * i
    b_decayed = b + dt/tau_adapt * (v_th - b)   # decays toward v_th, not 0
    z = step(v_decayed - b_decayed)             # fires on the decayed values
    v = v_reset if z else v_decayed             # hard reset
    b = b_decayed + beta * z
    i = i_decayed + input                       # current-based synapse

This is a CuBaLIF with adaptation (three states), structurally different from
`nirx.spyx_alif` and `nirx.alif`. The three ALIFs also differ in step order and reset:
Norse decays fully before comparing, Spyx compares against the stored state, and
`nirx.alif` decays then subtracts a fixed `v_th`.

Forward Euler with ``dt = 1``. Fires on strict ``>``, matching Norse's threshold.
"""

from __future__ import annotations

import nirx


class NorseALIF(nirx.SpikingPrimitive, primitive_name="nirx.norse_alif"):
    v = nirx.State(init=0.0)
    i_syn = nirx.State(init=0.0)
    b = nirx.State(init=0.0)

    tau_mem = nirx.Param()
    tau_syn = nirx.Param()
    tau_adapt = nirx.Param()
    v_leak = nirx.Param()
    v_th = nirx.Param()
    v_reset = nirx.Param()
    beta = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        v_decayed = self.v + (1 / self.tau_mem) * (self.v_leak - self.v + self.i_syn)
        i_decayed = self.i_syn - (1 / self.tau_syn) * self.i_syn
        b_decayed = self.b + (1 / self.tau_adapt) * (self.v_th - self.b)

        self.fired = v_decayed > b_decayed

        if self.fired:
            self.v = self.v_reset
            self.b = b_decayed + self.beta
        else:
            self.v = v_decayed
            self.b = b_decayed
        self.i_syn = i_decayed + self.input
