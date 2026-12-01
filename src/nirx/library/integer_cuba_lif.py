"""Shift-decay integer CuBaLIF, checkable bit for bit against an integer forward pass.

Extends `IntegerLIF` with a synaptic-current state `i`, which has its own shift decay,
and with saturation of both states to ``[sat_min, sat_max]``. Every state, parameter
and op is integer, and ``>>`` is ``floor(x / 2**k)``.

The reset is subtractive (``v -= v_th``), as in `nirx.alif`, so a trained network can
replicate it exactly with a learned threshold.

Decay is ``x - (x >> k)``, which keeps ``1 - 2**-k`` of the state; `IntegerLIF` uses
``x >> k``, which keeps ``2**-k``. The ``1 - 2**-k`` form matches the decay factors of
the other library cells and reduces to shift-and-subtract in hardware.
"""

from __future__ import annotations

import nirx


class IntegerCuBaLIF(
    nirx.SpikingPrimitive, primitive_name="nirx.integer_cuba_lif"
):
    v = nirx.State(dtype=int, init=0)
    i = nirx.State(dtype=int, init=0)

    leak_shift_v = nirx.Param(dtype=int)
    leak_shift_i = nirx.Param(dtype=int)
    v_th = nirx.Param(dtype=int)
    sat_min = nirx.Param(dtype=int)
    sat_max = nirx.Param(dtype=int)

    syn_in = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.i = nirx.clamp(
            self.i - (self.i >> self.leak_shift_i) + self.syn_in,
            self.sat_min, self.sat_max,
        )
        self.v = nirx.clamp(
            self.v - (self.v >> self.leak_shift_v) + self.i, self.sat_min, self.sat_max
        )

        self.fired = self.v >= self.v_th

        if self.fired:
            self.v = self.v - self.v_th
