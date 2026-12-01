"""Shift-decay integer LIF, in the style of the RAVENS and Caspian neuroprocessors.

Leak is a right shift rather than ``exp(-1/tau)``. The exponential folds to a float
literal, so a built-in ``LIF`` is never integer-only; a shift-decay neuron is a
different neuron, not a discretization of NIR's ``LIF``.

Every state, parameter and op is integer, so the primitive needs no fractional bits,
rounding or scaling and is bit-exact against hardware. ``>>`` is ``floor(x / 2**k)``,
so ``v >> 1`` and ``v // 2`` agree on negative potentials. The shift amount is an
ordinary value: a constant costs a wire, a runtime amount a barrel shifter.
"""

from __future__ import annotations

import nirx


class IntegerLIF(nirx.SpikingPrimitive, primitive_name="nirx.integer_lif"):
    v = nirx.State(dtype=int, init=0)

    leak_shift = nirx.Param(dtype=int)
    v_th = nirx.Param(dtype=int)
    v_reset = nirx.Param(dtype=int)

    i = nirx.InputPort(dtype=int)

    def step(self) -> None:
        self.v = (self.v >> self.leak_shift) + self.i

        self.fired = self.v >= self.v_th

        if self.fired:
            self.v = self.v_reset
