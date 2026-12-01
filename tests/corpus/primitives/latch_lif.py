"""Test fixture: LIF with two input ports, only one of which feeds through.

Combinational feedthrough is a property of an (input port, output port) pair, not of a
node:

- ``input`` reaches ``output`` in the same timestep, through ``v`` and the threshold;
- ``gate`` reaches only ``latched``, a state variable, so it lands in the next timestep
  and cannot close a combinational loop.

A cycle through ``gate`` is already broken, while a cycle through ``input`` needs a
delay. A per-node analysis would get one of them wrong.
"""

from __future__ import annotations

import nirx


class LatchLIF(nirx.SpikingPrimitive):
    v = nirx.State(init=0.0)
    latched = nirx.State(init=0.0)

    tau = nirx.Param()
    v_th = nirx.Param()

    input = nirx.InputPort()
    gate = nirx.InputPort()

    def step(self) -> None:
        self.v = nirx.exp(-1 / self.tau) * self.v + self.latched * self.input

        self.fired = self.v > self.v_th
        if self.fired:
            self.v = 0.0

        # Last, so this timestep reads the previous gate. Writing it before
        # `self.fired` means the same, but the printer emits state assignments after
        # the fire phase, so the printed source would lower to a differently phased AST.
        self.latched = self.gate
