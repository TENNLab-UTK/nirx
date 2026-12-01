"""The Izhikevich neuron: two coupled state variables and a quadratic membrane term.

Reproduces a wide range of cortical firing patterns (regular spiking, bursting,
chattering) by tuning four parameters. NIR has no counterpart for the quadratic term or
the recovery variable.

The published model integrates ``dv/dt = 0.04v^2 + 5v + 140 - u + I`` and is usually
stepped at ``dt = 0.5`` ms for stability. Here each timestep is one step, and the
sub-step size is the parameter ``dt``.
"""

from __future__ import annotations

import nirx


class Izhikevich(nirx.SpikingPrimitive, primitive_name="nirx.izhikevich"):
    v = nirx.State(init=-65.0)
    u = nirx.State(init=-13.0)

    a = nirx.Param()
    b = nirx.Param()
    c = nirx.Param()
    d = nirx.Param()
    v_th = nirx.Param()
    dt = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        dv = 0.04 * self.v * self.v + 5.0 * self.v + 140.0 - self.u + self.i
        self.v = self.v + self.dt * dv
        self.u = self.u + self.dt * (self.a * (self.b * self.v - self.u))

        self.fired = self.v >= self.v_th

        # The model's reset: v snaps to c, u steps by d.
        if self.fired:
            self.v = self.c
            self.u = self.u + self.d
