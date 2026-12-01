"""The ``spyx`` semantics set: Spyx's step order and reset.

Spyx's exported ``.nir`` nodes look like standard zero-reset nodes, but Spyx 1.0.0
computes something different, in two ways:

1. Reset is subtractive (``V -= spikes * threshold``). Spyx's `IF`, `LIF` and `CuBaLIF`
   have no `v_reset` parameter.
2. The spike decision reads the stored membrane from the previous step, before this
   step's integration. The neuron then resets if it fired and integrates this step's
   input.

With both, the definitions below match Spyx bit-exactly over randomized
``(seed, threshold, beta)`` sweeps. Only `IF`, `LIF` and `CubaLIF` differ from the
``nir`` set; the other node types have no spike decision or reset.

Every class still declares `v_reset`, because an exported `nir.LIF` always carries it
and a node must bind exactly the declared parameters. An unread `Param` raises
``warning[unused-declaration]``, so the reset line reads it as ``+ 0.0 * self.v_reset``,
which is zero for any finite value.

Spyx's exporter (`spyx/nir.py::to_nir`) writes ``r=beta`` on every `LIF` and `CuBaLIF`
node. The forward Euler formula ``(1/tau)*(v_leak - v + r*input)`` gives the input a
coefficient of ``r/tau``, while Spyx adds ``input`` with coefficient 1. With
``tau = 1/(1-beta)``, matching requires ``r = tau``. A semantics set cannot change a
value the exporter wrote, so the file must be corrected after export.
"""

from __future__ import annotations

import nirx
from nirx.semantics.nir import (
    LI,
    CubaLI,
    Scale,
    Threshold,
)
from nirx.semantics.nir import (
    I as _I,
)

__all__ = ["IF", "LI", "LIF", "CubaLI", "CubaLIF", "I", "Scale", "Threshold"]

I = _I  # noqa: E741 -- re-exported unchanged; it has no reset.


class IF(nirx.SpikingPrimitive, primitive_name="spyx.if"):
    """Integrate-and-fire in Spyx's order (`spyx.nn.IF.__call__`).

    ``spikes = spike(V - threshold)`` from the stored `V`, then
    ``V = V + x - spikes*threshold``.
    """

    v = nirx.State(init=0.0)

    r = nirx.Param()
    v_threshold = nirx.Param()
    v_reset = nirx.Param()  # unused; see the module docstring

    input = nirx.InputPort()

    def step(self) -> None:
        self.fired = self.v > self.v_threshold  # from the stored v, before integrating
        self.v = (
            self.v + self.r * self.input
            - self.fired * self.v_threshold
            + 0.0 * self.v_reset
        )


class LIF(nirx.SpikingPrimitive, primitive_name="spyx.lif"):
    """Leaky integrate-and-fire in Spyx's order (`spyx.nn.LIF.__call__`).

    ``spikes = spike(V - threshold)`` from the stored `V`, then
    ``V = beta*V + x - spikes*threshold``. The integration is the forward Euler of
    `nir.lif`.
    """

    v = nirx.State(init=0.0)

    tau = nirx.Param()
    r = nirx.Param()
    v_leak = nirx.Param()
    v_threshold = nirx.Param()
    v_reset = nirx.Param()  # unused; see the module docstring

    input = nirx.InputPort()

    def step(self) -> None:
        self.fired = self.v > self.v_threshold  # from the stored v, before integrating
        self.v = (
            self.v
            + (1 / self.tau) * (self.v_leak - self.v + self.r * self.input)
            - self.fired * self.v_threshold
            + 0.0 * self.v_reset
        )


class CubaLIF(nirx.SpikingPrimitive, primitive_name="spyx.cuba_lif"):
    """Current-based leaky integrate-and-fire in Spyx's order (`spyx.nn.CuBaLIF`).

    Decide `spikes` from the stored `V`, reset `V` if fired, update `i_syn` from its
    stored value, then integrate the membrane from the reset `V` and the new `i_syn`.
    Unlike `LIF`, the reset comes before the leak, because Spyx's membrane update starts
    from the reset `V`.
    """

    i_syn = nirx.State(init=0.0)
    v = nirx.State(init=0.0)

    tau_syn = nirx.Param()
    tau_mem = nirx.Param()
    r = nirx.Param()
    v_leak = nirx.Param()
    v_threshold = nirx.Param()
    v_reset = nirx.Param()  # unused; see the module docstring
    w_in = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        self.fired = self.v > self.v_threshold  # from the stored v, before anything
        self.v = self.v - self.fired * self.v_threshold + 0.0 * self.v_reset
        self.i_syn = self.i_syn + (1 / self.tau_syn) * (
            -self.i_syn + self.w_in * self.input
        )
        self.v = self.v + (1 / self.tau_mem) * (
            self.v_leak - self.v + self.r * self.i_syn
        )
