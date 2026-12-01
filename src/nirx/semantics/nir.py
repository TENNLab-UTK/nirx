"""The ``nir`` semantics set: NIR's eight elementwise node types. The default set.

The choices these definitions make where NIR is silent are documented in
`nirx.semantics`.

Parameters are named as the `nir` package names its fields, and the input port is
``input`` to match ``input_type = {"input": ...}``, so nodes bind by name. State names
are NIRX's: ``v`` for the membrane, ``i_syn`` for the synaptic current.

Nothing here uses ``exp``: forward Euler needs only ``1 / tau``, which folds to a
literal.
"""

from __future__ import annotations

import nirx

__all__ = ["IF", "LI", "LIF", "CubaLI", "CubaLIF", "I", "Scale", "Threshold"]


class I(nirx.NonSpikingPrimitive, primitive_name="nir.i"):  # noqa: E742
    """Integrator: ``v̇ = R·i``.

    No leak, so nothing bounds ``v``: a non-zero mean input integrates without limit. A
    fixed-point or integer consumer must reject it for want of a finite range.
    """

    v = nirx.State(init=0.0)

    r = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + self.r * self.input
        self.output = self.v


class IF(nirx.SpikingPrimitive, primitive_name="nir.if"):
    """Integrate-and-fire: `I` plus a threshold and a reset to ``v_reset``."""

    v = nirx.State(init=0.0)

    r = nirx.Param()
    v_threshold = nirx.Param()
    v_reset = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + self.r * self.input
        self.fired = self.v > self.v_threshold
        if self.fired:
            self.v = self.v_reset


class LI(nirx.NonSpikingPrimitive, primitive_name="nir.li"):
    """Leaky integrator: ``τ·v̇ = (v_leak - v) + R·i``, forward Euler at ``dt = 1``.

    ``output`` depends on this timestep's ``input``, so although `LI` is stateful it
    does not break a cycle.
    """

    v = nirx.State(init=0.0)

    tau = nirx.Param()
    r = nirx.Param()
    v_leak = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + (1 / self.tau) * (self.v_leak - self.v + self.r * self.input)
        self.output = self.v


class LIF(nirx.SpikingPrimitive, primitive_name="nir.lif"):
    """Leaky integrate-and-fire.

    Integrate fully, then threshold, then reset to ``v_reset``. Moving the leak after
    the fire decision gives the Rockpool/Sinabs ordering; moving the fire decision to
    the top gives Lava/Loihi's.
    """

    v = nirx.State(init=0.0)

    tau = nirx.Param()
    r = nirx.Param()
    v_leak = nirx.Param()
    v_threshold = nirx.Param()
    v_reset = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + (1 / self.tau) * (self.v_leak - self.v + self.r * self.input)
        self.fired = self.v > self.v_threshold
        if self.fired:
            self.v = self.v_reset


class CubaLI(nirx.NonSpikingPrimitive, primitive_name="nir.cuba_li"):
    """Current-based leaky integrator with two coupled states.

    ``τ_syn·İ = -I + w_in·s`` feeding ``τ_mem·v̇ = (v_leak - v) + R·I``.

    The synaptic current is updated first, so the membrane sees this timestep's current,
    as the membrane of `LI` sees this timestep's input.
    """

    i_syn = nirx.State(init=0.0)
    v = nirx.State(init=0.0)

    tau_syn = nirx.Param()
    tau_mem = nirx.Param()
    r = nirx.Param()
    v_leak = nirx.Param()
    w_in = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        self.i_syn = self.i_syn + (1 / self.tau_syn) * (
            -self.i_syn + self.w_in * self.input
        )
        self.v = self.v + (1 / self.tau_mem) * (
            self.v_leak - self.v + self.r * self.i_syn
        )
        self.output = self.v


class CubaLIF(nirx.SpikingPrimitive, primitive_name="nir.cuba_lif"):
    """Current-based leaky integrate-and-fire: `CubaLI` plus threshold and reset.

    Only the membrane is reset; the synaptic current carries across a spike.
    """

    i_syn = nirx.State(init=0.0)
    v = nirx.State(init=0.0)

    tau_syn = nirx.Param()
    tau_mem = nirx.Param()
    r = nirx.Param()
    v_leak = nirx.Param()
    v_threshold = nirx.Param()
    v_reset = nirx.Param()
    w_in = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        self.i_syn = self.i_syn + (1 / self.tau_syn) * (
            -self.i_syn + self.w_in * self.input
        )
        self.v = self.v + (1 / self.tau_mem) * (
            self.v_leak - self.v + self.r * self.i_syn
        )
        self.fired = self.v > self.v_threshold
        if self.fired:
            self.v = self.v_reset


class Threshold(nirx.SpikingPrimitive, primitive_name="nir.threshold"):
    """Heaviside step. Stateless and purely combinational."""

    threshold = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        self.fired = self.input > self.threshold


class Scale(nirx.NonSpikingPrimitive, primitive_name="nir.scale"):
    """Elementwise multiply by a parameter. Stateless and non-spiking."""

    scale = nirx.Param()

    input = nirx.InputPort()

    def step(self) -> None:
        self.output = self.scale * self.input
