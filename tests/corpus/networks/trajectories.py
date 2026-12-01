"""One-neuron graphs wrapping `tests.corpus.closed_form.TRAJECTORIES`.

Each is ``Input → <node> → Output`` with the trajectory's parameters, so a graph
evaluator can be checked against the closed forms. There is no weight between the
boundary and the neuron, so the input port sees exactly the supplied value.

Not in `NETWORKS`: they add no import coverage beyond `lif_chain`.
"""

from __future__ import annotations

import nir
import numpy as np

from tests.corpus.closed_form import TRAJECTORIES, Trajectory

__all__ = ["TRAJECTORY_NODES", "trajectory_net"]

#: NIR node class per built-in registry name. `SEMANTICS` maps the other way.
TRAJECTORY_NODES: dict[str, type[nir.NIRNode]] = {
    "nir.i": nir.I,
    "nir.if": nir.IF,
    "nir.li": nir.LI,
    "nir.lif": nir.LIF,
    "nir.cuba_li": nir.CubaLI,
    "nir.cuba_lif": nir.CubaLIF,
}


def trajectory_net(trajectory: Trajectory, *, n: int = 1) -> nir.NIRGraph:
    """`Input → <the trajectory's node> → Output`, `n` identical neurons wide.

    With ``n > 1``, every neuron must still match the closed form, which checks that
    per-neuron parameters are indexed rather than taken from neuron 0.
    """
    node_type = TRAJECTORY_NODES[trajectory.primitive_name]
    parameters = {
        name: np.full(n, value) for name, value in trajectory.params.items()
    }
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "neuron": node_type(**parameters),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "neuron"), ("neuron", "output")],
        type_check=False,
    )


def _covered() -> set[str]:
    """Check at import that every trajectory has a node class."""
    missing = {
        trajectory.primitive_name
        for trajectory in TRAJECTORIES
        if trajectory.primitive_name not in TRAJECTORY_NODES
    }
    if missing:
        raise AssertionError(f"no NIR node class for {sorted(missing)}")
    return set(TRAJECTORY_NODES)


_covered()
