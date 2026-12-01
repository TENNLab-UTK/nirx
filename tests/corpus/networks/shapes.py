"""Graphs built to exercise one import behaviour each.

Fixtures that are meant to fail live here too, outside `NETWORKS`; each test names the
one it wants.
"""

from __future__ import annotations

import nir
import numpy as np

__all__ = [
    "ambiguous_subgraph",
    "biased_delay",
    "delayed",
    "input_less",
    "nested",
    "unreachable",
]


def _lif(n: int, tau: float = 20.0) -> nir.LIF:
    return nir.LIF(
        tau=np.full(n, tau),
        r=np.ones(n),
        v_leak=np.zeros(n),
        v_threshold=np.ones(n),
    )


def nested(*, n: int = 4, depth: int = 2) -> nir.NIRGraph:
    """Subgraphs nested `depth` deep, for flattening.

    Each level wraps the next in its own `Input`/`Output` pair. At ``depth=2`` the
    innermost LIF is named ``outer.inner.lif``.
    """
    inner: nir.NIRGraph | nir.LIF = _lif(n)
    for level in range(depth):
        name = "lif" if level == 0 else f"level{level}"
        inner = nir.NIRGraph(
            nodes={
                "entry": nir.Input(input_type={"input": np.array([n])}),
                name: inner,
                "exit": nir.Output(output_type={"output": np.array([n])}),
            },
            edges=[("entry", name), (name, "exit")],
            type_check=False,
        )
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "outer": inner,
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "outer"), ("outer", "output")],
        type_check=False,
    )


def ambiguous_subgraph(*, n: int = 4) -> nir.NIRGraph:
    """A subgraph with two interior `Input` nodes, reached by a bare edge.

    The only multi-port case a vanilla NIR file can produce: a subgraph's `input_type`
    is keyed by its interior `Input` names, so this node has two ports and a bare edge
    names neither (`error[ambiguous-port]`).
    """
    sub = nir.NIRGraph(
        nodes={
            "left": nir.Input(input_type={"input": np.array([n])}),
            "right": nir.Input(input_type={"input": np.array([n])}),
            "lif": _lif(n),
            "exit": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("left", "lif"), ("right", "lif"), ("lif", "exit")],
        type_check=False,
    )
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "sub": sub,
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "sub"), ("sub", "output")],
        type_check=False,
    )


def delayed(*, n: int = 4, steps: float = 2.0) -> nir.NIRGraph:
    """A `Delay` on the path. A fractional `steps` triggers the discrete-time error."""
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "delay": nir.Delay(delay=np.full(n, steps)),
            "lif": _lif(n),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "delay"), ("delay", "lif"), ("lif", "output")],
        type_check=False,
    )


def input_less(*, n: int = 4, silent: int = 1) -> nir.NIRGraph:
    """A neuron with no incoming connection, for the empty-row case.

    Neuron `silent` has a zero row in the incoming weight matrix, so its sparse row is
    empty. numpy's `add.reduceat` returns a neighbouring value rather than 0 on an empty
    segment, which makes a segment-summed matvec wrong for such a neuron. The node is
    still reachable, so nothing warns.
    """
    weight = np.eye(n)
    weight[silent] = 0.0
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "fc": nir.Linear(weight=weight),
            "lif": _lif(n),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "fc"), ("fc", "lif"), ("lif", "output")],
        type_check=False,
    )


def biased_delay(*, n: int = 3, delay: int = 2, bias: float = 1.0) -> nir.NIRGraph:
    """`Affine` with a bias followed by a `Delay`: a delay that cannot move.

    Moving a delay toward the spike source relies on ``W·s(t-d) = (W·s)(t-d)``, which
    fails here: with delay registers starting at 0, `Affine → Delay` emits 0 for the
    first `d` timesteps while `Delay → Affine` emits `b`. So the delay buffers currents
    (``delay_kind == "post"``). The weight is the identity, so the output shows the
    startup transient directly.
    """
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "fc": nir.Affine(weight=np.eye(n), bias=np.full(n, bias)),
            "wait": nir.Delay(delay=np.full(n, delay)),
            "lif": _lif(n),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "fc"), ("fc", "wait"), ("wait", "lif"), ("lif", "output")],
        type_check=False,
    )


def unreachable(*, n: int = 4) -> nir.NIRGraph:
    """A LIF wired to nothing, for `warning[unreachable-node]`."""
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "lif": _lif(n),
            "orphan": _lif(n),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "lif"), ("lif", "output")],
        type_check=False,
    )
