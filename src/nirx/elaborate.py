"""Semantic elaboration: built-in NIR neuron nodes become NIRX primitives.

NIR leaves details such as leak-before-threshold and the reset rule open. Elaboration
replaces each of the eight elementwise NIR node types (`IF`, `LIF`, `CubaLIF`, ...)
with a `PrimitiveInstance` of its definition in a semantics set (`nirx.semantics`), so
every neuron in the result is an explicit dataflow graph and every tool reads it the
same way. Connectivity nodes (`Affine`, `Conv2d`, `Delay`, ...) and custom nodes pass
through unchanged.
"""

from __future__ import annotations

import dataclasses

import nir
import numpy as np

from nirx.authoring import NIRGraph, ParamValue, PrimitiveInstance
from nirx.diagnostics import Severity, batch, emit
from nirx.io import infer_shapes, multi_port_nodes, needs_inference
from nirx.metadata import as_str, split_metadata
from nirx.semantics import DEFAULT, NODE_TYPES, SEMANTICS, resolve

__all__ = ["elaborate"]

#: Fields every `nir.NIRNode` has that describe shape and metadata, not parameters.
_STRUCTURAL_FIELDS = frozenset({"input_type", "output_type", "metadata"})

#: NIR's time-constant field names. Forward Euler with `dt = 1` needs `tau >= 1`.
_TIME_CONSTANTS = frozenset({"tau", "tau_mem", "tau_syn"})


def elaborate(graph: nir.NIRGraph, semantics: str = DEFAULT) -> NIRGraph:
    """``graph`` with every built-in neuron node replaced by its NIRX primitive.

    ``semantics`` names the set used for the whole graph; a node's
    ``metadata["nirx.semantics"]`` overrides it for that node. Missing shapes are
    inferred first (in place), since a primitive node needs its shape. Subgraphs are
    elaborated recursively. The input graph's nodes are not modified otherwise.

    Raises `NirxErrors` listing every problem found.
    """
    resolve(semantics)
    with batch():
        _infer_shapes_if_needed(graph)
    with batch():
        result = _elaborate(graph, semantics)
    result.nir_version = getattr(graph, "nir_version", None)
    result.nirx_version = getattr(graph, "nirx_version", None)
    return result


def _infer_shapes_if_needed(graph: nir.NIRGraph) -> None:
    """Fill missing shapes with `nir`'s inference, which cannot handle multi-port
    nodes. Graphs read from `.nirx` files or built with `nirx` always have shapes."""
    if not needs_inference(graph):
        return
    crowded = multi_port_nodes(graph)
    if crowded:
        emit(
            "missing-shape",
            f"{', '.join(repr(name) for name in crowded)} "
            f"{'has' if len(crowded) == 1 else 'have'} more than one port, and some "
            f"node in this graph has no shape. Shape inference cannot run on a "
            f"multi-port graph, so give every node an explicit shape",
            severity=Severity.ERROR,
        )
        return
    infer_shapes(graph)


def _elaborate(graph: nir.NIRGraph, semantics: str) -> NIRGraph:
    nodes: dict[str, nir.NIRNode] = {}
    for name, node in graph.nodes.items():
        if isinstance(node, nir.NIRGraph):
            nodes[name] = _elaborate(node, semantics)
        elif _is_builtin_neuron(node):
            nodes[name] = _elaborate_node(name, node, semantics) or node
        else:
            nodes[name] = node
    metadata = getattr(graph, "metadata", None)
    return NIRGraph(
        nodes=nodes,
        edges=[(str(src), str(dst)) for src, dst in graph.edges],
        metadata=dict(metadata) if isinstance(metadata, dict) else {},
    )


def _is_builtin_neuron(node: nir.NIRNode) -> bool:
    return not isinstance(node, PrimitiveInstance) and type(node).__name__ in NODE_TYPES


def _elaborate_node(
    name: str, node: nir.NIRNode, semantics: str
) -> PrimitiveInstance | None:
    """One built-in neuron node as a `PrimitiveInstance`, or `None` after an error."""
    _, owned = split_metadata(getattr(node, "metadata", None))
    chosen = as_str(owned.get("nirx.semantics", semantics))
    if chosen not in SEMANTICS:
        emit(
            "unknown-semantics",
            f"{name!r} selects semantics set {chosen!r}; available sets: "
            f"{', '.join(sorted(SEMANTICS))}",
            severity=Severity.ERROR,
        )
        return None
    params: dict[str, ParamValue] = {
        field.name: getattr(node, field.name)
        for field in dataclasses.fields(node)
        if field.name not in _STRUCTURAL_FIELDS
    }
    primitive = resolve(chosen)[type(node).__name__].primitive
    declared = {decl.name for decl in primitive.params}
    missing = sorted(declared - set(params))
    if missing:
        emit(
            "semantics-mismatch",
            f"{name!r}: semantics set {chosen!r} defines {type(node).__name__} as "
            f"{primitive.name!r}, which declares {', '.join(missing)}; a "
            f"{type(node).__name__} node has no such field",
            severity=Severity.ERROR,
        )
        return None
    # A definition may ignore a field (a subtractive reset has no use for v_reset).
    params = {key: value for key, value in params.items() if key in declared}
    _check_discretization(name, params)
    metadata = getattr(node, "metadata", None)
    return PrimitiveInstance(
        primitive=primitive,
        params=params,
        shape=_output_shape(node),
        metadata=dict(metadata) if isinstance(metadata, dict) else {},
    )


def _check_discretization(name: str, params: dict[str, ParamValue]) -> None:
    """`warning[unstable-discretization]`: time constants are in timesteps (`dt = 1`),
    so a `tau` exported in seconds is below 1 and makes forward Euler unstable."""
    for key in sorted(_TIME_CONSTANTS & set(params)):
        values = np.atleast_1d(np.asarray(params[key], dtype=float))
        worst = float(np.min(np.abs(values)))
        if np.any(values <= 0):
            emit(
                "unstable-discretization",
                f"{name!r} has a non-positive {key}; forward Euler needs {key} > 0",
            )
        elif worst < 1.0:
            emit(
                "unstable-discretization",
                f"{name!r} has {key} as small as {worst:g}, so 1/{key} is "
                f"{1 / worst:g} and forward Euler is unstable (it needs {key} >= 1). "
                f"Time constants are denominated in timesteps here; this usually means "
                f"they were exported in seconds and need rescaling",
            )


def _output_shape(node: nir.NIRNode) -> tuple[int, ...]:
    """The node's output shape; may be multi-dimensional, e.g. `(C, H, W)`."""
    types = getattr(node, "output_type", None) or {}
    if not types:
        return ()
    shape = next(iter(types.values()))
    if shape is None:
        return ()
    return tuple(int(dim) for dim in np.atleast_1d(np.asarray(shape)))
