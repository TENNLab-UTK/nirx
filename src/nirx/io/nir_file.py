"""Reading vanilla `.nir` files, version checks, and shape inference.

Files are read with ``type_check=False``, so the caller's own checks can report errors
with codes and the user's node names. Shape inference uses the `nir` library's
`NIRGraph.infer_types()` rather than re-deriving the padding and stride conventions of
convolution and pooling.
"""

from __future__ import annotations

from pathlib import Path

import nir
import nir.serialization as nir_serialization

from nirx.diagnostics import NirxError, Severity, emit

__all__ = [
    "infer_shapes",
    "multi_port_nodes",
    "needs_inference",
    "read_nir",
    "read_nir_version",
]


def read_nir(path: str | Path) -> nir.NIRGraph:
    """Parse a `.nir` file into the `nir` library's own graph, unvalidated."""
    try:
        return nir_serialization.read(str(path), type_check=False)
    except (OSError, KeyError, ValueError) as error:
        raise NirxError(
            "invalid-nir", f"cannot read {Path(path).name}: {error}"
        ) from error


def read_nir_version(path: str | Path) -> str | None:
    """The `/version` dataset: the `nir` version that wrote the file.

    `None` when the file has none, which is not an error: older files lack it.
    """
    try:
        return str(nir_serialization.read_version(str(path)))
    except (OSError, KeyError, ValueError):
        return None


def check_version(declared: str | None) -> None:
    """Warn on a major-version mismatch against the installed `nir`; never reject.

    A renamed node type in a future `nir` still fails at node parsing with a specific
    error, which is more useful than a version gate.
    """
    if declared is None:
        return
    installed = getattr(nir, "version", None) or getattr(nir, "__version__", "")
    if not installed:
        return
    if declared.split(".")[0] != str(installed).split(".")[0]:
        emit(
            "nir-version",
            f"file was written by nir {declared}, but nir {installed} is installed; "
            f"node definitions may have changed",
        )


def needs_inference(graph: nir.NIRGraph) -> bool:
    """Whether any node still has an unknown port shape.

    Only `Conv1d`, `Conv2d`, `SumPool2d`, `AvgPool2d` and `Flatten` need a graph walk to
    learn their shapes; other node types fill theirs from their parameter arrays.

    `infer_types()` cannot run on a graph containing a multi-port node, so a graph that
    both needs inference and has a multi-port node must be given shapes by the user.
    """
    for node in graph.nodes.values():
        if isinstance(node, nir.NIRGraph):
            if needs_inference(node):
                return True
            continue
        for direction in ("input_type", "output_type"):
            types = getattr(node, direction, None)
            if types is None or any(value is None for value in types.values()):
                return True
    return False


def multi_port_nodes(graph: nir.NIRGraph, prefix: str = "") -> list[str]:
    """Names of nodes the library's inference would choke on."""
    found: list[str] = []
    for name, node in graph.nodes.items():
        qualified = f"{prefix}{name}"
        if isinstance(node, nir.NIRGraph):
            found.extend(multi_port_nodes(node, f"{qualified}."))
            continue
        for direction in ("input_type", "output_type"):
            if len(getattr(node, direction, None) or {}) > 1:
                found.append(qualified)
                break
    return found


def infer_shapes(graph: nir.NIRGraph) -> None:
    """Run the library's shape inference in place, keeping only the inferred shapes.

    `infer_types()` also adds an `Input`/`Output` pair to every node lacking an incoming
    or outgoing edge. Those nodes are not in the file, and they would hide unreachable
    nodes from later checks, so they are removed again.
    """
    original = _node_names(graph)
    try:
        graph.infer_types()  # type: ignore[no-untyped-call]
    except (ValueError, AssertionError, KeyError) as error:
        emit(
            "invalid-nir",
            f"the nir library rejected this graph during shape inference: {error}",
            severity=Severity.ERROR,
        )
        return
    _drop_synthesized(graph, original)


def _node_names(graph: nir.NIRGraph) -> dict[str, object]:
    """Every node name in the graph, subgraphs included, before inference runs."""
    found: dict[str, object] = {}
    for name, node in graph.nodes.items():
        found[name] = _node_names(node) if isinstance(node, nir.NIRGraph) else None
    return found


def _drop_synthesized(graph: nir.NIRGraph, original: dict[str, object]) -> None:
    for name in [n for n in graph.nodes if n not in original]:
        del graph.nodes[name]
    graph.edges = [
        edge for edge in graph.edges if edge[0] in graph.nodes and edge[1] in
        graph.nodes
    ]
    for name, node in graph.nodes.items():
        nested = original.get(name)
        if isinstance(node, nir.NIRGraph) and isinstance(nested, dict):
            _drop_synthesized(node, nested)
    # A subgraph's ports are its interior `Input`/`Output` names, so recompute them
    # after removing synthesized nodes.
    graph._update_input_output_types()  # type: ignore[no-untyped-call]
