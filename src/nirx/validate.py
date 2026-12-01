"""File-level validation: the rules every NIRX graph must follow.

Checked on the graph as written, so messages use the user's own node names. Every
problem is reported in one `NirxErrors`; inside an outer `collect()` block the
diagnostics go to that block instead.
"""

from __future__ import annotations

import nir

from nirx.authoring import PORT_SEPARATOR, endpoint
from nirx.diagnostics import Severity, batch, emit
from nirx.metadata import KNOWN_KEYS, as_str, parse_dtype, parse_range, split_metadata
from nirx.primitives.types import DType
from nirx.semantics import SEMANTICS

__all__ = ["RESERVED_CHARACTERS", "validate"]

#: Reserved for port addressing (``"latch:gate"``), so not allowed in node names.
RESERVED_CHARACTERS = PORT_SEPARATOR


def validate(graph: nir.NIRGraph) -> None:
    """Check node names, edges, port references and `nirx.*` metadata.

    Raises `NirxErrors` listing every problem found.
    """
    with batch():
        _validate(graph, ())


def _validate(graph: nir.NIRGraph, prefix: tuple[str, ...]) -> None:
    where = f" in subgraph {'.'.join(prefix)!r}" if prefix else ""
    known = set(graph.nodes)

    for name, node in graph.nodes.items():
        for character in RESERVED_CHARACTERS:
            if character in name:
                emit(
                    "reserved-character",
                    f"node name {name!r}{where} contains {character!r}, which NIRX "
                    f"reserves for addressing ports",
                    severity=Severity.ERROR,
                )
        if isinstance(node, nir.NIRGraph):
            _validate(node, (*prefix, name))
            continue
        _check_metadata(name, where, node)

    seen: set[tuple[str, str]] = set()
    for edge in graph.edges:
        src, dst = str(edge[0]), str(edge[1])
        src_name, src_port = endpoint(src)
        dst_name, dst_port = endpoint(dst)
        for name, role in ((src_name, "source"), (dst_name, "destination")):
            if name not in known:
                emit(
                    "dangling-edge",
                    f"edge ({src!r}, {dst!r}){where} names {role} {name!r}, which "
                    f"is not a node in this graph",
                    severity=Severity.ERROR,
                )
        if (src, dst) in seen:
            emit(
                "duplicate-edge",
                f"edge ({src!r}, {dst!r}){where} appears more than once",
                severity=Severity.ERROR,
            )
        seen.add((src, dst))
        if src_name in known and dst_name in known:
            _check_edge_ports(
                graph.nodes[src_name],
                (src_name, src_port),
                graph.nodes[dst_name],
                (dst_name, dst_port),
                where,
            )


def _check_metadata(name: str, where: str, node: nir.NIRNode) -> None:
    """Every `nirx.*` key must be one NIRX defines, with a well-formed value."""
    _, owned = split_metadata(getattr(node, "metadata", None))
    for key, value in owned.items():
        if key not in KNOWN_KEYS:
            emit(
                "unknown-metadata",
                f"{name!r}{where} carries metadata key {key!r}, which NIRX does not "
                f"define. The 'nirx.' namespace is reserved, so this is a typo rather "
                f"than an extension; known keys are {', '.join(sorted(KNOWN_KEYS))}",
                severity=Severity.ERROR,
            )
        elif key == "nirx.dtype":
            try:
                parse_dtype(value)
            except ValueError:
                emit(
                    "type",
                    f"{name!r}{where} declares nirx.dtype {value!r}; expected one of "
                    f"{', '.join(item.value for item in DType)}",
                    severity=Severity.ERROR,
                )
        elif key == "nirx.range":
            try:
                parse_range(value)
            except ValueError as error:
                emit("type", f"{name!r}{where}: {error}", severity=Severity.ERROR)
        elif key == "nirx.semantics" and as_str(value) not in SEMANTICS:
            emit(
                "unknown-semantics",
                f"{name!r}{where} selects semantics set {value!r}; available sets: "
                f"{', '.join(sorted(SEMANTICS))}",
                severity=Severity.ERROR,
            )


def _check_edge_ports(
    src_node: nir.NIRNode,
    source: tuple[str, str | None],
    dst_node: nir.NIRNode,
    destination: tuple[str, str | None],
    where: str,
) -> None:
    """Each end must name one port, explicitly or because the node has only one.

    A port is named as ``"latch:gate"``, the only way to wire a multi-port node. A
    subgraph's ports are the names of its interior `Input` and `Output` nodes.
    """
    spelled = f"({_spell(source)!r}, {_spell(destination)!r})"
    for node, (name, port), direction in (
        (src_node, source, "output"),
        (dst_node, destination, "input"),
    ):
        ports = list(getattr(node, f"{direction}_type", None) or {})
        if port is not None:
            if port not in ports:
                emit(
                    "port-arity",
                    f"{name!r}{where} has no {direction} port {port!r}; it declares "
                    f"{', '.join(sorted(ports)) or 'none'}",
                    severity=Severity.ERROR,
                )
            continue
        if len(ports) == 1:
            continue
        if not ports:
            emit(
                "port-arity",
                f"{name!r}{where} declares no {direction} port, but the edge "
                f"{spelled} needs one",
                severity=Severity.ERROR,
            )
        else:
            emit(
                "ambiguous-port",
                f"edge {spelled}{where} names no port, but {name!r} has "
                f"{len(ports)} {direction} ports: {', '.join(sorted(ports))}. Name one "
                f"of them: {name}:{sorted(ports)[0]}",
                severity=Severity.ERROR,
            )


def _spell(side: tuple[str, str | None]) -> str:
    name, port = side
    return name if port is None else f"{name}{PORT_SEPARATOR}{port}"
