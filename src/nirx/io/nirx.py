"""Reading and writing `.nirx` files.

The format is a strict superset of `.nir`: a vanilla `.nir` file reads fine, and a graph
with no custom nodes writes a file vanilla `nir.read` can open. The extension adds, at
the root next to the library's `/version`:

    /nirx                 = "0.1"              the container version
    /primitives/nirx.alif = <canonical JSON>   the definition registry
    /node/nodes/pop1/type = "nirx.Primitive"   a node referencing it

The registry stores each definition once however many nodes use it, and keeps `/node`
structurally vanilla. Reading walks the file here because `nir.serialization.read`
asserts on unknown node types; vanilla nodes are still built by `nir.dict2NIRNode`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import nir
import numpy as np

from nirx.authoring import NODE_TYPE, NIRGraph, ParamValue, PrimitiveInstance
from nirx.diagnostics import NirxError, emit
from nirx.primitives.canonical import RESERVED_NODE_FIELDS, decode, encode
from nirx.primitives.expr import PrimitiveDef

__all__ = ["NIRX_VERSION", "read_nirx", "read_nirx_version", "write_nirx"]

#: The container layout version, independent of ``nirx.__version__``. A reader rejects
#: an unknown major version and warns on a newer minor one.
NIRX_VERSION = "0.1"

_STRING = h5py.string_dtype()

#: Fields that may be `None` before shape inference. HDF5 has no null, so the writer
#: omits them and the reader restores them.
_OPTIONAL_FIELDS = {"Conv1d": ("input_shape",), "Conv2d": ("input_shape",)}


# -- writing ---------------------------------------------------------------------------


def write_nirx(
    path: str | Path,
    graph: nir.NIRGraph,
    *,
    compression: str | int | None = "gzip",
    compression_opts: Any = None,
) -> None:
    """Write a graph, with format-level checks only.

    A graph with a dangling edge or an unreachable node still writes, so it can be
    inspected. ``/version`` records the installed `nir`, not the version of any input
    file.
    """
    registry = _collect_primitives(graph)
    image = graph.to_dict()
    with h5py.File(str(path), "w") as handle:
        handle.create_dataset("version", data=str(nir.version), dtype=_STRING)
        handle.create_dataset("nirx", data=NIRX_VERSION, dtype=_STRING)
        if registry:
            group = handle.create_group("primitives")
            for name in sorted(registry):
                group.create_dataset(name, data=registry[name], dtype=_STRING)
        _write_group(
            handle.create_group("node"), image, compression, compression_opts
        )


def _collect_primitives(graph: nir.NIRGraph) -> dict[str, str]:
    """Every definition the graph references, keyed by name and deduplicated.

    Two different definitions with one name is an error.
    """
    registry: dict[str, str] = {}
    owners: dict[str, str] = {}
    for name, node in _walk(graph):
        if not isinstance(node, PrimitiveInstance):
            continue
        blob = encode(node.primitive)
        key = node.primitive.name
        if registry.setdefault(key, blob) != blob:
            raise NirxError(
                "primitive-collision",
                f"nodes {owners[key]!r} and {name!r} both define a primitive named "
                f"{key!r}, but their definitions differ. A registry name is an "
                f"identity: give one of them its own name with "
                f"primitive_name=",
            )
        owners.setdefault(key, name)
    return registry


def _walk(graph: nir.NIRGraph, prefix: str = "") -> list[tuple[str, nir.NIRNode]]:
    """Every node, subgraphs included, named as the user would address it."""
    found: list[tuple[str, nir.NIRNode]] = []
    for name, node in graph.nodes.items():
        qualified = f"{prefix}{name}"
        if isinstance(node, nir.NIRGraph):
            found.extend(_walk(node, f"{qualified}."))
        else:
            found.append((qualified, node))
    return found


def _write_group(
    group: h5py.Group,
    image: dict[str, Any],
    compression: str | int | None,
    compression_opts: Any,
) -> None:
    """Like the library's ``write_recursive``, with keys in sorted order.

    Sorting makes writing the same graph twice produce the same file.
    """
    for key in sorted(image):
        value = image[key]
        if value is None or (key == "metadata" and not value):
            continue
        if isinstance(value, str):
            group.create_dataset(key, data=value, dtype=_STRING)
        elif isinstance(value, dict):
            _write_group(
                group.create_group(str(key)), value, compression, compression_opts
            )
        elif isinstance(value, np.ndarray):
            group.create_dataset(
                key,
                data=value,
                dtype=value.dtype,
                compression=compression,
                compression_opts=compression_opts,
            )
        else:
            group.create_dataset(key, data=value)


# -- reading ---------------------------------------------------------------------------


def read_nirx(path: str | Path) -> NIRGraph:
    """Read a `.nirx` or a vanilla `.nir` file into an authoring graph.

    The inverse of `write_nirx`: nothing is flattened, desugared or validated beyond
    what the container requires.
    """
    try:
        with h5py.File(str(path), "r") as handle:
            nir_version = _text(handle["version"]) if "version" in handle else None
            nirx_version = _text(handle["nirx"]) if "nirx" in handle else None
            _check_nirx_version(nirx_version, Path(path).name)
            registry = _read_registry(handle)
            if "node" not in handle:
                raise NirxError(
                    "invalid-nirx",
                    f"{Path(path).name} has no /node group; it is not a NIR file",
                )
            image = _read_group(handle["node"])
    except OSError as error:
        raise NirxError(
            "invalid-nirx", f"cannot read {Path(path).name}: {error}"
        ) from error

    graph = _node_from_image(image, registry, "the graph")
    if not isinstance(graph, NIRGraph):
        raise NirxError(
            "invalid-nirx",
            f"{Path(path).name} holds a single "
            f"{image.get('type', 'unknown')} node rather than a graph",
        )
    graph.nir_version = nir_version
    graph.nirx_version = nirx_version
    return graph


def read_nirx_version(path: str | Path) -> str | None:
    """The `/nirx` dataset, or `None` for a vanilla file."""
    try:
        with h5py.File(str(path), "r") as handle:
            return _text(handle["nirx"]) if "nirx" in handle else None
    except OSError:
        return None


def _check_nirx_version(declared: str | None, filename: str) -> None:
    """Reject an unknown major, warn on an unknown minor, ignore absence."""
    if declared is None:
        return  # a vanilla .nir file
    ours = _semver(NIRX_VERSION)
    theirs = _semver(str(declared))
    if theirs[0] != ours[0]:
        raise NirxError(
            "nirx-version",
            f"{filename} declares nirx format {declared}, but this nirx writes and "
            f"reads {NIRX_VERSION}. A major version is a different container; install "
            f"a nirx that speaks {theirs[0]}.x",
        )
    if theirs[1:] > ours[1:]:
        emit(
            "nirx-version",
            f"{filename} declares nirx format {declared}, which is newer than this "
            f"nirx's {NIRX_VERSION}; anything it adds will be ignored",
        )


def _semver(text: str) -> tuple[int, ...]:
    """``"0.10"`` is newer than ``"0.9"``; comparing the strings would say otherwise."""
    parts: list[int] = []
    for piece in text.split("."):
        digits = "".join(c for c in piece if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts) or (0,)


def _read_registry(handle: h5py.File) -> dict[str, PrimitiveDef]:
    """Decode `/primitives` once per key, so nodes sharing a name share one AST."""
    if "primitives" not in handle:
        return {}
    registry: dict[str, PrimitiveDef] = {}
    for key, dataset in handle["primitives"].items():
        ast = decode(_text(dataset))
        if ast.name != key:
            raise NirxError(
                "invalid-nirx",
                f"/primitives/{key} holds a definition named {ast.name!r}. The "
                f"registry key is the primitive's identity, so the two must agree",
            )
        registry[key] = ast
    return registry


def _read_group(group: h5py.Group) -> dict[str, Any]:
    image: dict[str, Any] = {}
    for key, item in group.items():
        name = _text_value(key)
        if isinstance(item, h5py.Group):
            image[name] = _read_group(item)
        else:
            image[name] = _text_value(item[()])
    return image


def _node_from_image(
    image: dict[str, Any], registry: dict[str, PrimitiveDef], where: str
) -> nir.NIRNode:
    kind = image.get("type")
    if kind == "NIRGraph":
        return _graph_from_image(image, registry, where)
    if kind == NODE_TYPE:
        return _primitive_from_image(image, registry, where)
    if not isinstance(kind, str):
        raise NirxError("invalid-nirx", f"{where} has no node type")
    fields = dict(image)
    for missing in _OPTIONAL_FIELDS.get(kind, ()):
        fields.setdefault(missing, None)
    try:
        return nir.dict2NIRNode(fields)
    except (AssertionError, KeyError, TypeError, ValueError) as error:
        raise NirxError(
            "invalid-nirx", f"{where} is a {kind!r} nirx cannot build: {error}"
        ) from error


def _graph_from_image(
    image: dict[str, Any], registry: dict[str, PrimitiveDef], where: str
) -> NIRGraph:
    raw_nodes = image.get("nodes", {})
    if not isinstance(raw_nodes, dict):
        raise NirxError("invalid-nirx", f"{where} has no nodes group")
    nodes = {
        name: _node_from_image(entry, registry, f"node {name!r}")
        for name, entry in raw_nodes.items()
    }
    edges = [
        (_text_value(src), _text_value(dst)) for src, dst in image.get("edges", [])
    ]
    metadata = image.get("metadata", {})
    return NIRGraph(
        nodes=nodes,
        edges=edges,
        metadata=metadata if isinstance(metadata, dict) else {},
    )


def _primitive_from_image(
    image: dict[str, Any], registry: dict[str, PrimitiveDef], where: str
) -> PrimitiveInstance:
    key = image.get("primitive")
    if not isinstance(key, str):
        raise NirxError(
            "invalid-nirx", f"{where} is a custom node with no primitive reference"
        )
    if key not in registry:
        raise NirxError(
            "unknown-primitive",
            f"{where} references primitive {key!r}, which is not in /primitives. "
            f"The file holds {', '.join(sorted(registry)) or 'no definitions'}",
        )
    ast = registry[key]
    params = {
        name: _value(value)
        for name, value in image.items()
        if name not in RESERVED_NODE_FIELDS
    }
    declared = {decl.name for decl in ast.params}
    unknown = sorted(set(params) - declared)
    if unknown:
        raise NirxError(
            "invalid-nirx",
            f"{where} binds {', '.join(repr(n) for n in unknown)}, which "
            f"{key!r} does not declare",
        )
    missing = sorted(declared - set(params))
    if missing:
        raise NirxError(
            "invalid-nirx",
            f"{where} does not bind {', '.join(repr(n) for n in missing)}, declared by "
            f"{key!r}",
        )
    raw_init = image.get("init", {})
    init = {
        name: _value(value)
        for name, value in (raw_init.items() if isinstance(raw_init, dict) else ())
    }
    # `range/<name>` is a group `{lo, hi}`; each half may have its own shape.
    raw_range = image.get("range", {})
    node_range = {
        name: (_value(pair["lo"]), _value(pair["hi"]))
        for name, pair in (raw_range.items() if isinstance(raw_range, dict) else ())
    }
    metadata = image.get("metadata", {})
    return PrimitiveInstance(
        primitive=ast,
        params=params,
        shape=tuple(int(dim) for dim in np.atleast_1d(np.asarray(image["shape"]))),
        init=init,
        range=node_range,
        metadata=dict(metadata) if isinstance(metadata, dict) else {},
    )


def _value(raw: Any) -> ParamValue:
    """A stored value, back to what the user wrote.

    HDF5 returns ``tau=20.0`` as a 0-d array or a ``np.float64``; normalizing here lets
    a graph equal its round trip.
    """
    if isinstance(raw, np.generic):
        return raw.item()  # type: ignore[no-any-return]
    if isinstance(raw, np.ndarray):
        return raw.item() if raw.ndim == 0 else raw
    if isinstance(raw, bool | int | float):
        return raw
    raise NirxError(
        "invalid-nirx", f"a parameter value is a {type(raw).__name__}, not a number"
    )


def _text(dataset: Any) -> str:
    return str(_text_value(dataset[()]))


def _text_value(raw: Any) -> Any:
    return raw.decode("utf-8") if isinstance(raw, bytes) else raw
