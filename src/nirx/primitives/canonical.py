"""Canonical JSON: the serialized form of a primitive definition.

A ``.nirx`` file stores the definition as a serialized AST, not Python source, so
opening a file never runs code and two definitions can be compared as strings.

The format is NIRX's own, not RFC 8785, which requires ES6 number formatting that
Python does not produce. Python's ``repr`` is shortest-round-trip and stable, which is
the property needed.

- separators ``(",", ":")``, no whitespace
- object keys sorted by code point
- floats via ``repr``; non-finite values are rejected
- identifiers restricted to ASCII, so there are no Unicode normalization concerns
- UTF-8, no BOM, no trailing newline

Source spans are not serialized: canonical JSON is primitive identity, and two
identical neurons written at different lines must compare equal.
"""

from __future__ import annotations

import json
import re
from typing import Any

from nirx.diagnostics import NirxError
from nirx.primitives.expr import (
    ExprNode,
    InputDecl,
    OutputDecl,
    ParamDecl,
    Phases,
    PrimitiveDef,
    StateDecl,
)
from nirx.primitives.types import DType

__all__ = [
    "IDENTIFIER",
    "RESERVED_NODE_FIELDS",
    "SCHEMA",
    "decode",
    "encode",
    "to_object",
]

#: The primitive AST schema version. A reader rejects any version it does not know.
SCHEMA = 1

IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

#: Names a declaration may not take. A `.nirx` node group stores parameters as plain
#: datasets next to these keys, so a vanilla reader finds them where it expects. Checked
#: at class creation.
RESERVED_NODE_FIELDS = frozenset(
    {"init", "metadata", "primitive", "range", "shape", "type"}
)

#: Registry names may be dotted, so the library can namespace its primitives
#: (``nirx.alif``).
REGISTRY_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)*$")


def _identifier(name: str, what: str) -> str:
    if not IDENTIFIER.match(name):
        raise NirxError(
            "identifier",
            f"{what} {name!r} is not a valid identifier; names are ASCII "
            f"[A-Za-z_][A-Za-z0-9_]*",
        )
    return name


def _registry_name(name: str) -> str:
    if not REGISTRY_NAME.match(name):
        raise NirxError(
            "identifier",
            f"primitive name {name!r} is not valid; registry names are ASCII "
            f"identifiers, optionally dotted (for example nirx.alif)",
        )
    return name


def _range(entry: Any) -> tuple[float, float] | None:
    return None if entry is None else (entry[0], entry[1])


def to_object(ast: PrimitiveDef) -> dict[str, Any]:
    """The plain-data form, before serialization."""
    values: list[dict[str, Any]] = []
    for node in ast.values:
        entry: dict[str, Any] = {"op": node.op, "type": str(node.type)}
        if node.args:
            entry["args"] = list(node.args)
        if node.name is not None:
            entry["name"] = node.name
        if node.value is not None:
            entry["value"] = node.value
        if node.index is not None:
            entry["index"] = node.index
        values.append(entry)

    document: dict[str, Any] = {
        "schema": ast.schema,
        "name": _registry_name(ast.name),
        "kind": ast.kind,
        "state": [
            {
                "name": _identifier(decl.name, "state"),
                "dtype": str(decl.dtype),
                "init": decl.init,
                **({} if decl.range is None else {"range": list(decl.range)}),
            }
            for decl in ast.state
        ],
        "params": [
            {"name": _identifier(decl.name, "param"), "dtype": str(decl.dtype)}
            for decl in ast.params
        ],
        "ports": {
            "in": [
                {"name": _identifier(decl.name, "input port"), "dtype": str(decl.dtype)}
                for decl in ast.inputs
            ],
            "out": [
                {
                    "name": _identifier(decl.name, "output port"),
                    "dtype": str(decl.dtype),
                }
                for decl in ast.outputs
            ],
        },
        "values": values,
        "phases": {
            "pre_fire": list(ast.phases.pre_fire),
            "fire": list(ast.phases.fire),
            "post_fire": list(ast.phases.post_fire),
        },
        "state_next": dict(ast.state_next),
        "outputs": dict(ast.output_values),
    }
    if ast.fired is not None:
        document["fired"] = ast.fired
    return document


def encode(ast: PrimitiveDef) -> str:
    """Serialize to canonical JSON."""
    return json.dumps(
        to_object(ast),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def decode(text: str) -> PrimitiveDef:
    """Parse canonical JSON back to an AST.

    An unknown ``schema`` is rejected: there is no forward compatibility.
    """
    document = json.loads(text)
    schema = document.get("schema")
    if schema != SCHEMA:
        raise NirxError(
            "schema",
            f"primitive schema {schema!r} is not recognized; this nirx understands "
            f"schema {SCHEMA}. A primitive AST is executable semantics, so an unknown "
            f"schema is never guessed at",
        )

    kind = document["kind"]
    if kind not in ("spiking", "non_spiking"):
        raise NirxError("schema", f"unknown primitive kind {kind!r}")

    values = tuple(
        ExprNode(
            op=entry["op"],
            args=tuple(entry.get("args", ())),
            type=DType(entry["type"]),
            name=entry.get("name"),
            value=entry.get("value"),
            index=entry.get("index"),
        )
        for entry in document["values"]
    )
    phases = document["phases"]
    return PrimitiveDef(
        name=document["name"],
        kind=kind,
        state=tuple(
            StateDecl(
                entry["name"],
                DType(entry["dtype"]),
                entry["init"],
                _range(entry.get("range")),
            )
            for entry in document["state"]
        ),
        params=tuple(
            ParamDecl(entry["name"], DType(entry["dtype"]))
            for entry in document["params"]
        ),
        inputs=tuple(
            InputDecl(entry["name"], DType(entry["dtype"]))
            for entry in document["ports"]["in"]
        ),
        outputs=tuple(
            OutputDecl(entry["name"], DType(entry["dtype"]))
            for entry in document["ports"]["out"]
        ),
        values=values,
        phases=Phases(
            pre_fire=tuple(phases["pre_fire"]),
            fire=tuple(phases["fire"]),
            post_fire=tuple(phases["post_fire"]),
        ),
        state_next=dict(document["state_next"]),
        output_values=dict(document["outputs"]),
        fired=document.get("fired"),
        schema=schema,
    )
