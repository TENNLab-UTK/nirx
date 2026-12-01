"""Canonical JSON: byte stability, the encoding rules, and schema strictness."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from nirx.diagnostics import NirxError
from nirx.library import ALIF
from nirx.primitives import canonicalize, decode, encode
from nirx.primitives.canonical import SCHEMA, to_object
from nirx.primitives.dsl import Primitive
from tests.conftest import load_primitive

_SUBPROCESS = textwrap.dedent(
    """
    import json
    from nirx.primitives import encode
    from tests.corpus import CORPUS

    print(json.dumps({p.primitive_name: encode(p.primitive) for p in CORPUS}))
    """
)


def _encode_in_subprocess(hash_seed: str, root: Path) -> dict[str, str]:
    result = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env={"PYTHONHASHSEED": hash_seed, "PATH": "/usr/bin:/bin"},
    )
    return dict(json.loads(result.stdout))


def test_encoding_is_byte_stable_across_processes() -> None:
    """Byte-identical under different hash seeds.

    Hash-seed variation catches an accidental dependency on set or dict iteration order.
    """
    root = Path(__file__).resolve().parent.parent
    first = _encode_in_subprocess("0", root)
    second = _encode_in_subprocess("12345", root)
    third = _encode_in_subprocess("98765", root)
    assert first == second == third
    assert first, "the corpus must not be empty"


def test_encoding_has_no_whitespace_and_sorted_keys(
    corpus_primitive: type[Primitive],
) -> None:
    text = encode(corpus_primitive.primitive)
    # Every string is an identifier or op name, so any space comes from a separator.
    assert ": " not in text
    assert ", " not in text
    document = json.loads(text)
    assert list(document) == sorted(document)


def test_encoding_is_ascii(corpus_primitive: type[Primitive]) -> None:
    encode(corpus_primitive.primitive).encode("ascii")


def test_canonicalize_is_idempotent(corpus_primitive: type[Primitive]) -> None:
    once = canonicalize(corpus_primitive.primitive)
    assert encode(canonicalize(once)) == encode(once)


def test_signed_zero_is_normalized(tmp_path: Path) -> None:
    """`repr(-0.0)` differs from `repr(0.0)`, so -0.0 is normalized.

    Written through the DSL, since `-0.0` reaches the builder as a negated literal.
    """
    negative = load_primitive(
        "class P(nirx.NonSpikingPrimitive):\n"
        "    i = nirx.InputPort()\n\n"
        "    def step(self) -> None:\n"
        "        self.output = self.i + -0.0\n",
        tmp_path,
    )
    positive = load_primitive(
        "class P(nirx.NonSpikingPrimitive):\n"
        "    i = nirx.InputPort()\n\n"
        "    def step(self) -> None:\n"
        "        self.output = self.i + 0.0\n",
        tmp_path,
    )
    assert encode(negative) == encode(positive)
    assert "-0.0" not in encode(negative)


def test_spans_are_not_serialized(corpus_primitive: type[Primitive]) -> None:
    """The same neuron at different line numbers encodes the same."""
    assert corpus_primitive.primitive.spans, "spans should exist in memory"
    assert "line" not in encode(corpus_primitive.primitive)
    assert "file" not in to_object(corpus_primitive.primitive)


def test_unknown_schema_is_rejected(corpus_primitive: type[Primitive]) -> None:
    """An unknown schema is rejected, never guessed at."""
    document = to_object(corpus_primitive.primitive)
    document["schema"] = SCHEMA + 1
    with pytest.raises(NirxError, match="schema"):
        decode(json.dumps(document))


def test_non_finite_literals_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(NirxError, match="non-finite"):
        load_primitive(
            "class P(nirx.NonSpikingPrimitive):\n"
            "    i = nirx.InputPort()\n\n"
            "    def step(self) -> None:\n"
            "        self.output = self.i + 1e400\n",
            tmp_path,
        )


def test_dotted_registry_names_survive() -> None:
    """Dotted, namespaced registry names round-trip."""
    assert ALIF.primitive_name == "nirx.alif"
    assert json.loads(encode(ALIF.primitive))["name"] == "nirx.alif"
