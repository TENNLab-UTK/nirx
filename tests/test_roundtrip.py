"""The round-trip test: ``parse(print(ast)) == ast`` over the corpus.

It exercises the AST, lowering, canonical ordering and JSON canonicalization at once:
precedence, phase-partition and operand-sorting bugs all surface here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nirx.primitives import decode, encode, print_primitive
from nirx.primitives.dsl import Primitive
from tests.conftest import load_primitive


def test_print_then_parse_is_identity(
    corpus_primitive: type[Primitive], tmp_path: Path
) -> None:
    original = corpus_primitive.primitive
    reparsed = load_primitive(print_primitive(original), tmp_path)
    assert encode(reparsed) == encode(original)


def test_printing_is_stable_under_a_second_round_trip(
    corpus_primitive: type[Primitive], tmp_path: Path
) -> None:
    """Reprinting must give byte-identical source, not merely an equal AST."""
    once = print_primitive(corpus_primitive.primitive)
    twice = print_primitive(load_primitive(once, tmp_path))
    assert once == twice


def test_json_decode_round_trips(corpus_primitive: type[Primitive]) -> None:
    original = corpus_primitive.primitive
    assert encode(decode(encode(original))) == encode(original)


def test_decoded_ast_compares_equal(corpus_primitive: type[Primitive]) -> None:
    """Equality ignores spans, which decode cannot recover."""
    assert decode(encode(corpus_primitive.primitive)) == corpus_primitive.primitive


@pytest.mark.parametrize("index", range(2))
def test_lowering_is_deterministic(
    corpus_primitive: type[Primitive], tmp_path: Path, index: int
) -> None:
    """Re-lowering the same source twice yields identical bytes."""
    source = print_primitive(corpus_primitive.primitive)
    first = load_primitive(source, tmp_path)
    second = load_primitive(source, tmp_path)
    assert encode(first) == encode(second)
