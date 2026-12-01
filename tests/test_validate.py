"""File-level validation: names, edges, ports and `nirx.*` metadata."""

from __future__ import annotations

import nir
import numpy as np
import pytest

import nirx
from nirx.diagnostics import NirxErrors
from tests.corpus.networks import NETWORKS, ambiguous_subgraph


def _graph(nodes: dict[str, nir.NIRNode], edges: list[tuple[str, str]]) -> nir.NIRGraph:
    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


def _io(n: int = 2, **metadata: object) -> dict[str, nir.NIRNode]:
    return {
        "input": nir.Input(
            input_type={"input": np.array([n])}, metadata=dict(metadata)
        ),
        "output": nir.Output(output_type={"output": np.array([n])}),
    }


@pytest.mark.parametrize("name", sorted(NETWORKS))
def test_every_corpus_network_is_valid(name: str) -> None:
    nirx.validate(NETWORKS[name]())


def test_every_problem_is_reported_at_once() -> None:
    graph = _graph(
        {**_io(), "a:b": nir.Scale(scale=np.ones(2))},
        [
            ("input", "a:b"),
            ("input", "ghost"),
            ("input", "output"),
            ("input", "output"),
        ],
    )
    with pytest.raises(NirxErrors) as caught:
        nirx.validate(graph)
    codes = {d.code for d in caught.value.diagnostics}
    assert {"reserved-character", "dangling-edge", "duplicate-edge"} <= codes


def test_an_unnamed_port_on_a_multi_port_subgraph_is_ambiguous() -> None:
    with pytest.raises(NirxErrors, match="ambiguous-port"):
        nirx.validate(ambiguous_subgraph())


@pytest.mark.parametrize(
    ("metadata", "code"),
    [
        ({"nirx.sematics": "nir"}, "unknown-metadata"),
        ({"nirx.dtype": "float16"}, "type"),
        ({"nirx.range": [0.0, 1.0, 2.0]}, "type"),
        ({"nirx.semantics": "brian"}, "unknown-semantics"),
    ],
)
def test_malformed_nirx_metadata_is_refused(
    metadata: dict[str, object], code: str
) -> None:
    graph = _graph(_io(**metadata), [("input", "output")])
    with pytest.raises(NirxErrors, match=code):
        nirx.validate(graph)


def test_well_formed_and_foreign_metadata_pass() -> None:
    metadata = {"nirx.dtype": "int", "nirx.range": [0, 1], "snntorch.beta": 0.9}
    nirx.validate(_graph(_io(**metadata), [("input", "output")]))
