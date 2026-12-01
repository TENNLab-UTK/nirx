"""Semantic elaboration: built-in NIR neurons become primitives from a semantics set."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import nir
import numpy as np
import pytest

import nirx
from nirx.authoring import PrimitiveInstance
from nirx.diagnostics import NirxError, NirxErrors, NirxWarning
from nirx.semantics import NODE_TYPES, SEMANTICS
from tests.corpus.networks import custom_alif, lif_chain, mixed_net, nested, scnn


def _lif(n: int = 3, **metadata: object) -> nir.LIF:
    return nir.LIF(
        tau=np.full(n, 10.0),
        r=np.ones(n),
        v_leak=np.zeros(n),
        v_threshold=np.ones(n),
        metadata=dict(metadata),
    )


def _single(node: nir.NIRNode, n: int = 3) -> nir.NIRGraph:
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "lif": node,
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "lif"), ("lif", "output")],
        type_check=False,
    )


def test_a_vanilla_lif_becomes_the_sets_primitive() -> None:
    node = _lif()
    elaborated = nirx.elaborate(_single(node)).nodes["lif"]
    assert isinstance(elaborated, PrimitiveInstance)
    assert elaborated.primitive == SEMANTICS["nir"]["LIF"].primitive
    assert elaborated.shape == (3,)
    for field in dataclasses.fields(node):
        if field.name not in ("input_type", "output_type", "metadata"):
            assert np.array_equal(
                elaborated.params[field.name], getattr(node, field.name)
            )


def test_the_graph_wide_set_and_a_per_node_override_both_apply() -> None:
    graph = _single(_lif())
    assert nirx.elaborate(graph, "spyx").nodes["lif"].primitive.name == "spyx.lif"
    override = _single(_lif(**{"nirx.semantics": "spyx"}))
    assert nirx.elaborate(override, "nir").nodes["lif"].primitive.name == "spyx.lif"


def test_connectivity_and_custom_nodes_pass_through_unchanged() -> None:
    graph = mixed_net()
    elaborated = nirx.elaborate(graph)
    for name, node in graph.nodes.items():
        if type(node).__name__ in NODE_TYPES:
            assert isinstance(elaborated.nodes[name], PrimitiveInstance)
        else:
            assert elaborated.nodes[name] is node
    assert elaborated.edges == graph.edges


def test_every_neuron_is_a_primitive_afterwards_including_in_subgraphs() -> None:
    def neurons(graph: nir.NIRGraph) -> list[nir.NIRNode]:
        found = []
        for node in graph.nodes.values():
            if isinstance(node, nir.NIRGraph):
                found += neurons(node)
            elif type(node).__name__ in NODE_TYPES or isinstance(
                node, PrimitiveInstance
            ):
                found.append(node)
        return found

    for graph in (lif_chain(), nested(depth=2), scnn(), custom_alif()):
        found = neurons(nirx.elaborate(graph))
        assert found and all(isinstance(node, PrimitiveInstance) for node in found)


def test_missing_shapes_are_inferred_first() -> None:
    graph = scnn()
    elaborated = nirx.elaborate(graph)
    shapes = [
        n.shape for n in elaborated.nodes.values() if isinstance(n, PrimitiveInstance)
    ]
    assert shapes and all(len(shape) >= 1 for shape in shapes)


def test_an_unknown_set_is_refused() -> None:
    with pytest.raises(NirxError, match="unknown-semantics"):
        nirx.elaborate(_single(_lif()), "brian")
    with pytest.raises(NirxErrors, match="unknown-semantics"):
        nirx.elaborate(_single(_lif(**{"nirx.semantics": "brian"})))


def test_a_time_constant_in_seconds_warns() -> None:
    node = _lif()
    node.tau = np.full(3, 0.01)
    with pytest.warns(NirxWarning, match="unstable-discretization"):
        nirx.elaborate(_single(node))


def test_an_elaborated_graph_round_trips_through_a_file(tmp_path: Path) -> None:
    elaborated = nirx.elaborate(lif_chain())
    nirx.write(tmp_path / "net.nirx", elaborated)
    back = nirx.read(tmp_path / "net.nirx")
    assert back.nodes["lif"].primitive == elaborated.nodes["lif"].primitive
    # Elaborating again changes nothing: every neuron is already a primitive.
    again = nirx.elaborate(back)
    assert again.nodes["lif"].primitive == elaborated.nodes["lif"].primitive


def test_read_elaborates_only_when_asked(tmp_path: Path) -> None:
    nirx.write(tmp_path / "net.nirx", lif_chain())
    assert isinstance(nirx.read(tmp_path / "net.nirx").nodes["lif"], nir.LIF)
    read = nirx.read(tmp_path / "net.nirx", semantics="spyx")
    assert read.nodes["lif"].primitive.name == "spyx.lif"


class _SubtractiveLIF(nirx.SpikingPrimitive, primitive_name="test.subtractive_lif"):
    v = nirx.State(init=0.0)
    tau = nirx.Param()
    r = nirx.Param()
    v_leak = nirx.Param()
    v_threshold = nirx.Param()
    input = nirx.InputPort()

    def step(self) -> None:
        self.v = self.v + (1 / self.tau) * (self.v_leak - self.v + self.r * self.input)
        self.fired = self.v > self.v_threshold
        if self.fired:
            self.v = self.v - self.v_threshold


def test_a_registered_set_is_used_like_a_built_in_one() -> None:
    from nirx.library import IntegerLIF
    from nirx.semantics import register

    register("subtractive", {**SEMANTICS["nir"], "LIF": _SubtractiveLIF})
    register("mismatched", {**SEMANTICS["nir"], "LIF": IntegerLIF})
    try:
        node = nirx.elaborate(_single(_lif()), "subtractive").nodes["lif"]
        assert node.primitive == _SubtractiveLIF.primitive
        with pytest.raises(NirxErrors, match="semantics-mismatch"):
            nirx.elaborate(_single(_lif()), "mismatched")
        with pytest.raises(NirxError, match="duplicate-semantics"):
            register("subtractive", SEMANTICS["nir"])
        with pytest.raises(NirxError, match="incomplete-semantics-set"):
            register("partial", {"LIF": IntegerLIF})
    finally:
        SEMANTICS.pop("subtractive", None)
        SEMANTICS.pop("mismatched", None)
