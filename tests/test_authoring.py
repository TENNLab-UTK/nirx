"""The construction API: `ALIF(...)` and `nirx.NIRGraph(...)`.

Everything is checked at the call, so a malformed node fails at the user's line.
"""

from __future__ import annotations

import numpy as np
import pytest

import nirx
from nirx.authoring import PrimitiveInstance
from nirx.diagnostics import NirxError
from nirx.library import ALIF, IntegerLIF
from tests.corpus.primitives.latch_lif import LatchLIF

# -- identity is data, not a Python type -----------------------------------------------


def test_instantiating_a_primitive_does_not_return_that_class() -> None:
    """A primitive call returns a data node, so a reader needs no authoring code."""
    node = ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1)
    assert not isinstance(node, ALIF)
    assert isinstance(node, PrimitiveInstance)
    assert node.primitive is ALIF.primitive
    assert node.primitive_name == "nirx.alif"


def test_two_nodes_of_one_primitive_share_one_definition() -> None:
    """Nodes of one primitive share one `PrimitiveDef` object."""
    first = ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1)
    second = ALIF(tau=5.0, tau_a=50.0, v_th=np.full(4, 2.0), beta=0.9)
    assert first.primitive is second.primitive
    assert first.params != second.params


# -- shape -----------------------------------------------------------------------------


def test_shape_comes_from_an_array_parameter() -> None:
    node = ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(6), beta=0.1)
    assert node.shape == (6,)
    assert node.input_type == {"i": pytest.approx(np.array([6]))}


def test_an_all_scalar_node_must_declare_its_shape() -> None:
    """A scalar says what every neuron holds, never how many there are."""
    with pytest.raises(NirxError) as caught:
        IntegerLIF(leak_shift=3, v_th=64, v_reset=0)
    assert caught.value.code == "missing-shape"

    node = IntegerLIF(leak_shift=3, v_th=64, v_reset=0, shape=(16,))
    assert node.shape == (16,)


def test_arrays_that_disagree_are_an_error() -> None:
    with pytest.raises(NirxError) as caught:
        ALIF(tau=np.ones(3), tau_a=np.ones(4), v_th=1.0, beta=0.1)
    assert caught.value.code == "shape-mismatch"


def test_an_explicit_shape_must_match_the_arrays() -> None:
    with pytest.raises(NirxError) as caught:
        ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1, shape=(8,))
    assert caught.value.code == "shape-mismatch"


def test_a_multidimensional_shape_survives() -> None:
    """An `IF` downstream of a `Conv2d` is elementwise over `(C, H, W)`."""
    node = ALIF(tau=20.0, tau_a=200.0, v_th=np.ones((2, 3, 3)), beta=0.1)
    assert node.shape == (2, 3, 3)


# -- parameters ------------------------------------------------------------------------


def test_every_declared_parameter_must_be_bound() -> None:
    with pytest.raises(NirxError) as caught:
        ALIF(tau=20.0, v_th=np.ones(4))
    assert caught.value.code == "missing-param"
    assert "beta" in caught.value.message and "tau_a" in caught.value.message


def test_an_undeclared_parameter_is_refused() -> None:
    with pytest.raises(NirxError) as caught:
        ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1, v_leak=0.0)
    assert caught.value.code == "unknown-param"


def test_an_int_parameter_rejects_a_fractional_value() -> None:
    with pytest.raises(NirxError) as caught:
        IntegerLIF(leak_shift=3.5, v_th=64, v_reset=0, shape=(4,))
    assert caught.value.code == "type"


def test_an_int_parameter_keeps_its_type() -> None:
    """An `int` parameter must not silently become `float`."""
    node = IntegerLIF(leak_shift=3, v_th=np.full(4, 64.0), v_reset=0)
    assert isinstance(node.params["leak_shift"], int)
    assert np.asarray(node.params["v_th"]).dtype == np.int64


def test_values_are_normalized_to_python_scalars() -> None:
    """So a graph built in memory equals the same graph read from a file."""
    node = ALIF(
        tau=np.float64(20.0), tau_a=np.array(200.0), v_th=[1.0, 1.0], beta=0.1
    )
    assert type(node.params["tau"]) is float
    assert type(node.params["tau_a"]) is float
    assert isinstance(node.params["v_th"], np.ndarray)


# -- init overrides --------------------------------------------------------------------


def test_init_overrides_a_declared_state() -> None:
    node = ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1, init={"v": 0.5})
    assert node.init == {"v": 0.5}


def test_init_may_be_per_neuron() -> None:
    node = ALIF(
        tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1, init={"v": np.zeros(4)}
    )
    assert isinstance(node.init["v"], np.ndarray)


def test_init_must_name_state() -> None:
    with pytest.raises(NirxError) as caught:
        ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1, init={"tau": 1.0})
    assert caught.value.code == "unknown-param"


def test_an_init_array_may_supply_the_shape() -> None:
    """A per-neuron init array says how many neurons there are."""
    node = IntegerLIF(leak_shift=3, v_th=64, v_reset=0, init={"v": np.zeros(5)})
    assert node.shape == (5,)


# -- range overrides -------------------------------------------------------------------


def test_range_overrides_a_declared_state() -> None:
    node = ALIF(
        tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1, range={"v": (-1.0, 1.0)},
    )
    assert node.range == {"v": (-1.0, 1.0)}


def test_range_may_be_per_neuron() -> None:
    node = ALIF(
        tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1,
        range={"v": (-np.ones(4), np.ones(4))},
    )
    lo, hi = node.range["v"]
    assert isinstance(lo, np.ndarray) and isinstance(hi, np.ndarray)


def test_range_halves_may_independently_be_scalar_or_per_neuron() -> None:
    """A uniform lower bound with a per-neuron upper bound is valid."""
    node = ALIF(
        tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1,
        range={"v": (-1.0, np.linspace(0.5, 1.5, 4))},
    )
    lo, hi = node.range["v"]
    assert lo == -1.0
    assert np.array_equal(hi, np.linspace(0.5, 1.5, 4))


def test_range_must_name_state() -> None:
    with pytest.raises(NirxError) as caught:
        ALIF(
            tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1,
            range={"tau": (-1.0, 1.0)},
        )
    assert caught.value.code == "unknown-param"


def test_range_must_be_a_lo_hi_pair() -> None:
    with pytest.raises(NirxError) as caught:
        ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1, range={"v": -1.0})
    assert caught.value.code == "type"


def test_range_rejects_lo_greater_than_hi() -> None:
    with pytest.raises(NirxError) as caught:
        ALIF(
            tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1,
            range={"v": (1.0, -1.0)},
        )
    assert caught.value.code == "type"


def test_a_range_array_may_supply_the_shape() -> None:
    """A per-neuron range array says how many neurons there are, like `init`."""
    node = IntegerLIF(
        leak_shift=3, v_th=64, v_reset=0, range={"v": (-64, np.zeros(5))},
    )
    assert node.shape == (5,)


# -- ports -----------------------------------------------------------------------------


def test_a_two_port_primitive_declares_both_ports() -> None:
    """The `nir` library's type checking raises on this, so it is off."""
    node = LatchLIF(tau=20.0, v_th=np.ones(4))
    assert set(node.input_type) == {"input", "gate"}
    assert set(node.output_type) == {"output"}


# -- the graph -------------------------------------------------------------------------


def test_a_graph_accepts_custom_and_vanilla_nodes_together() -> None:
    graph = nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([4])}),
            "pop": ALIF(tau=20.0, tau_a=200.0, v_th=np.ones(4), beta=0.1),
            "vanilla": nirx.LIF(
                tau=np.full(4, 20.0),
                r=np.ones(4),
                v_leak=np.zeros(4),
                v_threshold=np.ones(4),
            ),
            "output": nirx.Output(output_type={"output": np.array([4])}),
        },
        edges=[("input", "pop"), ("pop", "vanilla"), ("vanilla", "output")],
    )
    assert set(graph.nodes) == {"input", "pop", "vanilla", "output"}
    assert graph.nir_version is None  # nothing was read, so nothing is declared


def test_passing_the_class_instead_of_a_node_is_caught() -> None:
    """Passing `ALIF` instead of `ALIF(...)` is caught."""
    with pytest.raises(NirxError) as caught:
        nirx.NIRGraph(nodes={"pop": ALIF}, edges=[])  # type: ignore[dict-item]
    assert caught.value.code == "type"
    assert "ALIF(...)" in caught.value.message


def test_an_edge_to_nowhere_is_caught_at_construction() -> None:
    with pytest.raises(NirxError) as caught:
        nirx.NIRGraph(
            nodes={"input": nirx.Input(input_type={"input": np.array([4])})},
            edges=[("input", "missing")],
        )
    assert caught.value.code == "dangling-edge"


def test_a_port_qualified_edge_resolves_against_the_node_it_names() -> None:
    graph = nirx.NIRGraph(
        nodes={
            "drive": nirx.Input(input_type={"input": np.array([4])}),
            "latch": LatchLIF(tau=20.0, v_th=np.ones(4)),
        },
        edges=[("drive", "latch:gate")],
    )
    assert graph.edges == [("drive", "latch:gate")]
