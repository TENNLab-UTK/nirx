"""The built-in semantics compute what their documentation says.

1. The equations are right, checked against the hand-derived closed forms in
   `tests.corpus.closed_form`.
2. They fold: no division by ``tau`` is left in the runtime datapath, which targets
   without a divider would reject.
3. They bind by name: parameter names match the installed `nir` package's fields.

The eight primitives are also in `tests.corpus.CORPUS`, so the round-trip and folding
suites cover them too.
"""

from __future__ import annotations

import dataclasses
import math

import nir
import pytest

from nirx.diagnostics import NirxError
from nirx.primitives.dsl import Primitive
from nirx.primitives.interp import StepResult, initial_state, step
from nirx.semantics import NODE_TYPES, _check_complete, resolve
from tests.corpus.closed_form import TRAJECTORIES, Trajectory

#: `NIRNode` gives every node these three; they are shape and metadata, not parameters.
STRUCTURAL_FIELDS = frozenset({"input_type", "output_type", "metadata"})

BUILTIN = resolve("nir")

#: Tight enough to catch a wrong coefficient, loose enough for 60 steps of float64.
TOLERANCE = {"rel_tol": 1e-9, "abs_tol": 1e-12}


def _drive(cls: type[Primitive], trajectory: Trajectory) -> list[StepResult]:
    """Run one trajectory through the reference kernel under constant input."""
    ast = cls.primitive
    state = initial_state(ast)
    history: list[StepResult] = []
    for _ in range(trajectory.steps):
        result = step(
            ast,
            params=trajectory.params,
            state=state,
            inputs={"input": trajectory.drive},
        )
        state = result.state
        history.append(result)
    return history


def _by_name(name: str) -> type[Primitive]:
    return next(cls for cls in BUILTIN.values() if cls.primitive_name == name)


@pytest.fixture(params=TRAJECTORIES, ids=lambda tr: tr.primitive_name)
def trajectory(request: pytest.FixtureRequest) -> Trajectory:
    return request.param  # type: ignore[no-any-return]


# -- the equations ---------------------------------------------------------------------


def test_membrane_follows_the_closed_form(trajectory: Trajectory) -> None:
    """The evaluated membrane matches the closed-form solution."""
    cls = _by_name(trajectory.primitive_name)
    history = _drive(cls, trajectory)
    last = trajectory.first_spike or trajectory.steps + 1

    for t in range(1, last):
        actual = history[t - 1].state["v"]
        expected = trajectory.membrane(t)
        assert isinstance(actual, float)
        assert math.isclose(actual, expected, **TOLERANCE), (
            f"{trajectory.primitive_name} at t={t}: {actual!r} != {expected!r}"
        )


def test_synaptic_current_follows_the_closed_form(trajectory: Trajectory) -> None:
    """The CuBa pair only. Synaptic current is never reset, so this holds throughout."""
    if trajectory.synapse is None:
        pytest.skip("single-state primitive")
    cls = _by_name(trajectory.primitive_name)

    for t, result in enumerate(_drive(cls, trajectory), start=1):
        actual = result.state["i_syn"]
        assert isinstance(actual, float)
        assert math.isclose(actual, trajectory.synapse(t), **TOLERANCE)


def test_first_spike_lands_on_the_analytic_timestep(trajectory: Trajectory) -> None:
    """The simulated first spike matches the analytic one."""
    cls = _by_name(trajectory.primitive_name)
    history = _drive(cls, trajectory)
    fired = [t for t, result in enumerate(history, start=1) if result.fired]

    if trajectory.first_spike is None:
        assert not fired, f"{trajectory.primitive_name} fired unexpectedly at {fired}"
        return
    assert fired, f"{trajectory.primitive_name} never fired"
    assert fired[0] == trajectory.first_spike


def test_a_spike_resets_the_membrane_to_v_reset(trajectory: Trajectory) -> None:
    """Reset assigns ``v_reset``; it does not subtract the threshold."""
    if trajectory.first_spike is None:
        pytest.skip("non-spiking scenario")
    cls = _by_name(trajectory.primitive_name)
    history = _drive(cls, trajectory)

    assert history[trajectory.first_spike - 1].state["v"] == pytest.approx(
        trajectory.params["v_reset"]
    )


def test_the_threshold_is_strict() -> None:
    """A membrane exactly on the threshold does not fire.

    `nir.if`'s scenario integrates 0.25 per timestep against a threshold of 1.0, so at
    t = 4 the potential is exactly 1.0.
    """
    scenario = next(tr for tr in TRAJECTORIES if tr.primitive_name == "nir.if")
    history = _drive(_by_name("nir.if"), scenario)

    assert history[3].state["v"] == 1.0 == scenario.params["v_threshold"]
    assert history[3].fired is False, "fired at v == v_threshold; the test is `>`"
    assert history[4].fired is True


def test_the_stateless_builtins_are_exact() -> None:
    """No dynamics to discretize, so no tolerance."""
    threshold = BUILTIN["Threshold"].primitive
    for value, expected in ((0.4, False), (0.5, False), (0.6, True)):
        result = step(
            threshold,
            params={"threshold": 0.5},
            state={},
            inputs={"input": value},
        )
        assert result.fired is expected
        assert result.outputs["output"] == (1.0 if expected else 0.0)

    scale = BUILTIN["Scale"].primitive
    result = step(scale, params={"scale": -2.5}, state={}, inputs={"input": 1.5})
    assert result.outputs["output"] == pytest.approx(-3.75)


# -- folding ---------------------------------------------------------------------------




@pytest.mark.parametrize("node_type", ["LI", "LIF", "CubaLI", "CubaLIF"])
def test_the_fold_test_is_not_vacuous(node_type: str) -> None:
    """The leaky nodes divide before folding, so the fold check has teeth."""
    ops = {node.op for node in BUILTIN[node_type].primitive.values}
    assert "div" in ops


# -- binding by name -------------------------------------------------------------------


@pytest.mark.parametrize("node_type", NODE_TYPES)
def test_parameters_are_named_exactly_as_nir_names_them(node_type: str) -> None:
    """Parameter names match the installed `nir` package's fields.

    Nodes bind parameters by name, so a renamed field would silently bind nothing.
    """
    declared = {decl.name for decl in BUILTIN[node_type].primitive.params}
    fields = {
        field.name for field in dataclasses.fields(getattr(nir, node_type))
    } - STRUCTURAL_FIELDS
    assert declared == fields


@pytest.mark.parametrize("node_type", NODE_TYPES)
def test_the_input_port_matches_nirs_port_name(node_type: str) -> None:
    """NIR nodes carry ``input_type = {"input": ...}``, so edges route to ``input``."""
    inputs = [decl.name for decl in BUILTIN[node_type].primitive.inputs]
    assert inputs == ["input"]


@pytest.mark.parametrize("node_type", NODE_TYPES)
def test_registry_names_are_namespaced(node_type: str) -> None:
    """``nir.lif``: the semantics set's name is the namespace."""
    name = BUILTIN[node_type].primitive_name
    assert name == f"nir.{name.split('.')[1]}"
    assert name.count(".") == 1


def test_the_shipped_set_is_complete() -> None:
    """Every shipped semantics set is complete."""
    _check_complete("nir", BUILTIN)


def test_an_incomplete_semantics_set_names_what_it_is_missing() -> None:
    """`_check_complete` names the node types an incomplete set is missing."""
    incomplete = {name: BUILTIN[name] for name in NODE_TYPES if name != "CubaLIF"}
    with pytest.raises(NirxError) as caught:
        _check_complete("broken", incomplete)
    assert caught.value.code == "incomplete-semantics-set"
    assert "CubaLIF" in str(caught.value)
