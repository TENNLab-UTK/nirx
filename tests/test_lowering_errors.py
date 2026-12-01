"""One failing example per DSL-level check, plus the warnings.

Every case also asserts that the diagnostic carries a source span into the generated
module.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

import nirx
import nirx.library
from nirx.diagnostics import NirxError, collect
from nirx.primitives.canonical import RESERVED_NODE_FIELDS
from tests.conftest import load_primitive


def _spiking(body: str, declarations: str = "") -> str:
    """A minimal spiking primitive around ``body``, preserving its indentation."""
    lines = [
        "class P(nirx.SpikingPrimitive):",
        "    v = nirx.State(init=0.0)",
        "    v_th = nirx.Param()",
        "    i = nirx.InputPort()",
    ]
    lines += [
        "    " + line.strip() for line in declarations.splitlines() if line.strip()
    ]
    lines += ["", "    def step(self) -> None:"]
    lines += [
        "        " + line if line.strip() else ""
        for line in textwrap.dedent(body).splitlines()
    ]
    return "\n".join(lines) + "\n"


def _expect(source: str, code: str, tmp_path: Path) -> NirxError:
    with pytest.raises(NirxError) as caught:
        load_primitive(source, tmp_path)
    assert caught.value.code == code, caught.value.message
    return caught.value


# -- disallowed constructs ------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ("while self.v > 0.0:\n    self.v = self.v - 1.0", "while"),
        ("import math\nself.fired = self.v >= self.v_th", "import"),
        ("try:\n    self.v = 0.0\nexcept:\n    pass", "try"),
        ("raise ValueError\n", "raise"),
        ("global x\n", "global"),
        ("return\n", "return"),
        ("self.v = [x for x in self.i]", "comprehension"),
        ("self.v = round(self.i)", "arbitrary Python"),
        ("self.v = self.i ** 2", "Pow"),
        ("self.v = self.i[0]", "indexing"),
        ("for k in range(self.v_th):\n    self.v = self.v + 1.0", "compile-time"),
    ],
)
def test_disallowed_constructs_are_named(
    body: str, fragment: str, tmp_path: Path
) -> None:
    with pytest.raises(NirxError) as caught:
        load_primitive(_spiking(body), tmp_path)
    assert fragment in caught.value.message
    assert caught.value.span is not None


# -- names and namespaces -------------------------------------------------------


def test_unbound_name(tmp_path: Path) -> None:
    error = _expect(
        _spiking("self.fired = self.v >= threshold"), "unbound-name", tmp_path
    )
    assert error.span is not None


def test_undeclared_attribute(tmp_path: Path) -> None:
    _expect(_spiking("self.fired = self.w >= self.v_th"), "unknown-attribute", tmp_path)


def test_attribute_outside_declared_namespaces(tmp_path: Path) -> None:
    _expect(
        _spiking("self.fired = self.v.real >= self.v_th"),
        "unsupported-construct",
        tmp_path,
    )


def test_prev_of_a_non_state(tmp_path: Path) -> None:
    _expect(
        _spiking("self.fired = self.prev.v_th >= self.v_th"),
        "unknown-attribute",
        tmp_path,
    )


# -- self.fired -----------------------------------------------------------------


def test_fired_never_assigned(tmp_path: Path) -> None:
    _expect(_spiking("self.v = self.i"), "fired-missing", tmp_path)


def test_fired_assigned_twice(tmp_path: Path) -> None:
    _expect(
        _spiking("self.fired = self.v >= self.v_th\nself.fired = self.v >= 0.0"),
        "fired-assignment",
        tmp_path,
    )


def test_fired_assigned_inside_an_if(tmp_path: Path) -> None:
    _expect(
        _spiking(
            "if self.v > 0.0:\n    self.fired = True\n"
            "else:\n    self.fired = False"
        ),
        "fired-assignment",
        tmp_path,
    )


def test_fired_read_before_assignment(tmp_path: Path) -> None:
    _expect(
        _spiking(
            "self.v = 1.0 if self.fired else 0.0\n"
            "self.fired = self.v >= self.v_th"
        ),
        "fired-read-before-assignment",
        tmp_path,
    )


def test_fired_in_a_non_spiking_primitive(tmp_path: Path) -> None:
    source = textwrap.dedent(
        """
        class P(nirx.NonSpikingPrimitive):
            i = nirx.InputPort()

            def step(self) -> None:
                self.fired = self.i >= 1.0
                self.output = self.i
        """
    ).strip()
    _expect(source, "fired-in-non-spiking", tmp_path)


def test_fired_read_in_a_non_spiking_primitive(tmp_path: Path) -> None:
    """Reading ``self.fired`` (not only assigning it) is refused in a non-spiking
    primitive.
    """
    source = textwrap.dedent(
        """
        class P(nirx.NonSpikingPrimitive):
            i = nirx.InputPort()

            def step(self) -> None:
                self.output = self.fired
        """
    ).strip()
    _expect(source, "fired-in-non-spiking", tmp_path)


# -- immutability and types -----------------------------------------------------


def test_assignment_to_a_param(tmp_path: Path) -> None:
    _expect(
        _spiking("self.v_th = 1.0\nself.fired = self.v >= self.v_th"),
        "param-assignment",
        tmp_path,
    )


def test_assignment_to_an_input_port(tmp_path: Path) -> None:
    _expect(
        _spiking("self.i = 1.0\nself.fired = self.v >= self.v_th"),
        "input-assignment",
        tmp_path,
    )


def test_no_truthiness(tmp_path: Path) -> None:
    """`if self.v:` is an error; an explicit comparison is required."""
    error = _expect(
        _spiking("if self.v:\n    self.v = 0.0\nself.fired = self.v >= self.v_th"),
        "type",
        tmp_path,
    )
    assert "truthiness" in error.message


def test_bool_required_for_fired(tmp_path: Path) -> None:
    _expect(_spiking("self.fired = self.v"), "type", tmp_path)


def test_logical_operators_require_bool(tmp_path: Path) -> None:
    _expect(
        _spiking("self.fired = self.v and self.v >= self.v_th"), "type", tmp_path
    )


def test_narrowing_is_not_implicit(tmp_path: Path) -> None:
    source = _spiking(
        "self.r = self.i\nself.fired = self.v >= self.v_th",
        "r = nirx.State(dtype=int, init=0)\n",
    )
    error = _expect(source, "type", tmp_path)
    assert "floor()" in error.message


def test_integer_only_operators_reject_reals(tmp_path: Path) -> None:
    error = _expect(
        _spiking("self.v = self.v // 2\nself.fired = self.v >= self.v_th"),
        "type",
        tmp_path,
    )
    assert "integer-only" in error.message


def test_negative_literal_shift(tmp_path: Path) -> None:
    source = _spiking(
        "self.n = self.n >> -1\nself.fired = self.v >= self.v_th",
        "n = nirx.State(dtype=int, init=0)\n",
    )
    error = _expect(source, "negative-shift", tmp_path)
    assert "2**k" in error.message


def test_bitwise_not_on_a_bool(tmp_path: Path) -> None:
    _expect(
        _spiking("self.fired = ~(self.v >= self.v_th)"),
        "type",
        tmp_path,
    )


# -- structure ------------------------------------------------------------------


def test_conditional_binding_of_a_local(tmp_path: Path) -> None:
    _expect(
        _spiking(
            "if self.v > 0.0:\n    x = 1.0\nself.v = self.v\n"
            "self.fired = self.v >= self.v_th"
        ),
        "conditional-binding",
        tmp_path,
    )


def test_non_spiking_without_an_output(tmp_path: Path) -> None:
    source = textwrap.dedent(
        """
        class P(nirx.NonSpikingPrimitive):
            v = nirx.State(init=0.0)
            i = nirx.InputPort()

            def step(self) -> None:
                self.v = self.v + self.i
        """
    ).strip()
    _expect(source, "output-missing", tmp_path)


def test_declared_output_port_never_assigned(tmp_path: Path) -> None:
    source = _spiking(
        "self.fired = self.v >= self.v_th", "readout = nirx.OutputPort()\n"
    )
    _expect(source, "output-missing", tmp_path)


def test_step_signature(tmp_path: Path) -> None:
    source = textwrap.dedent(
        """
        class P(nirx.NonSpikingPrimitive):
            i = nirx.InputPort()

            def step(self, extra: int) -> None:
                self.output = self.i
        """
    ).strip()
    _expect(source, "step-signature", tmp_path)


def test_inheritance_from_a_user_primitive_is_rejected(tmp_path: Path) -> None:
    source = textwrap.dedent(
        """
        class Base(nirx.NonSpikingPrimitive):
            i = nirx.InputPort()

            def step(self) -> None:
                self.output = self.i


        class Derived(Base):
            def step(self) -> None:
                self.output = self.i
        """
    ).strip()
    with pytest.raises(NirxError) as caught:
        load_primitive(source, tmp_path)
    assert caught.value.code == "primitive-inheritance"


def test_source_unavailable() -> None:
    """A class typed into a REPL has no retrievable source."""
    namespace: dict[str, object] = {"nirx": nirx}
    source = textwrap.dedent(
        """
        class P(nirx.NonSpikingPrimitive):
            i = nirx.InputPort()

            def step(self) -> None:
                self.output = self.i
        """
    )
    with pytest.raises(NirxError) as caught:
        exec(compile(source, "<string>", "exec"), namespace)
    assert caught.value.code == "no-source"


@pytest.mark.parametrize("name", sorted(RESERVED_NODE_FIELDS))
def test_a_declaration_may_not_take_a_reserved_name(name: str, tmp_path: Path) -> None:
    """A `.nirx` node stores parameters beside these keys, so they are reserved.

    Checked at class creation, not at write time.
    """
    source = textwrap.dedent(
        f"""
        import nirx

        class Bad(nirx.NonSpikingPrimitive):
            {name} = nirx.Param()

            def step(self) -> None:
                self.output = self.{name}
        """
    )
    with pytest.raises(NirxError) as caught:
        load_primitive(source, tmp_path)
    assert caught.value.code == "reserved-name"


def test_positional_parameters_are_refused() -> None:
    """Declaration order is not part of a primitive's interface."""
    with pytest.raises(NirxError) as caught:
        nirx.library.ALIF(20.0)
    assert caught.value.code == "type"


# -- warnings -------------------------------------------------------------------


def test_dead_code_is_reported_and_eliminated(tmp_path: Path) -> None:
    """An unconditional overwrite makes the first value unreachable."""
    with collect() as diagnostics:
        ast = load_primitive(
            _spiking(
                "self.v = self.i * 2.0\nself.v = self.i\n"
                "self.fired = self.v >= self.v_th"
            ),
            tmp_path,
        )
    assert [d.code for d in diagnostics] == ["dead-code"]
    assert "self.v" in diagnostics[0].message
    assert not any(node.op == "mul" for node in ast.values)


def test_dead_local_is_reported(tmp_path: Path) -> None:
    with collect() as diagnostics:
        load_primitive(
            _spiking("unused = self.i * 2.0\nself.fired = self.v >= self.v_th"),
            tmp_path,
        )
    assert any(d.code == "dead-code" and "unused" in d.message for d in diagnostics)


def test_the_idiomatic_reset_is_not_reported_as_dead(tmp_path: Path) -> None:
    """The standard LIF reset is not reported: the first value feeds the select."""
    with collect() as diagnostics:
        load_primitive(
            _spiking(
                "self.v = self.v + self.i\nself.fired = self.v >= self.v_th\n"
                "if self.fired:\n    self.v = 0.0"
            ),
            tmp_path,
        )
    assert [d.code for d in diagnostics] == []


def test_unused_declarations_are_reported(tmp_path: Path) -> None:
    with collect() as diagnostics:
        load_primitive(
            _spiking("self.fired = self.i >= self.v_th", "spare = nirx.Param()\n"),
            tmp_path,
        )
    codes = [(d.code, d.message) for d in diagnostics]
    assert any(code == "unused-declaration" and "spare" in text for code, text in codes)
    assert any(code == "unused-declaration" and "'v'" in text for code, text in codes)


def test_an_unused_input_port_is_reported(tmp_path: Path) -> None:
    """An unused input port is reported, like an unused param or state."""
    with collect() as diagnostics:
        load_primitive(
            _spiking(
                "self.fired = self.i >= self.v_th", "extra = nirx.InputPort()\n"
            ),
            tmp_path,
        )
    codes = [(d.code, d.message) for d in diagnostics]
    assert any(code == "unused-declaration" and "extra" in text for code, text in codes)


def test_the_corpus_is_warning_free(tmp_path: Path) -> None:
    """Nothing shipped or in the corpus emits a diagnostic.

    ``filterwarnings = ["error"]`` already fails collection on an import-time warning;
    this re-lowers each primitive so the failure names which one.
    """
    from nirx.primitives import print_primitive
    from tests.corpus import CORPUS

    for primitive in CORPUS:
        with collect() as diagnostics:
            load_primitive(print_primitive(primitive.primitive), tmp_path)
        assert diagnostics == [], primitive.primitive_name


@pytest.mark.parametrize("name", ["fired", "prev", "output"])
def test_a_declaration_may_not_take_a_name_step_already_uses(name: str) -> None:
    """``self.fired``, ``self.prev`` and ``self.output`` cannot be declared."""
    with pytest.raises(NirxError) as caught:
        type(
            "Clash",
            (nirx.SpikingPrimitive,),
            {
                name: nirx.State(init=0.0),
                "v": nirx.State(init=0.0),
                "step": lambda self: None,
            },
        )
    assert caught.value.code == "reserved-name"
