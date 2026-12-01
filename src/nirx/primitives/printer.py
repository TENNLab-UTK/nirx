"""Render a stored definition back to DSL source.

The round trip ``parse(print(ast)) == ast``, compared as canonical JSON, tests the AST,
lowering and canonicalization together. Two rules keep it exact:

- Conditionals print as conditional expressions, never ``if`` blocks; regrouping the
  ``select`` nodes into blocks would be cosmetic and error-prone.
- Single-use values are inlined only within their own phase. Inlining a ``pre_fire``
  value into a ``post_fire`` use would move it to ``post_fire`` when lowered again.
"""

from __future__ import annotations

from collections import Counter

from nirx.primitives.expr import ExprNode, PrimitiveDef
from nirx.primitives.types import DType, python_from_dtype

__all__ = ["print_primitive"]

# (spelling, precedence). Higher binds tighter, following Python's precedence table.
_INFIX = {
    "or": ("or", 1),
    "and": ("and", 2),
    "bitor": ("|", 4),
    "xor": ("^", 5),
    "bitxor": ("^", 5),
    "bitand": ("&", 6),
    "shl": ("<<", 7),
    "shr": (">>", 7),
    "add": ("+", 8),
    "sub": ("-", 8),
    "mul": ("*", 9),
    "div": ("/", 9),
    "floordiv": ("//", 9),
    "mod": ("%", 9),
    "lt": ("<", 3),
    "le": ("<=", 3),
    "gt": (">", 3),
    "ge": (">=", 3),
    "eq": ("==", 3),
    "ne": ("!=", 3),
}
_PREFIX = {"neg": ("-", 10), "not": ("not ", 2), "bitnot": ("~", 10)}
_CALLS = {
    "exp", "log", "tanh", "sigmoid", "clamp",
    "min", "max", "abs", "floor", "ceil",
}

_ATOM = 12
_TERNARY = 0


class _Printer:
    def __init__(self, ast: PrimitiveDef) -> None:
        self.ast = ast
        self.phase_of = {
            value_id: phase for phase, ids in (
                ("pre_fire", ast.phases.pre_fire),
                ("fire", ast.phases.fire),
                ("post_fire", ast.phases.post_fire),
            )
            for value_id in ids
        }
        self.names: dict[int, str] = {}
        self.uses = self._count_uses()

    def _count_uses(self) -> Counter[int]:
        """How many times each value is consumed, counting result maps as uses."""
        uses: Counter[int] = Counter()
        for node in self.ast.values:
            for arg in node.args:
                uses[arg] += 1
        for value_id in self.ast.state_next.values():
            uses[value_id] += 1
        for value_id in self.ast.output_values.values():
            uses[value_id] += 1
        if self.ast.fired is not None:
            uses[self.ast.fired] += 1
        return uses

    # -- naming ------------------------------------------------------------------

    def _inlineable(self, value_id: int) -> bool:
        node = self.ast.values[value_id]
        if value_id == self.ast.fired:
            return False  # spelled `self.fired` at its uses
        if self.phase_of.get(value_id) == "fire":
            # The fire phase is inlined into `self.fired`, shared values included: a
            # `_tN = ...` line before it would land in pre_fire. Hash-consing merges
            # the duplicated text again on parse.
            return True
        if node.op == "rng":
            # Draws are numbered by order of creation; naming each one keeps that
            # order across a round trip.
            return False
        if node.op in ("const", "param", "state_in", "input"):
            return True
        if self.uses[value_id] != 1:
            return False
        return not self._crosses_phase(value_id)

    def _crosses_phase(self, value_id: int) -> bool:
        phase = self.phase_of.get(value_id, "pre_fire")
        consumers = [
            other
            for other, node in enumerate(self.ast.values)
            if value_id in node.args
        ]
        for consumer in consumers:
            if self.phase_of.get(consumer, "pre_fire") != phase:
                return True
        # A value consumed only by a result map is emitted at the end, which is
        # post_fire territory; naming it keeps it where it was defined.
        return not consumers and phase != "post_fire"

    # -- expression rendering ----------------------------------------------------

    def _render(self, value_id: int, parent_precedence: int = 0) -> str:
        if value_id in self.names:
            return self.names[value_id]
        if value_id == self.ast.fired:
            return "self.fired"
        return self._render_definition(value_id, parent_precedence)

    def _render_definition(self, value_id: int, parent_precedence: int = 0) -> str:
        """Render a value's expression, ignoring any name that stands for it.

        Used for defining lines, so ``self.fired = ...`` does not print as
        ``self.fired = self.fired``.
        """
        node = self.ast.values[value_id]
        text, precedence = self._render_node(node, value_id)
        if precedence < parent_precedence:
            return f"({text})"
        return text

    def _render_node(self, node: ExprNode, value_id: int) -> tuple[str, int]:
        match node.op:
            case "const":
                return self._literal(node), _ATOM
            case "param" | "input":
                return f"self.{node.name}", _ATOM
            case "state_in":
                return f"self.prev.{node.name}", _ATOM
            case "rng":
                return "uniform()", _ATOM
            case "select":
                condition, taken, untaken = node.args
                return (
                    f"{self._render(taken, _TERNARY + 1)} if "
                    f"{self._render(condition, _TERNARY + 1)} else "
                    f"{self._render(untaken, _TERNARY)}",
                    _TERNARY,
                )
        if node.op in _PREFIX:
            spelling, precedence = _PREFIX[node.op]
            return f"{spelling}{self._render(node.args[0], precedence)}", precedence
        if node.op in _INFIX:
            spelling, precedence = _INFIX[node.op]
            left = self._render(node.args[0], precedence)
            # Left-associative: the right operand needs one more to stay parenthesized.
            right = self._render(node.args[1], precedence + 1)
            return f"{left} {spelling} {right}", precedence
        if node.op in _CALLS:
            arguments = ", ".join(self._render(arg) for arg in node.args)
            return f"{node.op}({arguments})", _ATOM
        raise AssertionError(f"no surface syntax for {node.op}")  # pragma: no cover

    def _literal(self, node: ExprNode) -> str:
        if node.type is DType.BOOL:
            return "True" if node.value else "False"
        if node.type is DType.REAL:
            return repr(float(node.value or 0.0))
        return repr(int(node.value or 0))

    # -- statements --------------------------------------------------------------

    def render(self) -> str:
        spiking = self.ast.kind == "spiking"
        base = "SpikingPrimitive" if spiking else "NonSpikingPrimitive"
        lines = [
            f"class {_class_name(self.ast.name)}(nirx.{base}, "
            f"primitive_name={self.ast.name!r}):"
        ]
        lines.extend(self._declarations())
        lines.append("")
        lines.append("    def step(self) -> None:")
        body = self._body()
        lines.extend(body or ["        pass"])
        return "\n".join(lines) + "\n"

    def _declarations(self) -> list[str]:
        lines = []
        for decl in self.ast.state:
            arguments = [f"dtype={python_from_dtype(decl.dtype).__name__}"]
            arguments.append(f"init={_scalar(decl.init, decl.dtype)}")
            if decl.range is not None:
                arguments.append(f"range=({decl.range[0]!r}, {decl.range[1]!r})")
            lines.append(f"    {decl.name} = nirx.State({', '.join(arguments)})")
        for param in self.ast.params:
            kind = python_from_dtype(param.dtype).__name__
            lines.append(f"    {param.name} = nirx.Param(dtype={kind})")
        for source in self.ast.inputs:
            kind = python_from_dtype(source.dtype).__name__
            lines.append(f"    {source.name} = nirx.InputPort(dtype={kind})")
        for sink in self.ast.outputs:
            if sink.name != "output":
                lines.append(f"    {sink.name} = nirx.OutputPort()")
        return lines

    def _body(self) -> list[str]:
        lines: list[str] = []
        emitted: set[int] = set()

        for phase in ("pre_fire", "fire", "post_fire"):
            ids = getattr(self.ast.phases, phase)
            for value_id in ids:
                if self._inlineable(value_id) or value_id in emitted:
                    continue
                if value_id == self.ast.fired:
                    continue
                name = f"_t{len(self.names)}"
                lines.append(f"        {name} = {self._render_definition(value_id)}")
                self.names[value_id] = name
                emitted.add(value_id)
            if phase == "fire" and self.ast.fired is not None:
                rendered = self._render_definition(self.ast.fired)
                lines.append(f"        self.fired = {rendered}")

        for name, value_id in self.ast.output_values.items():
            lines.append(f"        self.{name} = {self._render(value_id)}")
        for name, value_id in self.ast.state_next.items():
            lines.append(f"        self.{name} = {self._render(value_id)}")
        return lines


def _scalar(value: bool | int | float, dtype: DType) -> str:
    if dtype is DType.BOOL:
        return "True" if value else "False"
    if dtype is DType.REAL:
        return repr(float(value))
    return repr(int(value))


def _class_name(registry_name: str) -> str:
    """A syntactically valid class name for a possibly-dotted registry name."""
    parts = [part for part in registry_name.replace(".", "_").split("_") if part]
    if not parts:  # pragma: no cover
        return "Primitive_"
    head = parts[0]
    name = head if head[0].isupper() else head[0].upper() + head[1:]
    return name + "".join("_" + part for part in parts[1:])


def print_primitive(ast: PrimitiveDef) -> str:
    """Render ``ast`` as a primitive class definition."""
    return _Printer(ast).render()
