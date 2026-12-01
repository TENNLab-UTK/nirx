"""The DSL lowering pass: a Python ``step()`` body becomes a primitive AST.

The source AST is read rather than traced with operator overloading, because tracing
cannot capture ``if`` on a symbolic value (Python calls ``__bool__`` and picks one
arm). So ``if``/``elif``/``else``, ``and``/``or`` and chained comparisons all work, and
error line numbers are exact.

Statements execute in order and reads see the most recent write. Once each read is
bound to a value id, statement order is replaced by data dependencies.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nirx.diagnostics import NirxError, Span, emit
from nirx.primitives.canonical import RESERVED_NODE_FIELDS
from nirx.primitives.expr import (
    Builder,
    ExprNode,
    InputDecl,
    OutputDecl,
    ParamDecl,
    Phases,
    PrimitiveDef,
    StateDecl,
    canonicalize,
)
from nirx.primitives.types import DType

if TYPE_CHECKING:
    from nirx.primitives.dsl import Primitive

__all__ = ["lower_class"]

# Ops reachable through a call, and how many arguments each takes.
_FUNCTIONS = {
    "exp": 1,
    "log": 1,
    "tanh": 1,
    "sigmoid": 1,
    "clamp": 3,
    "min": 2,
    "max": 2,
    "abs": 1,
    "floor": 1,
    "ceil": 1,
    "uniform": 0,
}

_BINOPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.FloorDiv: "floordiv",
    ast.Mod: "mod",
    ast.LShift: "shl",
    ast.RShift: "shr",
    ast.BitAnd: "bitand",
    ast.BitOr: "bitor",
    ast.BitXor: "bitxor",
}

# `&`/`|`/`^` on two bools mean the logical operation. One canonical spelling per op
# keeps `bitnot` (two's complement) from being confused with logical `not`.
_BOOL_FORM = {"bitand": "and", "bitor": "or", "bitxor": "xor"}

_COMPARES = {
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
    ast.Eq: "eq",
    ast.NotEq: "ne",
}

_REJECTED = {
    ast.While: "while",
    ast.Return: "return",
    ast.Import: "import",
    ast.ImportFrom: "import",
    ast.Try: "try",
    ast.Raise: "raise",
    ast.With: "with",
    ast.Global: "global",
    ast.Nonlocal: "nonlocal",
    ast.Assert: "assert",
    ast.Delete: "del",
    ast.Break: "break",
    ast.Continue: "continue",
    ast.FunctionDef: "a nested function definition",
    ast.ClassDef: "a nested class definition",
    ast.Match: "match",
    ast.Lambda: "lambda",
    ast.ListComp: "a comprehension",
    ast.SetComp: "a comprehension",
    ast.DictComp: "a comprehension",
    ast.GeneratorExp: "a generator expression",
    ast.Await: "await",
    ast.Yield: "yield",
    ast.Subscript: "indexing",
    ast.Starred: "unpacking",
    ast.JoinedStr: "an f-string",
}


#: Attributes of ``self`` that `step()` already gives a meaning, so a declaration may
#: not take the name.
_DSL_NAMES = {
    "fired": "the spike condition of a spiking primitive",
    "prev": "the previous timestep's values",
    "output": "the default output of a primitive",
}


@dataclass
class _Scope:
    """The three mutable environments, snapshotted and merged around an ``if``."""

    locals: dict[str, int]
    state: dict[str, int]
    outputs: dict[str, int]

    def copy(self) -> _Scope:
        return _Scope(dict(self.locals), dict(self.state), dict(self.outputs))


class _Lowerer:
    def __init__(self, cls: type[Primitive]) -> None:
        from nirx.primitives.dsl import (
            InputPort,
            OutputPort,
            Param,
            State,
            declarations,
        )

        self.cls = cls
        self.spiking = cls.kind == "spiking"
        self.builder = Builder()

        self.states: dict[str, State] = {}
        self.params: dict[str, Param] = {}
        self.inputs: dict[str, InputPort] = {}
        self.output_ports: dict[str, OutputPort] = {}
        for decl in declarations(cls):
            if decl.name in self._all_names():
                raise NirxError(
                    "duplicate-declaration",
                    f"{decl.name!r} is declared more than once in {cls.__name__}",
                )
            if decl.name in RESERVED_NODE_FIELDS:
                raise NirxError(
                    "reserved-name",
                    f"{decl.name!r} cannot be declared in {cls.__name__}: a .nirx node "
                    f"spells its parameters as datasets alongside "
                    f"{', '.join(sorted(RESERVED_NODE_FIELDS))}, so those names are "
                    f"reserved. Rename it",
                )
            if decl.name in _DSL_NAMES:
                raise NirxError(
                    "reserved-name",
                    f"{decl.name!r} cannot be declared in {cls.__name__}: "
                    f"self.{decl.name} already has a meaning in step() "
                    f"({_DSL_NAMES[decl.name]}). Rename it",
                )
            if isinstance(decl, State):
                self.states[decl.name] = decl
            elif isinstance(decl, Param):
                self.params[decl.name] = decl
            elif isinstance(decl, InputPort):
                self.inputs[decl.name] = decl
            elif isinstance(decl, OutputPort):
                self.output_ports[decl.name] = decl

        self.scope = _Scope({}, {}, {})
        self.static_ints: dict[str, int] = {}
        self.fired: int | None = None
        self.fired_count = 0
        self.depth = 0
        self.fire_start = 0
        self.fire_end = 0
        self.bindings: list[tuple[str, int, Span | None]] = []
        self.read_declarations: set[str] = set()

        self.filename, self.line_offset, self.col_offset, self.tree = _parse(cls)

    def _all_names(self) -> set[str]:
        return (
            set(self.states)
            | set(self.params)
            | set(self.inputs)
            | set(self.output_ports)
        )

    # -- entry point -------------------------------------------------------------

    def run(self) -> PrimitiveDef:
        for statement in self.tree.body:
            self._statement(statement)

        if self.spiking and self.fired_count == 0:
            raise NirxError(
                "fired-missing",
                f"{self.cls.__name__} is a SpikingPrimitive but never assigns "
                f"self.fired. Assign it exactly once, at statement top level",
            )

        # A state never assigned commits the value it started with.
        state_next = {
            name: self._current_state(name) for name in self.states
        }
        outputs = self._finish_outputs()
        self._warn_unused()
        return self._assemble(state_next, outputs)

    def _current_state(self, name: str, scope: _Scope | None = None) -> int:
        """The state's current SSA value, materializing its register read on demand.

        Value id 0 is a legitimate id, so this must never be written as ``x or y``.
        """
        source = self.scope if scope is None else scope
        existing = source.state.get(name)
        if existing is not None:
            return existing
        return self.builder.state_in(name, self.states[name].dtype)

    def _finish_outputs(self) -> dict[str, int]:
        outputs = dict(self.scope.outputs)
        if "output" not in outputs:
            if self.spiking:
                # An unassigned output on a spiking primitive is a binary
                # spike. Materialized here so downstream sees no special case.
                assert self.fired is not None
                outputs["output"] = self.builder.op(
                    "select",
                    self.fired,
                    self.builder.const(1.0),
                    self.builder.const(0.0),
                )
            else:
                raise NirxError(
                    "output-missing",
                    f"{self.cls.__name__} never assigns self.output. A non-spiking "
                    f"primitive has no default output",
                )
        for name in self.output_ports:
            if name not in outputs:
                raise NirxError(
                    "output-missing",
                    f"output port {name!r} is declared but never assigned in step()",
                )
        return outputs

    def _warn_unused(self) -> None:
        for name in self.params:
            if name not in self.read_declarations:
                emit(
                    "unused-declaration",
                    f"parameter {name!r} of {self.cls.__name__} is never used",
                )
        for name in self.inputs:
            if name not in self.read_declarations:
                emit(
                    "unused-declaration",
                    f"input port {name!r} of {self.cls.__name__} is never read",
                )
        for name in self.states:
            if name not in self.read_declarations:
                emit(
                    "unused-declaration",
                    f"state {name!r} of {self.cls.__name__} is never read",
                )

    # -- statements --------------------------------------------------------------

    def _statement(self, node: ast.stmt) -> None:
        match node:
            case ast.Assign():
                self._assign(node)
            case ast.AugAssign():
                self._aug_assign(node)
            case ast.If():
                self._if(node)
            case ast.For():
                self._for(node)
            case ast.Pass():
                pass
            case ast.Expr(value=ast.Constant(value=str())):
                pass  # a docstring
            case ast.AnnAssign():
                raise self._error(
                    "unsupported-construct",
                    "annotated assignment is not part of the DSL",
                    node,
                )
            case _:
                name = _REJECTED.get(type(node))
                raise self._error(
                    "unsupported-construct",
                    f"{name or type(node).__name__} is not part of the DSL"
                    if name
                    else f"{type(node).__name__} is not part of the DSL",
                    node,
                )

    def _assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            raise self._error(
                "unsupported-construct", "chained assignment is not part of the DSL",
                node
            )
        target = node.targets[0]

        if isinstance(target, ast.Tuple):
            if not isinstance(node.value, ast.Tuple) or len(node.value.elts) != len(
                target.elts
            ):
                raise self._error(
                    "tuple-assignment",
                    "tuple assignment needs a tuple of the same length on the right",
                    node,
                )
            # Parallel: every right-hand side is evaluated before anything is bound, so
            # `self.v, self.r = self.r, self.v` swaps.
            values = [self._expr(element) for element in node.value.elts]
            for element, value in zip(target.elts, values, strict=True):
                self._bind(element, value, node)
            return

        if self._is_fired_target(target):
            self._assign_fired(node)
            return
        self._bind(target, self._expr(node.value), node)

    def _aug_assign(self, node: ast.AugAssign) -> None:
        # `self.v += x` is `self.v = self.v + x`.
        op_name = _BINOPS.get(type(node.op))
        if op_name is None:
            raise self._error(
                "unsupported-construct",
                f"{type(node.op).__name__} is not part of the DSL",
                node,
            )
        if self._is_fired_target(node.target):
            raise self._error(
                "fired-assignment", "self.fired must be assigned with `=`", node
            )
        current = self._expr(_as_load(node.target))
        value = self._binary(op_name, current, self._expr(node.value), node)
        self._bind(node.target, value, node)

    def _is_fired_target(self, target: ast.expr) -> bool:
        return (
            isinstance(target, ast.Attribute)
            and target.attr == "fired"
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        )

    def _assign_fired(self, node: ast.Assign) -> None:
        if not self.spiking:
            raise self._error(
                "fired-in-non-spiking",
                "self.fired is not available in a NonSpikingPrimitive",
                node,
            )
        if self.depth > 0:
            raise self._error(
                "fired-assignment",
                "self.fired must be assigned at statement top level, never inside an "
                "if — the phase split depends on it",
                node,
            )
        self.fired_count += 1
        if self.fired_count > 1:
            raise self._error(
                "fired-assignment", "self.fired is assigned more than once", node
            )
        self.fire_start = len(self.builder.nodes)
        value = self._expr(node.value)
        if self.builder.type_of(value) is not DType.BOOL:
            raise self._error(
                "type",
                f"self.fired must be bool, got {self.builder.type_of(value)}",
                node,
            )
        self.fire_end = len(self.builder.nodes)
        self.fired = value
        self.bindings.append(("self.fired", value, self._span(node)))

    def _bind(self, target: ast.expr, value: int, node: ast.stmt) -> None:
        if isinstance(target, ast.Name):
            self.scope.locals[target.id] = value
            self.static_ints.pop(target.id, None)
            self.bindings.append((target.id, value, self._span(node)))
            return

        if not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            raise self._error(
                "unsupported-construct",
                "assignment targets are locals, self.<state>, self.<output>, or "
                "self.fired",
                node,
            )

        name = target.attr
        if name in self.states:
            coerced = self.builder.coerce(
                value, self.states[name].dtype, self._span(node)
            )
            self.scope.state[name] = coerced
            self.bindings.append((f"self.{name}", coerced, self._span(node)))
            return
        if name == "output" or name in self.output_ports:
            self.scope.outputs[name] = value
            self.bindings.append((f"self.{name}", value, self._span(node)))
            return
        if name in self.params:
            raise self._error(
                "param-assignment",
                f"{name!r} is a Param and is a compile-time constant; parameters are "
                f"immutable",
                node,
            )
        if name in self.inputs:
            raise self._error(
                "input-assignment", f"{name!r} is an input port and cannot be assigned",
                node
            )
        if name == "fired":
            raise self._error(
                "fired-assignment", "self.fired must be assigned with `=`", node
            )
        raise self._error(
            "unknown-attribute",
            f"self.{name} is not declared. Declare it as State, or assign a plain "
            f"local for an intermediate value",
            node,
        )

    def _if(self, node: ast.If) -> None:
        condition = self._expr(node.test)
        if self.builder.type_of(condition) is not DType.BOOL:
            raise self._error(
                "type",
                f"an if condition must be bool, got {self.builder.type_of(condition)}. "
                f"There is no truthiness in the DSL — write an explicit comparison",
                node,
            )

        base = self.scope.copy()
        self.depth += 1
        for statement in node.body:
            self._statement(statement)
        taken = self.scope
        self.scope = base.copy()
        for statement in node.orelse:
            self._statement(statement)
        untaken = self.scope
        self.depth -= 1

        # `if` is predication, not control flow: both arms lower to a select. An `if`
        # with no `else` is well-defined because an unassigned variable keeps its value.
        self.scope = self._merge(condition, base, taken, untaken, node)

    def _merge(
        self,
        condition: int,
        base: _Scope,
        taken: _Scope,
        untaken: _Scope,
        node: ast.If,
    ) -> _Scope:
        merged = _Scope({}, {}, {})

        for name in set(taken.locals) | set(untaken.locals):
            if name not in taken.locals or name not in untaken.locals:
                raise self._error(
                    "conditional-binding",
                    f"local {name!r} is assigned on only one branch, so it has no "
                    f"value on the other. Assign it on both, or before the if",
                    node,
                )
            merged.locals[name] = self._select(
                condition, taken.locals[name], untaken.locals[name], node
            )

        for name in set(taken.state) | set(untaken.state):
            fallback = self._current_state(name, base)
            merged.state[name] = self._select(
                condition,
                taken.state.get(name, fallback),
                untaken.state.get(name, fallback),
                node,
            )
            # A select's result must still fit the register it commits to.
            merged.state[name] = self.builder.coerce(
                merged.state[name], self.states[name].dtype, self._span(node)
            )
        for name, value in base.state.items():
            merged.state.setdefault(name, value)

        for name in set(taken.outputs) | set(untaken.outputs):
            if name not in taken.outputs or name not in untaken.outputs:
                prior = base.outputs.get(name)
                if prior is None:
                    raise self._error(
                        "conditional-binding",
                        f"output {name!r} is assigned on only one branch. An output "
                        f"must have a value on every path",
                        node,
                    )
                merged.outputs[name] = self._select(
                    condition,
                    taken.outputs.get(name, prior),
                    untaken.outputs.get(name, prior),
                    node,
                )
            else:
                merged.outputs[name] = self._select(
                    condition, taken.outputs[name], untaken.outputs[name], node
                )
        for name, value in base.outputs.items():
            merged.outputs.setdefault(name, value)

        return merged

    def _select(self, condition: int, taken: int, untaken: int, node: ast.AST) -> int:
        if taken == untaken:
            return taken
        return self.builder.op(
            "select", condition, taken, untaken, span=self._span(node)
        )

    def _for(self, node: ast.For) -> None:
        if node.orelse:
            raise self._error(
                "unsupported-construct", "for ... else is not part of the DSL", node
            )
        if not isinstance(node.target, ast.Name):
            raise self._error(
                "unsupported-construct", "the loop variable must be a plain name", node
            )
        bounds = self._range_bounds(node.iter)
        for index in range(*bounds):
            # Compile-time unrolling: the loop variable is a literal in each iteration,
            # so nothing data-dependent survives into the DAG.
            self.static_ints[node.target.id] = index
            self.scope.locals.pop(node.target.id, None)
            for statement in node.body:
                self._statement(statement)
        self.static_ints.pop(node.target.id, None)

    def _range_bounds(self, node: ast.expr) -> tuple[int, int, int]:
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
            and not node.keywords
        ):
            raise self._error(
                "unbounded-loop",
                "for may only iterate over range(...) with compile-time bounds",
                node,
            )
        args = [self._static_int(argument) for argument in node.args]
        match args:
            case [stop]:
                return (0, stop, 1)
            case [start, stop]:
                return (start, stop, 1)
            case [start, stop, step]:
                if step == 0:
                    raise self._error(
                        "unbounded-loop", "range step must not be 0", node
                    )
                return (start, stop, step)
            case _:
                raise self._error(
                    "unbounded-loop", "range takes 1 to 3 arguments", node
                )

    def _static_int(self, node: ast.expr) -> int:
        """Evaluate a compile-time integer for a loop bound.

        Only literals, loop variables and arithmetic over them. A `Param` value is bound
        at instantiation, so it cannot set a loop count.
        """
        match node:
            case ast.Constant(value=bool()):
                raise self._error("unbounded-loop", "range bounds must be int", node)
            case ast.Constant(value=int() as value):
                return value
            case ast.Name(id=name) if name in self.static_ints:
                return self.static_ints[name]
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return -self._static_int(operand)
            case ast.BinOp(left=left, op=op, right=right):
                lhs, rhs = self._static_int(left), self._static_int(right)
                match op:
                    case ast.Add():
                        return lhs + rhs
                    case ast.Sub():
                        return lhs - rhs
                    case ast.Mult():
                        return lhs * rhs
        raise self._error(
            "unbounded-loop",
            "range bounds must be compile-time integers (literals and loop variables)",
            node,
        )

    # -- expressions -------------------------------------------------------------

    def _expr(self, node: ast.expr) -> int:
        match node:
            case ast.Constant():
                return self._constant(node)
            case ast.Name():
                return self._name(node)
            case ast.Attribute():
                return self._attribute(node)
            case ast.BinOp():
                op_name = _BINOPS.get(type(node.op))
                if op_name is None:
                    raise self._error(
                        "unsupported-construct",
                        f"{type(node.op).__name__} is not part of the DSL"
                        + (
                            "; use repeated multiplication or a shift"
                            if isinstance(node.op, ast.Pow)
                            else ""
                        ),
                        node,
                    )
                return self._binary(
                    op_name, self._expr(node.left), self._expr(node.right), node
                )
            case ast.UnaryOp():
                return self._unary(node)
            case ast.BoolOp():
                return self._bool_op(node)
            case ast.Compare():
                return self._compare(node)
            case ast.IfExp():
                condition = self._expr(node.test)
                if self.builder.type_of(condition) is not DType.BOOL:
                    raise self._error(
                        "type",
                        "a conditional expression's condition must be bool",
                        node,
                    )
                return self.builder.op(
                    "select",
                    condition,
                    self._expr(node.body),
                    self._expr(node.orelse),
                    span=self._span(node),
                )
            case ast.Call():
                return self._call(node)
        name = _REJECTED.get(type(node))
        raise self._error(
            "unsupported-construct",
            f"{name or type(node).__name__} is not part of the DSL",
            node,
        )

    def _constant(self, node: ast.Constant) -> int:
        value = node.value
        if isinstance(value, bool | int | float):
            try:
                return self.builder.const(value, self._span(node))
            except NirxError as error:
                raise NirxError(
                    error.code, error.message, self._span(node)
                ) from None
        raise self._error(
            "unsupported-construct",
            f"{type(value).__name__} literals are not part of the DSL",
            node,
        )

    def _name(self, node: ast.Name) -> int:
        if node.id in self.scope.locals:
            return self.scope.locals[node.id]
        if node.id in self.static_ints:
            return self.builder.const(self.static_ints[node.id], self._span(node))
        if node.id in _FUNCTIONS:
            raise self._error(
                "unbound-name", f"{node.id} is a function and must be called", node
            )
        raise self._error(
            "unbound-name",
            f"{node.id!r} is not defined. Only locals assigned earlier in step(), "
            f"declared members via self, and the whitelisted builtins are in scope",
            node,
        )

    def _attribute(self, node: ast.Attribute) -> int:
        # self.prev.<state>: the register's value at the start of the timestep.
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "prev"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "self"
        ):
            name = node.attr
            if name not in self.states:
                raise self._error(
                    "unknown-attribute",
                    f"self.prev.{name} is not a declared State; only state has a "
                    f"previous value",
                    node,
                )
            self.read_declarations.add(name)
            return self.builder.state_in(
                name, self.states[name].dtype, self._span(node)
            )

        if not (isinstance(node.value, ast.Name) and node.value.id == "self"):
            raise self._error(
                "unsupported-construct",
                "attribute access outside self, self.prev, and the nirx module "
                "is not part of the DSL",
                node,
            )

        name = node.attr
        if name in self.states:
            self.read_declarations.add(name)
            if name in self.scope.state:
                return self.scope.state[name]
            return self.builder.state_in(
                name, self.states[name].dtype, self._span(node)
            )
        if name in self.params:
            self.read_declarations.add(name)
            return self.builder.param(
                name, self.params[name].dtype, self._span(node)
            )
        if name in self.inputs:
            self.read_declarations.add(name)
            return self.builder.input(
                name, self.inputs[name].dtype, self._span(node)
            )
        if name == "fired":
            if not self.spiking:
                raise self._error(
                    "fired-in-non-spiking",
                    "self.fired is not available in a NonSpikingPrimitive",
                    node,
                )
            if self.fired is None:
                raise self._error(
                    "fired-read-before-assignment",
                    "self.fired is read before it is assigned",
                    node,
                )
            return self.fired
        if name == "output" or name in self.output_ports:
            if name in self.scope.outputs:
                return self.scope.outputs[name]
            raise self._error(
                "unknown-attribute", f"self.{name} is read before it is assigned", node
            )
        raise self._error(
            "unknown-attribute", f"self.{name} is not declared", node
        )

    def _binary(self, op_name: str, left: int, right: int, node: ast.AST) -> int:
        if op_name in _BOOL_FORM and (
            self.builder.type_of(left) is DType.BOOL
            and self.builder.type_of(right) is DType.BOOL
        ):
            op_name = _BOOL_FORM[op_name]
        if op_name in ("shl", "shr"):
            amount = self.builder.node(right)
            negative = isinstance(amount.value, int) and amount.value < 0
            if amount.op == "const" and negative:
                raise self._error(
                    "negative-shift",
                    f"shift amount {amount.value} is negative; shifts are defined as "
                    f"x << k == x * 2**k and x >> k == floor(x / 2**k) for k >= 0",
                    node,
                )
        return self._op(op_name, left, right, node=node)

    def _unary(self, node: ast.UnaryOp) -> int:
        # Python parses `-1` as USub applied to `1`. Treating the pair as one literal
        # keeps `-1` a constant, so `>> -1` is caught here and `-0.0` is normalized.
        if (
            isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int | float)
            and not isinstance(node.operand.value, bool)
        ):
            return self.builder.const(-node.operand.value, self._span(node))

        operand = self._expr(node.operand)
        match node.op:
            case ast.UAdd():
                return operand
            case ast.USub():
                return self._op("neg", operand, node=node)
            case ast.Not():
                return self._op("not", operand, node=node)
            case ast.Invert():
                if self.builder.type_of(operand) is DType.BOOL:
                    raise self._error(
                        "type", "use `not` to negate a bool, not `~`", node
                    )
                return self._op("bitnot", operand, node=node)
        raise self._error(  # pragma: no cover
            "unsupported-construct", f"{type(node.op).__name__} is not part of the DSL",
            node
        )

    def _bool_op(self, node: ast.BoolOp) -> int:
        op_name = "and" if isinstance(node.op, ast.And) else "or"
        result = self._expr(node.values[0])
        for operand in node.values[1:]:
            result = self._op(op_name, result, self._expr(operand), node=node)
        return result

    def _compare(self, node: ast.Compare) -> int:
        # `0 < v < 1` becomes two comparisons sharing one middle value node.
        operands = [self._expr(node.left)] + [
            self._expr(comparator) for comparator in node.comparators
        ]
        result: int | None = None
        for index, operator in enumerate(node.ops):
            op_name = _COMPARES.get(type(operator))
            if op_name is None:
                raise self._error(
                    "unsupported-construct",
                    f"{type(operator).__name__} is not part of the DSL",
                    node,
                )
            comparison = self._op(
                op_name, operands[index], operands[index + 1], node=node
            )
            result = (
                comparison if result is None
                else self._op("and", result, comparison, node=node)
            )
        assert result is not None
        return result

    def _call(self, node: ast.Call) -> int:
        name = self._callee(node)
        arity = _FUNCTIONS[name]
        if node.keywords:
            raise self._error(
                "unsupported-construct", f"{name}() takes no keyword arguments", node
            )
        if len(node.args) != arity:
            raise self._error(
                "arity", f"{name}() takes {arity} argument(s), got {len(node.args)}",
                node
            )
        if name == "uniform":
            # Each occurrence is one independent draw, modeled as a distinct implicit
            # input, which keeps step() pure.
            return self.builder.rng(self._span(node))
        args = [self._expr(argument) for argument in node.args]
        if name in ("exp", "log", "tanh", "sigmoid"):
            args = [self.builder.coerce(args[0], DType.REAL, self._span(node))]
        return self._op(name, *args, node=node)

    def _callee(self, node: ast.Call) -> str:
        func = node.func
        if isinstance(func, ast.Name) and func.id in _FUNCTIONS:
            return func.id
        if (
            isinstance(func, ast.Attribute)
            and func.attr in _FUNCTIONS
            and isinstance(func.value, ast.Name)
            and self._is_nirx_alias(func.value.id)
        ):
            return func.attr
        raise self._error(
            "unsupported-construct",
            "calls into arbitrary Python are not part of the DSL; the whitelist is "
            + ", ".join(sorted(_FUNCTIONS)),
            node,
        )

    def _is_nirx_alias(self, name: str) -> bool:
        """Whether ``name`` refers to the nirx package in the defining module."""
        import sys

        import nirx

        module = sys.modules.get(self.cls.__module__)
        return module is not None and getattr(module, name, None) is nirx

    def _op(self, name: str, *args: int, node: ast.AST) -> int:
        try:
            return self.builder.op(name, *args, span=self._span(node))
        except NirxError as error:
            raise NirxError(error.code, error.message, self._span(node)) from None

    # -- assembly ----------------------------------------------------------------

    def _assemble(
        self, state_next: dict[str, int], outputs: dict[str, int]
    ) -> PrimitiveDef:
        roots = set(state_next.values()) | set(outputs.values())
        if self.fired is not None:
            roots.add(self.fired)

        live = self._reachable(roots)
        self._warn_dead(live)

        # Node ids are assigned in creation order, which is also topological order, so
        # pruning is a filter and renumbering preserves both properties.
        old_ids = [i for i in range(len(self.builder.nodes)) if i in live]
        remap = {old: new for new, old in enumerate(old_ids)}

        rng_index = 0
        values: list[ExprNode] = []
        for old in old_ids:
            node = self.builder.nodes[old]
            if node.op == "rng":
                # Dense taps after pruning: a dropped draw must not leave a gap.
                node = ExprNode("rng", (), node.type, index=rng_index)
                rng_index += 1
            else:
                node = ExprNode(
                    node.op,
                    tuple(remap[arg] for arg in node.args),
                    node.type,
                    node.name,
                    node.value,
                    node.index,
                )
            values.append(node)

        phases = Phases(
            pre_fire=tuple(remap[i] for i in old_ids if i < self.fire_start),
            fire=tuple(
                remap[i] for i in old_ids if self.fire_start <= i < self.fire_end
            ),
            post_fire=tuple(remap[i] for i in old_ids if i >= self.fire_end),
        )
        if not self.spiking:
            phases = Phases(pre_fire=tuple(remap[i] for i in old_ids))

        assembled = PrimitiveDef(
            name=self.cls.primitive_name,
            kind="spiking" if self.spiking else "non_spiking",
            state=tuple(
                StateDecl(
                    decl.name,
                    decl.dtype,
                    decl.init,
                    None if decl.range is None else (decl.range[0], decl.range[1]),
                )
                for decl in self.states.values()
            ),
            params=tuple(
                ParamDecl(decl.name, decl.dtype) for decl in self.params.values()
            ),
            inputs=tuple(
                InputDecl(decl.name, decl.dtype) for decl in self.inputs.values()
            ),
            outputs=tuple(
                OutputDecl(name, values[remap[value]].type)
                for name, value in outputs.items()
            ),
            values=tuple(values),
            phases=phases,
            state_next={name: remap[value] for name, value in state_next.items()},
            output_values={name: remap[value] for name, value in outputs.items()},
            fired=None if self.fired is None else remap[self.fired],
            spans={
                remap[old]: span
                for old, span in self.builder.spans.items()
                if old in remap
            },
        )
        # Replace authoring order with a structural one, so printed source lowers back
        # to a byte-identical definition.
        return canonicalize(assembled)

    def _reachable(self, roots: set[int]) -> set[int]:
        live: set[int] = set()
        stack = list(roots)
        while stack:
            value_id = stack.pop()
            if value_id in live:
                continue
            live.add(value_id)
            stack.extend(self.builder.nodes[value_id].args)
        return live

    def _warn_dead(self, live: set[int]) -> None:
        # A dead binding (a local never read, or a state overwritten before the end of
        # the timestep) is always a bug in a pure expression language.
        for name, value_id, span in self.bindings:
            if value_id not in live:
                emit(
                    "dead-code",
                    f"{name} is assigned but never used; it has been eliminated",
                    span,
                )

    # -- diagnostics -------------------------------------------------------------

    def _span(self, node: ast.AST) -> Span | None:
        line = getattr(node, "lineno", None)
        if line is None:
            return None
        end_line = getattr(node, "end_lineno", None)
        return Span(
            self.filename,
            line + self.line_offset,
            getattr(node, "col_offset", 0) + self.col_offset,
            None if end_line is None else end_line + self.line_offset,
            getattr(node, "end_col_offset", None),
        )

    def _error(self, code: str, message: str, node: ast.AST) -> NirxError:
        return NirxError(code, message, self._span(node))


def _as_load(node: ast.expr) -> ast.expr:
    """Re-read an assignment target, for desugaring augmented assignment."""
    clone = ast.parse(ast.unparse(node), mode="eval").body
    ast.copy_location(clone, node)
    for child in ast.walk(clone):
        ast.copy_location(child, node)
    return clone


def _parse(cls: type[Primitive]) -> tuple[str, int, int, ast.FunctionDef]:
    try:
        lines, start = inspect.getsourcelines(cls)
    except (OSError, TypeError) as error:
        raise NirxError(
            "no-source",
            f"cannot read the source of {cls.__name__}: {error}. Primitive classes "
            f"must live in an importable source file — a class typed into a REPL has "
            f"no retrievable source",
        ) from None

    filename = inspect.getsourcefile(cls) or "<unknown>"
    source = "".join(lines)
    indent = len(lines[0]) - len(lines[0].lstrip())
    module = ast.parse(textwrap.dedent(source))
    class_def = module.body[0]
    if not isinstance(class_def, ast.ClassDef):  # pragma: no cover
        raise NirxError("no-source", f"{cls.__name__} did not parse as a class")

    for statement in class_def.body:
        if isinstance(statement, ast.FunctionDef) and statement.name == "step":
            arguments = statement.args
            if (
                len(arguments.args) != 1
                or arguments.args[0].arg != "self"
                or arguments.posonlyargs or arguments.kwonlyargs or arguments.vararg or
                arguments.kwarg or arguments.defaults
            ):
                raise NirxError(
                    "step-signature",
                    f"{cls.__name__}.step() must take only self — a primitive "
                    f"describes one timestep with no arguments",
                )
            return filename, start - 1, indent, statement
    raise NirxError("step-missing", f"{cls.__name__} defines no step() method")


def lower_class(cls: type[Primitive]) -> PrimitiveDef:
    """Lower a primitive class to its AST. Called at class-creation time."""
    return _Lowerer(cls).run()
