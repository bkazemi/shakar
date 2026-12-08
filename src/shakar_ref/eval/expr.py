from __future__ import annotations

import math
from typing import Callable, List, Optional, Set

from ..tree import Tok, is_grouped_rebind
from ..token_types import TT

from ..types import DURATION_NANOS, SIZE_BYTES, merge_units
from ..runtime import (
    DotValue,
    Frame,
    ShkArray,
    ShkSet,
    ShkBool,
    ShkEnvVar,
    ShkFan,
    ShkNil,
    ShkNumber,
    ShkDuration,
    ShkSize,
    ShkObject,
    ShkModule,
    ShkPath,
    ShkValue,
    ShkSelector,
    ShkString,
    ShkRegex,
    ShakarKeyError,
    ShakarIndexError,
    ShakarRuntimeError,
    ShakarTypeError,
    regex_match_value,
)
from ..tree import Node, Tree, node_meta, tree_children, tree_label
from ..utils import shk_equals, is_nil_like, envvar_value_by_name
from .bind import FanContext, RebindContext, apply_numeric_delta
from .chains import apply_op as chain_apply_op, evaluate_index_operand
from .common import ensure_error_span, require_number, stringify, token_kind
from .helpers import (
    eval_anchor_scoped,
    is_truthy,
    isolate_anchor_override,
    retargets_anchor,
)
from .selector import selector_iter_values
from .write_targets import apply_write_target

EvalFn = Callable[[Node, Frame], ShkValue]


def _unwrap_op_label(op: Node) -> str:
    """Get the inner label from an op, unwrapping noanchor if present."""
    label = tree_label(op)
    return tree_label(op.children[0]) if label == "noanchor" else label


def maybe_valuefan_broadcast(
    val: ShkValue,
    op: Node,
    ops: List[Node],
    next_index: int,
    frame: Frame,
    eval_fn: EvalFn,
) -> Optional[ShkFan]:
    """If valuefan with trailing ops and val is array, return fan chain result; else None."""
    if _unwrap_op_label(op) == "valuefan" and next_index < len(ops):
        if isinstance(val, ShkArray):
            return eval_fan_chain(ShkFan(val.items), ops[next_index:], frame, eval_fn)
    return None


def _consume_anchor_override(frame: Frame) -> Optional[ShkValue]:
    """Consume and return any pending anchor override set by chain evaluation."""
    override = frame.pending_anchor_override
    frame.pending_anchor_override = None
    return override


def _is_noanchor_wrapper(node: Node) -> bool:
    return tree_label(node) == "noanchor"


def eval_explicit_chain(node: Tree, frame: Frame, eval_fn: EvalFn) -> ShkValue:
    children = tree_children(node)
    if not children:
        raise ShakarRuntimeError("Malformed explicit chain")

    head, *ops = children

    if ops and tree_label(ops[-1]) in {"incr", "decr"}:
        tail = ops[-1]
        from .bind import resolve_chain_assignment
        from .chains import evaluate_index_operand

        context = resolve_chain_assignment(
            head,
            ops[:-1],
            frame,
            eval_fn=eval_fn,
            apply_op=chain_apply_op,
            evaluate_index_operand=evaluate_index_operand,
        )
        delta = 1 if tree_label(tail) == "incr" else -1
        if isinstance(context, FanContext):
            results = []
            for ctx in context.contexts:
                old_val, _ = apply_numeric_delta(ctx, delta)
                results.append(old_val)
            return ShkFan(results)
        old_val, _ = apply_numeric_delta(context, delta)
        return old_val

    val = eval_fn(head, frame)
    if isinstance(val, ShkFan):
        return eval_fan_chain(val, ops, frame, eval_fn)
    head_label = tree_label(head)
    head_is_rebind = head_label == "rebind_primary"
    head_is_grouped_rebind = is_grouped_rebind(head)
    tail_has_effect = False

    for i, op in enumerate(ops):
        inner_label = _unwrap_op_label(op)
        if inner_label not in {"field", "fieldsel", "index"}:
            tail_has_effect = True
        val = chain_apply_op(val, op, frame, eval_fn)

        # Valuefan with trailing ops: switch to fan broadcasting
        fan_result = maybe_valuefan_broadcast(val, op, ops, i + 1, frame, eval_fn)
        if fan_result:
            return fan_result

    if head_is_rebind:
        if not ops:
            raise ShakarRuntimeError("Prefix rebind requires a tail expression")
        if not head_is_grouped_rebind and not tail_has_effect:
            raise ShakarRuntimeError("Prefix rebind requires a tail expression")

    if isinstance(val, RebindContext):
        final = val.value
        apply_write_target(val.target, final)
        return final

    if isinstance(val, FanContext):
        return ShkArray(val.snapshot())
    return val


def eval_fan_chain(
    fan: ShkFan, ops: List[Node], frame: Frame, eval_fn: EvalFn
) -> ShkFan:
    results: List[ShkValue] = []
    saved_dot = frame.dot
    saved_pending = frame.pending_anchor_override

    try:
        for item in fan.items:
            current: ShkValue | RebindContext | FanContext = item

            for op in ops:
                frame.dot = item
                frame.pending_anchor_override = None
                current = chain_apply_op(current, op, frame, eval_fn)

                if isinstance(current, RebindContext):
                    current = current.value
                if isinstance(current, FanContext):
                    current = ShkArray(current.snapshot())

            if isinstance(current, RebindContext):
                final = current.value
                apply_write_target(current.target, final)
                current = final

            if isinstance(current, FanContext):
                current = ShkArray(current.snapshot())

            results.append(current)
    finally:
        frame.dot = saved_dot
        frame.pending_anchor_override = saved_pending

    return ShkFan(results)


def _update_anchor(node: Node, value: ShkValue, frame: Frame) -> None:
    """Update frame.dot if node retargets anchor, using any pending override."""
    override = _consume_anchor_override(frame)  # always consume
    if not retargets_anchor(node):
        return
    frame.dot = override if override else value


def normalize_unary_op(op_node: Node, frame: Frame) -> Node | str:
    if tree_label(op_node) == "unaryprefixop":
        if op_node.children:
            return normalize_unary_op(op_node.children[0], frame)
        src = getattr(frame, "source", None)
        meta = node_meta(op_node)

        if src is not None and meta is not None:
            return src[meta.start_pos : meta.end_pos]
        return ""
    return op_node


def _negate_scalar(val: ShkValue) -> ShkValue:
    """Negate a scalar number, duration, or size."""
    if isinstance(val, ShkNumber):
        return ShkNumber(-val.value)
    if isinstance(val, ShkDuration):
        return ShkDuration(-val.nanos, units=val.units)
    if isinstance(val, ShkSize):
        return ShkSize(-val.byte_count, units=val.units)

    raise ShakarTypeError("Expected number, duration, or size")


def eval_unary(
    op_node: Node,
    rhs_node: Tree,
    frame: Frame,
    eval_fn: EvalFn,
    apply_op_func=chain_apply_op,
) -> ShkValue:
    op_norm = normalize_unary_op(op_node, frame)
    op_value = op_norm.value if isinstance(op_norm, Tok) else op_norm

    if op_value in ("++", "--"):
        from .bind import resolve_assignable_node, apply_numeric_delta

        context = resolve_assignable_node(
            rhs_node,
            frame,
            eval_fn=eval_fn,
            apply_op=apply_op_func,
            evaluate_index_operand=evaluate_index_operand,
        )
        delta = 1 if op_value == "++" else -1
        if isinstance(context, FanContext):
            results = []
            for ctx in context.contexts:
                _, new_val = apply_numeric_delta(ctx, delta)
                results.append(new_val)
            return ShkFan(results)
        _, new_val = apply_numeric_delta(context, delta)
        return new_val

    rhs = eval_fn(rhs_node, frame)

    match op_norm:
        case Tok(type=TT.PLUS) | "+":
            raise ShakarRuntimeError("unary + not supported")
        case Tok(type=TT.MINUS) | "-":
            if isinstance(rhs, ShkFan):
                return ShkFan([_negate_scalar(item) for item in rhs.items])
            return _negate_scalar(rhs)
        case Tok(type=TT.TILDE) | "~":
            raise ShakarRuntimeError("bitwise ~ not supported yet")
        case Tok(type=TT.NOT) | "not":
            if isinstance(rhs, ShkFan):
                return ShkFan([ShkBool(not is_truthy(item)) for item in rhs.items])
            return ShkBool(not is_truthy(rhs))
        case Tok(type=TT.NEG) | "!":
            if isinstance(rhs, ShkFan):
                return ShkFan([ShkBool(not is_truthy(item)) for item in rhs.items])
            return ShkBool(not is_truthy(rhs))
        case _:
            raise ShakarRuntimeError("Unsupported unary op")


def eval_infix(
    children: List[Tree],
    frame: Frame,
    eval_fn: EvalFn,
    right_assoc_ops: Optional[Set[str]] = None,
) -> ShkValue:
    if not children:
        return ShkNil()

    def _should_retarget(node: Node) -> bool:
        return retargets_anchor(node)

    def _eval_and_update(node: Node) -> ShkValue:
        val = eval_fn(node, frame)
        if _should_retarget(node):
            override = _consume_anchor_override(frame)
            frame.dot = override if override else val
        else:
            _consume_anchor_override(frame)  # discard unused override
        return val

    operands = children[0::2]
    ops = [as_op(op_node) for op_node in children[1::2]]

    def evaluate_operands() -> List[ShkValue]:
        return [_eval_and_update(node) for node in operands]

    if right_assoc_ops and all(op in right_assoc_ops for op in ops):
        vals = evaluate_operands()
        acc = vals[-1]
        for i in range(len(vals) - 2, -1, -1):
            acc = apply_binary_operator(ops[i], vals[i], acc)
        return acc

    vals = evaluate_operands()
    acc = vals[0]

    for i in range(1, len(vals)):
        op = ops[i - 1]
        acc = apply_binary_operator(op, acc, vals[i])

    return acc


def _eval_operand(node: Node, frame: Frame, eval_fn: EvalFn) -> ShkValue:
    """Evaluate a comparison operand, retargeting the anchor as infix operands do."""
    val = eval_fn(node, frame)
    _update_anchor(node, val, frame)

    return val


def eval_compare_head(
    children: List[Node], frame: Frame, eval_fn: EvalFn
) -> tuple[ShkValue, DotValue, ShkValue]:
    """Evaluate a guard head `lhs op rhs`: (lhs value, anchor after lhs, result)."""
    lhs_node, op_node, rhs_node = children
    subject = _eval_operand(lhs_node, frame, eval_fn)
    # Guard arms see the anchor the lhs established, not the rhs's
    anchor = frame.dot
    rhs = _eval_operand(rhs_node, frame, eval_fn)

    try:
        result = _compare_values(as_op(op_node), subject, rhs)
    except ShakarRuntimeError as exc:
        # Called outside eval_node, so point the error at this operator
        ensure_error_span(exc, op_node, frame)
        raise

    return subject, anchor, result


def eval_compare(children: List[Tree], frame: Frame, eval_fn: EvalFn) -> ShkValue:
    if not children:
        return ShkNil()

    if len(children) == 1:
        return eval_fn(children[0], frame)

    if (
        len(children) == 3
        and tree_label(children[1]) == "cmpop"
        and as_op(children[1]) == "~~"
    ):
        lhs_node, _, rhs_node = children
        lhs = _eval_operand(lhs_node, frame, eval_fn)
        rhs = _eval_operand(rhs_node, frame, eval_fn)
        return _regex_match_compare(lhs, rhs)

    first_node = children[0]
    subject = _eval_operand(first_node, frame, eval_fn)
    idx = 1
    joiner = "and"
    last_comp: Optional[str] = None
    # `and` binds tighter than `or`: legs fold into the current and-group,
    # and finished groups fold with `or`
    or_acc: Optional[ShkValue] = None
    and_acc: Optional[ShkValue] = None
    group_node: Node = first_node

    def _combine_at(join: str, lhs: ShkValue, rhs: ShkValue, node: Node) -> ShkValue:
        # Point combine errors (e.g. fan arity) at the leg that introduced them
        try:
            return _combine_compare_results(join, lhs, rhs)
        except ShakarRuntimeError as exc:
            ensure_error_span(exc, node, frame)
            raise

    while idx < len(children):
        node = children[idx]
        tok = token_kind(node)

        if tok in {"AND", "and"}:
            joiner = "and"
            idx += 1
            continue
        if tok in {"OR", "or"}:
            joiner = "or"
            idx += 1
            continue

        # Where a failing leg points: its operator, or its operand when the
        # comparator is carried forward
        leg_node = node
        label = tree_label(node)
        if label == "cmpop":
            comp = as_op(node)
            last_comp = comp
            idx += 1
            if idx >= len(children):
                raise ShakarRuntimeError("Missing right-hand side for comparison")
            rhs = _eval_operand(children[idx], frame, eval_fn)
            idx += 1
        else:
            if last_comp is None:
                raise ShakarRuntimeError("Comparator required in comparison chain")
            comp = last_comp
            rhs = _eval_operand(node, frame, eval_fn)
            idx += 1

        try:
            leg_val = _compare_values(comp, subject, rhs)
        except ShakarRuntimeError as exc:
            ensure_error_span(exc, leg_node, frame)
            raise
        if comp == "~~":
            leg_val = _booleanize_compare_result(leg_val)

        if and_acc is None:
            and_acc, group_node = leg_val, leg_node
        elif joiner == "and":
            and_acc = _combine_at("and", and_acc, leg_val, leg_node)
        else:
            # `or` closes the current and-group and starts a new one
            if or_acc is None:
                or_acc = and_acc
            else:
                or_acc = _combine_at("or", or_acc, and_acc, group_node)
            and_acc, group_node = leg_val, leg_node

    if and_acc is None:
        return ShkBool(True)
    if or_acc is None:
        return and_acc

    return _combine_at("or", or_acc, and_acc, group_node)


def eval_logical(
    kind: str, children: List[Tree], frame: Frame, eval_fn: EvalFn
) -> ShkValue:
    if not children:
        return ShkNil()

    normalized = "and" if "and" in kind else "or"
    prev_dot = frame.dot

    try:
        last_val: ShkValue = ShkBool(normalized == "and")

        for child in children:
            if token_kind(child) in {"AND", "OR"}:
                continue

            val = eval_fn(child, frame)
            _update_anchor(child, val, frame)
            last_val = val

            if normalized == "and" and not is_truthy(val):
                return val
            if normalized == "or" and is_truthy(val):
                return val

        return last_val
    finally:
        frame.dot = prev_dot


def eval_nullish(children: List[Tree], frame: Frame, eval_fn: EvalFn) -> ShkValue:
    exprs = [
        child
        for child in children
        if not (isinstance(child, Tok) and child.value == "??")
    ]

    if not exprs:
        return ShkNil()

    current = eval_anchor_scoped(exprs[0], frame, eval_fn)

    for expr in exprs[1:]:
        if not is_nil_like(current):
            return current
        current = eval_anchor_scoped(expr, frame, eval_fn)

    return current


def eval_nullsafe(node: Tree, frame: Frame, eval_fn: EvalFn) -> ShkValue:
    with isolate_anchor_override(frame):
        target = node
        if tree_label(node) == "nullsafe" and tree_children(node):
            target = tree_children(node)[0]

        if tree_label(target) != "explicit_chain":
            try:
                return eval_fn(target, frame)
            except (ShakarKeyError, ShakarIndexError):
                return ShkNil()

        children = tree_children(target)
        if not children:
            return ShkNil()

        head = children[0]
        current = eval_fn(head, frame)

        if is_nil_like(current):
            return ShkNil()

        for op in children[1:]:
            try:
                current = chain_apply_op(current, op, frame, eval_fn)
            except (ShakarRuntimeError, ShakarTypeError) as err:
                if _nullsafe_recovers(err, current):
                    return ShkNil()
                raise

            if isinstance(current, RebindContext):
                current = current.value

            if is_nil_like(current):
                return ShkNil()
        return current


def eval_ternary(n: Tree, frame: Frame, eval_fn: EvalFn) -> ShkValue:
    if len(n.children) != 3:
        raise ShakarRuntimeError("Malformed ternary expression")

    cond_node, true_node, false_node = n.children
    with isolate_anchor_override(frame):
        cond_val = eval_fn(cond_node, frame)

    if is_truthy(cond_val):
        with isolate_anchor_override(frame):
            return eval_fn(true_node, frame)

    with isolate_anchor_override(frame):
        return eval_fn(false_node, frame)


def as_op(x: Node) -> str:
    if isinstance(x, Tok):
        return str(x.value)

    label = tree_label(x)
    if label:
        if (
            label in ("addop", "mulop", "powop")
            and len(x.children) == 1
            and isinstance(x.children[0], Tok)
        ):
            return str(x.children[0].value)

        if label == "cmpop":
            tokens: list[str] = [
                str(tok.value) for tok in x.children if isinstance(tok, Tok)
            ]
            if not tokens:
                raise ShakarRuntimeError("Empty comparison operator")

            if tokens[0] == "!" and len(tokens) > 1:
                return "!" + "".join(tokens[1:])

            if len(tokens) > 1:
                return " ".join(tokens)
            return tokens[0]

    raise ShakarRuntimeError(f"Expected operator token, got {x!r}")


def _scaled_int64(value: float, kind: str) -> int:
    scaled = int(round(value))
    if scaled < -(2**63) or scaled > 2**63 - 1:
        raise ShakarRuntimeError(f"{kind} arithmetic overflow")
    return scaled


def _mul_duration(lhs: ShkValue, rhs: ShkValue) -> ShkDuration:
    if isinstance(lhs, ShkDuration) and isinstance(rhs, ShkNumber):
        return ShkDuration(
            _scaled_int64(lhs.nanos * rhs.value, "Duration"), units=lhs.units
        )
    if isinstance(rhs, ShkDuration) and isinstance(lhs, ShkNumber):
        return ShkDuration(
            _scaled_int64(rhs.nanos * lhs.value, "Duration"), units=rhs.units
        )
    if isinstance(lhs, ShkDuration) or isinstance(rhs, ShkDuration):
        raise ShakarTypeError("Duration multiplication expects a number")
    raise ShakarTypeError("Expected duration or number")


def _div_duration(lhs: ShkValue, rhs: ShkValue) -> ShkDuration | ShkNumber:
    if isinstance(lhs, ShkDuration) and isinstance(rhs, ShkDuration):
        if rhs.nanos == 0:
            raise ShakarRuntimeError("Division by zero duration")
        return ShkNumber(lhs.nanos / rhs.nanos)
    if isinstance(lhs, ShkDuration) and isinstance(rhs, ShkNumber):
        if rhs.value == 0:
            raise ShakarRuntimeError("Division by zero")
        return ShkDuration(
            _scaled_int64(lhs.nanos / rhs.value, "Duration"), units=lhs.units
        )
    if isinstance(lhs, ShkDuration) or isinstance(rhs, ShkDuration):
        raise ShakarTypeError("Duration division expects a number or duration")
    raise ShakarTypeError("Expected duration or number")


def _mul_size(lhs: ShkValue, rhs: ShkValue) -> ShkSize:
    if isinstance(lhs, ShkSize) and isinstance(rhs, ShkNumber):
        return ShkSize(
            _scaled_int64(lhs.byte_count * rhs.value, "Size"), units=lhs.units
        )
    if isinstance(rhs, ShkSize) and isinstance(lhs, ShkNumber):
        return ShkSize(
            _scaled_int64(rhs.byte_count * lhs.value, "Size"), units=rhs.units
        )
    if isinstance(lhs, ShkSize) or isinstance(rhs, ShkSize):
        raise ShakarTypeError("Size multiplication expects a number")
    raise ShakarTypeError("Expected size or number")


def _div_size(lhs: ShkValue, rhs: ShkValue) -> ShkSize | ShkNumber:
    if isinstance(lhs, ShkSize) and isinstance(rhs, ShkSize):
        if rhs.byte_count == 0:
            raise ShakarRuntimeError("Division by zero size")
        return ShkNumber(lhs.byte_count / rhs.byte_count)
    if isinstance(lhs, ShkSize) and isinstance(rhs, ShkNumber):
        if rhs.value == 0:
            raise ShakarRuntimeError("Division by zero")
        return ShkSize(
            _scaled_int64(lhs.byte_count / rhs.value, "Size"), units=lhs.units
        )
    if isinstance(lhs, ShkSize) or isinstance(rhs, ShkSize):
        raise ShakarTypeError("Size division expects a number or size")
    raise ShakarTypeError("Expected size or number")


def _fan_map_binary(
    lhs: ShkValue,
    rhs: ShkValue,
    *,
    err_msg: str,
    apply_scalar: Callable[[ShkValue, ShkValue], ShkValue],
) -> Optional[ShkValue]:
    if not isinstance(lhs, ShkFan) and not isinstance(rhs, ShkFan):
        return None

    if isinstance(lhs, ShkFan) and isinstance(rhs, ShkFan):
        if len(lhs.items) != len(rhs.items):
            raise ShakarRuntimeError(err_msg)
        return ShkFan(
            [
                apply_scalar(lhs_item, rhs_item)
                for lhs_item, rhs_item in zip(lhs.items, rhs.items)
            ]
        )

    if isinstance(lhs, ShkFan):
        return ShkFan([apply_scalar(item, rhs) for item in lhs.items])

    return ShkFan([apply_scalar(lhs, item) for item in rhs.items])


def apply_binary_operator(op: str, lhs: ShkValue, rhs: ShkValue) -> ShkValue:
    fan_result = _fan_map_binary(
        lhs,
        rhs,
        err_msg="Fan binary operators require matching arity",
        apply_scalar=lambda lhs_item, rhs_item: apply_binary_operator(
            op, lhs_item, rhs_item
        ),
    )
    if fan_result is not None:
        return fan_result

    match op:
        case "+":
            if isinstance(lhs, ShkSet) and isinstance(rhs, ShkSet):
                # Union: deduplicate
                from ..utils import value_in_list

                merged: List[ShkValue] = list(lhs.items)
                for item in rhs.items:
                    if not value_in_list(merged, item):
                        merged.append(item)

                return ShkSet(merged)
            if isinstance(lhs, ShkArray) and isinstance(rhs, ShkArray):
                return ShkArray(lhs.items + rhs.items)
            if isinstance(lhs, (ShkString, ShkEnvVar)) or isinstance(
                rhs, (ShkString, ShkEnvVar)
            ):
                return ShkString(stringify(lhs) + stringify(rhs))
            if isinstance(lhs, ShkDuration) or isinstance(rhs, ShkDuration):
                if not (isinstance(lhs, ShkDuration) and isinstance(rhs, ShkDuration)):
                    raise ShakarTypeError("Duration arithmetic expects durations")
                units = merge_units(lhs.units, rhs.units, DURATION_NANOS)
                return ShkDuration(
                    _scaled_int64(lhs.nanos + rhs.nanos, "Duration"), units=units
                )
            if isinstance(lhs, ShkSize) or isinstance(rhs, ShkSize):
                if not (isinstance(lhs, ShkSize) and isinstance(rhs, ShkSize)):
                    raise ShakarTypeError("Size arithmetic expects sizes")
                units = merge_units(lhs.units, rhs.units, SIZE_BYTES)
                return ShkSize(
                    _scaled_int64(lhs.byte_count + rhs.byte_count, "Size"), units=units
                )
            lhs_num = require_number(lhs)
            rhs_num = require_number(rhs)
            return ShkNumber(lhs_num.value + rhs_num.value)
        case "-":
            if isinstance(lhs, ShkSet) and isinstance(rhs, ShkSet):
                # Difference: items in lhs not in rhs
                from ..utils import value_in_list

                diff: List[ShkValue] = [
                    item for item in lhs.items if not value_in_list(rhs.items, item)
                ]

                return ShkSet(diff)
            if isinstance(lhs, ShkDuration) or isinstance(rhs, ShkDuration):
                if not (isinstance(lhs, ShkDuration) and isinstance(rhs, ShkDuration)):
                    raise ShakarTypeError("Duration arithmetic expects durations")
                units = merge_units(lhs.units, rhs.units, DURATION_NANOS)
                return ShkDuration(
                    _scaled_int64(lhs.nanos - rhs.nanos, "Duration"), units=units
                )
            if isinstance(lhs, ShkSize) or isinstance(rhs, ShkSize):
                if not (isinstance(lhs, ShkSize) and isinstance(rhs, ShkSize)):
                    raise ShakarTypeError("Size arithmetic expects sizes")
                units = merge_units(lhs.units, rhs.units, SIZE_BYTES)
                return ShkSize(
                    _scaled_int64(lhs.byte_count - rhs.byte_count, "Size"), units=units
                )
            lhs_num = require_number(lhs)
            rhs_num = require_number(rhs)
            return ShkNumber(lhs_num.value - rhs_num.value)
        case "*":
            if isinstance(lhs, ShkDuration) or isinstance(rhs, ShkDuration):
                return _mul_duration(lhs, rhs)
            if isinstance(lhs, ShkSize) or isinstance(rhs, ShkSize):
                return _mul_size(lhs, rhs)
            lhs_num = require_number(lhs)
            rhs_num = require_number(rhs)
            return ShkNumber(lhs_num.value * rhs_num.value)
        case "/":
            if isinstance(lhs, ShkPath):
                if isinstance(rhs, ShkPath):
                    return ShkPath(str(lhs.as_path() / rhs.as_path()))
                if isinstance(rhs, ShkString):
                    return ShkPath(str(lhs.as_path() / rhs.value))
                raise ShakarTypeError("Path join expects a path or string on the right")
            if isinstance(lhs, ShkDuration) or isinstance(rhs, ShkDuration):
                return _div_duration(lhs, rhs)
            if isinstance(lhs, ShkSize) or isinstance(rhs, ShkSize):
                return _div_size(lhs, rhs)
            lhs_num = require_number(lhs)
            rhs_num = require_number(rhs)
            if rhs_num.value == 0:
                raise ShakarRuntimeError("Division by zero")
            return ShkNumber(lhs_num.value / rhs_num.value)
        case "//":
            lhs_num = require_number(lhs)
            rhs_num = require_number(rhs)
            if rhs_num.value == 0:
                raise ShakarRuntimeError("Division by zero")
            return ShkNumber(math.floor(lhs_num.value / rhs_num.value))
        case "%":
            lhs_num = require_number(lhs)
            rhs_num = require_number(rhs)
            if rhs_num.value == 0:
                raise ShakarRuntimeError("Division by zero")
            return ShkNumber(lhs_num.value % rhs_num.value)
        case "**":
            lhs_num = require_number(lhs)
            rhs_num = require_number(rhs)
            return ShkNumber(lhs_num.value**rhs_num.value)
    raise ShakarRuntimeError(f"Unknown operator {op}")


def _compare_numeric(op: str, lhs_val: int, rhs_val: int) -> bool:
    match op:
        case "==":
            return lhs_val == rhs_val
        case "!=":
            return lhs_val != rhs_val
        case "<":
            return lhs_val < rhs_val
        case "<=":
            return lhs_val <= rhs_val
        case ">":
            return lhs_val > rhs_val
        case ">=":
            return lhs_val >= rhs_val
        case "is":
            return lhs_val == rhs_val
        case "!is" | "is not":
            return lhs_val != rhs_val
        case _:
            raise ShakarTypeError(f"Unsupported comparator '{op}' for values")


def _regex_match_compare(lhs: ShkValue, rhs: ShkValue) -> ShkValue:
    fan_result = _fan_map_binary(
        lhs,
        rhs,
        err_msg="Fan comparisons require matching arity",
        apply_scalar=_regex_match_compare,
    )
    if fan_result is not None:
        return fan_result

    return _regex_match(lhs, rhs)


def _compare_values_scalar(op: str, lhs: ShkValue, rhs: ShkValue) -> bool:
    # Scalar-vs-selector comparisons test membership against the selector's
    # values. Selector-vs-selector must not take this path: it would treat the
    # left selector as a scalar member and never match.
    if isinstance(rhs, ShkSelector) and not isinstance(lhs, ShkSelector):
        return _compare_with_selector(op, lhs, rhs)

    if op in {"<", "<=", ">", ">=", "is", "!is", "is not"}:
        if isinstance(lhs, ShkDuration) or isinstance(rhs, ShkDuration):
            if not (isinstance(lhs, ShkDuration) and isinstance(rhs, ShkDuration)):
                raise ShakarTypeError("Duration comparisons require durations")
            return _compare_numeric(op, lhs.nanos, rhs.nanos)

        if isinstance(lhs, ShkSize) or isinstance(rhs, ShkSize):
            if not (isinstance(lhs, ShkSize) and isinstance(rhs, ShkSize)):
                raise ShakarTypeError("Size comparisons require sizes")
            return _compare_numeric(op, lhs.byte_count, rhs.byte_count)

    match op:
        case "==":
            return shk_equals(lhs, rhs)
        case "!=":
            return not shk_equals(lhs, rhs)
        case "<":
            return _coerce_number(lhs) < _coerce_number(rhs)
        case "<=":
            return _coerce_number(lhs) <= _coerce_number(rhs)
        case ">":
            return _coerce_number(lhs) > _coerce_number(rhs)
        case ">=":
            return _coerce_number(lhs) >= _coerce_number(rhs)
        case "is":
            return shk_equals(lhs, rhs)
        case "!is" | "is not":
            return not shk_equals(lhs, rhs)
        case "in":
            return _contains(rhs, lhs)
        case "not in" | "!in":
            return not _contains(rhs, lhs)
        case "~":
            from .match import match_structure

            return match_structure(lhs, rhs)
        case _:
            raise ShakarRuntimeError(f"Unknown comparator {op}")


def _compare_values(op: str, lhs: ShkValue, rhs: ShkValue) -> ShkValue:
    if op == "~~":
        return _regex_match_compare(lhs, rhs)

    fan_result = _fan_map_binary(
        lhs,
        rhs,
        err_msg="Fan comparisons require matching arity",
        apply_scalar=lambda lhs_item, rhs_item: _compare_values(op, lhs_item, rhs_item),
    )
    if fan_result is not None:
        return fan_result

    return ShkBool(_compare_values_scalar(op, lhs, rhs))


def _booleanize_compare_result(value: ShkValue) -> ShkValue:
    if isinstance(value, ShkFan):
        return ShkFan([_booleanize_compare_result(item) for item in value.items])

    if isinstance(value, ShkBool):
        return value

    return ShkBool(is_truthy(value))


def _compare_condition(op: str, lhs: ShkValue, rhs: ShkValue) -> bool:
    result = _booleanize_compare_result(_compare_values(op, lhs, rhs))

    if not isinstance(result, ShkBool):
        raise ShakarRuntimeError("Control-flow comparison requires a scalar result")

    return result.value


def _combine_compare_results(joiner: str, lhs: ShkValue, rhs: ShkValue) -> ShkValue:
    fan_result = _fan_map_binary(
        lhs,
        rhs,
        err_msg="Fan comparison chains require matching arity",
        apply_scalar=lambda lhs_item, rhs_item: _combine_compare_results(
            joiner, lhs_item, rhs_item
        ),
    )
    if fan_result is not None:
        return fan_result

    if not isinstance(lhs, ShkBool) or not isinstance(rhs, ShkBool):
        raise ShakarRuntimeError("Comparison chain expected boolean results")

    if joiner == "and":
        return ShkBool(lhs.value and rhs.value)

    return ShkBool(lhs.value or rhs.value)


def _regex_match(lhs: ShkValue, rhs: ShkValue) -> ShkValue:
    if isinstance(lhs, ShkEnvVar):
        env_val = envvar_value_by_name(lhs.name)
        if env_val is None:
            raise ShakarTypeError("Regex match expects a string on the left")
        lhs = ShkString(env_val)

    if not isinstance(lhs, ShkString):
        raise ShakarTypeError("Regex match expects a string on the left")
    if not isinstance(rhs, ShkRegex):
        raise ShakarTypeError("Regex match expects a regex on the right")
    return regex_match_value(rhs, lhs.value)


def _selector_values(selector: ShkSelector) -> List[ShkNumber]:
    values = selector_iter_values(selector)
    if not values:
        raise ShakarRuntimeError("Selector literal produced no values")

    return [val for val in values if isinstance(val, ShkNumber)]


def _coerce_number(value: ShkValue) -> float:
    if isinstance(value, ShkNumber):
        return value.value

    raise ShakarTypeError("Expected number")


def _compare_with_selector(op: str, lhs: ShkValue, selector: ShkSelector) -> bool:
    values = _selector_values(selector)

    if op == "==":
        return any(shk_equals(lhs, val) for val in values)

    if op == "!=":
        return all(not shk_equals(lhs, val) for val in values)

    lhs_num = _coerce_number(lhs)
    rhs_nums = [_coerce_number(val) for val in values]

    match op:
        case "<":
            return all(lhs_num < num for num in rhs_nums)
        case "<=":
            return all(lhs_num <= num for num in rhs_nums)
        case ">":
            return all(lhs_num > num for num in rhs_nums)
        case ">=":
            return all(lhs_num >= num for num in rhs_nums)
        case _:
            raise ShakarTypeError(f"Unsupported comparator '{op}' for selector literal")


def _contains(container: ShkValue, item: ShkValue) -> bool:
    match container:
        case ShkSet(items=items):
            return any(shk_equals(element, item) for element in items)
        case ShkArray(items=items):
            return any(shk_equals(element, item) for element in items)
        case ShkString(value=text):
            if isinstance(item, ShkString):
                return item.value in text
            if isinstance(item, ShkEnvVar):
                env_val = envvar_value_by_name(item.name)
                if env_val is None:
                    raise ShakarTypeError("String membership requires a string value")
                return env_val in text
            raise ShakarTypeError("String membership requires a string value")
        case ShkEnvVar(name=name):
            env_val = envvar_value_by_name(name)
            if env_val is None:
                raise ShakarTypeError("String membership requires a string value")
            if isinstance(item, ShkString):
                return item.value in env_val
            if isinstance(item, ShkEnvVar):
                item_val = envvar_value_by_name(item.name)
                if item_val is None:
                    raise ShakarTypeError("String membership requires a string value")
                return item_val in env_val
            raise ShakarTypeError("String membership requires a string value")
        case ShkModule(slots=slots) | ShkObject(slots=slots):
            if isinstance(item, ShkString):
                return item.value in slots
            if isinstance(item, ShkEnvVar):
                env_val = envvar_value_by_name(item.name)
                if env_val is None:
                    raise ShakarTypeError("Object membership requires a string key")
                return env_val in slots
            raise ShakarTypeError("Object membership requires a string key")
        case _:
            raise ShakarTypeError(
                f"Unsupported container type for 'in': {type(container).__name__}"
            )


def _nullsafe_recovers(err: Exception, recv: ShkValue) -> bool:
    if isinstance(recv, ShkNil):
        return True
    return isinstance(err, (ShakarKeyError, ShakarIndexError))
