from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Callable, Iterator, List, Literal, Optional

from ..tree import Tree

from ..runtime import (
    BoundMethod,
    BoundCallable,
    BuiltinMethod,
    DeferEntry,
    DeferredAction,
    DotValue,
    Frame,
    ShkDecorator,
    ShkFn,
    ShkNil,
    ShkValue,
    StdlibFunction,
    DecoratorContinuation,
    ShakarBreakSignal,
    ShakarContinueSignal,
    ShakarRuntimeError,
)
from ..tree import (
    Node,
    Tree,
    is_token,
    is_tree,
    tree_children,
    tree_label,
    is_inline_body,
    unwrap_node,
)
from .common import expect_ident_token as _expect_ident_token, token_kind as _token_kind
from .helpers import is_truthy as _is_truthy
from .expr import eval_compare_head
from .chains import call_value, eval_args_node_with_named

EvalFn = Callable[[Node, Frame], ShkValue]


def eval_program(
    children: List[Node],
    frame: Frame,
    eval_fn: EvalFn,
    allow_loop_control: bool = False,
) -> ShkValue:
    """Run a stmt list under a fresh defer scope, returning last value."""
    result: ShkValue = ShkNil()
    skip_tokens = {"SEMI", "_NL", "INDENT", "DEDENT"}
    push_defer_scope(frame)
    push_let_scope(frame)
    prev_hoisted = frame.hoisted_names
    hoisted = _collect_hoisted_defs(children, skip_tokens)
    if hoisted:
        if prev_hoisted:
            hoisted.update(prev_hoisted)
        frame.hoisted_names = hoisted

    try:
        try:
            # Identify the last non-skip child for discard tagging.
            real_children = [c for c in children if _token_kind(c) not in skip_tokens]
            last_real = real_children[-1] if real_children else None

            for child in children:
                if _token_kind(child) in skip_tokens:
                    continue

                # Tag non-final once expressions so lazy registration
                # knows this is a true statement-discard position.
                is_final = child is last_real
                if not is_final and tree_label(child) == "once_expr":
                    if child.attrs is None:
                        child.attrs = {}
                    child.attrs["discard"] = True

                # Each statement starts with the enclosing binder's subject.
                # Updates may retarget it within the statement, but must restore
                # it even when evaluation exits through return/throw/continue.
                with temporary_subject(frame, frame.dot):
                    try:
                        result = eval_fn(child, frame)
                    finally:
                        frame.pending_anchor_override = None
        except ShakarBreakSignal:
            if allow_loop_control:
                raise
            raise ShakarRuntimeError("break outside of a loop") from None
        except ShakarContinueSignal:
            if allow_loop_control:
                raise
            raise ShakarRuntimeError("continue outside of a loop") from None
    finally:
        try:
            pop_defer_scope(frame, eval_fn)
        finally:
            pop_let_scope(frame)
        frame.hoisted_names = prev_hoisted

    return result


def _collect_hoisted_defs(children: List[Node], skip_tokens: set[str]) -> set[str]:
    """Collect function-like names declared in the current stmt list."""
    names: set[str] = set()
    for child in children:
        if is_token(child) and _token_kind(child) in skip_tokens:
            continue
        node = child
        if tree_label(node) == "stmt" and tree_children(node):
            node = tree_children(node)[0]
        label = tree_label(node)
        if label is None:
            continue
        if label not in {"fndef", "decorator_def"}:
            continue
        first = node.children[0] if node.children else None
        if first and is_token(first) and _token_kind(first) == "IDENT":
            names.add(str(first.value))
    return names


def get_subject(frame: Frame) -> ShkValue:
    if frame.dot is None:
        raise ShakarRuntimeError("No subject available for '.'")

    return frame.dot


def push_defer_scope(frame: Frame) -> None:
    frame.push_defer_frame()


def pop_defer_scope(frame: Frame, eval_fn: EvalFn) -> None:
    entries = frame.pop_defer_frame()
    if entries:
        _run_defer_entries(frame, entries, eval_fn)


def push_let_scope(frame: Frame) -> None:
    frame.push_let_scope()


def pop_let_scope(frame: Frame) -> None:
    frame.pop_let_scope()


_DEFER_UNVISITED = 0
_DEFER_VISITING = 1
_DEFER_DONE = 2


def _run_defer_entries(
    frame: Frame, entries: List[DeferEntry], eval_fn: EvalFn
) -> None:
    if not entries:
        return

    label_map: dict[str, int] = {}

    for idx, entry in enumerate(entries):
        if entry.action.label:
            label_map[entry.action.label] = idx
    state = [_DEFER_UNVISITED] * len(entries)

    def run_index(idx: int) -> None:
        marker = state[idx]
        if marker == _DEFER_DONE:
            return
        if marker == _DEFER_VISITING:
            raise ShakarRuntimeError("Defer dependency cycle detected")

        state[idx] = _DEFER_VISITING
        entry = entries[idx]

        for dep in entry.action.deps:
            dep_idx = label_map.get(dep)

            if dep_idx is None:
                raise ShakarRuntimeError(f"Unknown defer handle '{dep}'")
            run_index(dep_idx)

        state[idx] = _DEFER_DONE
        run_deferred_action(frame, entry.action, eval_fn)

    for idx in reversed(range(len(entries))):
        run_index(idx)


def schedule_defer(
    frame: Frame,
    action: DeferredAction,
) -> None:
    if not frame.has_defer_frame():
        raise ShakarRuntimeError("Cannot use defer outside of a block")

    defer_frame = frame.current_defer_frame()
    entry = DeferEntry(action=action)

    if action.label:
        for existing in defer_frame:
            if existing.action.label == action.label:
                raise ShakarRuntimeError(f"Duplicate defer handle '{action.label}'")

    defer_frame.append(entry)


def run_deferred_action(frame: Frame, action: DeferredAction, eval_fn: EvalFn) -> None:
    """Execute one deferred action in a child frame with preserved schedule-time context."""
    child_frame = Frame(
        parent=action.origin_frame,
        dot=action.saved_dot,
        source=action.saved_source,
        source_path=action.saved_source_path,
    )
    # Deferred cleanup is a yield boundary — yielding during cleanup
    # is invalid regardless of whether the enclosing generator closed
    # explicitly or exhausted normally.
    child_frame.mark_yield_boundary()
    push_defer_scope(child_frame)

    try:
        if action.kind == "block":
            eval_body_node(action.payload_node, child_frame, eval_fn)
            return
        if action.kind == "call":
            eval_fn(action.payload_node, child_frame)
            return
        raise ShakarRuntimeError(f"Unknown deferred action kind '{action.kind}'")
    finally:
        pop_defer_scope(child_frame, eval_fn)


def _eval_inline_body(
    node: Tree, frame: Frame, eval_fn: EvalFn, allow_loop_control: bool = False
) -> ShkValue:
    """Evaluate an inline body node (single statement or brace-enclosed block)."""
    for child in tree_children(node):
        if tree_label(child) == "stmtlist":
            return eval_program(
                child.children,
                frame,
                eval_fn,
                allow_loop_control=allow_loop_control,
            )

    if not tree_children(node):
        return ShkNil()

    push_let_scope(frame)
    try:
        return eval_fn(node.children[0], frame)
    finally:
        pop_let_scope(frame)


def _eval_indent_block(
    node: Tree, frame: Frame, eval_fn: EvalFn, allow_loop_control: bool = False
) -> ShkValue:
    """Evaluate an indented block body node."""
    return eval_program(
        node.children, frame, eval_fn, allow_loop_control=allow_loop_control
    )


def eval_guard(children: List[Node], frame: Frame, eval_fn: EvalFn) -> ShkValue:
    """Execute guard chains (`cond1, cond2: body`) in inline or indented form."""
    branches: List[Tree] = []
    else_body: Optional[Tree] = None

    for child in children:
        data = tree_label(child)
        if data in {"guardbranch", "guardcmparm"}:
            branches.append(child)
        elif data == "body":
            else_body = child

    outer_dot = frame.dot
    # Comparison arms (`| op rhs`) reuse the head's left operand, evaluated once
    has_cmp_arms = any(tree_label(b) == "guardcmparm" for b in branches)
    saved_lhs: ShkValue = ShkNil()
    saved_anchor: DotValue = outer_dot

    for index, branch in enumerate(branches):
        branch_children = tree_children(branch)

        if len(branch_children) != 2:
            raise ShakarRuntimeError("Malformed guard branch")
        cond_node, body_node = branch_children

        if tree_label(branch) == "guardcmparm":
            # The arm's implicit lhs reads saved_lhs; its operands see the `.`
            # the head's rhs saw: the anchor after the head's lhs
            outer_subject = frame.guard_subject
            frame.guard_subject = saved_lhs
            try:
                with temporary_subject(frame, saved_anchor):
                    cond_val = eval_fn(cond_node, frame)
            finally:
                frame.guard_subject = outer_subject
        else:
            with temporary_subject(frame, outer_dot):
                if has_cmp_arms and index == 0:
                    head = unwrap_node(cond_node, {"expr", "group"})
                    saved_lhs, saved_anchor, cond_val = eval_compare_head(
                        tree_children(head), frame, eval_fn
                    )
                else:
                    cond_val = eval_fn(cond_node, frame)

        if _is_truthy(cond_val):
            with temporary_subject(frame, outer_dot):
                return eval_body_node(
                    body_node, frame, eval_fn, allow_loop_control=True
                )

    if else_body:
        with temporary_subject(frame, outer_dot):
            return eval_body_node(else_body, frame, eval_fn, allow_loop_control=True)

    frame.dot = outer_dot

    return ShkNil()


def eval_body_node(
    body_node: Node,
    frame: Frame,
    eval_fn: EvalFn,
    allow_loop_control: bool = False,
) -> ShkValue:
    label = tree_label(body_node)

    if label == "body":
        if is_inline_body(body_node):
            return _eval_inline_body(
                body_node, frame, eval_fn, allow_loop_control=allow_loop_control
            )
        return _eval_indent_block(
            body_node, frame, eval_fn, allow_loop_control=allow_loop_control
        )

    return eval_fn(body_node, frame)


def run_body_with_subject(
    body_node: Node,
    frame: Frame,
    subject_value: DotValue,
    eval_fn: EvalFn,
    extra_bindings: Optional[dict[str, ShkValue]] = None,
) -> ShkValue:
    if extra_bindings:
        with (
            temporary_subject(frame, subject_value),
            temporary_bindings(frame, extra_bindings),
        ):
            return eval_body_node(body_node, frame, eval_fn)

    with temporary_subject(frame, subject_value):
        return eval_body_node(body_node, frame, eval_fn)


@contextmanager
def temporary_subject(frame: Frame, dot: DotValue) -> Iterator[None]:
    prev = frame.dot
    frame.dot = dot

    try:
        yield
    finally:
        frame.dot = prev


@contextmanager
def temporary_bindings(frame: Frame, bindings: dict[str, ShkValue]) -> Iterator[None]:
    records = frame.apply_temporary_bindings(bindings)

    try:
        yield
    finally:
        frame.restore_temporary_bindings(records)


@contextmanager
def temporary_emit_target(frame: Frame, target: ShkValue) -> Iterator[None]:
    prev = frame.emit_target
    frame.emit_target = target

    try:
        yield
    finally:
        frame.emit_target = prev


def _is_callable_emit_target(value: ShkValue) -> bool:
    return isinstance(
        value,
        (
            ShkFn,
            BoundMethod,
            BoundCallable,
            BuiltinMethod,
            StdlibFunction,
            DecoratorContinuation,
            ShkDecorator,
        ),
    )


def eval_call_stmt(n: Tree, frame: Frame, eval_fn: EvalFn) -> ShkValue:
    bind_tok: Optional[Node] = None
    target_node: Optional[Node] = None
    body_node: Optional[Tree] = None

    for child in tree_children(n):
        if tree_label(child) == "call_bind":
            bind_tok = tree_children(child)[0] if tree_children(child) else None
            continue

        if tree_label(child) == "body":
            body_node = child
            continue

        if target_node is None:
            target_node = child

    if target_node is None or body_node is None:
        raise ShakarRuntimeError("Malformed call statement")

    emit_target = eval_fn(target_node, frame)

    if not _is_callable_emit_target(emit_target):
        raise ShakarRuntimeError("call expects a callable emit target")

    bind_name = _expect_ident_token(bind_tok, "Call binder") if bind_tok else None
    ctx = (
        temporary_bindings(frame, {bind_name: emit_target})
        if bind_name
        else nullcontext()
    )

    with ctx:
        with temporary_emit_target(frame, emit_target):
            return eval_body_node(body_node, frame, eval_fn)


def eval_emit_expr(n: Tree, frame: Frame, eval_fn: EvalFn) -> ShkValue:
    emit_target = frame.get_emit_target()
    args_node = n.children[0] if n.children else None
    positional, named, interleaved = eval_args_node_with_named(
        args_node, frame, eval_fn
    )
    return call_value(
        emit_target,
        positional,
        frame,
        eval_fn,
        named=named,
        interleaved=interleaved,
        call_node=n,
    )


def eval_defer_stmt(children: List[Node], frame: Frame, eval_fn: EvalFn) -> ShkValue:
    if not children:
        raise ShakarRuntimeError("Malformed defer statement")

    idx = 0
    label = None

    if tree_label(children[0]) == "deferlabel":
        label = _expect_ident_token(tree_children(children[0])[0], "Defer label")
        idx += 1

    if idx >= len(children):
        raise ShakarRuntimeError("Missing deferred body")

    body_wrapper = children[idx]
    idx += 1
    deps: List[str] = []

    if idx < len(children):
        deps_node = children[idx]

        if tree_label(deps_node) == "deferdeps":
            deps = [
                _expect_ident_token(tok, "Defer dependency")
                for tok in tree_children(deps_node)
                if is_token(tok)
            ]
            idx += 1

    if idx != len(children):
        raise ShakarRuntimeError("Unexpected defer statement shape")

    body_kind: Literal["block", "call"] = (
        "block" if tree_label(body_wrapper) == "deferblock" else "call"
    )
    payload = body_wrapper

    if body_kind == "block":
        payload = (
            tree_children(body_wrapper)[0]
            if tree_children(body_wrapper)
            else Tree("body", [], attrs={"inline": True})
        )

    action = DeferredAction(
        kind=body_kind,
        payload_node=payload,
        origin_frame=frame,
        saved_dot=frame.dot,
        saved_source=frame.source,
        saved_source_path=frame.source_path,
        deps=list(deps),
        label=label,
    )
    schedule_defer(frame, action)

    return ShkNil()
