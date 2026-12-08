from __future__ import annotations

from textwrap import dedent

import pytest

from shakar_ref.runner import run
from shakar_ref.runtime import ShakarRuntimeError
from tests.support.harness import (
    ShakarTypeError,
    run_runtime_case,
)

SCENARIOS = [
    pytest.param(
        dedent(
            """\
            src := [1, 2, 3, 4]
            odds := [ n over src if n % 2 == 1 ]
            odds[1]
        """
        ),
        ("number", 3),
        None,
        id="listcomp-filter",
    ),
    pytest.param(
        dedent(
            """\
            pairs := [[i, v] over [i, v] [[0, "a"], [1, "b"]]]
            pairs[1][1]
        """
        ),
        ("string", "b"),
        None,
        id="listcomp-binder",
    ),
    pytest.param(
        dedent(
            """\
            fn make():
              [x over [1, 2]]
            x := 99
            make()[0]
        """
        ),
        ("number", 1),
        None,
        id="listcomp-implicit-binder-freeze",
    ),
    pytest.param(
        dedent(
            """\
            fn board_lines(board):
              [row_str(row) over board]
            fn row_str(row): row[0]
            board_lines([[1]])[0]
        """
        ),
        ("number", 1),
        None,
        id="listcomp-forward-fn",
    ),
    pytest.param(
        dedent(
            """\
            board := [[0, 0, 0], [1, 1, 1], [1, 0, 1]]
            keep := [row over board if row.len and !all(row)]
            keep.len
        """
        ),
        ("number", 2),
        None,
        id="listcomp-guard-builtin-name",
    ),
    pytest.param(
        dedent(
            """\
            xs := ["1", "2", "3"]
            nums := [int(x) over xs]
            nums[2]
        """
        ),
        ("number", 3),
        None,
        id="listcomp-head-builtin-name",
    ),
    pytest.param(
        dedent(
            """\
            fn make():
              a := 10
              [a over [1, 2]][0]
            make()
        """
        ),
        ("number", 10),
        None,
        id="listcomp-local-capture",
    ),
    pytest.param(
        dedent(
            """\
            src := [[0, 2], [1, 3]]
            sums := set{ i + v over [i, v] src }
            total := 0
            for v in sums: total += v
            total
        """
        ),
        ("number", 6),
        None,
        id="setcomp-overspec",
    ),
    pytest.param(
        dedent(
            """\
            xs := [1, 2, 3]
            squares := set{. * . over xs}
            squares[2]
        """
        ),
        ("number", 9),
        None,
        id="setcomp-dot-binary-body",
    ),
    pytest.param(
        dedent(
            """\
            xs := [1, 2, 3]
            squares := [. * . over xs]
            squares[2]
        """
        ),
        ("number", 9),
        None,
        id="listcomp-dot-binary-body",
    ),
    pytest.param(
        dedent(
            """\
            items := ["a", "b"]
            obj := { k: k + "!" over items bind k }
            obj["b"]
        """
        ),
        ("string", "b!"),
        None,
        id="dictcomp-basic",
    ),
    pytest.param(
        dedent(
            """\
            i := 0
            while i < 3: { i += 1 }
            i
        """
        ),
        ("number", 3),
        None,
        id="while-basic",
    ),
    pytest.param(
        dedent(
            """\
            i := 0
            acc := 0
            while true:
              i += 1
              if i == 5: break
              if i % 2 == 0: continue
              acc += i
            acc
        """
        ),
        ("number", 4),
        None,
        id="while-break-continue",
    ),
    pytest.param(
        dedent(
            """\
            sum := 0
            for x in [1, 2, 3]: sum = sum + x
            sum
        """
        ),
        ("number", 6),
        None,
        id="for-in-sum",
    ),
    pytest.param(
        dedent(
            """\
            acc := ""
            for ["a", "b"]: acc += .upper()
            acc
        """
        ),
        ("string", "AB"),
        None,
        id="for-subject-dot",
    ),
    pytest.param(
        dedent(
            """\
            o := {a: 1, b: 2}
            for [o, o]: .{a,b}
        """
        ),
        None,
        None,
        id="for-subject-list-ident-valuefan",
    ),
    pytest.param(
        dedent(
            """\
            acc := ""
            items := ["x", "y"]
            for items: acc += .
            acc
        """
        ),
        ("string", "xy"),
        None,
        id="for-subject-bare-ident",
    ),
    pytest.param(
        dedent(
            """\
            sum := 0
            for 3: sum += .
            sum
        """
        ),
        ("number", 3),
        None,
        id="for-subject-number-int",
    ),
    pytest.param(
        "for 2.5: print(.)",
        None,
        ShakarTypeError,
        id="for-subject-number-float",
    ),
    pytest.param(
        "for -2: print(.)",
        None,
        ShakarTypeError,
        id="for-subject-number-negative",
    ),
    pytest.param(
        dedent(
            """\
            log := ""
            fn out(s): log = log + s
            items := ["a", "b"]
            call out:
              for items: > .
            log
        """
        ),
        ("string", "ab"),
        None,
        id="for-subject-in-call-block",
    ),
    pytest.param(
        dedent(
            """\
            logs := ""
            items := ["a", "b"]
            for[i] items: logs = logs + ("" + i)
            logs
        """
        ),
        ("string", "01"),
        None,
        id="for-indexed",
    ),
    pytest.param(
        dedent(
            """\
            obj := { "a": 1, "b": 2 }
            keys := ""
            sum := 0
            for[k, v] obj: { keys = keys + k; sum = sum + v }
            keys + ":" + ("" + sum)
        """
        ),
        ("string", "ab:3"),
        None,
        id="for-map-key-value",
    ),
    pytest.param(
        dedent(
            """\
            obj := { "a": 1, "b": 2 }
            keys := ""
            sum := 0
            for k, v in obj: { keys = keys + k; sum = sum + v }
            keys + ":" + ("" + sum)
        """
        ),
        ("string", "ab:3"),
        None,
        id="for-map-destructure",
    ),
    pytest.param(
        dedent(
            """\
            x := 99
            for x in [1, 2]:
              nil
            x
        """
        ),
        ("number", 99),
        None,
        id="for-in-binder-does-not-rebind-outer",
    ),
    pytest.param(
        dedent(
            """\
            x := 99
            for[x] [10, 20]:
              nil
            x
        """
        ),
        ("number", 99),
        None,
        id="for-indexed-binder-does-not-rebind-outer",
    ),
    pytest.param(
        dedent(
            """\
            for[^idx] [10, 20]: idx = idx
            idx
        """
        ),
        ("number", 1),
        None,
        id="for-hoist-index",
    ),
    pytest.param(
        dedent(
            """\
            x := 99
            [x over[x] [1, 2]][0]
            x
        """
        ),
        ("number", 99),
        None,
        id="listcomp-explicit-binder-does-not-rebind-outer",
    ),
    pytest.param(
        dedent(
            """\
            sum := 0
            for x in [1, 2, 3]: { if x == 2: break; sum = sum + x }
            sum
        """
        ),
        ("number", 1),
        None,
        id="for-break",
    ),
    pytest.param(
        dedent(
            """\
            sum := 0
            for x in [1, 2, 3]: { if x == 2: continue; sum = sum + x }
            sum
        """
        ),
        ("number", 4),
        None,
        id="for-continue",
    ),
]


@pytest.mark.parametrize("source, expectation, expected_exc", SCENARIOS)
def test_loops(source: str, expectation, expected_exc) -> None:
    run_runtime_case(source, expectation, expected_exc)


def test_loop_control_in_guard_branches() -> None:
    run(
        dedent(
            """\
        seen := []
        for [1, 2, 3, 4, 5]:
          . == 2: { seen.append(20); continue }
          | . < 4: seen.append(.)
          |:
            seen.append(40)
            break
          seen.append(0)
        assert seen == [1, 0, 20, 3, 0, 40]
    """
        )
    )


@pytest.mark.parametrize("action", ["break", "continue"])
@pytest.mark.parametrize("in_callee", [False, True])
def test_guard_requires_loop_in_same_function(action: str, in_callee: bool) -> None:
    source = f"true: {{ 0; {action} }}"
    if in_callee:
        source = f"fn f(): {source}\nfor [1]: f()"

    with pytest.raises(ShakarRuntimeError, match=f"{action} outside of a loop"):
        run(source)
