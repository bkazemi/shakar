from __future__ import annotations

from textwrap import dedent

import pytest

from shakar_ref.parser_rd import ParseError
from shakar_ref.runner import run
from shakar_ref.runtime import ShakarRuntimeError
from tests.support.harness import run_runtime_case

CLAMP = dedent(
    """\
    fn clamp(x, lo, hi):
      x < lo: return lo
      | > hi: return hi
      x
    clamp({x}, 0, 10)
"""
)

CLAMP_CASES = [
    pytest.param(CLAMP.format(x=-1), ("number", 0), None, id="clamp-below"),
    pytest.param(CLAMP.format(x=0), ("number", 0), None, id="clamp-at-lo"),
    pytest.param(CLAMP.format(x=5), ("number", 5), None, id="clamp-between"),
    pytest.param(CLAMP.format(x=10), ("number", 10), None, id="clamp-at-hi"),
    pytest.param(CLAMP.format(x=11), ("number", 10), None, id="clamp-above"),
]

SCENARIOS = [
    pytest.param(
        dedent(
            """\
            calls := 0
            log := ""
            fn reading():
              calls += 1
              12
            reading() > 10: log += "high"
            | > 0: log += "positive"
            | == 0: log += "zero"
            |: log += "negative"
            log + ":" + str(calls)
        """
        ),
        ("string", "high:1"),
        None,
        id="lhs-once-first-match-wins",
    ),
    pytest.param(
        dedent(
            """\
            calls := 0
            fn reading():
              calls += 1
              -4
            out := ""
            reading() > 10: out = "high"
            | > 0: out = "positive"
            | == 0: out = "zero"
            |: out = "negative"
            out + ":" + str(calls)
        """
        ),
        ("string", "negative:1"),
        None,
        id="lhs-once-falls-to-else",
    ),
    pytest.param(
        dedent(
            """\
            fn boom(): throw "should not run"
            x := -1
            out := ""
            x < 0: out = "neg" | > boom(): out = "big"
            out
        """
        ),
        ("string", "neg"),
        None,
        id="unreached-rhs-not-evaluated",
    ),
    pytest.param(
        dedent(
            """\
            fn boom(): throw "rhs ran"
            x := 5
            x < 0: "neg" | > boom(): "big"
        """
        ),
        None,
        ShakarRuntimeError,
        id="reached-rhs-evaluated",
    ),
    pytest.param(
        dedent(
            """\
            x := 5
            fn bump():
              x = 100
              false
            out := ""
            x < 0: out = "neg"
            | bump(): out = "bumped"
            | > 10: out = "big"
            |: out = "mid"
            out
        """
        ),
        ("string", "mid"),
        None,
        id="intervening-condition-keeps-saved-lhs",
    ),
    pytest.param(
        dedent(
            """\
            flag := true
            x := 20
            out := ""
            x < 0: out = "neg" | flag: out = "flag" | > 10: out = "big"
            out
        """
        ),
        ("string", "flag"),
        None,
        id="intervening-condition-matches",
    ),
    pytest.param(
        dedent(
            """\
            out := ""
            for [{t: 95}, {t: -3}, {t: 50}]:
              .t > 90: out += "A" + str(.t)
              | < 0: out += "F" + str(.t)
              |: out += "-"
            out
        """
        ),
        ("string", "A95F-3-"),
        None,
        id="dot-in-body-is-loop-element",
    ),
    pytest.param(
        dedent(
            """\
            out := ""
            for [{t: 5, lo: 10}, {t: 50, lo: 10}]:
              .t > 90: out += "hot"
              | < .lo: out += "cold"
              |: out += "ok"
            out
        """
        ),
        ("string", "coldok"),
        None,
        id="dot-in-arm-rhs-is-loop-element",
    ),
    pytest.param(
        dedent(
            """\
            x := 15
            out := ""
            x < 0:
              out += "a"
              out += "b"
            | > 10:
              out += "c"
              out += "d"
            |:
              out += "e"
            out
        """
        ),
        ("string", "cd"),
        None,
        id="multiline-bodies",
    ),
    pytest.param(
        dedent(
            """\
            a := 1
            b := 7
            out := "none"
            a > 0: b < 1: out = "small" | > 5: out = "inner-big"
            out
        """
        ),
        ("string", "inner-big"),
        None,
        id="nested-oneline-nearest-guard-owns-arm",
    ),
    pytest.param(
        dedent(
            """\
            cmd := "zap"
            aliases := ["z"]
            known := ["a", "b"]
            cmd == "quit": "exit"
            | in aliases: "alias"
            | not in known: "unknown"
            |: "run"
        """
        ),
        ("string", "unknown"),
        None,
        id="compound-not-in",
    ),
    pytest.param(
        dedent(
            """\
            v := 3
            v == 0: "zero" | !in [1, 2]: "other" |: "small"
        """
        ),
        ("string", "other"),
        None,
        id="compound-bang-in",
    ),
    pytest.param(
        dedent(
            """\
            v := 3
            v == 0: "zero" | !is nil: "set" |: "nil"
        """
        ),
        ("string", "set"),
        None,
        id="compound-bang-is",
    ),
    pytest.param(
        dedent(
            """\
            v := nil
            v == 0: "zero" | is nil: "nil" |: "other"
        """
        ),
        ("string", "nil"),
        None,
        id="compound-is",
    ),
    pytest.param(
        dedent(
            """\
            s := "abc123"
            s == "": "empty" | ~~ r"\\d+": "digits" |: "plain"
        """
        ),
        ("string", "digits"),
        None,
        id="regex-arm-truthiness",
    ),
    pytest.param(
        dedent(
            """\
            ready := false
            x := 1
            x > 5: "big" | not ready: "not-ready" |: "else"
        """
        ),
        ("string", "not-ready"),
        None,
        id="not-prefix-stays-ordinary-condition",
    ),
    pytest.param(
        dedent(
            """\
            x := -3
            x < -5: "very" | < -1: "some" |: "none"
        """
        ),
        ("string", "some"),
        None,
        id="negative-rhs-needs-space",
    ),
    pytest.param(
        dedent(
            """\
            fn f(lo, hi):
              1 < lo: return lo
                > hi
              return 9
            f(5, 3)
        """
        ),
        ("bool", True),
        None,
        id="indented-comparator-stays-continuation",
    ),
    pytest.param(
        dedent(
            """\
            ready := true
            x := 7
            ready and x < 1: "a" | > 5: "b"
        """
        ),
        None,
        ParseError,
        id="logical-head-rejected",
    ),
    pytest.param(
        dedent(
            """\
            x := 7
            x > 0, < 10: "a" | > 20: "b"
        """
        ),
        None,
        ParseError,
        id="ccc-head-rejected",
    ),
    pytest.param(
        dedent(
            """\
            log := ""
            fn out(v):
              log += v
              false
            flag := false
            call out:
              flag: log += "flag" | > "e": log += "x"
            log
        """
        ),
        ("string", "e"),
        None,
        id="call-block-emit-after-ineligible-head",
    ),
    pytest.param(
        dedent(
            """\
            log := ""
            fn out(v): log += v
            x := 7
            call out:
              x < 0: > "neg" | > 5: > "big"
            log
        """
        ),
        ("string", "big"),
        None,
        id="call-block-cmp-arm-after-eligible-head",
    ),
    pytest.param(
        dedent(
            """\
            log := ""
            fn out(v):
              log += v
              true
            x := 3
            call out:
              x < 0: log += "neg" | (> "e"): log += "!"
            log
        """
        ),
        ("string", "e!"),
        None,
        id="call-block-parenthesized-emit-condition",
    ),
    pytest.param(
        dedent(
            """\
            s := "HELLO"
            s == "": "empty" | == .upper(): "upper" |: "mixed"
        """
        ),
        ("string", "upper"),
        None,
        id="dot-in-arm-rhs-follows-explicit-lhs-anchor",
    ),
    pytest.param(
        dedent(
            """\
            s := "AB"
            other := "cd"
            s == other: "head" | == .upper(): "arm" |: "else"
        """
        ),
        ("string", "arm"),
        None,
        id="head-rhs-does-not-retarget-arm-anchor",
    ),
    pytest.param(
        dedent(
            """\
            fn chill(r):
              r.t = -10
              false
            out := ""
            for [{t: 5}]:
              .t > 90: out = "hot"
              | chill(.): out = "chilled"
              | < 0: out = "frost"
              |: out = "ok" + str(.t)
            out
        """
        ),
        ("string", "ok-10"),
        None,
        id="implicit-lhs-saved-despite-mutation",
    ),
    pytest.param(
        dedent(
            """\
            calls := 0
            fn reading():
              calls += 1
              5
            out := ""
            (reading() < 1): out = "low" | > 3: out = "high"
            out + str(calls)
        """
        ),
        ("string", "high1"),
        None,
        id="parenthesized-head-eligible",
    ),
    pytest.param(
        dedent(
            """\
            x := 5
            out := ""
            x < 1: out = "low"
            | >
                3: out = "high"
            out
        """
        ),
        ("string", "high"),
        None,
        id="rhs-on-continuation-line",
    ),
    pytest.param(
        dedent(
            """\
            x := 5
            out := ""
            (x < 1): out = "low"
            | >
                3: out = "high"
            out
        """
        ),
        ("string", "high"),
        None,
        id="parenthesized-head-with-continued-rhs",
    ),
    pytest.param(
        dedent(
            """\
            calls := 0
            fn reading():
              calls += 1
              5
            out := ""
            reading() > 3: out = "high" | < undefined_name: out = "low"
            out + str(calls)
        """
        ),
        ("string", "high1"),
        None,
        id="unreached-arm-may-name-undefined-variable",
    ),
    pytest.param(
        dedent(
            """\
            out := ""
            for [-5, 3, 15, 40]:
              . < 0: out += "F"
              | >= 0, < 10: out += "C"
              | >= 10, < 25: out += "M"
              |: out += "H"
            out
        """
        ),
        ("string", "FCMH"),
        None,
        id="arm-ccc-range",
    ),
    pytest.param(
        dedent(
            """\
            out := ""
            for [-1, 50, 200]:
              . == 0: out += "z"
              | < 0, or > 100: out += "x"
              |: out += "i"
            out
        """
        ),
        ("string", "xix"),
        None,
        id="arm-ccc-or-leg",
    ),
    pytest.param(
        dedent(
            """\
            attempts := 1
            out := ""
            for [200, 503, 503]:
              . == 200: out += "ok"
              | >= 500 and attempts < 2:
                attempts += 1
                out += "retry"
              | >= 500: out += "fail"
            out
        """
        ),
        ("string", "okretryfail"),
        None,
        id="arm-and-tail",
    ),
    pytest.param(
        dedent(
            """\
            x := 3
            x < 0: "neg" | > 5 or x == 3: "big-or-three" |: "other"
        """
        ),
        ("string", "big-or-three"),
        None,
        id="arm-or-tail-precedence",
    ),
    pytest.param(
        dedent(
            """\
            fn boom(): throw "and-tail ran"
            x := 1
            x < 0: "neg" | > 5 and boom(): "big" |: "small"
        """
        ),
        ("string", "small"),
        None,
        id="arm-and-tail-short-circuits",
    ),
    pytest.param(
        dedent(
            """\
            calls := 0
            fn reading():
              calls += 1
              7
            out := ""
            reading() < 0: out = "neg"
            | > 100: out = "huge"
            | >= 0, < 10 and calls == 1: out = "digit"
            out + str(calls)
        """
        ),
        ("string", "digit1"),
        None,
        id="arm-ccc-and-tail-lhs-once",
    ),
    pytest.param(
        dedent(
            """\
            fn sign(v):
              v < 0: "n" | > 0: "p" |: "z"
            x := 5
            x < 0: "neg" | > 0 and sign(0) == "z": "pos" |: "bad"
        """
        ),
        ("string", "pos"),
        None,
        id="arm-tail-calls-guard-with-arms",
    ),
    pytest.param(
        dedent(
            """\
            cmd := "zap"
            ready := true
            cmd == "q": "quit" | not in ["a"] and ready: "unknown" |: "run"
        """
        ),
        ("string", "unknown"),
        None,
        id="arm-compound-op-and-tail",
    ),
    pytest.param(
        dedent(
            """\
            x := 5
            x < 0: "head" | == 5, or == 9, and == 10: "arm" |: "else"
        """
        ),
        ("string", "arm"),
        None,
        id="arm-ccc-and-binds-tighter-than-or",
    ),
    pytest.param(
        dedent(
            """\
            x := 5
            x < 0: "head" | == 0, or 5: "arm"
        """
        ),
        None,
        ParseError,
        id="arm-ccc-or-requires-comparator",
    ),
]


@pytest.mark.parametrize("source, expectation, expected_exc", CLAMP_CASES + SCENARIOS)
def test_guard_comparison_arms(source: str, expectation, expected_exc) -> None:
    run_runtime_case(source, expectation, expected_exc)


@pytest.mark.parametrize(
    "arm, line, col",
    [
        pytest.param('| > "bad": 3', 3, 3, id="comparison-error-at-arm-operator"),
        pytest.param("| > missing: 3", 3, 5, id="operand-error-keeps-own-span"),
        pytest.param('| > 0, < "bad": 3', 3, 8, id="ccc-leg-error-at-its-operator"),
        pytest.param(
            "| > fan {1, 2}, < fan {1, 2, 3}: 3",
            3,
            17,
            id="ccc-combine-error-at-introducing-leg",
        ),
    ],
)
def test_comparison_arm_error_location(arm: str, line: int, col: int) -> None:
    source = f"5 < 1: 1\n| > 9: 2\n{arm}\n"

    with pytest.raises(ShakarRuntimeError) as excinfo:
        run(source)

    span = excinfo.value.context.span
    assert span is not None
    assert (span.line, span.column) == (line, col)
