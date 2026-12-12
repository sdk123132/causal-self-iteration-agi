"""M5-191：ConceptLoopResult 构造输入别名与冻结闭环读数契约。"""
from __future__ import annotations

import pytest

from causal_rsi.audit.eventlog import EventLog
from causal_rsi.concepts.guard import ConceptVerdict
from causal_rsi.concepts.loop import ConceptLoopResult


_TERMINALS = (
    "no_gap",
    "rejected_by_guard",
    "ladder_verification_failed",
    "installed_verified",
)
_VERDICT = ConceptVerdict(
    "concept_candidate_restricted",
    {
        "s2_affine_body": False,
        "s3_heldout_supported": True,
        "s4_affine_reachable": None,
    },
    {},
).to_json()
_LADDER = {
    "l1": {"baseline": 2, "installed": 4, "independent": 4},
    "l2": {"baseline": 3, "installed": 9, "independent": 9},
    "l3": {
        "factual_y": 4,
        "baseline": 2,
        "installed": 4,
        "independent": 4,
    },
}


def _seeded_log() -> EventLog:
    log = EventLog()
    log.append("seed", {"nested": {"value": 1}})
    return log


def _result(terminal_state: str, log: EventLog) -> ConceptLoopResult:
    installed = terminal_state == "installed_verified"
    return ConceptLoopResult(
        terminal_state,
        "y",
        "0" * 64,
        "1" * 64 if installed else None,
        None if terminal_state == "no_gap" else _VERDICT,
        log,
        _LADDER if installed else None,
    )


@pytest.mark.parametrize("terminal_state", _TERMINALS)
def test_constructor_snapshots_input_event_log(terminal_state: str) -> None:
    log = _seeded_log()
    result = _result(terminal_state, log)
    before = result.to_json()
    before_head = result.event_log.head_hash

    log.append("late", {"value": 2})

    assert len(log) == 2
    assert result.to_json() == before
    assert result.event_log.head_hash == before_head
    assert len(result.event_log.events) == 1


@pytest.mark.parametrize("terminal_state", _TERMINALS)
def test_result_json_roundtrip_preserves_all_terminals(terminal_state: str) -> None:
    result = _result(terminal_state, _seeded_log())
    restored = ConceptLoopResult.from_json(result.to_json())
    assert restored == result
    assert restored.terminal_state == terminal_state


def test_public_event_log_is_a_defensive_copy() -> None:
    result = _result("no_gap", _seeded_log())
    before = result.to_json()
    exported = result.event_log
    exported.append("late", {"value": 2})
    assert result.to_json() == before


def test_to_dict_event_log_is_a_defensive_copy() -> None:
    result = _result("no_gap", _seeded_log())
    before = result.to_json()
    exported = result.to_dict()
    exported["event_log"]["events"][0]["payload"]["nested"]["value"] = 99
    assert result.to_json() == before


def test_from_dict_input_is_a_defensive_copy() -> None:
    result = _result("no_gap", _seeded_log())
    before = result.to_json()
    raw = result.to_dict()
    restored = ConceptLoopResult.from_dict(raw)
    raw["event_log"]["events"][0]["payload"]["nested"]["value"] = 99
    assert restored.to_json() == before


def test_constructor_rejects_event_log_subclass() -> None:
    class DerivedLog(EventLog):
        pass

    with pytest.raises(TypeError, match="必须是 EventLog"):
        _result("no_gap", DerivedLog())


@pytest.mark.parametrize(
    ("terminal_state", "change"),
    (
        ("no_gap", {"verdict_json": _VERDICT}),
        ("rejected_by_guard", {"verdict_json": None}),
        ("no_gap", {"installed_hash": "1" * 64}),
        ("no_gap", {"ladder": _LADDER}),
    ),
)
def test_terminal_constraints_remain_enforced(
    terminal_state: str, change: dict[str, object]
) -> None:
    arguments = {
        "terminal_state": terminal_state,
        "target": "y",
        "original_hash": "0" * 64,
        "installed_hash": None,
        "verdict_json": None if terminal_state == "no_gap" else _VERDICT,
        "event_log": _seeded_log(),
        "ladder": None,
    }
    arguments.update(change)
    with pytest.raises(ValueError):
        ConceptLoopResult(**arguments)
