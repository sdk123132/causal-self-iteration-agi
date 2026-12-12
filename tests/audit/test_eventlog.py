"""M0-4 append-only 事件日志哈希链与 replay 契约。纲领坐标：Q1/L0。"""

import re

import pytest

from causal_rsi.audit import EventLog, LoggedEvent


def sample_log() -> EventLog:
    log = EventLog()
    log.append("predict", {"graph": "g0", "value": 5})
    log.append("intervene", {"do": {"x": 10}, "value": 30})
    log.append("counterfactual", {"factual": {"x": 2}, "value": 39})
    return log


def test_empty_log_roundtrip_and_replay() -> None:
    log = EventLog()

    assert len(log) == 0
    assert log.events == ()
    assert log.head_hash is None
    assert log.replay() == ()
    assert log.verify()
    assert log.to_dict() == {"events": []}
    assert EventLog.from_json(log.to_json()).to_json() == log.to_json()


def test_event_hash_links_previous_event_and_replay_preserves_order() -> None:
    log = sample_log()
    events = log.events

    assert len(log) == 3
    assert events[0].previous_hash is None
    assert events[1].previous_hash == events[0].event_hash
    assert events[2].previous_hash == events[1].event_hash
    assert all(re.fullmatch(r"[0-9a-f]{64}", event.event_hash) for event in events)
    assert log.head_hash == events[-1].event_hash
    assert [kind for kind, _ in log.replay()] == ["predict", "intervene", "counterfactual"]
    assert log.replay()[0][1] == {"graph": "g0", "value": 5}


def test_identical_events_are_valid_and_have_distinct_chain_hashes() -> None:
    log = EventLog()
    first = log.append("mark", {"x": 1})
    second = log.append("mark", {"x": 1})

    assert first.event_hash != second.event_hash
    assert second.previous_hash == first.event_hash
    assert log.replay() == (("mark", {"x": 1}), ("mark", {"x": 1}))


def test_json_object_insertion_order_does_not_change_chain() -> None:
    left = EventLog()
    right = EventLog()
    left.append("predict", {"x": 1, "y": [True, 0.0]})
    right.append("predict", {"y": [True, 0.0], "x": 1})

    assert left.head_hash == right.head_hash
    assert left.to_json() == right.to_json()


def test_append_event_replay_and_export_use_defensive_payloads() -> None:
    payload = {"nested": {"values": [1, 2]}}
    log = EventLog()
    event = log.append("predict", payload)
    payload["nested"]["values"][0] = 99
    exposed = event.payload
    replayed = log.replay()
    exported = log.to_dict()
    exposed["nested"]["values"][0] = 98
    replayed[0][1]["nested"]["values"][0] = 97
    exported["events"][0]["payload"]["nested"]["values"][0] = 96

    assert event.payload == {"nested": {"values": [1, 2]}}
    assert log.replay()[0][1] == {"nested": {"values": [1, 2]}}


def test_log_dict_json_roundtrip_preserves_exact_chain() -> None:
    log = sample_log()

    assert EventLog.from_dict(log.to_dict()).to_json() == log.to_json()
    restored = EventLog.from_json(log.to_json())
    assert restored.to_json() == log.to_json()
    assert restored.head_hash == log.head_hash
    assert restored.replay() == log.replay()


@pytest.mark.parametrize("field", ["payload", "kind", "previous_hash", "event_hash"])
def test_deserialization_rejects_single_field_tampering(field: str) -> None:
    payload = sample_log().to_dict()
    if field == "payload":
        payload["events"][1][field]["value"] = 999
    elif field == "kind":
        payload["events"][1][field] = "predict"
    else:
        payload["events"][1][field] = "0" * 64

    with pytest.raises(ValueError, match="事件哈希不符"):
        EventLog.from_dict(payload)


def test_deserialization_rejects_reordered_events() -> None:
    payload = sample_log().to_dict()
    payload["events"][1], payload["events"][2] = payload["events"][2], payload["events"][1]

    with pytest.raises(ValueError, match="前一事件哈希不符"):
        EventLog.from_dict(payload)


def test_trusted_head_detects_truncation_and_coordinated_rewrite() -> None:
    log = sample_log()
    trusted_head = log.head_hash
    truncated = log.to_dict()
    truncated["events"].pop()
    restored = EventLog.from_dict(truncated)
    assert restored.verify()
    with pytest.raises(ValueError, match="日志头哈希不符"):
        restored.verify(expected_head_hash=trusted_head)
    with pytest.raises(ValueError, match="日志头哈希不符"):
        EventLog.from_dict(truncated, expected_head_hash=trusted_head)

    alternate = EventLog()
    alternate.append("predict", {"graph": "forged", "value": 5})
    alternate.append("intervene", {"do": {"x": 10}, "value": 30})
    alternate.append("counterfactual", {"factual": {"x": 2}, "value": 39})
    assert alternate.verify()
    with pytest.raises(ValueError, match="日志头哈希不符"):
        alternate.verify(expected_head_hash=trusted_head)
    with pytest.raises(ValueError, match="日志头哈希不符"):
        EventLog.from_json(alternate.to_json(), expected_head_hash=trusted_head)


def test_verify_and_replay_detect_in_memory_tampering() -> None:
    log = sample_log()
    object.__setattr__(log._events[1], "previous_hash", "0" * 64)

    with pytest.raises(ValueError, match="前一事件哈希不符"):
        log.verify()
    with pytest.raises(ValueError, match="前一事件哈希不符"):
        log.replay()
    with pytest.raises(ValueError, match="前一事件哈希不符"):
        log.append("later", {})


def test_invalid_append_is_atomic_and_kind_is_exact_string() -> None:
    log = sample_log()
    before = log.to_json()
    with pytest.raises(TypeError, match="kind 必须是字符串"):
        log.append(["predict"], {})
    with pytest.raises(TypeError, match=r"payload\.bad 含非 JSON 值"):
        log.append("predict", {"bad": object()})
    with pytest.raises(ValueError, match="kind 不得为空"):
        log.append(" ", {})
    assert log.to_json() == before


def test_arbitrary_precision_int_and_lone_surrogate_roundtrip() -> None:
    log = EventLog()
    log.append("edge", {"big": 10**5000, "text": chr(0xD800)})

    assert log.to_json().isascii()
    restored = EventLog.from_json(log.to_json())
    assert restored.replay() == log.replay()
    assert restored.head_hash == log.head_hash


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        ([], TypeError, "必须是 dict"),
        ({}, ValueError, "字段不符"),
        ({"events": ()}, TypeError, "events 必须是 list"),
        ({"events": [0]}, TypeError, "事件记录必须是 dict"),
    ],
)
def test_log_deserialization_rejects_malformed_schema(value, error, match) -> None:
    with pytest.raises(error, match=match):
        EventLog.from_dict(value)


def test_log_json_rejects_duplicate_keys_and_logged_event_requires_dict() -> None:
    with pytest.raises(ValueError, match="重复键: 'events'"):
        EventLog.from_json('{"events":[],"events":[]}')
    with pytest.raises(TypeError, match="事件记录必须是 dict"):
        LoggedEvent.from_dict([])
