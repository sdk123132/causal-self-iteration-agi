"""M0-2 append-only CausalIR 版本 history 契约。纲领坐标：Q1/L0。"""

import copy
import json

import pytest

from causal_rsi.ir import CausalIR, CausalIRHistory, Lit, Node


def graph(value: object = 0, **meta: object) -> CausalIR:
    return CausalIR([Node("a", "variable", (), Lit(value), meta)])


def three_versions() -> tuple[CausalIRHistory, CausalIR, CausalIR, CausalIR]:
    first = graph(0, source="first")
    second = graph(1, source="second")
    third = graph(2, source="third")
    history = CausalIRHistory(first)
    history.append(second)
    history.append(third)
    return history, first, second, third


def test_empty_history_roundtrip_and_empty_replay_contract() -> None:
    history = CausalIRHistory()

    assert len(history) == 0
    assert history.versions == ()
    assert history.head is None
    assert history.verify()
    assert history.to_dict() == {"versions": []}
    assert history.to_json() == '{"versions":[]}'
    assert CausalIRHistory.from_json(history.to_json()).to_dict() == history.to_dict()
    with pytest.raises(ValueError, match="空 history"):
        history.replay()


def test_content_hash_versions_form_an_append_only_parent_chain() -> None:
    history, first, second, third = three_versions()

    versions = history.versions
    assert [item.content_hash for item in versions] == [
        first.content_hash(),
        second.content_hash(),
        third.content_hash(),
    ]
    assert [item.parent_hash for item in versions] == [
        None,
        first.content_hash(),
        second.content_hash(),
    ]
    assert history.head == versions[-1]
    assert history.verify()


def test_semantically_identical_head_append_is_idempotent() -> None:
    nodes = [
        Node("b", "variable", (), Lit(0), {"x": 1, "y": 2}),
        Node("a", "variable", (), Lit(0), {}),
    ]
    history = CausalIRHistory(CausalIR(nodes))
    before = history.to_json()
    original_head = history.head

    returned = history.append(CausalIR(reversed(nodes)))

    assert returned is original_head
    assert len(history) == 1
    assert history.to_json() == before


def test_old_duplicate_content_is_rejected_atomically() -> None:
    history, first, second, _ = three_versions()
    before = history.to_json()

    with pytest.raises(ValueError, match="重复历史内容"):
        history.append(first)
    with pytest.raises(ValueError, match="重复历史内容"):
        history.append(second)

    assert history.to_json() == before


@pytest.mark.parametrize(("first", "second"), [(1, True), (0.0, -0.0)])
def test_type_and_signed_zero_changes_create_distinct_versions(first, second) -> None:
    history = CausalIRHistory(graph(first))
    history.append(graph(second))

    assert len(history) == 2
    assert history.versions[0].content_hash != history.versions[1].content_hash
    assert history.replay() == graph(second)


def test_version_diff_has_explicit_direction_and_empty_self_diff() -> None:
    history, first, _, third = three_versions()

    assert history.diff(first.content_hash(), third.content_hash()) == first.diff(third)
    assert history.diff(third.content_hash(), first.content_hash()) == third.diff(first)
    assert history.diff(first.content_hash(), first.content_hash()) == {
        "added": [],
        "removed": [],
        "changed": [],
    }
    with pytest.raises(KeyError, match="未知版本哈希"):
        history.diff(first.content_hash(), "0" * 64)


def test_replay_defaults_to_head_and_returns_isolated_graph_snapshots() -> None:
    history, first, _, third = three_versions()

    assert history.replay() == third
    assert history.replay(first.content_hash()) == first
    replayed = history.replay(first.content_hash())
    replayed._index["a"].meta["source"] = "external-mutation"
    exposed = history.versions[0].graph
    exposed._index["a"].meta["source"] = "another-mutation"

    assert history.replay(first.content_hash()) == first
    assert history.verify()


def test_serialization_roundtrip_preserves_chain_and_export_is_fresh() -> None:
    history, first, _, third = three_versions()
    exported = history.to_dict()
    exported["versions"][0]["graph"]["nodes"][0]["meta"]["source"] = "changed"

    assert history.replay(first.content_hash()) == first
    restored = CausalIRHistory.from_json(history.to_json())
    assert restored.to_dict() == history.to_dict()
    assert restored.to_json() == history.to_json()
    assert restored.replay() == third
    assert [item.parent_hash for item in restored.versions] == [
        item.parent_hash for item in history.versions
    ]
    assert CausalIRHistory.from_dict(history.to_dict()).to_json() == history.to_json()


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        ([], TypeError, "必须是 dict"),
        ({}, ValueError, r"缺少=\['versions'\]"),
        ({"versions": [], "extra": 0}, ValueError, r"额外=\['extra'\]"),
        ({"versions": ()}, TypeError, "versions 必须是 list"),
        ({"versions": [0]}, TypeError, "版本记录必须是 dict"),
    ],
)
def test_history_deserialization_rejects_malformed_schema(value, error, match) -> None:
    with pytest.raises(error, match=match):
        CausalIRHistory.from_dict(value)


def test_deserialization_recomputes_hash_and_validates_every_parent() -> None:
    history, _, _, _ = three_versions()

    changed_graph = history.to_dict()
    changed_graph["versions"][1]["graph"]["nodes"][0]["body"]["value"] = 99
    with pytest.raises(ValueError, match="版本内容哈希不符"):
        CausalIRHistory.from_dict(changed_graph)

    forged_hash = history.to_dict()
    forged_hash["versions"][1]["content_hash"] = "0" * 64
    with pytest.raises(ValueError, match="版本内容哈希不符"):
        CausalIRHistory.from_dict(forged_hash)

    broken_parent = history.to_dict()
    broken_parent["versions"][2]["parent_hash"] = "0" * 64
    with pytest.raises(ValueError, match="父哈希不符"):
        CausalIRHistory.from_dict(broken_parent)

    bad_root = history.to_dict()
    bad_root["versions"][0]["parent_hash"] = "0" * 64
    with pytest.raises(ValueError, match="根版本 parent_hash 必须为 None"):
        CausalIRHistory.from_dict(bad_root)


def test_deserialization_rejects_duplicate_reordered_and_missing_versions() -> None:
    history, _, _, _ = three_versions()

    duplicated = history.to_dict()
    duplicated["versions"].append(copy.deepcopy(duplicated["versions"][1]))
    with pytest.raises(ValueError, match="重复版本内容哈希"):
        CausalIRHistory.from_dict(duplicated)

    reordered = history.to_dict()
    reordered["versions"][1], reordered["versions"][2] = (
        reordered["versions"][2],
        reordered["versions"][1],
    )
    with pytest.raises(ValueError, match="父哈希不符"):
        CausalIRHistory.from_dict(reordered)

    missing = history.to_dict()
    del missing["versions"][1]
    with pytest.raises(ValueError, match="父哈希不符"):
        CausalIRHistory.from_dict(missing)


def test_verify_and_replay_detect_in_memory_tampering() -> None:
    history, _, _, _ = three_versions()
    record = history._records[1]
    object.__setattr__(record, "parent_hash", "0" * 64)

    with pytest.raises(ValueError, match="父哈希不符"):
        history.verify()
    with pytest.raises(ValueError, match="父哈希不符"):
        history.replay()
    with pytest.raises(ValueError, match="父哈希不符"):
        history.append(graph(3))


def test_from_json_rejects_duplicate_keys_at_any_level() -> None:
    with pytest.raises(ValueError, match="重复键: 'versions'"):
        CausalIRHistory.from_json('{"versions":[],"versions":[]}')
    with pytest.raises(ValueError, match="顶层必须是 JSON 对象"):
        CausalIRHistory.from_json("[]")


def test_trusted_chain_hash_detects_tail_truncation() -> None:
    history, _, _, _ = three_versions()
    trusted_chain_hash = history.chain_hash
    truncated = history.to_dict()
    truncated["versions"].pop()

    restored = CausalIRHistory.from_dict(truncated)
    assert restored.verify()
    with pytest.raises(ValueError, match="链承诺哈希不符"):
        restored.verify(expected_chain_hash=trusted_chain_hash)
    with pytest.raises(ValueError, match="链承诺哈希不符"):
        CausalIRHistory.from_dict(truncated, expected_chain_hash=trusted_chain_hash)
    with pytest.raises(ValueError, match="链承诺哈希不符"):
        CausalIRHistory.from_json(
            json.dumps(truncated),
            expected_chain_hash=trusted_chain_hash,
        )
    assert CausalIRHistory.from_dict(
        history.to_dict(), expected_chain_hash=trusted_chain_hash
    ).to_json() == history.to_json()


def test_trusted_chain_hash_detects_coordinated_interior_rewrite() -> None:
    history, _, _, _ = three_versions()
    trusted_chain_hash = history.chain_hash
    rewritten = history.to_dict()
    replacement = graph(99, source="forged")
    rewritten["versions"][0]["graph"] = replacement.to_dict()
    rewritten["versions"][0]["content_hash"] = replacement.content_hash()
    rewritten["versions"][1]["parent_hash"] = replacement.content_hash()

    restored = CausalIRHistory.from_dict(rewritten)
    assert restored.verify()
    assert restored.head.content_hash == history.head.content_hash
    with pytest.raises(ValueError, match="链承诺哈希不符"):
        restored.verify(expected_chain_hash=trusted_chain_hash)
