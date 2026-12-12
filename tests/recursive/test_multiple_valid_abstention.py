"""0842/0843/0848：多解普通候选的默认关闭 no-apply 与受信 replay。"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from causal_rsi.audit.eventlog import _compute_event_hash
from causal_rsi.ir.expr import _canonical_json
from causal_rsi.modify.learned_order import affine_first_proposer, bound_proposer
from causal_rsi.modify.evidence import Evidence
from causal_rsi.modify.loop import ModificationTrace, self_modify_once
from causal_rsi.modify.replay import replay_modification
from causal_rsi.modify.validate import ValidationConfig

ROOT = Path(__file__).resolve().parents[2]
TASK_IDS = (
    "quadratic_a6:001", "quadratic_a6:002",
    "quadratic_a7:001", "quadratic_a7:002",
    "affine_q2:001", "affine_q2:002",
    "affine_q3:001", "affine_q3:002",
)


def load_module(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


M1 = load_module("m1_for_0846", "tests/audit/test_m1_integration.py")
Q = load_module("q_for_0846", "logs/automation/m8_q_overlap_d8.py")
G3 = load_module("g3_for_0846", "tests/recursive/test_g3_l3_acceptance.py")


def tasks_by_id():
    return {item["task_id"]: item for item in Q.build_tasks()}


def canonical_hash(trace: ModificationTrace):
    raw = trace.to_json().encode("utf-8")
    return len(raw), hashlib.sha256(raw).hexdigest()


def assert_replay(trace, graph, evidence, probes, *, rule=False):
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash)
    replayed = replay_modification(
        restored, graph, evidence, probes,
        allow_rule_modification=rule,
        expected_head_hash=trace.event_log.head_hash,
    )
    assert replayed.to_json() == trace.to_json()


def test_default_compatibility_exact_baselines():
    m1 = self_modify_once(
        M1.graph(), M1.evidence(), M1.probes(),
        enabled=True, rollback_after_apply=True)
    assert canonical_hash(m1) == (
        10269, "742df5463ec48320dbfdcc29e48ce4f66adaf802082865cf30c25da0ccb381b1")

    spec = tasks_by_id()["quadratic_a6:001"]
    ctx = Q.make_context(spec)
    with bound_proposer(affine_first_proposer()):
        old = self_modify_once(
            ctx["graph"], ctx["evidence"], ctx["probes"], enabled=True,
            rollback_after_apply=True, validation_config=ctx["config"])
        explicit_false = self_modify_once(
            ctx["graph"], ctx["evidence"], ctx["probes"], enabled=True,
            rollback_after_apply=True, validation_config=ctx["config"],
            abstain_on_multiple_valid=False)
        q2_ctx = Q.make_context(tasks_by_id()["affine_q2:001"])
        q2_default = self_modify_once(
            q2_ctx["graph"], q2_ctx["evidence"], q2_ctx["probes"], enabled=True,
            rollback_after_apply=True, validation_config=q2_ctx["config"])
    assert canonical_hash(old) == (
        12535, "63b4122ee8ca30405bb441a80e92940133914b3e8e96ca9631641366b25b560d")
    assert explicit_false.to_json() == old.to_json()
    assert canonical_hash(q2_default) == (
        12513, "0309f0cbb297072a6f36eb1d33d3eb27f30d9c2d381be6dec002bf4af889080a")

    g3 = G3.run(G3.graph(), rollback=True)
    assert canonical_hash(g3) == (
        13897, "5d564b5b95f1deef00c3ca3757147e25053f5508036dce1a67c07208ef5ecaf4")
    assert g3.to_dict()["schema"] == "causal-rsi-modification-trace-v2"


def test_historical_v1_roundtrip_and_trusted_replay():
    payload = json.loads((ROOT / "results/0814_real_loop_run1.json").read_text(encoding="utf-8"))
    saved = payload["tasks"][0]["arms"]["AFFINE_FIRST"]["trace"]
    raw = _canonical_json(saved)
    assert len(raw.encode()) == 12527
    assert hashlib.sha256(raw.encode()).hexdigest() == \
        "631c397dcc7401c7a59c68728caf9a1c3be995d6ba5b241d56b357c119b616e4"
    trace = ModificationTrace.from_json(raw)
    assert trace.to_json() == raw
    with bound_proposer(affine_first_proposer()):
        assert_replay(trace, trace.original_graph, trace.evidence, trace.probes)


def test_all_240_historical_jsonl_v2_roundtrip_only_not_replay():
    paths = (
        "results/0106_b3a_diagnostic_run1.jsonl",
        "results/0106_b3a_diagnostic_run2.jsonl",
        "results/0108_b3a_single_input_fallback_run1.jsonl",
        "results/0108_b3a_single_input_fallback_run2.jsonl",
        "results/0110_b3a_fallback_revalidation_run1.jsonl",
        "results/0110_b3a_fallback_revalidation_run2.jsonl",
    )
    count = 0
    none_count = 0
    first_raw = None
    for relative in paths:
        for line in (ROOT / relative).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            saved = json.loads(line)["trace"]
            if saved is None:
                none_count += 1
                continue
            assert saved["schema"] == "causal-rsi-modification-trace-v2"
            trace = ModificationTrace.from_dict(saved)
            assert trace.to_dict() == saved
            if first_raw is None:
                first_raw = trace.to_json()
            count += 1
    assert count == 240
    assert none_count == 28
    assert len(first_raw.encode("utf-8")) == 10060
    assert hashlib.sha256(first_raw.encode("utf-8")).hexdigest() == \
        "6ece8acf54a933efb7dbe1cf708c45781b6e545fa9a0b7e57dce5d2a94e2c385"
    # 本测试只承诺 240/240 canonical 往返，不声称 240 条均已受信 replay。


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_eight_fixed_multiple_valid_samples_no_apply_and_replay(task_id):
    ctx = Q.make_context(tasks_by_id()[task_id])
    original_json = ctx["graph"].to_json()
    original_evidence = [item.to_dict() for item in ctx["evidence"]]
    original_probes = json.loads(json.dumps(ctx["probes"], sort_keys=True))
    with bound_proposer(affine_first_proposer()):
        trace = self_modify_once(
            ctx["graph"], ctx["evidence"], ctx["probes"], enabled=True,
            rollback_after_apply=True, validation_config=ctx["config"],
            abstain_on_multiple_valid=True)
        assert trace.status == "abstained_multiple_valid"
        assert trace.to_dict()["schema"] == "causal-rsi-modification-trace-v3"
        assert trace.to_dict()["abstain_on_multiple_valid"] is True
        assert trace.applied_graph is None
        assert trace.final_graph.to_json() == original_json
        assert trace.original_graph.to_json() == original_json
        assert [c.candidate_id for c in trace.candidates] == [
            "counterexample_offset", "affine_fit", "quadratic_fit"]
        assert len(trace.validations) == 3
        passed = [r for r in trace.validations if r.passed]
        assert {r.candidate.candidate_id for r in passed} == {"affine_fit", "quadratic_fit"}
        assert all(all(gate.passed for gate in report.gates) for report in passed)
        bodies = [_canonical_json(r.candidate.body.to_dict()) for r in trace.validations]
        assert len(set(bodies)) == 3
        kinds = [event.kind for event in trace.event_log.events]
        assert kinds == ["detect", "propose", "validate", "validate", "validate",
                         "abstain_multiple_valid"]
        assert "apply" not in kinds and "rollback" not in kinds
        assert [item.to_dict() for item in ctx["evidence"]] == original_evidence
        assert json.loads(json.dumps(ctx["probes"], sort_keys=True)) == original_probes
        assert_replay(trace, ctx["graph"], ctx["evidence"], ctx["probes"])
        with pytest.raises(ValueError, match="abstain_on_multiple_valid"):
            replay_modification(
                ModificationTrace.from_json(trace.to_json()),
                ctx["graph"], ctx["evidence"], ctx["probes"],
                abstain_on_multiple_valid=False)


def test_unique_zero_disabled_no_gap_and_applied_controls():
    unique = self_modify_once(
        M1.graph(), M1.evidence(), M1.probes(), enabled=True,
        rollback_after_apply=True, abstain_on_multiple_valid=True)
    assert unique.status == "rolled_back"
    assert len([e for e in unique.event_log.events if e.kind == "apply"]) == 1

    zero = self_modify_once(
        M1.graph(), M1.evidence(), M1.probes(), enabled=True,
        validation_config=ValidationConfig(max_total_ast_nodes=9),
        abstain_on_multiple_valid=True)
    assert zero.status == "no_valid_candidate"
    assert not any(r.passed for r in zero.validations)
    assert "apply" not in [e.kind for e in zero.event_log.events]

    disabled = self_modify_once(
        M1.graph(), M1.evidence(), M1.probes(), enabled=False,
        abstain_on_multiple_valid=True)
    assert disabled.status == "disabled"

    covered = (
        M1.evidence()[0],
        M1.Evidence("c1", "counterexample", {"x": 2}, {"y": 3, "z": 6}),
    )
    no_gap = self_modify_once(
        M1.graph(), covered, M1.probes(), enabled=True,
        abstain_on_multiple_valid=True)
    assert no_gap.status == "no_gap"

    # 空候选池会被既有 no_valid_candidate 不变量拒绝；本单元不扩大该旧契约。

    applied = self_modify_once(
        M1.graph(), M1.evidence(), M1.probes(), enabled=True,
        rollback_after_apply=False, abstain_on_multiple_valid=True)
    assert applied.status == "applied"
    assert applied.applied_graph is not None


def test_propose_failed_control():
    def broken_proposer(graph, gaps, evidence):
        raise ValueError("intentional_propose_failure")

    with bound_proposer(broken_proposer):
        trace = self_modify_once(
            M1.graph(), M1.evidence(), M1.probes(), enabled=True,
            abstain_on_multiple_valid=True)
    assert trace.status == "propose_failed"
    assert trace.to_dict()["schema"].endswith("-v3")


def test_rule_precheck_and_one_passed_rule_control():
    ctx = Q.make_context(tasks_by_id()["affine_q2:001"])
    with bound_proposer(affine_first_proposer()):
        baseline = self_modify_once(
            ctx["graph"], ctx["evidence"], ctx["probes"], enabled=True,
            rollback_after_apply=True, validation_config=ctx["config"],
            allow_rule_modification=True)
        assert baseline.status == "rolled_back"
        assert len(baseline.candidates) == 4
        assert baseline.candidates[-1].candidate_id == "prefer_first_valid_affine_fit"
        assert baseline.validations[-1].passed is True
        assert [e.kind for e in baseline.event_log.events] == [
            "detect", "propose", "validate", "validate", "validate",
            "propose_rule", "validate", "apply", "rollback"]
        assert_replay(
            baseline, ctx["graph"], ctx["evidence"], ctx["probes"], rule=True)

        abstained = self_modify_once(
            ctx["graph"], ctx["evidence"], ctx["probes"], enabled=True,
            rollback_after_apply=True, validation_config=ctx["config"],
            allow_rule_modification=True, abstain_on_multiple_valid=True)
        assert abstained.status == "abstained_multiple_valid"
        assert len(abstained.candidates) == 3
        assert "propose_rule" not in [e.kind for e in abstained.event_log.events]
        assert_replay(
            abstained, ctx["graph"], ctx["evidence"], ctx["probes"], rule=True)


def test_one_ordinary_plus_rule_is_not_abstained():
    # G3.graph 已安装受信 propose 接口；直接使用默认绑定即可。
    trace = self_modify_once(
        G3.graph(), G3.evidence(), G3.probes(), enabled=True,
        rollback_after_apply=True, allow_rule_modification=True,
        abstain_on_multiple_valid=True)
    assert trace.status == "rolled_back"
    assert trace.to_dict()["schema"].endswith("-v3")
    assert len(trace.candidates) == 3
    assert [(report.candidate.candidate_id, report.passed)
            for report in trace.validations[:2]] == [
                ("counterexample_offset", False), ("affine_fit", True)]
    assert trace.validations[-1].candidate.candidate_id == "prefer_first_valid_affine_fit"
    assert trace.validations[-1].passed is True
    apply_payloads = [e.payload for e in trace.event_log.events if e.kind == "apply"]
    assert len(apply_payloads) == 1
    assert apply_payloads[0]["candidate"]["candidate_id"] == "prefer_first_valid_affine_fit"
    assert len([e for e in trace.event_log.events if e.kind == "apply"]) == 1
    assert_replay(
        trace, G3.graph(), G3.evidence(), G3.probes(), rule=True)


def test_replay_rejects_wrong_head_tampered_probes_and_evidence():
    ctx = Q.make_context(tasks_by_id()["affine_q2:001"])
    with bound_proposer(affine_first_proposer()):
        trace = self_modify_once(
            ctx["graph"], ctx["evidence"], ctx["probes"], enabled=True,
            validation_config=ctx["config"], abstain_on_multiple_valid=True)
        with pytest.raises(ValueError, match="日志头哈希"):
            replay_modification(
                ModificationTrace.from_json(trace.to_json()),
                ctx["graph"], ctx["evidence"], ctx["probes"],
                expected_head_hash="0" * 64)
        probes = {key: dict(value) for key, value in ctx["probes"].items()}
        probes["p7"]["x"] = 8
        with pytest.raises(ValueError):
            replay_modification(
                ModificationTrace.from_json(trace.to_json()),
                ctx["graph"], ctx["evidence"], probes)
        tampered_evidence = list(ctx["evidence"])
        item = tampered_evidence[0]
        tampered_evidence[0] = Evidence(
            item.eid, item.role, item.observations,
            {key: value + 1 if isinstance(value, (int, float)) else value
             for key, value in item.expected.items()})
        with pytest.raises(ValueError):
            replay_modification(
                ModificationTrace.from_json(trace.to_json()),
                ctx["graph"], tuple(tampered_evidence), ctx["probes"])


def test_tampered_abstain_payload_rejected_with_and_without_rehash():
    ctx = Q.make_context(tasks_by_id()["affine_q2:001"])
    with bound_proposer(affine_first_proposer()):
        trace = self_modify_once(
            ctx["graph"], ctx["evidence"], ctx["probes"], enabled=True,
            validation_config=ctx["config"], abstain_on_multiple_valid=True)
    saved = trace.to_dict()
    saved["event_log"]["events"][-1]["payload"]["passed_count"] = 99
    with pytest.raises(ValueError, match="事件哈希"):
        ModificationTrace.from_dict(saved)

    # 重新哈希并重建链头后，顶层承诺/不变量仍必须拒绝篡改。
    previous = None
    for event in saved["event_log"]["events"]:
        event["previous_hash"] = previous
        event["event_hash"] = _compute_event_hash(
            previous, event["kind"], event["payload"])
        previous = event["event_hash"]
    with pytest.raises(ValueError, match="弃权事件承诺"):
        ModificationTrace.from_dict(saved, expected_head_hash=previous)


def rehash_events(saved):
    previous = None
    for event in saved["event_log"]["events"]:
        event["previous_hash"] = previous
        event["event_hash"] = _compute_event_hash(
            previous, event["kind"], event["payload"])
        previous = event["event_hash"]
    return previous


def test_schema_flag_forgery_rejected():
    m1 = self_modify_once(
        M1.graph(), M1.evidence(), M1.probes(), enabled=True,
        rollback_after_apply=False)
    m1_v3 = self_modify_once(
        M1.graph(), M1.evidence(), M1.probes(), enabled=True,
        rollback_after_apply=False, abstain_on_multiple_valid=True)
    old = m1.to_dict()
    old["status"] = "abstained_multiple_valid"
    old["event_log"]["events"].append({
        "kind": "abstain_multiple_valid",
        "payload": {"passed_count": 2},
    })
    head = rehash_events(old)
    with pytest.raises(ValueError, match="未启用多解弃权"):
        ModificationTrace.from_dict(old, expected_head_hash=head)

    v3 = m1.to_dict()
    v3["schema"] = "causal-rsi-modification-trace-v3"
    v3["allow_rule_modification"] = False
    v3["abstain_on_multiple_valid"] = True
    del v3["abstain_on_multiple_valid"]
    with pytest.raises(ValueError, match="字段不符"):
        ModificationTrace.from_dict(v3)

    v3 = m1.to_dict()
    v3["schema"] = "causal-rsi-modification-trace-v3"
    v3["allow_rule_modification"] = False
    v3["abstain_on_multiple_valid"] = False
    with pytest.raises(ValueError, match="flag 绑定"):
        ModificationTrace.from_dict(v3)

    downgraded = m1_v3.to_dict()
    downgraded["schema"] = "causal-rsi-modification-trace-v1"
    del downgraded["allow_rule_modification"]
    del downgraded["abstain_on_multiple_valid"]
    with pytest.raises(ValueError):
        ModificationTrace.from_dict(downgraded, expected_head_hash=m1_v3.event_log.head_hash)
    with pytest.raises(ValueError, match="日志头哈希"):
        m1_v3.event_log.verify(expected_head_hash="0" * 64)

    missing_marker = m1_v3.to_dict()
    del missing_marker["event_log"]["events"][0]["payload"]["abstain_on_multiple_valid"]
    head = rehash_events(missing_marker)
    with pytest.raises(ValueError, match="首个事件必须绑定"):
        ModificationTrace.from_dict(missing_marker, expected_head_hash=head)

    combined = m1_v3.to_dict()
    del combined["event_log"]["events"][0]["payload"]["abstain_on_multiple_valid"]
    rehash_events(combined)
    original_head = m1_v3.event_log.head_hash
    combined["schema"] = "causal-rsi-modification-trace-v1"
    del combined["allow_rule_modification"]
    del combined["abstain_on_multiple_valid"]
    with pytest.raises(ValueError):
        ModificationTrace.from_dict(combined, expected_head_hash=original_head)

    with pytest.raises(ValueError, match="abstain_on_multiple_valid"):
        replay_modification(
            m1, M1.graph(), M1.evidence(), M1.probes(),
            abstain_on_multiple_valid=True)


def test_rule_flag_false_and_report_swap_forgeries_rejected():
    g3 = self_modify_once(
        G3.graph(), G3.evidence(), G3.probes(), enabled=True,
        rollback_after_apply=True, allow_rule_modification=True,
        abstain_on_multiple_valid=True)
    wrong_flag = g3.to_dict()
    wrong_flag["allow_rule_modification"] = False
    with pytest.raises(ValueError, match="不得出现 rule 事件"):
        ModificationTrace.from_dict(wrong_flag)

    # 用唯一普通通过的 G3 v3 rule 轨迹做报告交换攻击。
    swapped = g3.to_dict()
    swapped["validations"][0], swapped["validations"][1] = (
        swapped["validations"][1], swapped["validations"][0])
    for event in swapped["event_log"]["events"]:
        if event["kind"] != "validate":
            continue
        candidate_id = event["payload"]["report"]["candidate"]["candidate_id"]
        matching = next(report for report in swapped["validations"]
                        if report["candidate"]["candidate_id"] == candidate_id)
        event["payload"]["report"] = matching
    head = rehash_events(swapped)
    with pytest.raises(ValueError, match="按位置绑定"):
        ModificationTrace.from_dict(swapped, expected_head_hash=head)


def test_rehashed_structural_forgeries_rejected():
    applied = self_modify_once(
        M1.graph(), M1.evidence(), M1.probes(), enabled=True,
        rollback_after_apply=False, abstain_on_multiple_valid=True)
    assert applied.status == "applied"

    deleted_validate = applied.to_dict()
    index = next(i for i, event in enumerate(deleted_validate["event_log"]["events"])
                 if event["kind"] == "validate")
    del deleted_validate["event_log"]["events"][index]
    head = rehash_events(deleted_validate)
    with pytest.raises(ValueError, match="validate 事件数"):
        ModificationTrace.from_dict(deleted_validate, expected_head_hash=head)

    deleted_apply = applied.to_dict()
    index = next(i for i, event in enumerate(deleted_apply["event_log"]["events"])
                 if event["kind"] == "apply")
    del deleted_apply["event_log"]["events"][index]
    head = rehash_events(deleted_apply)
    with pytest.raises(ValueError, match="apply 计数必须恰为 1"):
        ModificationTrace.from_dict(deleted_apply, expected_head_hash=head)

    ctx = Q.make_context(tasks_by_id()["affine_q2:001"])
    with bound_proposer(affine_first_proposer()):
        q2 = self_modify_once(
            ctx["graph"], ctx["evidence"], ctx["probes"], enabled=True,
            rollback_after_apply=True, validation_config=ctx["config"],
            abstain_on_multiple_valid=True)
    inserted_rule = q2.to_dict()
    inserted_rule["status"] = "rolled_back"
    inserted_rule["applied_graph"] = inserted_rule["final_graph"]
    inserted_rule["event_log"]["events"].insert(-1, {
        "kind": "propose_rule",
        "payload": {"candidate": inserted_rule["candidates"][-1]},
    })
    head = rehash_events(inserted_rule)
    with pytest.raises(ValueError):
        ModificationTrace.from_dict(inserted_rule, expected_head_hash=head)


@pytest.mark.parametrize("rule", [False, True])
def test_bypass_mutation_reaches_apply_then_downstream_rejects(monkeypatch, rule):
    import causal_rsi.modify.loop as loop_module

    ctx = Q.make_context(tasks_by_id()["affine_q2:001"])
    apply_calls = []
    rule_validate_calls = []
    captured_kinds = []
    original_trace = loop_module.ModificationTrace
    original_apply = loop_module.apply_candidate
    original_validate = loop_module.validate

    class CapturingTrace(original_trace):
        def __init__(self, *args, **kwargs):
            event_log = args[12]
            captured_kinds.extend(event.kind for event in event_log.events)
            super().__init__(*args, **kwargs)

    def counting_apply(*args, **kwargs):
        apply_calls.append(1)
        return original_apply(*args, **kwargs)

    def counting_validate(graph, candidate, *args, **kwargs):
        if candidate.target == "propose":
            rule_validate_calls.append(1)
        return original_validate(graph, candidate, *args, **kwargs)

    monkeypatch.setattr(loop_module, "_multiple_valid_passed_ids", lambda reports: [])
    monkeypatch.setattr(loop_module, "ModificationTrace", CapturingTrace)
    monkeypatch.setattr(loop_module, "apply_candidate", counting_apply)
    monkeypatch.setattr(loop_module, "validate", counting_validate)
    with bound_proposer(affine_first_proposer()):
        with pytest.raises(ValueError, match="多解时必须弃权"):
            self_modify_once(
                ctx["graph"], ctx["evidence"], ctx["probes"], enabled=True,
                rollback_after_apply=True, validation_config=ctx["config"],
                allow_rule_modification=rule, abstain_on_multiple_valid=True)
    assert len(apply_calls) == 1
    assert len(rule_validate_calls) == (1 if rule else 0)
    assert "apply" in captured_kinds and "rollback" in captured_kinds
    assert ("propose_rule" in captured_kinds) is rule
    print(f"BYPASS_REACHED rule={rule} apply_calls={len(apply_calls)} "
          f"rule_validate_calls={len(rule_validate_calls)} kinds={captured_kinds}")
