"""0115/0116：语义保持成本压缩的等价性契约（M5-34）。

T1-T5 按 0116 §0.7 冻结。旗标默认关闭；开启不得改变任何 E1-E6 输出，
私有篡改面三处真实测试模式必须继续可检出。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

from causal_rsi.audit import EventLog
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.ir.expr import expr_to_dict
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
)
from causal_rsi.modify.compression import (
    compression_enabled,
    set_compression_enabled,
)
from causal_rsi.recursive import install_readonly_recursive_interface

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "logs" / "automation"))
_SPEC = importlib.util.spec_from_file_location(
    "compression_measure_driver",
    _ROOT / "logs" / "automation" / "compression_measure.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_M = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_M)
H = _M.H
PRE_ANCHOR = _M.PRE_ANCHOR


@pytest.fixture()
def compression_flag():
    original = compression_enabled()
    yield
    set_compression_enabled(original)


def _m1_graph():
    return install_readonly_recursive_interface(CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(1))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ]))


def _m1_evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def _m1_probes():
    return {"p_minus": {"x": -1}, "p_plus": {"x": 3}}


def _positive(**kwargs):
    return self_modify_once(
        _m1_graph(), _m1_evidence(), _m1_probes(), enabled=True, **kwargs
    )


def _replay_v1(trace):
    return replay_modification(
        trace, _m1_graph(), _m1_evidence(), _m1_probes(),
        enabled=True, rollback_after_apply=True,
        validation_config=ValidationConfig(),
    )


def _rehash_events(forged):
    rehashed = EventLog()
    for event in forged["event_log"]["events"]:
        rehashed.append(event["kind"], event["payload"])
    forged["event_log"] = rehashed.to_dict()
    return rehashed


def _arm_behavior(pair):
    return {
        arm: {
            "trace_json": pair[arm]["trace_json"],
            "records": [
                {
                    "info_json": record["info_json"],
                    "probe_y": record["probe_y"],
                    "final_projection": record["final_projection"],
                    "final_graph": record["final_graph"],
                    "rounds": [
                        {
                            "status": r["status"],
                            "event_kinds": r["event_kinds"],
                            "applied_target": r["applied_target"],
                            "before_y": r["before_y"],
                            "after_y": r["after_y"],
                            "candidate_ids": r["candidate_ids"],
                            "replay_ok": r["replay_ok"],
                        }
                        for r in record["rounds"]
                    ],
                }
                for record in pair[arm]["records"]
            ],
        }
        for arm in ("direct", "recursive")
    }


def test_t1_default_off_and_off_state_matches_pre_anchor(compression_flag):
    # 设计澄清（0116 §1 披露）：pre 源码锚点属于实现前测量态，由 T6 对
    # results/0115_pre_*.jsonl 逐行核验；实现后 off 态的行为零漂移由 T2 对照承担。
    assert compression_enabled() is False
    with pytest.raises(TypeError):
        set_compression_enabled(1)
    with pytest.raises(TypeError):
        set_compression_enabled("true")
    for family in ("H131", "H137"):
        for version in ("V9", "V10"):
            pair = H._run_pair(family, version, tasks=_M.TASKS[family])
            H._assert_common_contract(pair)
            for arm in ("direct", "recursive"):
                assert (
                    pair[arm]["source_before"]["manifest_sha256"]
                    == pair[arm]["source_after"]["manifest_sha256"]
                )


def test_t2_on_off_equivalence_matrix(compression_flag):
    for family in ("H131", "H137"):
        for version in ("V9", "V10"):
            set_compression_enabled(False)
            off = H._run_pair(family, version, tasks=_M.TASKS[family])
            set_compression_enabled(True)
            on = H._run_pair(family, version, tasks=_M.TASKS[family])
            H._assert_common_contract(on)
            assert _arm_behavior(on) == _arm_behavior(off)
            for arm in ("direct", "recursive"):
                for rec_on, rec_off in zip(on[arm]["records"], off[arm]["records"]):
                    assert rec_on["final_graph"] == rec_off["final_graph"]
                    assert rec_on["final_projection"] == rec_off["final_projection"]


def test_t3_negative_paths_and_attack_classes_under_compression(compression_flag):
    set_compression_enabled(True)
    # 六终态代表：disabled / no_gap / no_valid_candidate / applied / rolled_back
    disabled = self_modify_once(_m1_graph(), _m1_evidence(), _m1_probes())
    assert disabled.status == "disabled"
    no_gap_evidence = (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 3, "z": 6}),
    )
    no_gap = self_modify_once(
        _m1_graph(), no_gap_evidence, _m1_probes(), enabled=True
    )
    assert no_gap.status == "no_gap"
    positive = _positive(rollback_after_apply=True)
    assert positive.status == "rolled_back"
    applied = _positive()
    assert applied.status == "applied"
    tight = ValidationConfig.from_dict({
        "max_total_ast_nodes": 9, "max_node_ast_nodes": 5, "max_total_ops": 3,
    })
    no_valid = self_modify_once(
        _m1_graph(), _m1_evidence(), _m1_probes(), enabled=True,
        validation_config=tight,
    )
    assert no_valid.status == "no_valid_candidate"
    # 历史未覆盖类型错误：精确消息逐字保持（0109 T1 先例同构）
    bad_evidence = (
        Evidence("T1-h1", "history", {"x": 0}, {"y": True, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )
    with pytest.raises(ValueError) as excinfo:
        self_modify_once(_m1_graph(), bad_evidence, _m1_probes(), enabled=True)
    assert "T1-h1" in str(excinfo.value)
    # 攻击类 1：旧哈希篡改（detect gap target）
    forged = positive.to_dict()
    forged["event_log"]["events"][0]["payload"]["gaps"][0]["target"] = "z"
    with pytest.raises(ValueError):
        ModificationTrace.from_dict(forged)
    # 攻击类 2：截断 + 受信头
    truncated = positive.to_dict()
    truncated["event_log"]["events"].pop()
    with pytest.raises(ValueError, match="日志头哈希不符"):
        ModificationTrace.from_dict(
            truncated, expected_head_hash=positive.event_log.head_hash
        )
    # 攻击类 3（M-EQ1）：合法重哈希后语义篡改必须被独立 replay 拒绝
    forged = positive.to_dict()
    forged["event_log"]["events"][2]["payload"]["report"]["gates"][1]["passed"] = True
    rehashed = _rehash_events(forged)
    forged_trace = ModificationTrace.from_dict(
        forged, expected_head_hash=rehashed.head_hash
    )
    with pytest.raises(ValueError, match="重放漂移"):
        _replay_v1(forged_trace)
    # 攻击类 4（M-EQ2）：applied 态 final_graph body 篡改 + 事件链同步重哈希，
    # 独立受信 replay 必须拒绝（rolled_back 态会被 final==original 不变量先行拒绝，
    # 不能见证语义重放层，故选 applied 态）。
    forged = applied.to_dict()
    for field in ("final_graph", "applied_graph"):
        for node in forged[field]["nodes"]:
            if node["nid"] == "y":
                node["body"] = expr_to_dict(Op("add", (Var("x"), Lit(99))))
    rehashed = _rehash_events(forged)
    forged_trace = ModificationTrace.from_dict(
        forged, expected_head_hash=rehashed.head_hash
    )
    with pytest.raises(ValueError, match="重放漂移"):
        replay_modification(
            forged_trace, _m1_graph(), _m1_evidence(), _m1_probes(),
            enabled=True, validation_config=ValidationConfig(),
        )
    # v2 递归 replay 正常路径在 on 态零漂移
    task = _M.TASKS["H131"][0]
    before = H._graph(task, H.OLD, "V9")
    forward = self_modify_once(
        before, task["evidence"], task["probes"], enabled=True,
        allow_rule_modification=True, validation_config=ValidationConfig(),
    )
    replayed = H._replay(forward, before, task, True)
    assert replayed.to_json() == forward.to_json()


def test_t4_private_tamper_modes_still_detected(compression_flag):
    set_compression_enabled(True)
    # 模式 1：Node 可变——_index 内 body 改写必须反映到 content_hash
    graph = _m1_graph()
    original_hash = graph.content_hash()
    graph._index["x"].body = Lit(7)
    assert graph.content_hash() != original_hash
    # 模式 2：meta 改写同理
    graph2 = _m1_graph()
    hash2 = graph2.content_hash()
    graph2._index["x"].meta["source"] = "external-mutation"
    assert graph2.content_hash() != hash2
    # 模式 3：object.__setattr__ 改 frozen 事件字段
    log = EventLog()
    log.append("detect", {"value": 1})
    log.append("propose", {"value": 2})
    object.__setattr__(log._events[1], "previous_hash", "0" * 64)
    with pytest.raises(ValueError, match="前一事件哈希不符"):
        log.verify()
    with pytest.raises(ValueError, match="前一事件哈希不符"):
        log.replay()
    with pytest.raises(ValueError, match="前一事件哈希不符"):
        log.append("later", {})
    # _events 整体替换为异链必须被受信头检出
    log2 = EventLog()
    log2.append("detect", {"value": 1})
    trusted_head = log2.head_hash
    other = EventLog()
    other.append("forged", {"value": 9})
    log2._events = other._events
    with pytest.raises(ValueError, match="日志头哈希不符"):
        log2.verify(expected_head_hash=trusted_head)


def test_t9_defensive_copy_pollution_witness(compression_flag):
    """M-EQ3 红见证：构造期共享引用变异必须污染内部状态并被本测试检出。

    合法实现下 LoggedEvent 构造深拷贝 payload、ModificationTrace 深拷贝
    event_log；外部篡改构造输入不得影响内部读数。
    """
    set_compression_enabled(True)
    payload = {"value": 1, "nested": {"k": 2}}
    log = EventLog()
    event = log.append("probe", payload)
    payload["value"] = 999
    payload["nested"]["k"] = 888
    assert event.payload == {"value": 1, "nested": {"k": 2}}
    assert log.replay() == (("probe", {"value": 1, "nested": {"k": 2}}),)
    # payload 读取器深拷贝：篡改取出的副本不得污染内部状态
    exposed = event.payload
    exposed["value"] = -1
    exposed["nested"]["k"] = -2
    assert event.payload == {"value": 1, "nested": {"k": 2}}
    assert log.verify()
    # trace 构造期事件链深拷贝：以含探针事件的 log 直接构造 trace，
    # 随后私有篡改该 log 的事件字段，trace 内部读数不得被污染。
    base = self_modify_once(_m1_graph(), _m1_evidence(), _m1_probes())
    carrier = EventLog()
    carrier.append("self_modify_disabled", {"original_hash": base.original_graph.content_hash()})
    probe_trace = ModificationTrace(
        base.original_graph, base.evidence, base.probes, False, False,
        ValidationConfig(), "disabled", (), (), (), None,
        base.original_graph, carrier,
    )
    inner_json = probe_trace.to_json()
    object.__setattr__(carrier._events[0], "previous_hash", "0" * 64)
    assert probe_trace.to_json() == inner_json


def test_t5_scope_boundary_cross_call_tamper_is_reflected(compression_flag):
    set_compression_enabled(True)
    graph = _m1_graph()
    first = self_modify_once(graph, _m1_evidence(), _m1_probes(), enabled=True)
    first_hash = first.original_graph.content_hash()
    # 调用间私有篡改外部图：下一次调用必须如实反映新内容，不得复用旧哈希。
    # 证据同步改为与新图一致的 h1（y=4,z=8），使闭环可执行、聚焦哈希边界。
    graph._index["y"].body = Op("add", (Var("x"), Lit(4)))
    tampered_evidence = (
        Evidence("h1", "history", {"x": 0}, {"y": 4, "z": 8}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )
    second = self_modify_once(graph, tampered_evidence, _m1_probes(), enabled=True)
    assert second.original_graph.content_hash() != first_hash
    assert second.original_graph.content_hash() == graph.content_hash()
    # trace 防御性深拷贝：篡改导出副本不得污染内部状态
    exported = second.final_graph
    exported._index["x"].body = Lit(123)
    assert second.final_graph.content_hash() != exported.content_hash()
    log_copy = second.event_log
    object.__setattr__(log_copy._events[0], "previous_hash", "0" * 64)
    assert second.event_log.verify()
