"""0889 契约（0888 §5.3 D-1「钉死」动作）：单调保护旗标在 P-2 默认路径上
是**行为语义空操作、结构标记仍有效**。

性质：负结果契约兼变更触发器。若未来任何单元（含 VT 收紧单元）恢复了旗标
在信任根 `validate.py` 默认路径上的行为语义，本测试变红，强制重新登记。

判别力边界（0888 §5.3 末段，逐字继承）：本契约钉的是**已落地的 P-2 行为**，
故**无红阶段**；其反向判别力由「回退编辑 1 则必红」的反向核验（V-4）承担。

范围限定（0885 §4.2）：只限信任根 `validate.py` 默认路径。VT 旁路
`validate_tolerant.py:66` 旗标仍活，本契约不覆盖、也不声称覆盖。
本契约不升级任何能力门，不证明有效 RSI。

**禁止**断言两 trace 的完整 JSON 相等——那会因 propose meta 差异而恒假，
属恒假判据（项目禁区）。结构差异必须被断言为**存在**。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var  # noqa: E402
from causal_rsi.modify import (  # noqa: E402
    Evidence,
    ValidationConfig,
    self_modify_once,
    validate,
)
from causal_rsi.modify.rule import (  # noqa: E402
    _covered_counterexample_monotonic_enabled,
)
from causal_rsi.recursive import install_executable_propose_interface  # noqa: E402

NEW = "affine_fit,counterexample_offset"
V6_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 6,
    "covered_counterexample_monotonic": True,
    "affine_target_enabled": True,
}
V5_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 5,
    "affine_target_enabled": True,
}
INTERCEPT_BODY = Op("add", (Var("x"), Lit(2)))  # y = x+2
P5 = {"p5": {"x": 5}}


def _variable_graph(body):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def _installed(body, *, monotonic):
    return install_executable_propose_interface(
        _variable_graph(body),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=monotonic,
        affine_target_enabled=True,
    )


def v6(body=INTERCEPT_BODY):
    return _installed(body, monotonic=True)


def v5(body=INTERCEPT_BODY):
    return _installed(body, monotonic=False)


def e3():
    """与 tests/recursive/test_q5_stability.py 的 e3() 冻结值逐字节一致。"""
    return (
        Evidence("h4", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c4", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
        Evidence("c5", "counterexample", {"x": 4}, {"y": 6, "z": 12}),
    )


def _run(graph, ev):
    return self_modify_once(
        graph,
        ev,
        P5,
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
    )


def _behavior(trace):
    """行为投影：不含 propose meta、不含图哈希（结构差异另行断言）。"""
    return {
        "status": trace.status,
        "candidate_ids": [item.candidate_id for item in trace.candidates],
        "candidate_bodies": [item.to_json() for item in trace.candidates],
        "gaps": [gap.to_json() for gap in trace.gaps],
        "events": [event.kind for event in trace.event_log.events],
        "passed": [report.passed for report in trace.validations],
        "gate_reasons": [
            [(gate.name, gate.reason, gate.passed) for gate in report.gates]
            for report in trace.validations
        ],
    }


def test_flag_reader_still_distinguishes_v6_from_v5():
    # 旗标读取器本身仍有效（空操作发生在消费端，不是读取端）。
    assert _covered_counterexample_monotonic_enabled(v6()) is True
    assert _covered_counterexample_monotonic_enabled(v5()) is False


def test_structural_mark_remains_effective():
    # 结构标记仍有效：meta 与图哈希必须**不同**。若此断言变红，说明旗标被
    # 完全移除（比空操作更强的变更），同样须重新登记。
    g6, g5 = v6(), v5()
    assert g6.node("propose").meta == V6_META
    assert g5.node("propose").meta == V5_META
    assert g6.node("propose").meta != g5.node("propose").meta
    assert g6.content_hash() != g5.content_hash()
    assert g6.to_json() != g5.to_json()


def test_validate_gates_identical_across_flag():
    # 同证据、同候选：四关 name/passed/reason 逐项相同。
    ev = e3()
    t6, t5 = _run(v6(), ev), _run(v5(), ev)
    assert len(t6.candidates) == len(t5.candidates) > 0
    for cand in t6.candidates:
        r6 = validate(v6(), cand, ev, P5)
        r5 = validate(v5(), cand, ev, P5)
        assert r6.passed == r5.passed
        assert [
            (gate.name, gate.passed, gate.reason) for gate in r6.gates
        ] == [
            (gate.name, gate.passed, gate.reason) for gate in r5.gates
        ]


def test_self_modify_once_behavior_identical_across_flag():
    # 拒绝路径（E3 无解宇宙）与采纳路径（同装置有解宇宙）各测一遍：
    # 后者保证「行为等价」不是靠双双失败而空洞成立。
    e7 = (
        Evidence("h7", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c7", "counterexample", {"x": 2}, {"y": 7, "z": 14}),
    )
    for ev in (e3(), e7):
        t6, t5 = _run(v6(), ev), _run(v5(), ev)
        assert _behavior(t6) == _behavior(t5)
        # 结构差异必须存在（禁止断言完整 JSON 相等）。
        assert t6.to_json() != t5.to_json()
        assert t6.final_graph.content_hash() != t5.final_graph.content_hash()
        assert t6.final_graph.node("propose").meta == V6_META
        assert t5.final_graph.node("propose").meta == V5_META
    # 采纳路径确实发生过 apply（否则上面的等价性无判别力）。
    assert _run(v6(), e7).status == "applied"
    assert _run(v5(), e7).status == "applied"
    assert _run(v6(), e3()).status == "no_valid_candidate"


def test_five_round_chain_behavior_identical_across_flag():
    # 链式 5 轮：逐轮行为投影相同（原 S1↔S3 差分的直接替代见证）。
    ev = e3()
    cur6, cur5 = v6(), v5()
    for _ in range(5):
        t6, t5 = _run(cur6, ev), _run(cur5, ev)
        assert _behavior(t6) == _behavior(t5)
        assert t6.to_json() != t5.to_json()
        cur6, cur5 = t6.final_graph, t5.final_graph