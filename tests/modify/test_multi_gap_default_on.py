"""M5-147 契约：多 gap 容忍默认化（docs/0246）。先红后绿。"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var  # noqa: E402
from causal_rsi.modify import Evidence, self_modify_once  # noqa: E402

P = importlib.import_module("causal_rsi.modify.propose")
PROBES = {"p0": {"x": 0}, "p9": {"x": 9}}


def _carrier(b=3):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(b))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def _ev(eid, role, x, y):
    return Evidence(eid, role, {"x": x}, {"y": y, "z": 2 * y})


def _three_segment(b=3):
    """三段常数（多 gap）：history x=1 相容，x=3,5,7 各自与图不符。"""
    c = (1 + b, 11, 21)
    ev = (
        _ev("e1", "history", 1, c[0]),
        _ev("e2", "counterexample", 3, c[1]),
        _ev("e3", "counterexample", 5, c[2]),
        _ev("e4", "counterexample", 7, c[2]),
    )
    return _carrier(b), ev


def _single_gap(b=3):
    """单 gap（0182 P 形状）：history 相容、c1 相容、c2 偏移 ⇒ 恰一个 gap。"""
    ev = (
        _ev("h1", "history", 1, 1 + b),
        _ev("c1", "counterexample", 3, 3 + b),
        _ev("c2", "counterexample", 5, 5 + b + 2),
    )
    return _carrier(b), ev


# ---------- G1：默认值 ----------

def test_g1_default_flag_is_true():
    assert P._MULTI_GAP_TOLERANCE is True


# ---------- G2：多 gap 世界不再 propose_failed ----------

def test_g2_multi_gap_reaches_no_valid_candidate():
    graph, ev = _three_segment()
    trace = self_modify_once(graph, ev, PROBES, enabled=True)
    assert trace.status == "no_valid_candidate", trace.status


# ---------- G3：单 gap 世界（0889 P-2 范围闭合更新） ----------

def test_g3_single_gap_applies_affine_fit_under_numeric_equality():
    # 0889 P-2 范围闭合更新（0888 §4.2 #1）：函数名保留以稳定 test id，语义已变。
    # 旧断言：status=="applied"、apply 事件 candidate_id==["affine_fit"]。
    # 新语义：P-2 编辑 1 使「已覆盖反例必须精确一致」成为无条件约束——c1(x=3)
    #   已被 y=x+3 覆盖(6/12)，affine_fit 体 (x*1.5)+2.5 在该点取 7/14；
    #   counterexample_offset 体 x+5 在 h1(x=1) 取 6/12≠4/8 ⇒ 双候选均被拒。
    # 复核实测：两候选 all_exact=False ⇒ B 类（钉住旧语义），非 C 类。
    # 判别力损失登记：G2↔G3 差分塌缩（同为 no_valid_candidate），不可恢复。
    #   保护意图迁移落点＝本文件 test_g_temporary_off_still_raises（OFF 对照仍
    #   见证 propose_failed vs no_valid_candidate，容忍度旗标确有行为效果）。
    #   详见 docs/0889 §4。不得为制造假差分而改 G2。
    graph, ev = _single_gap()
    trace = self_modify_once(graph, ev, PROBES, enabled=True)
    assert trace.status == "no_valid_candidate", trace.status
    assert [event.kind for event in trace.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    assert [item.candidate_id for item in trace.candidates] == [
        "counterexample_offset", "affine_fit"
    ]
    assert [report.passed for report in trace.validations] == [False, False]
    for report in trace.validations:
        assert report.gates[1].reason == "covered_counterexample_regressed"
    assert trace.final_graph.to_json() == graph.to_json()
    # gap 检测先于 EP，冻结值不受 P-2 影响（V-3 实测确认）。
    assert trace.gaps[0].evidence_id == "c2"
    assert trace.gaps[0].actual == {"y": 8, "z": 16}
    assert trace.gaps[0].expected == {"y": 10, "z": 20}


# ---------- 可临时关闭（保留对拍能力） ----------

def test_g_temporary_off_still_raises(monkeypatch):
    P.bind_multi_gap_tolerance(False)
    try:
        graph, ev = _three_segment()
        trace = self_modify_once(graph, ev, PROBES, enabled=True)
        assert trace.status == "propose_failed"
    finally:
        P.bind_multi_gap_tolerance(True)
    assert P._MULTI_GAP_TOLERANCE is True
