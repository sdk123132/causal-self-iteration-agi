"""P-2（四关收紧：全证据精确一致）先契约后实现的契约测试。

预注册：docs/0881 §2（两处编辑）＋ docs/0885 §4.1／§5.2.7（红绿顺序），
构造逐字沿用 docs/0882 §5.2（A1 与 A4b，A4b 含 y 键）。

红绿纪律（0885 §5.2.7）：
  本文件必须先在**未修改**的 validate.py 上运行且两项均失败（红），
  红输出落盘登记后，方可实施 §2 两处编辑；实施后两项必须通过（绿）。
  红阶段不红 → 停止，判 APPARATUS_FAIL。

两项契约各自只钉一处编辑的判别力：
  test_a1_covered_counterexample_must_not_regress  → 编辑 1（反例侧去 monotonic 合取）
  test_a4b_history_must_be_exactly_explained       → 编辑 2（history 侧新增 history_not_explained）

范围限定：仅信任根 validate.py 的默认路径；validate_tolerant.py 旁路不在本契约范围。
"""
from __future__ import annotations

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import CandidatePatch, Evidence, validate

V5_META = "counterexample_offset,affine_fit"

PROBES = {"probe_a": {"r": 3}, "probe_b": {"r": 4}}


def _variable(nid: str, body: object, inputs: tuple[str, ...] = ()) -> Node:
    return Node(nid, "variable", inputs, body, {})


def _wrong_graph() -> CausalIR:
    """误图 m = -6r、y = m + 3，提议器为 v5 元串（无 covered_counterexample_monotonic 旗标）。"""
    return CausalIR([
        _variable("r", Lit(0)),
        _variable("m", Op("mul", (Lit(-6), Var("r"))), ("r",)),
        _variable("y", Op("add", (Var("m"), Lit(3))), ("m",)),
        _variable("propose", Lit(V5_META)),
    ])


def _cand_r2_plus_r(eid: str) -> CandidatePatch:
    """候选 m = r*r + r。"""
    return CandidatePatch(
        eid, "m", Op("add", (Op("mul", (Var("r"), Var("r"))), Var("r")))
    )


def _gate(report: object, name: str) -> object:
    for gate in report.gates:
        if gate.name == name:
            return gate
    raise AssertionError(f"报告缺少 {name} 关")


def test_a1_covered_counterexample_must_not_regress():
    """A1：反例点已被当前图覆盖时，候选在该点取值不一致必须被拒。

    误图 m=-6r：r=1 → -6（expected 2，未覆盖）；r=-2 → 12（expected 12，已覆盖）。
    候选 m=r²+r：r=1 → 2（新增覆盖）；r=-2 → 2（与已覆盖的 12 不一致）。
    v5 无 monotonic 旗标，故基线放行；P-2 编辑 1 后必须拒。
    """
    evidence = (
        Evidence("h", "history", {"r": 0}, {"r": 0, "m": 0, "y": 3}),
        Evidence("c1", "counterexample", {"r": 1}, {"r": 1, "m": 2, "y": 5}),
        Evidence("c2", "counterexample", {"r": -2}, {"r": -2, "m": 12, "y": 15}),
    )
    report = validate(_wrong_graph(), _cand_r2_plus_r("a1"), evidence, PROBES)
    ep = _gate(report, "explanatory_power")
    assert report.passed is False
    assert ep.passed is False
    assert ep.reason == "covered_counterexample_regressed"


def test_a4b_history_must_be_exactly_explained():
    """A4b：history 点未被当前图覆盖且候选取值不等于 expected 时必须被拒。

    history expected m=7／y=10；误图在 r=0 给 m=0／y=3（未覆盖），
    候选在 r=0 亦给 m=0／y=3（不等于 expected）。
    基线只要求「不回退」，未覆盖点无不回退可言故放行；P-2 编辑 2 后必须拒。
    """
    evidence = (
        Evidence("h", "history", {"r": 0}, {"r": 0, "m": 7, "y": 10}),
        Evidence("c1", "counterexample", {"r": 1}, {"r": 1, "m": 2, "y": 5}),
    )
    report = validate(_wrong_graph(), _cand_r2_plus_r("a4b"), evidence, PROBES)
    ep = _gate(report, "explanatory_power")
    assert report.passed is False
    assert ep.passed is False
    assert ep.reason == "history_not_explained"
