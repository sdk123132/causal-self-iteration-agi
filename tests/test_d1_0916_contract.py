"""0916/0918 契约：D1 养成可测性门——跨任务状态演化装置（先红后绿）。

冻结依据：
- `docs/0916_更正预注册_D1养成可测性门_按修法α新建跨任务状态演化装置_2026-12-06.md`
- `docs/0918_更正预注册_0916执行前更正吸收独立复审5非阻断_并复审登记_2026-12-06.md`（C-1～C-6）

本契约只检查**装置性质**，不产出科学判词、不跑正式双跑、不改 `src/`、不改封存件。
覆盖：
- 16 项复用对象的 `is`-同一性（0916 §2.5 / A1(i)）；
- 状态定义与行为哈希排除 `t`（§2.1，防恒真）；
- 状态转移规则 G/w/t（§2.3）；
- K=2 与排序键 `(-w[S], S)` 升序（§2.4 ＋ 0918 C-1）；
- 适应臂置换 π 的确定性、非恒等与重复标签边界（§2.6 ＋ 0918 C-5）；
- 种子块不交且避让 0–199（§7.2）；
- 预算逐项对称与闭环合计 1824（§7.3 / A1(iii)）；
- 判据常数 ε=δ=1/20、A0a ≥6/8、样本量 320/160、CI 冻结参数（§3/§4）；
- 判词树八叶齐备（§6 ＋ 0918 C-4）；
- D-量定义 `D = D_养 − D_适`（§2.7）；
- 留出测量不反馈（§2.7 硬断言）；
- 新装置默认关闭（硬规则 3）。

驱动缺失或性质不符即红（pytest 非 0）；实现后转绿。
"""
from __future__ import annotations

import hashlib
import json
import importlib.util
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_rsi.ir.expr import expr_from_dict  # noqa: E402
from causal_rsi.ir.graph import CausalIR  # noqa: E402
from causal_rsi.modify.validate import ValidationConfig  # noqa: E402

AUTO = ROOT / "logs" / "automation"
DRIVER_PATH = AUTO / "a_0916_d1_driver.py"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def d():
    """驱动缺失＝红态（契约先于实现）。"""
    assert DRIVER_PATH.exists(), f"驱动未实现：{DRIVER_PATH}"
    return _load(DRIVER_PATH, "a_0916_d1_driver")


@pytest.fixture(scope="module")
def ref():
    # 与驱动共用同一模块实例，才能做 is-同一性断言
    return _load(AUTO / "a_0872_driver.py", "a_0872_driver")


def _graph(coeff: int) -> CausalIR:
    return CausalIR.from_dict({"nodes": [
        {"nid": "r", "kind": "variable", "inputs": [], "body": {"type": "lit", "value": 0}, "meta": {}},
        {"nid": "m", "kind": "variable", "inputs": ["r"],
         "body": {"type": "op", "op": "mul",
                  "args": [{"type": "lit", "value": coeff}, {"type": "var", "name": "r"}]}, "meta": {}},
    ]})


# ---------- 1. 复用对象 is-同一性（A1(i)） ----------

REUSE_NAMES = ("PROPOSERS", "SK", "consistent_functions", "gen_tasks", "sample_skels", "task_seed",
               "PROBES", "CONFIG", "EVIDENCE", "WORLDS", "SCORE", "TASK_SEEDS", "_score",
               "DECISION_FIELDS", "integer_coeffs", "body")


def test_reuse_sixteen_is_identity(d, ref):
    assert len(REUSE_NAMES) == 16
    for name in REUSE_NAMES:
        assert hasattr(d, name), f"驱动缺少复用名 {name}"
        assert getattr(d, name) is getattr(ref, name), f"{name} 非同一对象（禁重新定义）"


def test_reuse_config_values(d, ref):
    assert d.CONFIG is ref.CONFIG
    assert d.CONFIG.to_dict() == ValidationConfig(24, 19, 10).to_dict()
    assert len(d.SK) == 23
    assert d.PROPOSERS is ref.PROPOSERS


# ---------- 2. 状态定义与行为哈希排除 t（§2.1） ----------

def test_state_hash_excludes_t(d):
    g = _graph(2)
    w = d.empty_w()
    h0 = d.behavior_hash(g, w)
    h1 = d.behavior_hash(g, w)
    assert h0 == h1 and len(h0) == 64
    # t 不入行为哈希：不同 t 同 (G,w) 必须同哈希
    assert d.event_hash(g, w, 0) != d.event_hash(g, w, 1)
    assert d.behavior_hash(g, w) == h0


def test_state_hash_sensitive_to_w_and_g(d):
    g = _graph(2)
    w0 = d.empty_w()
    w1 = d.bump(w0, d.SK[0])
    assert d.behavior_hash(g, w1) != d.behavior_hash(g, w0)
    assert d.behavior_hash(_graph(3), w0) != d.behavior_hash(g, w0)


def test_w_is_aligned_nonnegative_integer_tuple(d):
    w = d.empty_w()
    assert isinstance(w, tuple) and len(w) == len(d.W_KEYS)
    assert all(type(v) is int and v == 0 for v in w)
    w2 = d.bump(w, d.W_KEYS[3])
    assert w2[3] == 1 and sum(w2) == 1
    assert w[3] == 0  # 不可变


# ---------- 3. 状态转移（§2.3） ----------

def test_transition_applies_graph_and_counts_skeleton(d):
    g0 = _graph(2)
    g1 = _graph(5)
    st = (g0, d.empty_w(), 0)
    st2 = d.transition(st, g1, d.W_KEYS[0])
    assert st2[0] is g1
    assert st2[1][0] == 1 and sum(st2[1]) == 1
    assert st2[2] == 1


def test_transition_without_apply_keeps_state_but_advances_t(d):
    g0 = _graph(2)
    st = (g0, d.empty_w(), 7)
    st2 = d.transition(st, None, None)
    assert st2[0] is g0
    assert st2[1] == st[1]
    assert st2[2] == 8
    assert d.behavior_hash(st2[0], st2[1]) == d.behavior_hash(st[0], st[1])


# ---------- 4. K=2 与排序键（§2.4 ＋ C-1） ----------

def test_k_is_two(d):
    assert d.K == 2


def test_rank_key_ascending_by_neg_w_then_skeleton(d):
    skels = ((4, 3, 0), (3, 2, 0), (4,))
    w = d.empty_w()
    ranked = d.rank_candidates(skels, w)
    assert len(ranked) == 2
    assert ranked == ((3, 2, 0), (4,))  # w 全 0：按键升序＝骨架元组升序


def test_rank_prefers_higher_w(d):
    skels = ((4, 3, 0), (3, 2, 0), (4,))
    w = d.bump(d.empty_w(), (4, 3, 0))
    ranked = d.rank_candidates(skels, w)
    assert ranked[0] == (4, 3, 0)


def test_rank_tie_breaks_by_skeleton_ascending(d):
    # C-1：w 并列时骨架元组字典序升序（前缀短者在前）
    skels = ((4, 3, 0), (3, 2, 0), (4,))
    w = d.bump(d.bump(d.empty_w(), (4, 3, 0)), (4,))
    assert d.rank_candidates(skels, w) == ((4,), (4, 3, 0))


def test_rank_never_exceeds_candidates(d):
    one = ((3, 2, 0),)
    assert d.rank_candidates(one, d.empty_w()) == one


# ---------- 5. 置换 π（§2.6 ＋ C-5） ----------

def test_permutation_deterministic_and_preserves_multiset(d):
    labels = [3, 1, 4, 1, 5, 9]
    out1, ident1 = d.permute_expected(labels, 12345)
    out2, ident2 = d.permute_expected(labels, 12345)
    assert out1 == out2 and ident1 == ident2
    assert sorted(out1) == sorted(labels)
    assert out1 is not labels


def test_permutation_non_identity_for_distinct_labels(d):
    labels = [10, 20, 30, 40]
    out, ident = d.permute_expected(labels, 777)
    assert ident is False
    assert out != tuple(labels)


def test_permutation_repeated_labels_disclosed(d):
    # [a,b,a] 交换首尾可原样保留证据：必须如实报告 identical，不得静默
    labels = [5, 7, 5]
    out, ident = d.permute_expected(labels, 0)
    assert sorted(out) == sorted(labels)
    assert ident == (tuple(out) == tuple(labels))


# ---------- 6. 种子块（§7.2） ----------

def test_seed_blocks_disjoint_and_avoid_frozen_pool(d):
    blocks = d.SEED_BLOCKS
    assert set(blocks) == {"pre_interact", "pre_dev_holdout", "formal_interact", "formal_holdout"}
    spans = {k: tuple(v) for k, v in blocks.items()}
    assert spans["pre_interact"] == (220, 228)
    assert spans["pre_dev_holdout"] == (230, 250)
    assert spans["formal_interact"] == (200, 216)
    assert spans["formal_holdout"] == (300, 340)
    items = sorted(spans.items())
    for name, (lo, hi) in items:
        assert lo < hi
        assert lo >= 200, f"{name} 侵入 0872/0874 已用索引 0–199"
    for i, (n1, (lo1, hi1)) in enumerate(items):
        for n2, (lo2, hi2) in items[i + 1:]:
            assert hi1 <= lo2 or hi2 <= lo1, f"{n1} 与 {n2} 相交"


# ---------- 7. 预算对称（§7.3 / A1(iii)） ----------

def test_budget_symmetry_and_total(d):
    b = d.BUDGET
    assert b["cells"] == 8
    assert b["arms"] == 2
    assert b["holdout_states"] == 3
    assert b["pre_interact_per_cell_per_arm"] == 8
    assert b["pre_dev_holdout_per_cell"] == 20
    assert b["formal_interact_per_cell_per_arm"] == 16
    assert b["formal_holdout_per_cell"] == 40
    total = (b["cells"] * b["arms"] * b["pre_interact_per_cell_per_arm"]
             + b["cells"] * b["holdout_states"] * b["pre_dev_holdout_per_cell"]
             + b["cells"] * b["arms"] * b["formal_interact_per_cell_per_arm"]
             + b["cells"] * b["holdout_states"] * b["formal_holdout_per_cell"])
    assert total == 1824
    assert b["closed_loops"] == 1824
    assert b["holdout_n_formal"] == b["cells"] * b["formal_holdout_per_cell"] == 320
    assert b["holdout_n_pre"] == b["cells"] * b["pre_dev_holdout_per_cell"] == 160


def test_arms_identical_except_labels(d):
    spec = d.arm_spec("adaptive")
    ctrl = d.arm_spec("adaptation")
    assert spec["cells"] == ctrl["cells"]
    assert spec["interactions_per_cell"] == ctrl["interactions_per_cell"]
    assert spec["holdout_per_cell"] == ctrl["holdout_per_cell"]
    assert spec["K"] == ctrl["K"]
    assert spec["shuffle_expected"] is False and ctrl["shuffle_expected"] is True


# ---------- 8. 判据常数（§3/§4） ----------

def test_criteria_constants(d):
    c = d.CRITERIA
    assert c["A0a_cells"] == 8 and c["A0a_min_cells"] == 6
    assert c["epsilon"] == Fraction(1, 20)
    assert c["delta"] == Fraction(1, 20)
    assert c["holdout_n_formal"] == 320 and c["holdout_n_pre"] == 160
    assert c["ci_B"] == 10000 and c["ci_q"] == 0.95
    assert c["ci_seed_a0c"] == 920001
    assert c["ci_seed_a2"] == 920001
    assert c["ci_seed_a3"] == 920002
    assert c["K"] == 2
    assert c["resample_bound_a0"] == 160
    assert c["resample_bound_formal"] == 320
    assert c["percentile_idx"] == (250, 9750)
    assert c["ci_seed_a4"] == 920002


def test_trust_roots_include_frozen_apparatus(d):
    roots = d.trust_roots()
    assert "logs/automation/a_0872_driver.py" in roots
    assert len(roots) >= 10


# ---------- 9. 判词树八叶（§6 ＋ C-4） ----------

def test_verdict_tree_has_eight_leaves(d):
    expected = {
        "D1_养成量可测_SCOPED",
        "D1_养成量饱和不可测",
        "D1_养成与适应不可分",
        "D1_养成判别依赖出题器",
        "D1_ADAPTATION_CONTROL_HAS_GAIN",
        "D1_APPARATUS_NO_ADAPTATION_CONTROL",
        "D1_APPARATUS_NO_STATE_EVOLUTION",
        "D1_APPARATUS_FAIL",
    }
    assert set(d.VERDICTS) == expected
    assert len(d.VERDICTS) == 8


def test_verdict_p5_failure_is_apparatus_fail(d):
    # 0918 C-4：P5 失败（双跑不一致/重算 mismatch/不反馈断言失败/is-identity 失败）→ 技术性 fail-closed
    assert d.verdict_for({"p5": False}) == "D1_APPARATUS_FAIL"
    assert d.verdict_for({"a0a": False}) == "D1_APPARATUS_NO_STATE_EVOLUTION"
    assert d.verdict_for({"a0b": False}) == "D1_APPARATUS_FAIL"
    assert d.verdict_for({"a1": False}) == "D1_APPARATUS_NO_ADAPTATION_CONTROL"
    assert d.verdict_for({"a2": False}) == "D1_ADAPTATION_CONTROL_HAS_GAIN"
    assert d.verdict_for({"a4": False}) == "D1_养成判别依赖出题器"


# ---------- 10. D-量（§2.7） ----------

def test_normalized_gain_zero_denominator(d):
    assert d.normalized_gain(Fraction(0), Fraction(3)) == Fraction(0)
    assert d.normalized_gain(Fraction(10), Fraction(4)) == Fraction(3, 5)
    assert d.normalized_gain(Fraction(10), Fraction(10)) == Fraction(0)


def test_d_stat_is_exact_mean_difference(d):
    yang = [Fraction(1, 2), Fraction(1, 4)]
    shi = [Fraction(0), Fraction(1, 4)]
    out = d.d_stat(yang, shi)
    assert out["D_养"] == Fraction(3, 8)
    assert out["D_适"] == Fraction(1, 8)
    assert out["D"] == Fraction(1, 4)


# ---------- 11. 自助 CI 确定性与阶段界（§4 / C-3） ----------

def test_bootstrap_deterministic(d):
    vals = [Fraction(i - 5, 10) for i in range(320)]
    a = d.bootstrap_ci(vals, 920001, "formal")
    b = d.bootstrap_ci(vals, 920001, "formal")
    assert a == b
    lo, hi = a
    assert lo <= hi


def test_bootstrap_zero_vector_ci_is_zero(d):
    vals = [Fraction(0)] * 320
    assert d.bootstrap_ci(vals, 920001, "formal") == (Fraction(0), Fraction(0))
    assert d.bootstrap_ci([Fraction(0)] * 160, 920001, "a0") == (Fraction(0), Fraction(0))


def test_bootstrap_stage_bounds_enforced(d):
    with pytest.raises(ValueError):
        d.bootstrap_ci([Fraction(0)] * 320, 920001, "a0")
    with pytest.raises(ValueError):
        d.bootstrap_ci([Fraction(0)] * 160, 920001, "formal")


# ---------- 12. 留出测量不反馈（§2.7 硬断言） ----------

def test_holdout_measure_does_not_mutate_state(d):
    g = _graph(2)
    st = (g, d.empty_w(), 3)
    before = d.behavior_hash(st[0], st[1])
    measured = d.holdout_snapshot(st)
    assert measured["behavior_hash_before"] == measured["behavior_hash_after"] == before
    assert measured["rollback_after_apply"] is True
    assert d.behavior_hash(st[0], st[1]) == before


# ---------- 12. 交互证据构造（C-7，docs/0922 §3） ----------

@pytest.fixture(scope="module")
def tasks(d):
    return d.gen_tasks("A", 400, d.TASK_SEEDS["A"])


def test_c7_counts_and_r_points_preserved(d, tasks):
    g = tasks[200]["wrong"]
    for evname, n in (("E3", 3), ("E6", 6)):
        ev, _ = d.interaction_evidence(g, tasks[200], evname, "adaptive", 1)
        assert len(ev) == n
        orig = tasks[200]["evidence"][evname]
        assert [e.observations["r"] for e in ev] == [e.observations["r"] for e in orig]
        assert [e.eid for e in ev] == [e.eid for e in orig]


def test_c7_roles_unified_values_unchanged(d, tasks):
    g = tasks[221]["wrong"]
    ev, _ = d.interaction_evidence(g, tasks[220], "E3", "adaptive", 1)
    orig = tasks[220]["evidence"]["E3"]
    assert all(e.role == "counterexample" for e in ev)
    assert [e.expected for e in ev] == [e.expected for e in orig]


def test_c7_t0_e0_is_covered_by_start_graph(d, tasks):
    from causal_rsi.reason.predict import predict
    from causal_rsi.modify.projection import variable_projection
    for idx in (200, 210, 230, 300, 350):
        for evname in ("E3", "E6"):
            ev, _ = d.interaction_evidence(tasks[idx]["wrong"], tasks[idx], evname, "adaptive", 1)
            orig = tasks[idx]["evidence"][evname]
            assert [(e.eid, e.observations, e.expected) for e in ev] == \
                   [(e.eid, e.observations, e.expected) for e in orig]
            e0 = next(e for e in orig if e.observations["r"] == 0)
            vals = predict(variable_projection(tasks[idx]["wrong"]), {"r": 0}).values
            assert vals["m"] == e0.expected["m"]


def test_c7_permutation_covers_all_points(d, tasks):
    g = tasks[200]["wrong"]
    seed = d.task_seed("UNIFORM", "A", "E3", tasks[200]["id"])
    true_ev, _ = d.interaction_evidence(g, tasks[200], "E3", "adaptive", seed)
    perm_ev, identical = d.interaction_evidence(g, tasks[200], "E3", "adaptation", seed)
    key = lambda e: json.dumps(e.expected, sort_keys=True)
    assert sorted(map(key, perm_ev)) == sorted(map(key, true_ev))
    assert identical is False


# ---------- 13. 默认关闭（硬规则 3） ----------

def test_new_apparatus_not_wired_into_production(d):
    hits = []
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "a_0916" in text or "d1_driver" in text:
            hits.append(str(path))
    assert hits == []


# ---------- 14. D1c（C-9/C-10）：二值命中质量 ----------

def test_c9_quality_is_binary_exact_hit(d):
    assert d.quality_of(_graph(2), {6: 12, 7: 14}) == 1
    assert d.quality_of(_graph(3), {6: 12, 7: 14}) == 0
    assert d.quality_of(_graph(0), {6: 0, 7: 0}) == 1


def test_c10_d_quantity_is_net_hit_difference(d):
    base = [1, 0, 0, 1]
    t = [1, 1, 0, 0]
    ta = [1, 0, 0, 1]
    assert d._q(base, t) == [0, 1, 0, -1]
    assert d._q(base, ta) == [0, 0, 0, 0]  # s_T' = s_0 ⇒ 逐任务 0


def test_c10_verdict_tree_c9(d):
    assert set(d.D1C_VERDICTS) == {
        "D1C_养成量可测_SCOPED", "D1C_养成量饱和不可测", "D1C_养成与适应不可分",
        "D1C_养成判别依赖出题器", "D1C_ADAPTATION_CONTROL_HAS_GAIN",
        "D1C_APPARATUS_NO_ADAPTATION_CONTROL", "D1C_APPARATUS_NO_STATE_EVOLUTION",
        "D1C_APPARATUS_FAIL"}
    assert d._verdict_c9({"p5": False}) == "D1C_APPARATUS_FAIL"
    assert d._verdict_c9({"a1": False}) == "D1C_APPARATUS_NO_ADAPTATION_CONTROL"
    assert d._verdict_c9({"a0a": False}) == "D1C_APPARATUS_NO_STATE_EVOLUTION"
    assert d._verdict_c9({"a0b": False}) == "D1C_APPARATUS_FAIL"
    assert d._verdict_c9({"a2": False}) == "D1C_ADAPTATION_CONTROL_HAS_GAIN"
    assert d._verdict_c9({"a3": False, "saturated": True}) == "D1C_养成量饱和不可测"
    assert d._verdict_c9({"a3": False}) == "D1C_养成与适应不可分"
    assert d._verdict_c9({"a4": False}) == "D1C_养成判别依赖出题器"
    assert d._verdict_c9({}) == "D1C_养成量可测_SCOPED"


def test_c9_holdout_measure_no_feedback_and_flags(d, tasks):
    st = (tasks[220]["wrong"], d.empty_w(), 0)
    before = d.behavior_hash(st[0], st[1])
    hits = d.measure_holdout_c9(st, tasks, [230], "E3", "UNIFORM")
    assert len(hits) == 1
    assert hits[0]["hit"] in (0, 1) and isinstance(hits[0]["via_apply"], bool)
    assert d.behavior_hash(st[0], st[1]) == before


# ---------- 15. D1e（C-11）：K=3 全候选 ----------

def test_c11_constants_and_verdicts(d):
    assert d.D1E_K == 3 and d.D1E_ABSTAIN is False
    assert set(d.D1E_VERDICTS) == {
        "D1E_养成量可测_SCOPED", "D1E_养成量饱和不可测", "D1E_养成与适应不可分",
        "D1E_养成判别依赖出题器", "D1E_ADAPTATION_CONTROL_HAS_GAIN",
        "D1E_APPARATUS_NO_ADAPTATION_CONTROL", "D1E_APPARATUS_NO_STATE_EVOLUTION",
        "D1E_APPARATUS_FAIL"}
    assert d._verdict_d1e({"a1_vi": False}) == "D1E_APPARATUS_NO_ADAPTATION_CONTROL"
    assert d._verdict_d1e({"a3": False, "saturated": True}) == "D1E_养成量饱和不可测"


def test_c11_a1_vi_checks_ledger(d):
    good = {"x": {"adaptive": {"ledger": [
        {"n_candidates": 3, "abstain": False, "passed_indices": [1], "applied_index": 1}]},
        "adaptation": {"ledger": [
            {"n_candidates": 3, "abstain": False, "passed_indices": [], "applied_index": None}]}}}
    assert d._a1_vi(good) is True
    bad = {"x": {"adaptive": {"ledger": [
        {"n_candidates": 2, "abstain": True, "passed_indices": [1], "applied_index": 1}]},
        "adaptation": {"ledger": []}}}
    assert d._a1_vi(bad) is False


# ---------- 16. D1f（C-12/C-12a）：正式留出 640 ----------

def test_c12_seed_blocks_and_budget(d):
    assert d.SEED_BLOCKS_F["formal_holdout"] == (300, 380)
    assert d.SEED_BLOCKS_F["formal_holdout"][1] <= 399
    spans = sorted(d.SEED_BLOCKS_F.values())
    for i, (lo1, hi1) in enumerate(spans):
        for lo2, hi2 in spans[i + 1:]:
            assert hi1 <= lo2 or hi2 <= lo1
    assert d.BUDGET_F["closed_loops"] == 2784
    assert d.BUDGET_F["holdout_n_formal"] == 640


def test_c12_criteria_bounds(d):
    assert d.CRITERIA_F["holdout_n_formal"] == 640
    assert d.CRITERIA_F["resample_bound_formal"] == 640
    assert d.CRITERIA_F["resample_bound_a4"] == 320
    assert d.CRITERIA_F["resample_bound_a0"] == 160
    assert d.CRITERIA_F["percentile_idx"] == (250, 9750)


def test_c12_bootstrap_stage_a4(d):
    vals = [Fraction(0)] * 320
    assert d.bootstrap_ci(vals, 920002, "a4", d.CRITERIA_F) == (Fraction(0), Fraction(0))
    with pytest.raises(ValueError):
        d.bootstrap_ci([Fraction(0)] * 160, 920002, "a4", d.CRITERIA_F)


def test_c12_verdict_prefix(d):
    assert set(d.D1F_VERDICTS) == {v.replace("D1E_", "D1F_") for v in d.D1E_VERDICTS}
    assert d._verdict_d1f({"a3": False, "saturated": True}) == "D1F_养成量饱和不可测"


# ---------- 17. D1g（C-13/C-13a）：PEAKED 限定确认 ----------

def test_c13_blocks_cells_budget(d):
    assert len(d.CELLS_G) == 4 and all(c[2] == "PEAKED-A" for c in d.CELLS_G)
    b = d.SEED_BLOCKS_G
    assert b["formal_interact"] == (400, 416) and b["formal_holdout"] == (416, 496)
    assert b["pre_interact"] == (496, 504) and b["pre_dev_holdout"] == (504, 524)
    spans = sorted(b.values())
    for i, (lo1, hi1) in enumerate(spans):
        for lo2, hi2 in spans[i + 1:]:
            assert hi1 <= lo2 or hi2 <= lo1
    assert max(hi for _, hi in spans) <= 559
    assert d.BUDGET_G["closed_loops"] == 1392
    assert d.BUDGET_G["holdout_n_formal"] == 320


def test_c13_prefix_and_verdicts(d):
    assert d.assert_prefix_identical() is True
    assert len(d.D1G_VERDICTS) == 7
    assert d._verdict_d1g({}) == "D1G_养成量可测_限定确认"
    assert d._verdict_d1g({"a3": False, "saturated": True}) == "D1G_养成量饱和不可测"
    assert d._verdict_d1g({"a1_vi": False}) == "D1G_APPARATUS_NO_ADAPTATION_CONTROL"


# ---------- 18. D1h（C-14/C-14a）：单格极限确认 ----------

def test_c14_blocks_budget(d):
    b = d.SEED_BLOCKS_H
    assert b["formal_interact"] == (560, 576) and b["formal_holdout"] == (576, 816)
    assert b["pre_interact"] == (816, 824) and b["pre_dev_holdout"] == (824, 884)
    spans = sorted(b.values())
    for i, (lo1, hi1) in enumerate(spans):
        for lo2, hi2 in spans[i + 1:]:
            assert hi1 <= lo2 or hi2 <= lo1
    assert max(hi for _, hi in spans) <= 899
    assert d.BUDGET_H["closed_loops"] == 948
    assert d.CRITERIA_H["holdout_n_formal"] == 240
    assert d.CRITERIA_H["A0a_min_cells"] == 1
    assert d.assert_prefix_h() is True


def test_c14a_eight_leaves_exhaustive(d):
    assert len(d.D1H_VERDICTS) == 8
    base = {"a1_vi": True, "a2": True, "a0a": True, "a0b": True, "a0c": True}
    assert d._verdict_d1h({**base, "a3": True}) == "D1H_格级可测确认"
    assert d._verdict_d1h({**base, "a3": False, "zero": True}) == "D1H_格级饱和不可测"
    assert d._verdict_d1h({**base, "a3": False, "ci_excludes_zero": True,
                           "d_below_delta": True}) == "D1H_格级效应不达阈值"
    assert d._verdict_d1h({**base, "a3": False, "ci_excludes_zero": False}) == "D1H_格级效应不确定"
    assert d._verdict_d1h({**base, "a3": True, "p5": False}) == "D1H_APPARATUS_FAIL"


# ---------- 19. D2（C-15/C-15a）：三次独立养成批次 ----------

def test_c15_blocks_budget(d):
    assert d.RUN_BLOCKS == ((900, 916), (1156, 1172), (1412, 1428))
    spans = [(i, i + 16) for i, _ in d.RUN_BLOCKS] + [(h, h + 240) for _, h in d.RUN_BLOCKS]
    spans += [(d.PRE_BLOCK[0], d.PRE_BLOCK[0] + 8), (d.PRE_BLOCK[1], d.PRE_BLOCK[1] + 60)]
    spans.sort()
    for i, (lo1, hi1) in enumerate(spans):
        for lo2, hi2 in spans[i + 1:]:
            assert hi1 <= lo2 or hi2 <= lo1
    assert max(hi for _, hi in spans) <= 1739
    assert d.BUDGET_D2["closed_loops"] == 2452
    assert d.assert_prefix_d2() is True


def test_c15a_verdict_tree_exhaustive(d):
    assert len(d.D2_VERDICTS) == 9
    base = {"a1_vi": True, "a0a": True, "a0b": True, "a0c": True, "a2_any_fail": False}
    assert d._verdict_d2({**base, "n_pass": 3}) == "D2_养成增益成立_格级"
    assert d._verdict_d2({**base, "n_pass": 2}) == "D2_养成增益部分复现"
    assert d._verdict_d2({**base, "n_pass": 0, "all_zero": True}) == "D2_养成增益未复现"
    assert d._verdict_d2({**base, "n_pass": 0, "all_zero": False,
                          "any_below_delta": True}) == "D2_养成增益不达阈值"
    assert d._verdict_d2({**base, "n_pass": 0, "all_zero": False,
                          "any_below_delta": False}) == "D2_养成增益不确定"
    assert d._verdict_d2({**base, "n_pass": 3, "a2_any_fail": True}) == "D2_ADAPTATION_CONTROL_HAS_GAIN"
    assert d._verdict_d2({**base, "a1_vi": False}) == "D2_APPARATUS_NO_ADAPTATION_CONTROL"
    assert d._verdict_d2({**base, "p5": False}) == "D2_APPARATUS_FAIL"


# ---------- 20. D3（C-16/C-16a）：换出题器迁移 ----------

def test_c16_blocks_budget(d):
    b = d.D3_BLOCKS
    assert b["interact"] == (1800, 1816) and b["holdout"] == (1816, 2056)
    spans = sorted(b.values())
    for i, (lo1, hi1) in enumerate(spans):
        for lo2, hi2 in spans[i + 1:]:
            assert hi1 <= lo2 or hi2 <= lo1
    assert max(hi for _, hi in spans) <= 2139
    assert d.BUDGET_D3["closed_loops"] == 1668
    assert d.CRITERIA_D3["K"] == 3
    assert d.assert_prefix_d3() is True


def test_c16a_verdict_tree_exhaustive(d):
    assert len(d.D3_VERDICTS) == 10
    base = {"a1_vi": True, "a0a": True, "a0b": True, "a0c": True, "a2_any_fail": False,
            "same_pass": True}
    assert d._verdict_d3({**base, "switch_pass": True}) == "D3_迁移保持_格级"
    assert d._verdict_d3({**base, "switch_negative": True}) == "D3_负迁移_格级"
    assert d._verdict_d3({**base, "switch_decay": True}) == "D3_迁移衰减_格级"
    assert d._verdict_d3({**base, "switch_zero": True}) == "D3_迁移为零_格级"
    assert d._verdict_d3({**base}) == "D3_迁移不确定"
    assert d._verdict_d3({**base, "same_pass": False}) == "D3_同提问者未复现"
    assert d._verdict_d3({**base, "a1_vi": False}) == "D3_APPARATUS_NO_ADAPTATION_CONTROL"


# ---------- 21. D3b（C-17/C-17a）：跨世界迁移 ----------

def test_c17_blocks_and_budget(d):
    assert d.D3B_B_HOLDOUT == (524, 764)
    assert d.D3B_B_HOLDOUT[1] - 1 <= 763
    assert d.BUDGET_D3B["closed_loops"] == 948
    assert d.CRITERIA_D3B["K"] == 3
    assert d.assert_prefix_d3b() is True


def test_c17a_verdict_tree(d):
    assert len(d.D3B_VERDICTS) == 9
    base = {"a1_vi": True, "a0a": True, "a0b": True, "a0c": True, "a2": True, "p5": True}
    assert d._verdict_d3b({**base, "cross_pass": True}) == "D3B_跨世界保持_格级"
    assert d._verdict_d3b({**base, "negative": True}) == "D3B_负迁移_格级"
    assert d._verdict_d3b({**base, "decay": True}) == "D3B_跨世界衰减_格级"
    assert d._verdict_d3b({**base, "zero": True}) == "D3B_跨世界为零_格级"
    assert d._verdict_d3b({**base}) == "D3B_跨世界不确定"
    assert d._verdict_d3b({**base, "a0b": False}) == "D3B_APPARATUS_FAIL"
    assert d._verdict_d3b({**base, "p5": False}) == "D3B_APPARATUS_FAIL"


# ---------- 22. D4（C-18/C-18a）：养成可逆门 ----------

def test_c18_constants_and_tree(d):
    assert d.D4_BLOCK == (2200, 2216) and d.D4_SWITCH_STEP == 8
    assert len(d.D4_VERDICTS) == 8
    base = {"p5": True, "t4": True, "n1": True, "t3": True, "t1": True,
            "t2_rollback": True, "t2_replay": True}
    assert d._verdict_d4(base) == "D4_可逆成立_格级"
    assert d._verdict_d4({**base, "t1": False}) == "D4_快照不可重建"
    assert d._verdict_d4({**base, "t2_rollback": False}) == "D4_回滚不一致"
    assert d._verdict_d4({**base, "t2_replay": False}) == "D4_重放不一致"
    assert d._verdict_d4({**base, "t3": False}) == "D4_事件链缺口"
    assert d._verdict_d4({**base, "n1": False}) == "D4_判据不可失败"
    assert d._verdict_d4({**base, "t4": False}) == "D4_信任根变更"


def test_c18a_snapshot_roundtrip(d, tasks):
    st = (tasks[220]["wrong"], d.bump(d.empty_w(), d.SK[0]), 3)
    snap = d.snapshot(st)
    g, w, t = d.restore(snap)
    assert d.behavior_hash(g, w) == snap["behavior_hash"]
    assert d.event_hash(g, w, t) == snap["event_hash"]


# ---------- 23. D5（C-19/C-19a）：跨代养成 ----------

def test_c19_blocks_budget(d):
    spans = []
    for a, b in d.D5_BLOCKS + (d.D5_CONTROL,):
        spans += [a, b]
    spans.sort()
    for i, (lo1, hi1) in enumerate(spans):
        for lo2, hi2 in spans[i + 1:]:
            assert hi1 <= lo2 or hi2 <= lo1
    assert max(hi for _, hi in spans) <= 6539
    assert d.BUDGET_D5["closed_loops"] == 8128
    assert d.CRITERIA_D5["holdout_n_formal"] == 800
    assert d.CRITERIA_D5["ci_seed_delta"] == 920003


def test_c19a_verdict_tree_and_two_sample(d):
    assert len(d.D5_VERDICTS) == 8
    base = {"p5": True, "a0a": True, "first_fail": False, "later_fail": False,
            "growth": False, "decay": False, "stable": True}
    assert d._verdict_d5({**base, "stable": False, "growth": True}) == "D5_跨代增长_格级"
    assert d._verdict_d5(base) == "D5_跨代稳定_格级"
    assert d._verdict_d5({**base, "stable": False, "decay": True}) == "D5_跨代衰减_格级"
    assert d._verdict_d5({**base, "stable": False}) == "D5_跨代不确定"
    assert d._verdict_d5({**base, "first_fail": True}) == "D5_首代未复现"
    assert d._verdict_d5({**base, "later_fail": True}) == "D5_单代饱和_格级"
    assert d._verdict_d5({**base, "a0a": False}) == "D5_APPARATUS_NO_STATE_EVOLUTION"
    a = [1, 0, 1, 0] * 50
    b = [0, 0, 0, 0] * 50
    lo, hi = d.bootstrap_diff(a, b, 920003, {**d.CRITERIA_D5, "resample_bound_formal": 200,
                                             "ci_B": 100, "percentile_idx": (2, 97)})
    assert lo <= hi


# ---------- 24. D6（C-20/C-20a）：特征偏好迁移 ----------

def test_c20_features_and_blocks(d):
    assert len(d.FEATURES) == 11
    assert d.FEATURES == tuple(sorted(d.FEATURES))
    assert d._feat((4, 3, 0)) == d._feat((3, 2, 0))  # A/B 真骨架同类
    assert d.D6_BLOCK == (6800, 6816) and d.D6_SAME_HOLDOUT == (6816, 7616)
    assert d.D6_B_HOLDOUT == (800, 1600)


def test_c20a_verdict_tree(d):
    assert len(d.D6_VERDICTS) == 8
    base = {"p5": True, "a0a": True, "same_pass": True, "switch_pass": False,
            "cross_pass": False, "negative": False, "decay": False, "zero": False}
    assert d._verdict_d6({**base, "switch_pass": True, "cross_pass": True}) == "D6_特征迁移保持"
    assert d._verdict_d6({**base, "switch_pass": True}) == "D6_特征迁移部分保持"
    assert d._verdict_d6({**base, "decay": True}) == "D6_特征迁移衰减"
    assert d._verdict_d6({**base, "zero": True}) == "D6_特征迁移为零"
    assert d._verdict_d6({**base, "negative": True}) == "D6_特征迁移负迁移"
    assert d._verdict_d6({**base}) == "D6_特征迁移不确定"
    assert d._verdict_d6({**base, "same_pass": False}) == "D6_同格未复现"


def test_c20a_bump_and_hash(d, tasks):
    wf = d.empty_wf()
    wf2 = d.bump_f(wf, (4, 3, 0))
    wf3 = d.bump_f(wf, (3, 2, 0))
    assert sum(wf2) == 1 and wf2 == wf3  # 同类共享权重
    g = tasks[200]["wrong"]
    assert d.behavior_hash_f(g, wf2) == d.behavior_hash_f(g, wf3)
    assert d.behavior_hash_f(g, wf) != d.behavior_hash_f(g, wf2)
