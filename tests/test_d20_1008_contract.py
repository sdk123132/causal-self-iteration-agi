"""1008 D20 契约：有界预算 afffirst 前缀（前 16 步 afffirst → 后 48 步 lex）（C-35）。

冻结依据：
- docs/1008_预注册_D20有界预算afffirst前缀_Q1代价与Q3救回_C35_2026-12-09.md
  （§1 装置 / §2 判据 / §4 判词树 / §5 装置层自检 / §6 预算 / §7 停止条件；
   §10、§11 两轮规格复审补正项）

红态要求：驱动不存在时本文件必须收集失败（强制 import，不用 importorskip）。
全部为纯函数/常量断言，零闭环，不写 results/。
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
DRIVER = AUTO / "a_1008_d20_driver.py"

_spec = importlib.util.spec_from_file_location("a_1008_d20_driver", DRIVER)
if _spec is None or DRIVER.exists() is False:
    raise ModuleNotFoundError(f"D20 驱动缺失：{DRIVER}")
d20 = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("a_1008_d20_driver", d20)
_spec.loader.exec_module(d20)

import a_0996_d16_driver as d16  # noqa: E402  （afffirst/lex 逐字复用来源）
import a_1000_d17_driver as d17  # noqa: E402  （D17 判据/冻结清单继承来源）


# ---------- §1 装置：四臂表、两块、前缀日程、无注入 ----------

def test_arms_table_frozen():
    assert d20.ARMS == {
        "Q1_none": ("Q1", "lex"),
        "Q1_p16": ("Q1", "p16"),
        "Q3_none": ("Q3", "lex"),
        "Q3_p16": ("Q3", "p16"),
    }
    assert list(d20.ARMS) == ["Q1_none", "Q1_p16", "Q3_none", "Q3_p16"]
    assert d20.P16_ARMS == ("Q1_p16", "Q3_p16")
    assert d20.PRECHECK_ARMS == ("Q1_none", "Q3_none")
    assert d20.INJECT_WINDOW == 0
    assert d20.INJECT_SKEL is None


def test_prefix_schedule_frozen():
    assert d20.PREFIX == 16
    for step in range(16):
        assert d20.rule_at("p16", step) == "afffirst"
    for step in range(16, 64):
        assert d20.rule_at("p16", step) == "lex"
    for step in range(64):
        assert d20.rule_at("lex", step) == "lex"
    try:
        d20.rule_at("other", 0)
    except d20.ApparatusError:
        pass
    else:
        raise AssertionError("未知日程必须抛 ApparatusError")


def test_blocks_frozen():
    assert d20.BLOCKS == {"Q1": (7616, 7680), "Q3": (7744, 7808)}
    assert d20.STEPS == 64
    assert all(b[1] - b[0] == d20.STEPS for b in d20.BLOCKS.values())
    assert d20.BLOCKS["Q1"] != d20.BLOCKS["Q3"]
    assert d20.HOLDOUT == (4864, 5664)
    assert d20.CI_BOUND == 800 == d20.HOLDOUT[1] - d20.HOLDOUT[0]
    assert d20.TASKS_N == 8192
    assert d20.K == 3 and d20.LAMBDA == 1 and d20.NF_TASKS == 8


def test_block_compatibility():
    # §1 断言 1：两养成块均与留出块不相交
    assert d20.ranges_disjoint(d20.BLOCKS["Q1"], d20.HOLDOUT)
    assert d20.ranges_disjoint(d20.BLOCKS["Q3"], d20.HOLDOUT)
    # §1 断言 2：两块均落在权威已用区间 [6800, 7856] 内（复用事实）
    assert d20.BLOCK_AUTHORIZED_RANGE == (6800, 7856)
    for b in d20.BLOCKS.values():
        assert (d20.BLOCK_AUTHORIZED_RANGE[0] <= b[0]
                and b[1] <= d20.BLOCK_AUTHORIZED_RANGE[1])
        assert any(s <= b[0] and b[1] <= e for s, e in d20.USED_RANGES)
    # 权威已用区间表与 D13（0987）逐字一致
    assert d20.USED_RANGES == d16.D13_USED_RANGES


def test_block_definitions_from_d12():
    import json
    d12 = json.loads((ROOT / "results/0984_d12_run1.json").read_text(encoding="utf-8"))
    assert tuple(d12["config"]["q_blocks"][0]) == d20.BLOCKS["Q1"]
    assert tuple(d12["config"]["q_blocks"][2]) == d20.BLOCKS["Q3"]
    d13 = json.loads((ROOT / "results/0987_d13_run1.json").read_text(encoding="utf-8"))
    assert tuple(map(tuple, d13["config"]["used_ranges"])) == d20.USED_RANGES


# ---------- §1 账本 19 字段 ----------

def test_ledger_field_names_frozen():
    assert len(d20.LEDGER_FIELDS) == 19
    assert d20.LEDGER_FIELDS == (
        "index", "step", "status", "applied", "skeleton", "pool", "pool_skels",
        "chosen", "chosen_skels", "passed", "applied_index", "abstain",
        "is_inject", "w_210_after", "w_310_after", "w_430_after",
        "behavior_hash_after", "rule", "lex_skels")
    # 前 17 字段与 D17／D18 逐字相同，新增两列在尾部
    assert d20.LEDGER_FIELDS[:17] == d17.LEDGER_FIELDS
    assert d20.LEDGER_FIELDS[17:] == ("rule", "lex_skels")


# ---------- §1 冻结锚点与锚点读数 ----------

def test_frozen_anchors():
    assert d20.S0_HASH == "0600253ecb209bb3a696cae97ae4ced2d1d7dd2229a2e1ee2a4cefee447f097c"
    assert d20.BASE_LEVEL == "133/800"
    assert d20.ANCHOR_Q1_NONE == (
        "3d5ae6470876cfd4c4efb0b1a9ce85ac019a94d2a229bc08e5e62e358ae256d1")
    assert d20.ANCHOR_Q3_NONE == (
        "154573acda01fdd57c97214033bf4e4dbcdbbfa48677fa92ea7b9cbfdb9c07bb")


def test_anchor_sources_agree():
    import json
    d12 = json.loads((ROOT / "results/0984_d12_run1.json").read_text(encoding="utf-8"))
    d13 = json.loads((ROOT / "results/0987_d13_run1.json").read_text(encoding="utf-8"))
    d14 = json.loads((ROOT / "results/0990_d14_run1.json").read_text(encoding="utf-8"))
    assert d12["hashes"]["Q1"] == d20.ANCHOR_Q1_NONE
    assert d14["hashes"]["N0"] == d20.ANCHOR_Q1_NONE
    assert d12["hashes"]["Q3"] == d20.ANCHOR_Q3_NONE
    assert d13["hashes"]["R4"] == d20.ANCHOR_Q3_NONE
    assert d13["hashes"]["s0"] == d20.S0_HASH


def test_anchor_readings_frozen_and_match_sources():
    import json
    d12 = json.loads((ROOT / "results/0984_d12_run1.json").read_text(encoding="utf-8"))
    d14 = json.loads((ROOT / "results/0990_d14_run1.json").read_text(encoding="utf-8"))
    q1 = d12["conditions"]["Q1"]
    q3 = d12["conditions"]["Q3"]
    assert d20.ANCHOR_READINGS["Q1_none"] == {
        "D": "109/200", "level_arm": "569/800", "ci": ["101/200", "467/800"]}
    assert d20.ANCHOR_READINGS["Q3_none"] == {
        "D": "11/800", "level_arm": "9/50", "ci": ["-7/400", "9/200"]}
    for key in ("D", "level_arm", "ci"):
        assert q1[key] == d20.ANCHOR_READINGS["Q1_none"][key]
        assert q3[key] == d20.ANCHOR_READINGS["Q3_none"][key]
        assert d14["conditions"]["N0"][key] == d20.ANCHOR_READINGS["Q1_none"][key]


def test_reading_matches_pure_function():
    good = {"D": "109/200", "level_arm": "569/800", "ci": ["101/200", "467/800"]}
    assert d20.reading_matches(good, d20.ANCHOR_READINGS["Q1_none"]) is True
    bad_d = dict(good, D="109/801")
    assert d20.reading_matches(bad_d, d20.ANCHOR_READINGS["Q1_none"]) is False
    bad_ci = dict(good, ci=["101/200", "468/800"])
    assert d20.reading_matches(bad_ci, d20.ANCHOR_READINGS["Q1_none"]) is False
    bad_level = dict(good, level_arm="570/800")
    assert d20.reading_matches(bad_level, d20.ANCHOR_READINGS["Q1_none"]) is False


# ---------- §2 判据：seed、族、端点 ----------

SEEDS_USED_ELSEWHERE = {
    920001, 920002, 920003, 920004, 920005,
    920101, 920102, 920103, 920111, 920112, 920113,
    920201, 920202, 920211, 920212,
    920301, 920302, 920303, 920304, 920305, 920306, 920307,
    920401, 920402, 920403, 920501,
}


def test_seed_mapping_frozen():
    # §2：2 检验族，恢复 seed 920601、代价 seed 920602；其余披露 920002
    assert d20.CI_SEEDS == {"D_Q3_p16": 920601, "cost": 920602}
    assert d20.CI_SEED_DISCLOSURE == 920002
    assert set(d20.CI_SEEDS.values()).isdisjoint(SEEDS_USED_ELSEWHERE)
    assert len(set(d20.CI_SEEDS.values())) == 2


def test_ci_family_and_endpoints():
    assert d20.DELTA == Fraction(1, 20)
    assert d20.RECOVER_THRESHOLD == Fraction(9, 20)
    assert d20.CI_B == 10000
    assert d20.TAIL_X2 == Fraction(1, 80)
    assert d20.TAIL_SINGLE == Fraction(1, 40)
    assert d20.bootstrap_indices(d20.CI_B, d20.TAIL_X2) == (125, 9875)
    assert d20.bootstrap_indices(d20.CI_B, d20.TAIL_SINGLE) == (250, 9750)
    assert math.ceil((d20.CI_B - 1) * d20.TAIL_X2) == 125
    assert d20.CI_ENDPOINTS == {"x2": [125, 9875], "single": [250, 9750]}


def test_family_of_frozen_assignment():
    assert d20.family_of("Q3_p16") == ("x2", 920601, d20.TAIL_X2)
    assert d20.family_of("cost") == ("x2", 920602, d20.TAIL_X2)
    for name in ("Q1_none", "Q1_p16", "Q3_none"):
        assert d20.family_of(name) == ("disclosure_only", 920002, d20.TAIL_SINGLE)
    assert sorted(n for n in vars(d20) if n.startswith("family")) == ["family_of"]


def test_bootstrap_ci_pure_function():
    sig = inspect.signature(d20.bootstrap_ci)
    assert sig.parameters["tail"].default == d20.TAIL_SINGLE
    assert sig.parameters["bound"].default == d20.CI_BOUND
    assert sig.parameters["reps"].default == d20.CI_B
    values = [1] * 20
    lo, hi = d20.bootstrap_ci(values, 920601, d20.TAIL_X2, bound=20, reps=200)
    assert lo == hi == Fraction(1)
    mixed = [0, 1] * 10
    lo2, hi2 = d20.bootstrap_ci(mixed, 920601, d20.TAIL_X2, bound=20, reps=200)
    assert Fraction(0) <= lo2 <= hi2 <= Fraction(1)
    try:
        d20.bootstrap_ci(values, 920601, d20.TAIL_X2, bound=21, reps=10)
    except d20.ApparatusError:
        pass
    else:
        raise AssertionError("样本量不符必须抛 ApparatusError")


def test_recover_flag_boundaries():
    good = (Fraction(1, 10), Fraction(3, 5))
    assert d20.recover_flag(Fraction(9, 20), good) is True
    assert d20.recover_flag(Fraction(1, 2), good) is True
    assert d20.recover_flag(Fraction(9, 20) - Fraction(1, 800), good) is False
    assert d20.recover_flag(Fraction(1, 2), (Fraction(-1, 100), Fraction(3, 5))) is False
    assert d20.recover_flag(Fraction(1, 2), (Fraction(0), Fraction(3, 5))) is False


# ---------- §2：代价非劣（D17 三门逐字沿用） ----------

def test_cost_gates_verbatim_from_d17():
    assert d20.cost_gates is d17.noninferiority_gates
    assert d20.cost_noninferior is d17.noninferior_flag
    assert d20.cost_diffs is d17.cost_diffs
    assert d20.dcount_disagreements is d17.k_disagreements
    assert d20.NEAR_DEGENERATE_MAX == d17.NEAR_DEGENERATE_MAX == 8


def test_cost_gates_boundaries():
    delta = d20.DELTA
    assert d20.cost_gates(Fraction(1, 100), 20)["triggered"] is False
    assert d20.cost_gates(2 * delta, 20)["underpowered"] is True
    assert d20.cost_gates(2 * delta - Fraction(1, 800), 20)["underpowered"] is False
    assert d20.cost_gates(Fraction(1, 100), 0)["degenerate"] is True
    for k in range(1, 9):
        assert d20.cost_gates(Fraction(1, 100), k)["near_degenerate"] is True
    assert d20.cost_gates(Fraction(1, 100), 9)["near_degenerate"] is False
    labels = d20.cost_gates(Fraction(1, 10), 0)["labels"]
    assert "NONINFERIORITY_UNDERPOWERED" in labels
    assert "NONINFERIORITY_DEGENERATE" in labels


def test_cost_noninferior_boundaries():
    # 上界 < δ 且三门不触发才通过；上界恰等于 δ 不通过
    assert d20.cost_noninferior((Fraction(0), Fraction(19, 400)),
                                Fraction(19, 400), 20) is True
    assert d20.cost_noninferior((Fraction(0), d20.DELTA),
                                d20.DELTA, 20) is False
    # 负代价（前缀改善正常系）：上界仍须 < δ，且宽度门照常适用
    assert d20.cost_noninferior((Fraction(-1, 100), Fraction(-1, 200)),
                                Fraction(1, 200), 20) is True
    assert d20.cost_noninferior((Fraction(-1, 5), Fraction(-1, 100)),
                                Fraction(19, 100), 20) is False  # 宽度 ≥ 2δ → 欠功率
    # 欠功率门：上界 < δ 但宽度 ≥ 2δ → 不通过
    assert d20.cost_noninferior((Fraction(-19, 100), Fraction(1, 100)),
                                Fraction(1, 5), 20) is False
    # 退化／近退化门：上界 < δ 但 dcount 为 0 或 ≤ 8 → 不通过
    assert d20.cost_noninferior((Fraction(0), Fraction(0)), Fraction(0), 0) is False
    assert d20.cost_noninferior((Fraction(0), Fraction(1, 400)),
                                Fraction(1, 400), 8) is False
    assert d20.cost_noninferior((Fraction(0), Fraction(1, 400)),
                                Fraction(1, 400), 9) is True


def test_cost_diffs_and_dcount_pure_functions():
    h_none = [{"task": f"A-{i}", "index": i, "hit": 1 if i < 10 else 0}
              for i in range(800)]
    h_p16 = [{"task": f"A-{i}", "index": i, "hit": 1 if i < 7 else 0}
             for i in range(800)]
    diffs = d20.cost_diffs(h_none, h_p16)
    assert len(diffs) == 800
    assert sum(diffs) == 3
    assert d20.dcount_disagreements(h_none, h_p16) == 3
    try:
        d20.cost_diffs(h_none[:-1], h_p16)
    except d20.ApparatusError:
        pass
    else:
        raise AssertionError("配对长度不同必须抛 ApparatusError")
    shifted = h_p16
    shifted[0] = dict(shifted[0], task="A-9999")
    try:
        d20.cost_diffs(h_none, shifted)
    except d20.ApparatusError:
        pass
    else:
        raise AssertionError("配对任务序不一致必须抛 ApparatusError")


# ---------- §2：描述性部分恢复带（不入判据） ----------

def test_partial_rescue_band_boundaries():
    assert d20.PARTIAL_RESCUE_LO == Fraction(2, 5)
    assert d20.PARTIAL_RESCUE_HI == Fraction(9, 20)
    assert d20.partial_rescue_band(Fraction(2, 5)) is True
    assert d20.partial_rescue_band(Fraction(9, 20) - Fraction(1, 800)) is True
    assert d20.partial_rescue_band(Fraction(9, 20)) is False
    assert d20.partial_rescue_band(Fraction(2, 5) - Fraction(1, 800)) is False


def test_partial_band_not_in_verdict():
    params = list(inspect.signature(d20.verdict20).parameters)
    assert params == ["apparatus_ok", "r", "p"]
    assert "partial" not in " ".join(params)


# ---------- §4 判词树 5 叶 ----------

LEAF1 = "D20_APPARATUS_FAIL"
LEAF2 = "D20_前缀16_救回且低代价"
LEAF3 = "D20_前缀16_救回但代价未证"
LEAF4 = "D20_前缀16_未救回但低代价"
LEAF5 = "D20_前缀16_无效"


def test_verdict_tree_five_leaves_exhaustive():
    assert d20.verdict20(True, True, True) == LEAF2
    assert d20.verdict20(True, True, False) == LEAF3
    assert d20.verdict20(True, False, True) == LEAF4
    assert d20.verdict20(True, False, False) == LEAF5
    for r in (False, True):
        for p in (False, True):
            assert d20.verdict20(False, r, p) == LEAF1
    assert set(d20.VERDICTS) == {LEAF1, LEAF2, LEAF3, LEAF4, LEAF5}
    assert len(d20.VERDICTS) == 5
    assert d20.PRECHECK_PASS == "D20_PRECHECK_PASS"
    assert d20.PRECHECK_FAIL == "D20_PRECHECK_FAIL"


# ---------- §2：机制参与断言 ----------

def test_afffirst_verbatim_from_d16():
    assert d20.evidence_signals is d16.evidence_signals
    assert d20.rank_skel_afffirst is d16.rank_skel_afffirst
    assert d20.rank_candidates_lex is d16.rank_candidates_lex
    assert d20.inject_pool is d16.inject_pool
    assert d20.engagement_step is d16.engagement_step
    assert d20.IDX == d16.IDX


def test_rank_skel_afffirst_discriminates_from_lex():
    w = [0] * 23
    w[d20.IDX[(2, 1, 0)]] = 9
    w[d20.IDX[(4, 3, 0)]] = 1
    pool = ((4, 3, 0), (2, 1, 0), (4, 2, 0))
    rankmap = {tuple(S): i for i, S in enumerate(d20.SK)}
    chosen_aff = d20.rank_skel_afffirst(pool, tuple(w), rankmap, d20.K)
    chosen_lex = d20.rank_candidates_lex(pool, tuple(w), d20.K)
    assert chosen_aff != chosen_lex
    assert d20.engagement_step(chosen_aff, chosen_lex) is True
    assert d20.engagement_step(chosen_lex, chosen_lex) is False


def test_engagement_summary_semantics():
    assert d20.engagement_summary(0) == {"prefix_aff_diff_steps": 0, "engaged": False}
    assert d20.engagement_summary(1) == {"prefix_aff_diff_steps": 1, "engaged": True}
    assert d20.engagement_summary(16) == {"prefix_aff_diff_steps": 16, "engaged": True}


def test_prefix_engagement_from_rows_pure_function():
    rows = _rows("p16")
    assert d20.prefix_engagement_from_rows(rows) == 16
    for r in rows[:16]:
        r["chosen_skels"] = [list(S) for S in r["lex_skels"]]
    assert d20.prefix_engagement_from_rows(rows) == 0


# ---------- §5 账本结构规则（纯函数） ----------

def _skels():
    return [[4, 3, 0], [2, 1, 0], [4, 2, 1]]


def _row(step, index, arm_rule):
    pool = _skels()
    rule = d20.rule_at(arm_rule, step)
    chosen = [list(pool[1]), list(pool[0]), list(pool[2])] if rule == "afffirst" \
        else [list(S) for S in pool]
    return {"index": index, "step": step, "status": "applied", "applied": True,
            "skeleton": list(chosen[0]), "pool": len(pool),
            "pool_skels": [list(S) for S in pool],
            "chosen": len(chosen), "chosen_skels": chosen,
            "passed": [0], "applied_index": 0, "abstain": False, "is_inject": False,
            "w_210_after": 0, "w_310_after": 0, "w_430_after": 0,
            "behavior_hash_after": "0" * 64,
            "rule": rule, "lex_skels": [list(S) for S in pool]}


def _rows(arm_rule, block=(7744, 7808)):
    return [_row(s, block[0] + s, arm_rule) for s in range(64)]


def test_ledger_structure_pure_function():
    good = _rows("p16")
    res = d20.ledger_structure_check(good, d20.BLOCKS["Q3"], "p16")
    assert res["ok"] is True and res["total_rows"] == 64 and res["inject_rows"] == 0

    good_lex = _rows("lex")
    assert d20.ledger_structure_check(good_lex, d20.BLOCKS["Q3"], "lex")["ok"] is True

    bad_len = d20.ledger_structure_check(good[:-1], d20.BLOCKS["Q3"], "p16")
    assert bad_len["ok"] is False and "行数" in bad_len["reason"]

    bad_index = _rows("p16")
    bad_index[5]["index"] = 9999
    assert d20.ledger_structure_check(bad_index, d20.BLOCKS["Q3"], "p16")["ok"] is False

    bad_step = _rows("p16")
    bad_step[7]["step"] = 99
    assert d20.ledger_structure_check(bad_step, d20.BLOCKS["Q3"], "p16")["ok"] is False

    bad_rule = _rows("p16")
    bad_rule[0]["rule"] = "lex"
    assert d20.ledger_structure_check(bad_rule, d20.BLOCKS["Q3"], "p16")["ok"] is False

    bad_rule2 = _rows("p16")
    bad_rule2[20]["rule"] = "afffirst"
    assert d20.ledger_structure_check(bad_rule2, d20.BLOCKS["Q3"], "p16")["ok"] is False

    bad_lex_ref = _rows("lex")
    bad_lex_ref[10]["lex_skels"] = [[4, 3, 0], [4, 2, 1], [2, 1, 0]]
    assert d20.ledger_structure_check(bad_lex_ref, d20.BLOCKS["Q3"], "lex")["ok"] is False

    bad_pool = _rows("p16")
    bad_pool[0]["pool"] = 1
    assert d20.ledger_structure_check(bad_pool, d20.BLOCKS["Q3"], "p16")["ok"] is False

    bad_chosen = _rows("p16")
    bad_chosen[20]["chosen"] = 2
    assert d20.ledger_structure_check(bad_chosen, d20.BLOCKS["Q3"], "p16")["ok"] is False

    bad_applied = _rows("p16")
    bad_applied[20]["passed"] = [1, 2]
    bad_applied[20]["applied_index"] = 0
    assert d20.ledger_structure_check(bad_applied, d20.BLOCKS["Q3"], "p16")["ok"] is False

    bad_abstain = _rows("p16")
    bad_abstain[20]["abstain"] = True
    assert d20.ledger_structure_check(bad_abstain, d20.BLOCKS["Q3"], "p16")["ok"] is False

    bad_fields = _rows("p16")
    bad_fields[3]["extra"] = 1
    assert d20.ledger_structure_check(bad_fields, d20.BLOCKS["Q3"], "p16")["ok"] is False

    bad_inject = _rows("p16")
    bad_inject[16]["is_inject"] = True
    assert d20.ledger_structure_check(bad_inject, d20.BLOCKS["Q3"], "p16")["ok"] is False


def test_ledger_expected_counts():
    assert d20.PRECHECK_LEDGER_TOTAL == 128
    assert d20.PRECHECK_INJECT_TOTAL == 0
    assert d20.FORMAL_LEDGER_TOTAL == 256
    assert d20.FORMAL_INJECT_TOTAL == 0
    assert d20.PRECHECK_LEDGER_TOTAL == len(d20.PRECHECK_ARMS) * d20.STEPS
    assert d20.FORMAL_LEDGER_TOTAL == len(d20.ARMS) * d20.STEPS
    arm_results = {
        "Q1_none": {"rows": _rows("lex", d20.BLOCKS["Q1"])},
        "Q1_p16": {"rows": _rows("p16", d20.BLOCKS["Q1"])},
        "Q3_none": {"rows": _rows("lex", d20.BLOCKS["Q3"])},
        "Q3_p16": {"rows": _rows("p16", d20.BLOCKS["Q3"])},
    }
    good = d20.ledger_checks(arm_results, d20.FORMAL_LEDGER_TOTAL)
    assert good["ok"] is True and good["total_rows"] == 256
    arm_results["Q3_p16"]["rows"] = arm_results["Q3_p16"]["rows"][:-1]
    assert d20.ledger_checks(arm_results, d20.FORMAL_LEDGER_TOTAL)["ok"] is False


def test_ledger_checks_precheck_two_arms():
    # §5.A.7 预检只传 Q1_none／Q3_none（实现轴复审 B1：不得按全局 ARMS 遍历）
    two = {"Q1_none": {"rows": _rows("lex", d20.BLOCKS["Q1"])},
           "Q3_none": {"rows": _rows("lex", d20.BLOCKS["Q3"])}}
    good = d20.ledger_checks(two, d20.PRECHECK_LEDGER_TOTAL)
    assert good["ok"] is True and good["total_rows"] == 128
    assert set(good["detail"]) == {"Q1_none", "Q3_none"}
    unknown = {"Q9_none": {"rows": _rows("lex")}}
    assert d20.ledger_checks(unknown, 64)["ok"] is False


def test_ledger_structure_rejects_lex_ref_outside_pool():
    bad = _rows("lex")
    bad[5]["lex_skels"] = [[9, 9, 9], [2, 1, 0], [4, 2, 1]]
    assert d20.ledger_structure_check(bad, d20.BLOCKS["Q3"], "lex")["ok"] is False


# ---------- §6 预算 ----------

def test_budget_frozen():
    b = d20.BUDGET_D20
    assert b["train"] == 256 == 4 * 64
    assert b["holdout_measure"] == 3200 == 4 * 800
    assert b["base"] == 800
    assert b["nf"] == 8
    assert b["formal_per_run"] == 4264
    assert b["formal_per_run"] == b["train"] + b["holdout_measure"] + b["base"] + b["nf"]
    assert b["formal_two_runs"] == 8528
    assert b["precheck"] == 2536 == 128 + 1600 + 800 + 8
    assert b["independent_full_recompute"] == 8528
    assert b["planned_total_with_recompute"] == 19592
    assert b["planned_total_with_recompute"] == (b["formal_two_runs"]
                                                 + b["independent_full_recompute"]
                                                 + b["precheck"])


# ---------- 实现轴：封存件哈希绑定与产物路径 ----------

def test_sealed_driver_sha_binding():
    for name, sha in d20.SEALED_DRIVER_SHA.items():
        got = hashlib.sha256((AUTO / name).read_bytes()).hexdigest()
        assert got == sha, name


def test_frozen_artifact_sha_binding():
    for rel, sha in d20.FROZEN_ARTIFACT_SHA.items():
        got = hashlib.sha256((d20.ROOT / rel).read_bytes()).hexdigest()
        assert got == sha, rel


def test_inputs_sha_inherit_and_extend_d17():
    """§5.A.3：逐字继承 D17 的 5 项产物＋4 项驱动，并新增四项冻结。"""
    for rel, sha in d17.FROZEN_ARTIFACT_SHA.items():
        assert d20.FROZEN_ARTIFACT_SHA[rel] == sha
    for name, sha in d17.SEALED_DRIVER_SHA.items():
        assert d20.SEALED_DRIVER_SHA[name] == sha
    assert set(d20.FROZEN_ARTIFACT_SHA) == set(d17.FROZEN_ARTIFACT_SHA) | {
        "results/1003_d18_run1.json", "results/1006_d19a_run1.json"}
    assert set(d20.SEALED_DRIVER_SHA) == set(d17.SEALED_DRIVER_SHA) | {
        "a_1003_d18_driver.py", "a_1000_d17_driver.py"}


def test_artifact_paths_and_schema():
    assert d20.SCHEMA == "causal-rsi-1008-d20-run-v1"
    assert d20.UNIT == "1008"
    assert d20.PRECHECK_PATH.name == "1008_d20_precheck_run1.json"
    assert d20.RUN_PATHS == {"run1": "1008_d20_run1.json",
                             "run2": "1008_d20_run2.json"}
    assert d20.PRECHECK_PATH.parent == d20.RESULTS
    assert d20.RESULTS == d20.ROOT / "results"
    assert d20._write_exclusive is d20.ref._write_exclusive
    assert d20._encode is d20.ref._encode


# ---------- §7.8 资源门 ----------

def test_resource_gate_binding(monkeypatch):
    assert d20.GATE_SCRIPT == d20.ROOT / "scripts" / "pc_resource_gate.py"
    assert d20.GATE_SCRIPT.exists()
    assert d20.GATE_ARGS == ("--no-gpu",)
    seen = {}

    class _Proc:
        returncode = 0
        stdout = "{}"
        stderr = ""

    def fake_run(cmd, **kwargs):
        seen["cmd"] = list(cmd)
        return _Proc()

    monkeypatch.setattr(d20.subprocess, "run", fake_run)
    rep = d20.run_resource_gate()
    assert seen["cmd"][0] == d20.sys.executable
    assert seen["cmd"][1] == str(d20.GATE_SCRIPT)
    assert seen["cmd"][2:] == ["--no-gpu"]
    assert rep["returncode"] == 0 and rep["skipped"] is False


def test_gate_refusal_zero_write(monkeypatch):
    monkeypatch.setattr(d20, "stop_present", lambda: False)
    monkeypatch.setattr(d20, "run_resource_gate",
                        lambda: {"returncode": 1, "stdout": "{}", "stderr": "",
                                 "skipped": False})
    writes = []
    monkeypatch.setattr(d20, "_write_json", lambda path, result: writes.append(path))
    monkeypatch.setattr(d20.sys, "argv", ["a_1008_d20_driver.py", "precheck"])
    assert d20.main() == 3
    assert writes == []


def test_skip_gate_refused_on_results_dir(monkeypatch):
    monkeypatch.setattr(d20, "stop_present", lambda: False)
    writes = []
    monkeypatch.setattr(d20, "_write_json", lambda path, result: writes.append(path))
    monkeypatch.setattr(d20.sys, "argv",
                        ["a_1008_d20_driver.py", "precheck", "--skip-gate"])
    assert d20.main() == 3
    assert writes == []


# ---------- 实现轴：写盘本体 ----------

def test_write_json_uses_exclusive_binary_write(tmp_path, monkeypatch):
    calls = []
    real = d20.ref._write_exclusive

    def recorder(path, payload):
        calls.append((path, type(payload).__name__, len(payload)))
        return real(path, payload)

    monkeypatch.setattr(d20, "_write_exclusive", recorder)
    target = tmp_path / "x.json"
    payload = d20._write_json(target, {"a": 1, "b": "中"})
    assert len(calls) == 1
    assert calls[0][0] == target and calls[0][1] == "bytes"
    assert isinstance(payload, bytes)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.json"]
    assert target.read_bytes() == payload


def test_gate_script_sha_binding():
    got = hashlib.sha256((ROOT / "scripts" / "pc_resource_gate.py").read_bytes()).hexdigest()
    assert got == d20.GATE_SHA
    assert d20.GATE_ARGS == ("--no-gpu",)


def test_precheck_gate_rejects_missing_fail_and_sha_mismatch(tmp_path):
    import json as _json

    missing = tmp_path / "1008_d20_precheck_run1.json"
    try:
        d20.precheck_gate(missing)
    except d20.ApparatusError:
        pass
    else:
        raise AssertionError("预检产物缺失必须抛 ApparatusError")

    drv_sha = hashlib.sha256(DRIVER.read_bytes()).hexdigest()

    def write(status, sha):
        missing.write_text(_json.dumps({
            "status": status, "verdict": status,
            "implementation": {"driver_sha256": sha},
        }, ensure_ascii=False), encoding="utf-8")

    write("D20_PRECHECK_FAIL", drv_sha)
    try:
        d20.precheck_gate(missing)
    except d20.ApparatusError:
        pass
    else:
        raise AssertionError("预检未 PASS 必须抛 ApparatusError")

    write(d20.PRECHECK_PASS, "0" * 64)
    try:
        d20.precheck_gate(missing)
    except d20.ApparatusError:
        pass
    else:
        raise AssertionError("驱动 SHA 不一致必须抛 ApparatusError")

    write(d20.PRECHECK_PASS, drv_sha)
    assert d20.precheck_gate(missing) == hashlib.sha256(missing.read_bytes()).hexdigest()
