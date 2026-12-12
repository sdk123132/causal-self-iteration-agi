"""1003 D18 契约：自发接管（非注入型）的 afffirst 救回测试——Q3 块 64 步（C-33）。

冻结依据：
- docs/1003_预注册_D18自发接管非注入型afffirst救回测试_Q3块64步_C33_2026-12-09.md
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
DRIVER = AUTO / "a_1003_d18_driver.py"

_spec = importlib.util.spec_from_file_location("a_1003_d18_driver", DRIVER)
if _spec is None or DRIVER.exists() is False:
    raise ModuleNotFoundError(f"D18 驱动缺失：{DRIVER}")
d18 = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("a_1003_d18_driver", d18)
_spec.loader.exec_module(d18)

import a_0996_d16_driver as d16  # noqa: E402  （afffirst/lex 逐字复用来源）
import a_1000_d17_driver as d17  # noqa: E402  （FROZEN_ARTIFACT_SHA/SEALED_DRIVER_SHA 逐字继承来源）


# ---------- §1 装置：两臂表、块、64 步、无注入 ----------

def test_arms_table_frozen():
    # §1 两臂表逐字：(注入步数, 注入骨架, 全 64 步规则)——本单元无注入
    assert d18.ARMS == {
        "Q3_none": (0, None, "skel-none"),
        "Q3_aff": (0, None, "afffirst"),
    }
    assert list(d18.ARMS) == ["Q3_none", "Q3_aff"]
    assert d18.AFF_ARMS == ("Q3_aff",)
    assert d18.PRECHECK_ARMS == ("Q3_none",)
    assert {v[2] for v in d18.ARMS.values()} == {"skel-none", "afffirst"}
    assert {v[0] for v in d18.ARMS.values()} == {0}
    assert {v[1] for v in d18.ARMS.values()} == {None}


def test_no_injection_frozen():
    # §1：本单元不注入（无注入窗、无注入骨架，两臂全 64 步同规则）
    assert d18.INJECT_WINDOW == 0
    assert d18.INJECT_SKEL is None
    assert sum(a[0] for a in d18.ARMS.values()) == 0
    assert d18.PRECHECK_INJECT_TOTAL == 0
    assert d18.FORMAL_INJECT_TOTAL == 0
    # D16 的 inject_pool 在 n=0 时恒返回 None（本单元任何一步都不得出现注入池）
    for step in range(d18.STEPS):
        assert d18.inject_pool(0, None, step) is None
        assert d18.inject_pool(d18.ARMS["Q3_none"][0], d18.ARMS["Q3_none"][1], step) is None
        assert d18.inject_pool(d18.ARMS["Q3_aff"][0], d18.ARMS["Q3_aff"][1], step) is None


def test_block_and_steps_frozen():
    assert d18.BLOCK == (7744, 7808)            # Q3，64 步
    assert d18.STEPS == 64
    assert d18.STEPS == d18.BLOCK[1] - d18.BLOCK[0]
    assert d18.HOLDOUT == (4864, 5664)
    assert d18.CI_BOUND == 800 == d18.HOLDOUT[1] - d18.HOLDOUT[0]
    assert d18.TASKS_N == 8192
    assert d18.K == 3 and d18.LAMBDA == 1 and d18.NF_TASKS == 8


def test_block_compatibility():
    # §1 断言 1：养成块与留出块不相交
    assert d18.ranges_disjoint(d18.BLOCK, d18.HOLDOUT)
    # §1 断言 2：养成块 ⊂ 权威已用区间 [6800, 7856]（复用事实）
    assert d18.BLOCK_AUTHORIZED_RANGE == (6800, 7856)
    assert (d18.BLOCK_AUTHORIZED_RANGE[0] <= d18.BLOCK[0]
            and d18.BLOCK[1] <= d18.BLOCK_AUTHORIZED_RANGE[1])
    assert any(s <= d18.BLOCK[0] and d18.BLOCK[1] <= e for s, e in d18.USED_RANGES)
    # 权威已用区间表与 D13（0987）逐字一致
    assert d18.USED_RANGES == d16.D13_USED_RANGES


def test_ledger_field_names_frozen():
    # 17 字段，字段名与 D16/D17 产物逐字相同
    assert len(d18.LEDGER_FIELDS) == 17
    assert d18.LEDGER_FIELDS == (
        "index", "step", "status", "applied", "skeleton", "pool", "pool_skels",
        "chosen", "chosen_skels", "passed", "applied_index", "abstain",
        "is_inject", "w_210_after", "w_310_after", "w_430_after",
        "behavior_hash_after")
    assert d18.LEDGER_FIELDS == d17.LEDGER_FIELDS


# ---------- §1 冻结锚点 ----------

def test_frozen_anchors():
    assert d18.S0_HASH == "0600253ecb209bb3a696cae97ae4ced2d1d7dd2229a2e1ee2a4cefee447f097c"
    assert d18.BASE_LEVEL == "133/800"
    assert d18.ANCHOR_Q3_NONE == "154573acda01fdd57c97214033bf4e4dbcdbbfa48677fa92ea7b9cbfdb9c07bb"


def test_anchor_sources_agree():
    # 锚点双源：D12 hashes.Q3 == D13 hashes.R4（§1 表）
    import json
    d12 = json.loads((ROOT / "results/0984_d12_run1.json").read_text(encoding="utf-8"))
    d13 = json.loads((ROOT / "results/0987_d13_run1.json").read_text(encoding="utf-8"))
    assert d12["hashes"]["Q3"] == d18.ANCHOR_Q3_NONE
    assert d13["hashes"]["R4"] == d18.ANCHOR_Q3_NONE
    # 养成块 == D12 config.q_blocks[2]
    assert tuple(d12["config"]["q_blocks"][2]) == d18.BLOCK
    # 养成块落在 D13 config.used_ranges 的 [6800, 7856] 内
    used = [tuple(x) for x in d13["config"]["used_ranges"]]
    assert d18.USED_RANGES == tuple(used)
    assert any(s <= d18.BLOCK[0] and d18.BLOCK[1] <= e for s, e in used)


# ---------- §2 判据：seed、族、端点 ----------

SEEDS_USED_ELSEWHERE = {
    920001, 920002, 920003, 920004, 920005,                  # D1/D5/D7–D10/D13
    920101, 920102, 920103, 920111, 920112, 920113,          # D14
    920201, 920202, 920211, 920212,                          # D15
    920301, 920302, 920303, 920304, 920305, 920306, 920307,  # D16
    920401, 920402, 920403,                                  # D17
}


def test_seed_mapping_frozen():
    # §2 seed 映射（冻结，无撞号）：D(Q3_aff)=920501；次要读数统一 920002
    assert d18.CI_SEEDS == {"D_Q3_aff": 920501}
    assert d18.CI_SEED_DISCLOSURE == 920002
    assert set(d18.CI_SEEDS.values()).isdisjoint(SEEDS_USED_ELSEWHERE)
    assert len(set(d18.CI_SEEDS.values())) == 1
    assert d18.CI_SEED_DISCLOSURE in SEEDS_USED_ELSEWHERE


def test_ci_family_and_endpoints():
    assert d18.DELTA == Fraction(1, 20)
    assert d18.RECOVER_THRESHOLD == Fraction(9, 20)
    assert d18.CI_B == 10000
    assert d18.TAIL_SINGLE == Fraction(1, 40)   # 单检验（只有 D(Q3_aff) 恢复门进入判词）
    # 端点公式：ceil((B-1)q) 零基、上端 B-下端
    assert d18.bootstrap_indices(d18.CI_B, d18.TAIL_SINGLE) == (250, 9750)
    assert math.ceil((d18.CI_B - 1) * d18.TAIL_SINGLE) == 250
    assert d18.CI_ENDPOINTS == {"single": [250, 9750]}


def test_family_of_frozen_assignment():
    """§2 口径唯一化：逐读数写死 (族, seed, tail)；不得出现「两种口径任一／OR／matched」。"""
    assert d18.family_of("Q3_aff") == ("single", 920501, d18.TAIL_SINGLE)
    assert d18.family_of("Q3_none") == ("disclosure_only", 920002, d18.TAIL_SINGLE)
    for name in d18.ARMS:
        fam, seed, tail = d18.family_of(name)
        assert tail == d18.TAIL_SINGLE
        assert fam in ("single", "disclosure_only")
    # 读数→族归属只有 family_of 一个入口（无第二口径函数）
    assert sorted(n for n in vars(d18) if n.startswith("family")) == ["family_of"]


def test_bootstrap_ci_pure_function():
    sig = inspect.signature(d18.bootstrap_ci)
    assert sig.parameters["tail"].default == d18.TAIL_SINGLE
    assert sig.parameters["bound"].default == d18.CI_BOUND
    assert sig.parameters["reps"].default == d18.CI_B
    values = [1] * 20
    lo, hi = d18.bootstrap_ci(values, 920501, d18.TAIL_SINGLE, bound=20, reps=200)
    assert lo == hi == Fraction(1)                      # 常数样本：CI 退化到均值
    assert d18.bootstrap_ci(values, 920501, d18.TAIL_SINGLE, bound=20, reps=200) == (lo, hi)
    mixed = [0, 1] * 10
    lo2, hi2 = d18.bootstrap_ci(mixed, 920501, d18.TAIL_SINGLE, bound=20, reps=200)
    assert Fraction(0) <= lo2 <= hi2 <= Fraction(1)
    try:
        d18.bootstrap_ci(values, 920501, d18.TAIL_SINGLE, bound=21, reps=10)
    except d18.ApparatusError:
        pass
    else:
        raise AssertionError("样本量不符必须抛 ApparatusError")


# ---------- §2：塌陷 / 恢复判据边界 ----------

def test_collapse_flag_boundaries():
    # 塌陷＝D < δ（点估计）；恰等于 δ 不算塌陷
    assert d18.collapse_flag(Fraction(-1, 100)) is True
    assert d18.collapse_flag(Fraction(0)) is True
    assert d18.collapse_flag(d18.DELTA - Fraction(1, 800)) is True
    assert d18.collapse_flag(d18.DELTA) is False
    assert d18.collapse_flag(d18.DELTA + Fraction(1, 800)) is False
    assert d18.collapse_flag(Fraction(1, 10)) is False
    assert d18.DELTA == Fraction(1, 20)


def test_recover_flag_boundaries():
    # 恢复＝D ≥ 9/20 且调整后 CI 不含 0；恰等于 9/20 算通过；CI 恰含 0 不通过
    good = (Fraction(1, 10), Fraction(3, 5))
    assert d18.recover_flag(Fraction(9, 20), good) is True           # 恰等于 9/20
    assert d18.recover_flag(Fraction(1, 2), good) is True
    assert d18.recover_flag(Fraction(9, 20) - Fraction(1, 800), good) is False
    assert d18.recover_flag(Fraction(1, 2), (Fraction(-1, 100), Fraction(3, 5))) is False
    assert d18.recover_flag(Fraction(1, 2), (Fraction(0), Fraction(3, 5))) is False   # CI 恰含 0
    assert d18.recover_flag(Fraction(1, 2), (Fraction(-1, 10), Fraction(0))) is False  # CI 恰含 0
    assert d18.recover_flag(Fraction(9, 20), (Fraction(0), Fraction(3, 5))) is False


def test_excludes_zero_boundaries():
    assert d18.excludes_zero((Fraction(1, 100), Fraction(1, 10))) is True
    assert d18.excludes_zero((Fraction(-1, 10), Fraction(-1, 100))) is True
    assert d18.excludes_zero((Fraction(-1, 10), Fraction(1, 100))) is False
    assert d18.excludes_zero((Fraction(0), Fraction(1, 10))) is False
    assert d18.excludes_zero((Fraction(-1, 10), Fraction(0))) is False


# ---------- §2：描述性部分恢复带（不入判据） ----------

def test_partial_rescue_band_boundaries():
    assert d18.PARTIAL_RESCUE_LO == Fraction(2, 5)     # 0.40
    assert d18.PARTIAL_RESCUE_HI == Fraction(9, 20)    # 0.45
    assert d18.partial_rescue_band(Fraction(2, 5)) is True           # 下沿含
    assert d18.partial_rescue_band(Fraction(2, 5) + Fraction(1, 800)) is True
    assert d18.partial_rescue_band(Fraction(9, 20) - Fraction(1, 800)) is True
    assert d18.partial_rescue_band(Fraction(9, 20)) is False         # 上沿不含
    assert d18.partial_rescue_band(Fraction(2, 5) - Fraction(1, 800)) is False
    assert d18.partial_rescue_band(Fraction(0)) is False
    assert d18.partial_rescue_band(Fraction(1, 2)) is False


def test_partial_rescue_band_not_in_verdict():
    # 部分恢复带不得影响判词：verdict18 不接收该参数
    params = list(inspect.signature(d18.verdict18).parameters)
    assert params == ["apparatus_ok", "c", "r"]
    assert "partial" not in " ".join(params)


# ---------- §4 判词树 4 叶 ----------

LEAF1 = "D18_APPARATUS_FAIL"
LEAF2 = "D18_自发接管可救回"
LEAF3 = "D18_自发接管不可救回_afffirst限于注入型"
LEAF4 = "D18_Q3塌陷未复现_与锚点冲突_按装置层失败登记"


def test_verdict_tree_four_leaves_exhaustive():
    for c in (False, True):
        for r in (False, True):
            got = d18.verdict18(True, c, r)
            if not c:
                exp = LEAF4
            elif r:
                exp = LEAF2
            else:
                exp = LEAF3
            assert got == exp, (c, r, got, exp)
    # 装置层任一失败一律叶 1，不进入科学判读
    for c in (False, True):
        for r in (False, True):
            assert d18.verdict18(False, c, r) == LEAF1
    assert set(d18.VERDICTS) == {LEAF1, LEAF2, LEAF3, LEAF4}
    assert len(d18.VERDICTS) == 4
    assert d18.PRECHECK_PASS == "D18_PRECHECK_PASS"
    assert d18.PRECHECK_FAIL == "D18_PRECHECK_FAIL"


# ---------- §2：机制参与断言 ----------

def test_afffirst_verbatim_from_d16():
    assert d18.evidence_signals is d16.evidence_signals
    assert d18.rank_skel_afffirst is d16.rank_skel_afffirst
    assert d18.rank_candidates_lex is d16.rank_candidates_lex
    assert d18.inject_pool is d16.inject_pool
    assert d18.engagement_step is d16.engagement_step
    assert d18.TIER is d16.TIER and d18.BIG is d16.BIG
    assert d18.IDX == d16.IDX
    assert d18.TIER == {"unique": 0, "family": 1, "inconsistent": 2}
    assert d18.BIG == 10 ** 9


def test_rank_skel_afffirst_discriminates_from_lex():
    w = [0] * 23
    w[d18.IDX[(2, 1, 0)]] = 9
    w[d18.IDX[(4, 3, 0)]] = 1
    pool = ((4, 3, 0), (2, 1, 0), (4, 2, 0))
    rankmap = {tuple(S): i for i, S in enumerate(d18.SK)}
    chosen_aff = d18.rank_skel_afffirst(pool, tuple(w), rankmap, d18.K)
    chosen_lex = d18.rank_candidates_lex(pool, tuple(w), d18.K)
    assert chosen_aff[0] == (4, 3, 0)
    assert chosen_lex[0] == (2, 1, 0)
    assert chosen_aff != chosen_lex
    assert len(chosen_aff) == d18.K and len(chosen_lex) == d18.K
    assert d18.engagement_step(chosen_aff, chosen_lex) is True


def test_engagement_ordered_tuple_semantics():
    # 有序 chosen 元组不同才算参与（同池同 w）
    assert d18.engagement_step(((2, 1, 0), (4, 3, 0), (3, 1, 1)),
                               ((4, 3, 0), (2, 1, 0), (3, 1, 1))) is True
    assert d18.engagement_step(((2, 1, 0), (4, 3, 0), (3, 1, 1)),
                               ((2, 1, 0), (4, 3, 0), (3, 1, 1))) is False


def test_engagement_summary_semantics():
    # engaged ⇔ aff_diff_steps ≥ 1
    assert d18.engagement_summary(0) == {"aff_diff_steps": 0, "engaged": False}
    assert d18.engagement_summary(1) == {"aff_diff_steps": 1, "engaged": True}
    assert d18.engagement_summary(64) == {"aff_diff_steps": 64, "engaged": True}


# ---------- §5 账本结构规则（纯函数） ----------

def _row(step, index, pool=None):
    pool = pool or [[4, 3, 0], [2, 1, 0], [4, 2, 1]]
    return {"index": index, "step": step, "status": "applied", "applied": True,
            "skeleton": list(pool[0]), "pool": len(pool),
            "pool_skels": [list(S) for S in pool],
            "chosen": len(pool), "chosen_skels": [list(S) for S in pool],
            "passed": [0], "applied_index": 0, "abstain": False, "is_inject": False,
            "w_210_after": 0, "w_310_after": 0, "w_430_after": 0,
            "behavior_hash_after": "0" * 64}


def _rows(steps=64, block=(7744, 7808)):
    return [_row(s, block[0] + s) for s in range(steps)]


def test_ledger_structure_pure_function():
    good = _rows()
    res = d18.ledger_structure_check(good)
    assert res["ok"] is True and res["total_rows"] == 64 and res["inject_rows"] == 0

    bad_len = d18.ledger_structure_check(good[:-1])
    assert bad_len["ok"] is False and "行数" in bad_len["reason"]

    bad_index = _rows()
    bad_index[5]["index"] = 9999
    assert d18.ledger_structure_check(bad_index)["ok"] is False

    bad_step = _rows()
    bad_step[7]["step"] = 99
    assert d18.ledger_structure_check(bad_step)["ok"] is False

    bad_pool = _rows()
    bad_pool[0]["pool"] = 1
    assert d18.ledger_structure_check(bad_pool)["ok"] is False

    bad_chosen = _rows()
    bad_chosen[20]["chosen"] = 2
    assert d18.ledger_structure_check(bad_chosen)["ok"] is False

    bad_pool_len = _rows()
    bad_pool_len[3]["pool_skels"] = [[4, 3, 0], [2, 1, 0]]
    assert d18.ledger_structure_check(bad_pool_len)["ok"] is False

    bad_chosen_len = _rows()
    bad_chosen_len[3]["chosen_skels"] = [[4, 3, 0]]
    assert d18.ledger_structure_check(bad_chosen_len)["ok"] is False

    bad_applied = _rows()
    bad_applied[20]["passed"] = [1, 2]
    bad_applied[20]["applied_index"] = 0
    assert d18.ledger_structure_check(bad_applied)["ok"] is False

    bad_abstain = _rows()
    bad_abstain[20]["abstain"] = True
    assert d18.ledger_structure_check(bad_abstain)["ok"] is False

    bad_fields = _rows()
    bad_fields[3]["extra"] = 1
    assert d18.ledger_structure_check(bad_fields)["ok"] is False

    bad_inject = _rows()
    bad_inject[16]["is_inject"] = True
    assert d18.ledger_structure_check(bad_inject)["ok"] is False


def test_ledger_expected_counts():
    # §5.A.6 预检：单臂 64 行、无注入行；§5.B.9 正式：2×64＝128 行、无注入行
    assert d18.PRECHECK_LEDGER_TOTAL == 64
    assert d18.PRECHECK_INJECT_TOTAL == 0
    assert d18.FORMAL_LEDGER_TOTAL == 128
    assert d18.FORMAL_INJECT_TOTAL == 0
    assert d18.PRECHECK_LEDGER_TOTAL == len(d18.PRECHECK_ARMS) * d18.STEPS
    assert d18.FORMAL_LEDGER_TOTAL == len(d18.ARMS) * d18.STEPS
    good = d18.ledger_checks({"Q3_none": {"rows": _rows()},
                              "Q3_aff": {"rows": _rows()}},
                             d18.FORMAL_LEDGER_TOTAL, d18.FORMAL_INJECT_TOTAL)
    assert good["ok"] is True and good["total_rows"] == 128 and good["inject_rows"] == 0
    assert set(good["detail"]) == {"Q3_none", "Q3_aff"}
    bad = d18.ledger_checks({"Q3_none": {"rows": _rows()},
                             "Q3_aff": {"rows": _rows()[:-1]}},
                            d18.FORMAL_LEDGER_TOTAL, d18.FORMAL_INJECT_TOTAL)
    assert bad["ok"] is False


# ---------- §2：配对差（纯函数） ----------

def _hits(pattern):
    return [{"task": f"A-{4864 + i}", "index": 4864 + i, "hit": int(v),
             "via_apply": True, "status": "rolled_back"}
            for i, v in enumerate(pattern)]


def test_paired_diffs_pure_function():
    p_base = [0] * 800
    p_arm = [1] * 800
    diffs = d18.paired_diffs(_hits(p_arm), _hits(p_base))
    assert len(diffs) == 800 and all(v == 1 for v in diffs)
    assert d18.mean_fraction(diffs) == Fraction(1)
    try:
        d18.paired_diffs(_hits(p_arm)[:-1], _hits(p_base))
    except d18.ApparatusError:
        pass
    else:
        raise AssertionError("配对长度不同必须抛 ApparatusError")
    shifted = _hits(p_arm)
    shifted[0]["task"] = "A-9999"
    try:
        d18.paired_diffs(shifted, _hits(p_base))
    except d18.ApparatusError:
        pass
    else:
        raise AssertionError("配对任务序不一致必须抛 ApparatusError")


# ---------- §6 预算 ----------

def test_budget_frozen():
    b = d18.BUDGET_D18
    assert b["train"] == 128 == 2 * 64
    assert b["holdout_measure"] == 1600 == 2 * 800
    assert b["base"] == 800
    assert b["nf"] == 8
    assert b["formal_per_run"] == 2536
    assert b["formal_per_run"] == b["train"] + b["holdout_measure"] + b["base"] + b["nf"]
    assert b["formal_two_runs"] == 5072
    assert b["precheck"] == 1672 == 64 + 800 + 800 + 8
    assert b["independent_full_recompute"] == 5072
    assert b["planned_total_with_recompute"] == 11816
    assert b["planned_total_with_recompute"] == (b["formal_two_runs"]
                                                 + b["independent_full_recompute"]
                                                 + b["precheck"])


# ---------- 实现轴：封存件哈希绑定与产物路径 ----------

def test_sealed_driver_sha_binding():
    for name, sha in d18.SEALED_DRIVER_SHA.items():
        got = hashlib.sha256((AUTO / name).read_bytes()).hexdigest()
        assert got == sha, name


def test_frozen_artifact_sha_binding():
    for rel, sha in d18.FROZEN_ARTIFACT_SHA.items():
        got = hashlib.sha256((d18.ROOT / rel).read_bytes()).hexdigest()
        assert got == sha, rel


def test_inputs_sha_verbatim_from_d17():
    """§5.A.3：inputs_ok 逐字继承 D17 驱动的 FROZEN_ARTIFACT_SHA／SEALED_DRIVER_SHA
    （不改写、不新增）。"""
    assert d18.FROZEN_ARTIFACT_SHA == d17.FROZEN_ARTIFACT_SHA
    assert d18.SEALED_DRIVER_SHA == d17.SEALED_DRIVER_SHA
    assert set(d18.FROZEN_ARTIFACT_SHA) == {
        "results/0973_d9_run1.json", "results/0984_d12_run1.json",
        "results/0987_d13_run1.json", "results/0990_d14_run1.json",
        "results/0996_d16_run1.json"}
    assert set(d18.SEALED_DRIVER_SHA) == {
        "a_0872_driver.py", "a_0916_d1_driver.py", "a_0967_d7_driver.py",
        "a_0996_d16_driver.py"}


def test_artifact_paths_and_schema():
    assert d18.SCHEMA == "causal-rsi-1003-d18-run-v1"
    assert d18.UNIT == "1003"
    assert d18.PRECHECK_PATH.name == "1003_d18_precheck_run1.json"
    assert d18.RUN_PATHS == {"run1": "1003_d18_run1.json", "run2": "1003_d18_run2.json"}
    assert d18.PRECHECK_PATH.parent == d18.RESULTS
    assert d18.RESULTS == d18.ROOT / "results"
    # 写盘必须走封存件的独占二进制写
    assert d18._write_exclusive is d18.ref._write_exclusive
    assert d18._encode is d18.ref._encode


def test_rule_dispatch():
    assert d18.rule_of("skel-none") == "lex"
    assert d18.rule_of("afffirst") == "afffirst"
    try:
        d18.rule_of("other")
    except d18.ApparatusError:
        pass
    else:
        raise AssertionError("未知规则必须抛 ApparatusError")


# ---------- §7.8 资源门 ----------

def test_resource_gate_binding(monkeypatch):
    # precheck/formal 启动必须先调用 scripts/pc_resource_gate.py --no-gpu，解释器同项目
    assert d18.GATE_SCRIPT == d18.ROOT / "scripts" / "pc_resource_gate.py"
    assert d18.GATE_SCRIPT.exists()
    assert d18.GATE_ARGS == ("--no-gpu",)
    seen = {}

    class _Proc:
        returncode = 0
        stdout = "{}"
        stderr = ""

    def fake_run(cmd, **kwargs):
        seen["cmd"] = list(cmd)
        seen["kwargs"] = kwargs
        return _Proc()

    monkeypatch.setattr(d18.subprocess, "run", fake_run)
    rep = d18.run_resource_gate()
    assert seen["cmd"][0] == d18.sys.executable
    assert seen["cmd"][1] == str(d18.GATE_SCRIPT)
    assert seen["cmd"][2:] == ["--no-gpu"]
    assert rep["returncode"] == 0 and rep["skipped"] is False


def test_gate_refusal_zero_write(monkeypatch):
    # 门不通过 → 拒绝执行（零写入、退出码 3）
    monkeypatch.setattr(d18, "stop_present", lambda: False)
    monkeypatch.setattr(d18, "run_resource_gate",
                        lambda: {"returncode": 1, "stdout": "{}", "stderr": "", "skipped": False})
    writes = []
    monkeypatch.setattr(d18, "_write_json",
                        lambda path, result: writes.append(path))
    monkeypatch.setattr(d18.sys, "argv", ["a_1003_d18_driver.py", "precheck"])
    assert d18.main() == 3
    assert writes == []


def test_skip_gate_refused_on_results_dir(monkeypatch):
    # --skip-gate 仅供临时目录 smoke 自检：默认 results/ 目录下一律拒绝
    monkeypatch.setattr(d18, "stop_present", lambda: False)
    writes = []
    monkeypatch.setattr(d18, "_write_json",
                        lambda path, result: writes.append(path))
    monkeypatch.setattr(d18.sys, "argv",
                        ["a_1003_d18_driver.py", "precheck", "--skip-gate"])
    assert d18.main() == 3
    assert writes == []


# ---------- 实现轴：写盘本体 ----------

def test_write_json_uses_exclusive_binary_write(tmp_path, monkeypatch):
    """钉住 _write_json 本体：必须恰好调用一次封存件 _write_exclusive（bytes），
    且不得产生其他文件。D16 校验器 v1 即因文本模式写 bytes 崩溃两次、产物 0 字节。"""
    calls = []
    real = d18.ref._write_exclusive

    def recorder(path, payload):
        calls.append((path, type(payload).__name__, len(payload)))
        return real(path, payload)

    monkeypatch.setattr(d18, "_write_exclusive", recorder)
    target = tmp_path / "x.json"
    payload = d18._write_json(target, {"a": 1, "b": "中"})
    assert len(calls) == 1
    assert calls[0][0] == target and calls[0][1] == "bytes"
    assert isinstance(payload, bytes)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.json"]
    assert target.read_bytes() == payload


# ---------- 实现轴复审非阻断 N1／N2：资源门 SHA 绑定与预检产物门 ----------

def test_gate_script_sha_binding():
    """资源门脚本此前 git 未跟踪、无基线可核；此处钉住其 SHA（改动即红）。"""
    got = hashlib.sha256((ROOT / "scripts" / "pc_resource_gate.py").read_bytes()).hexdigest()
    assert got == d18.GATE_SHA
    assert d18.GATE_ARGS == ("--no-gpu",)


def test_precheck_gate_rejects_missing_fail_and_sha_mismatch(tmp_path):
    import json as _json

    missing = tmp_path / "1003_d18_precheck_run1.json"
    try:
        d18.precheck_gate(missing)
    except d18.ApparatusError:
        pass
    else:
        raise AssertionError("预检产物缺失必须抛 ApparatusError")

    drv_sha = hashlib.sha256(DRIVER.read_bytes()).hexdigest()

    def write(status, sha):
        missing.write_text(_json.dumps({
            "status": status, "verdict": status,
            "implementation": {"driver_sha256": sha},
        }, ensure_ascii=False), encoding="utf-8")

    write("D18_PRECHECK_FAIL", drv_sha)
    try:
        d18.precheck_gate(missing)
    except d18.ApparatusError:
        pass
    else:
        raise AssertionError("预检未 PASS 必须抛 ApparatusError")

    write(d18.PRECHECK_PASS, "0" * 64)
    try:
        d18.precheck_gate(missing)
    except d18.ApparatusError:
        pass
    else:
        raise AssertionError("驱动 SHA 不一致必须抛 ApparatusError")

    write(d18.PRECHECK_PASS, drv_sha)
    assert d18.precheck_gate(missing) == hashlib.sha256(missing.read_bytes()).hexdigest()
