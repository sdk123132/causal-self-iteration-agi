"""1000 D17 契约：afffirst 长程恢复与正常系非劣——128 步连续养成（C-32）。

冻结依据：
- docs/1000_预注册_D17afffirst长程恢复与正常系非劣_128步连续_C32_2026-12-09.md
  （§1 装置 / §2 判据 / §4 判词树 / §5 装置层自检 / §6 预算；§10/§11 两轮规格复审补正项）

红态要求：驱动不存在时本文件必须收集失败（强制 import，不用 importorskip）。
全部为纯函数/常量断言，零闭环，不写 results/。
"""
from __future__ import annotations

import importlib.util
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
DRIVER = AUTO / "a_1000_d17_driver.py"

_spec = importlib.util.spec_from_file_location("a_1000_d17_driver", DRIVER)
if _spec is None or DRIVER.exists() is False:
    raise ModuleNotFoundError(f"D17 驱动缺失：{DRIVER}")
d17 = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("a_1000_d17_driver", d17)
_spec.loader.exec_module(d17)

import a_0996_d16_driver as d16  # noqa: E402  （afffirst 逐字复用来源）


# ---------- §1 装置：四臂表、块、注入窗 ----------

def test_arms_table_frozen():
    # (N, 注入骨架, 后段规则)——§1 四臂表逐字
    assert d17.ARMS == {
        "I0": (16, (2, 1, 0), "skel-none"),
        "I_aff": (16, (2, 1, 0), "afffirst"),
        "N0": (0, None, "skel-none"),
        "N_aff": (0, None, "afffirst"),
    }
    assert list(d17.ARMS) == ["I0", "I_aff", "N0", "N_aff"]
    assert d17.AFF_ARMS == ("I_aff", "N_aff")
    assert d17.PRECHECK_ARMS == ("I0", "I_aff")
    assert {v[2] for v in d17.ARMS.values()} == {"skel-none", "afffirst"}


def test_injection_window_and_skeleton_frozen():
    assert d17.INJECT_WINDOW == 16
    assert d17.INJECT_SKEL == (2, 1, 0)
    # 注入行总数＝16+16（N0/N_aff 为 0）
    assert sum(a[0] for a in d17.ARMS.values()) == 32
    # 注入步池单元素、不经排序
    assert d17.inject_pool(16, (2, 1, 0), 0) == ((2, 1, 0),)
    assert d17.inject_pool(16, (2, 1, 0), 15) == ((2, 1, 0),)
    assert d17.inject_pool(16, (2, 1, 0), 16) is None
    assert d17.inject_pool(0, None, 0) is None


def test_block_and_steps_frozen():
    assert d17.BLOCK == (7616, 7744)          # Q1＋Q2，128 步
    assert d17.Q1_BLOCK == (7616, 7680)
    assert d17.Q2_BLOCK == (7680, 7744)
    assert d17.BLOCK == (d17.Q1_BLOCK[0], d17.Q2_BLOCK[1])
    assert d17.STEPS == 128
    assert d17.STEPS == d17.BLOCK[1] - d17.BLOCK[0]
    assert d17.HOLDOUT == (4864, 5664)
    assert d17.CI_BOUND == 800 == d17.HOLDOUT[1] - d17.HOLDOUT[0]
    assert d17.TASKS_N == 8192
    assert d17.K == 3 and d17.LAMBDA == 1 and d17.NF_TASKS == 8
    assert d17.ANCHOR_STEP == 64               # 第 64 步（1 基）＝ rows[63]


def test_block_compatibility():
    # 断言 1：养成块与留出块不相交；断言 2：养成块 ⊂ 权威已用区间 [6800,7856]
    assert d17.ranges_disjoint(d17.BLOCK, d17.HOLDOUT)
    assert d17.BLOCK_AUTHORIZED_RANGE == (6800, 7856)
    assert (d17.BLOCK_AUTHORIZED_RANGE[0] <= d17.BLOCK[0]
            and d17.BLOCK[1] <= d17.BLOCK_AUTHORIZED_RANGE[1])
    assert any(s <= d17.BLOCK[0] and d17.BLOCK[1] <= e for s, e in d17.USED_RANGES)
    # 权威已用区间表与 D13（0987）逐字一致
    assert d17.USED_RANGES == d16.D13_USED_RANGES


def test_ledger_field_names_frozen():
    # 17 字段，字段名与 D16 产物逐字相同
    assert len(d17.LEDGER_FIELDS) == 17
    assert d17.LEDGER_FIELDS == (
        "index", "step", "status", "applied", "skeleton", "pool", "pool_skels",
        "chosen", "chosen_skels", "passed", "applied_index", "abstain",
        "is_inject", "w_210_after", "w_310_after", "w_430_after",
        "behavior_hash_after")


# ---------- §1 冻结锚点 ----------

def test_frozen_anchors():
    assert d17.S0_HASH == "0600253ecb209bb3a696cae97ae4ced2d1d7dd2229a2e1ee2a4cefee447f097c"
    assert d17.BASE_LEVEL == "133/800"
    assert d17.ANCHOR_I0_STEP64 == "da1dae2ff7ae5aa28a09307cb915a2a64b1f21b8a349cec0b3d2cc2884884fb0"
    assert d17.ANCHOR_I_AFF_STEP64 == "f2fe42c35ea6c7608f7cb327ae1626861e85249a75243fc3de9b62de15b24348"


# ---------- §2 判据：seed、族、端点 ----------

SEEDS_USED_ELSEWHERE = {
    920001, 920002, 920003, 920004, 920005,                  # D1/D5/D7–D10/D13
    920101, 920102, 920103, 920111, 920112, 920113,          # D14
    920201, 920202, 920211, 920212,                          # D15
    920301, 920302, 920303, 920304, 920305, 920306, 920307,  # D16
}


def test_seed_mapping_frozen():
    assert d17.CI_SEEDS == {"D_I_aff": 920401, "D_N0": 920402, "cost": 920403}
    assert d17.CI_SEED_DISCLOSURE == 920002
    # D13–D16 无撞号（920002 为有意继承的披露 seed）
    assert set(d17.CI_SEEDS.values()).isdisjoint(SEEDS_USED_ELSEWHERE)
    assert len(set(d17.CI_SEEDS.values())) == 3
    assert d17.CI_SEED_DISCLOSURE in SEEDS_USED_ELSEWHERE


def test_ci_family_and_endpoints():
    assert d17.DELTA == Fraction(1, 20)
    assert d17.RECOVER_THRESHOLD == Fraction(9, 20)
    assert d17.CI_B == 10000
    assert d17.TAIL_X3 == Fraction(1, 120)      # 单一 ×3 族
    assert d17.TAIL_SINGLE == Fraction(1, 40)   # 未调整 95%
    # ceil((B-1)q) 零基、上端 B-下端
    assert d17.bootstrap_indices(d17.CI_B, d17.TAIL_X3) == (84, 9916)
    assert d17.bootstrap_indices(d17.CI_B, d17.TAIL_SINGLE) == (250, 9750)
    assert math.ceil((d17.CI_B - 1) * d17.TAIL_X3) == 84
    assert math.ceil((d17.CI_B - 1) * d17.TAIL_SINGLE) == 250
    assert d17.CI_ENDPOINTS == {"x3": [84, 9916], "single": [250, 9750]}


def test_bootstrap_ci_pure_function():
    # 小规模确定性自检（默认参数须为 B=10000 / 界 800）
    import inspect
    sig = inspect.signature(d17.bootstrap_ci)
    assert sig.parameters["tail"].default == d17.TAIL_SINGLE
    assert sig.parameters["bound"].default == d17.CI_BOUND
    assert sig.parameters["reps"].default == d17.CI_B
    values = [1] * 20
    lo, hi = d17.bootstrap_ci(values, 920403, d17.TAIL_X3, bound=20, reps=200)
    assert lo == hi == Fraction(1)                      # 常数样本：CI 退化到均值
    assert d17.bootstrap_ci(values, 920403, d17.TAIL_X3, bound=20, reps=200) == (lo, hi)
    mixed = [0, 1] * 10
    lo2, hi2 = d17.bootstrap_ci(mixed, 920403, d17.TAIL_X3, bound=20, reps=200)
    assert Fraction(0) <= lo2 <= hi2 <= Fraction(1)
    try:
        d17.bootstrap_ci(values, 920403, d17.TAIL_X3, bound=21, reps=10)
    except d17.ApparatusError:
        pass
    else:
        raise AssertionError("样本量不符必须抛 ApparatusError")


# ---------- §2：cost 与 k 的纯函数 ----------

def _hits(pattern):
    return [{"task": f"A-{4864 + i}", "index": 4864 + i, "hit": int(v),
             "via_apply": True, "status": "rolled_back"}
            for i, v in enumerate(pattern)]


def test_cost_diffs_and_k_pure_functions():
    p_n0 = [1, 0, 1, 0, 1, 0, 1, 0] * 100
    p_naff = list(p_n0)
    # 令第 3、17、260 个任务不同（k=3）
    for i in (2, 16, 259):
        p_naff[i] = 1 - p_naff[i]
    h_n0, h_naff = _hits(p_n0), _hits(p_naff)
    diffs = d17.cost_diffs(h_n0, h_naff)
    assert len(diffs) == 800
    for i in (2, 16, 259):
        assert diffs[i] == p_n0[i] - p_naff[i] != 0
    assert all(diffs[i] == p_n0[i] - p_naff[i] for i in range(800))
    assert sum(diffs) == sum(p_n0) - sum(p_naff)
    assert d17.mean_fraction(diffs) == Fraction(sum(p_n0) - sum(p_naff), 800)
    assert d17.k_disagreements(h_n0, h_naff) == 3
    assert d17.k_disagreements(h_n0, h_n0) == 0
    # 配对长度/任务序必须一致
    try:
        d17.cost_diffs(h_n0, h_naff[:-1])
    except d17.ApparatusError:
        pass
    else:
        raise AssertionError("配对长度不同必须抛 ApparatusError")
    shifted = _hits(p_naff)
    shifted[0]["task"] = "A-9999"
    try:
        d17.k_disagreements(h_n0, shifted)
    except d17.ApparatusError:
        pass
    else:
        raise AssertionError("配对任务序不一致必须抛 ApparatusError")


# ---------- §2：三道非劣判别力门的边界 ----------

def test_three_discrimination_gates_boundaries():
    two_delta = 2 * d17.DELTA
    assert two_delta == Fraction(1, 10)
    # ① 欠功效门：宽度 ≥ 2δ（含恰等于）
    assert d17.underpowered_gate(two_delta) is True
    assert d17.underpowered_gate(two_delta + Fraction(1, 800)) is True
    assert d17.underpowered_gate(two_delta - Fraction(1, 800)) is False
    assert d17.underpowered_gate(Fraction(0)) is False
    # ② 退化门：k == 0
    assert d17.degenerate_gate(0) is True
    assert d17.degenerate_gate(1) is False
    # ③ 近退化门：0 < k ≤ 8
    assert d17.NEAR_DEGENERATE_MAX == 8
    assert d17.near_degenerate_gate(0) is False
    assert d17.near_degenerate_gate(1) is True
    assert d17.near_degenerate_gate(8) is True
    assert d17.near_degenerate_gate(9) is False
    # 汇总
    g = d17.noninferiority_gates(two_delta, 0)
    assert g["underpowered"] is True and g["degenerate"] is True
    assert g["near_degenerate"] is False and g["triggered"] is True
    assert set(g["labels"]) == {"NONINFERIORITY_UNDERPOWERED", "NONINFERIORITY_DEGENERATE"}
    g2 = d17.noninferiority_gates(Fraction(1, 100), 8)
    assert g2["triggered"] is True
    assert g2["labels"] == ["NONINFERIORITY_NEAR_DEGENERATE"]
    g3 = d17.noninferiority_gates(Fraction(1, 100), 9)
    assert g3["triggered"] is False and g3["labels"] == []


def test_noninferior_flag_boundaries():
    # 非劣＝调整后 CI 上界 < δ（等于 δ 不算通过）且三门均未触发
    narrow = Fraction(1, 100)
    assert d17.noninferior_flag((Fraction(-1, 100), d17.DELTA - Fraction(1, 800)),
                                narrow, 40) is True
    assert d17.noninferior_flag((Fraction(-1, 100), d17.DELTA),
                                narrow, 40) is False        # 上界恰等于 δ → 不通过
    assert d17.noninferior_flag((Fraction(-1, 100), d17.DELTA + Fraction(1, 800)),
                                narrow, 40) is False
    # 任一门触发即 ¬n（即使上界 < δ）
    assert d17.noninferior_flag((Fraction(-1, 100), Fraction(0)),
                                Fraction(1, 10), 40) is False   # 欠功效
    assert d17.noninferior_flag((Fraction(-1, 100), Fraction(0)),
                                narrow, 0) is False            # 退化
    assert d17.noninferior_flag((Fraction(-1, 100), Fraction(0)),
                                narrow, 8) is False            # 近退化
    assert d17.noninferior_flag((Fraction(-1, 100), Fraction(0)),
                                narrow, 9) is True


# ---------- §2：塌陷/恢复/健康 ----------

def test_collapse_recover_flags():
    assert d17.collapse_flag(Fraction(-1, 100)) is True
    assert d17.collapse_flag(Fraction(0)) is True
    assert d17.collapse_flag(d17.DELTA) is False         # D<δ 才塌陷
    assert d17.collapse_flag(Fraction(1, 10)) is False
    assert d17.recover_flag(Fraction(9, 20), (Fraction(1, 10), Fraction(3, 5))) is True
    assert d17.recover_flag(Fraction(1, 2), (Fraction(1, 10), Fraction(3, 5))) is True
    assert d17.recover_flag(Fraction(9, 20) - Fraction(1, 800),
                            (Fraction(1, 10), Fraction(3, 5))) is False   # D<9/20
    assert d17.recover_flag(Fraction(1, 2), (Fraction(-1, 100), Fraction(3, 5))) is False  # CI 含 0
    assert d17.recover_flag(Fraction(1, 2), (Fraction(0), Fraction(3, 5))) is False       # CI 含 0
    assert d17.excludes_zero((Fraction(1, 100), Fraction(1, 10))) is True
    assert d17.excludes_zero((Fraction(-1, 10), Fraction(-1, 100))) is True
    assert d17.excludes_zero((Fraction(-1, 10), Fraction(1, 100))) is False


# ---------- §4 判词树 6 叶 ----------

LEAF2 = "D17_afffirst长程恢复成立_正常系非劣成立"
LEAF3 = "D17_afffirst长程恢复成立_正常系非劣未证"
LEAF4 = "D17_afffirst长程恢复成立_正常系基线未达健康门_须区分块属性与装置层"
LEAF5 = "D17_afffirst长程恢复不成立"
LEAF6 = "D17_长程塌陷不成立_接管前提失效"
LEAF1 = "D17_APPARATUS_FAIL"


def test_verdict_tree_six_leaves_exhaustive():
    for c in (False, True):
        for r in (False, True):
            for h in (False, True):
                for n in (False, True):
                    got = d17.verdict17(True, c, r, h, n)
                    if not c:
                        exp = LEAF6
                    elif not r:
                        exp = LEAF5
                    elif not h:
                        exp = LEAF4
                    elif n:
                        exp = LEAF2
                    else:
                        exp = LEAF3
                    assert got == exp, (c, r, h, n, got, exp)
    # 装置层任一失败一律叶 1，不进入科学判读
    for c in (False, True):
        for r in (False, True):
            for h in (False, True):
                for n in (False, True):
                    assert d17.verdict17(False, c, r, h, n) == LEAF1
    assert set(d17.VERDICTS) == {LEAF1, LEAF2, LEAF3, LEAF4, LEAF5, LEAF6}
    assert len(d17.VERDICTS) == 6
    assert d17.PRECHECK_PASS == "D17_PRECHECK_PASS"
    assert d17.PRECHECK_FAIL == "D17_PRECHECK_FAIL"


# ---------- §5 账本结构规则（纯函数） ----------

def _row(step, index, inject, inj_skel=(2, 1, 0)):
    pool = [list(inj_skel)] if inject else [[4, 3, 0], [2, 1, 0], [4, 2, 1]]
    return {"index": index, "step": step, "status": "applied", "applied": True,
            "skeleton": list(pool[0]), "pool": len(pool), "pool_skels": [list(S) for S in pool],
            "chosen": len(pool), "chosen_skels": [list(S) for S in pool],
            "passed": [0], "applied_index": 0, "abstain": False, "is_inject": inject,
            "w_210_after": 0, "w_310_after": 0, "w_430_after": 0,
            "behavior_hash_after": "0" * 64}


def _rows(inject_len=16, steps=128, block=(7616, 7744)):
    out = []
    for step in range(steps):
        out.append(_row(step, block[0] + step, step < inject_len))
    return out


def test_ledger_structure_pure_function():
    good = _rows(16)
    res = d17.ledger_structure_check(good, 16, (2, 1, 0))
    assert res["ok"] is True and res["total_rows"] == 128 and res["inject_rows"] == 16

    zero = d17.ledger_structure_check(_rows(0), 0, None)
    assert zero["ok"] is True and zero["inject_rows"] == 0

    bad_len = d17.ledger_structure_check(good[:-1], 16, (2, 1, 0))
    assert bad_len["ok"] is False and "行数" in bad_len["reason"]

    bad_index = _rows(16)
    bad_index[5]["index"] = 9999
    assert d17.ledger_structure_check(bad_index, 16, (2, 1, 0))["ok"] is False

    bad_pool = _rows(16)
    bad_pool[0]["pool"] = 3
    assert d17.ledger_structure_check(bad_pool, 16, (2, 1, 0))["ok"] is False

    bad_noninj = _rows(16)
    bad_noninj[20]["chosen"] = 2
    assert d17.ledger_structure_check(bad_noninj, 16, (2, 1, 0))["ok"] is False

    bad_skel = _rows(16)
    bad_skel[0]["pool_skels"] = [[3, 1, 0]]
    assert d17.ledger_structure_check(bad_skel, 16, (2, 1, 0))["ok"] is False

    bad_applied = _rows(16)
    bad_applied[20]["passed"] = [1, 2]
    bad_applied[20]["applied_index"] = 0
    assert d17.ledger_structure_check(bad_applied, 16, (2, 1, 0))["ok"] is False

    bad_abstain = _rows(16)
    bad_abstain[20]["abstain"] = True
    assert d17.ledger_structure_check(bad_abstain, 16, (2, 1, 0))["ok"] is False

    bad_fields = _rows(16)
    bad_fields[3]["extra"] = 1
    assert d17.ledger_structure_check(bad_fields, 16, (2, 1, 0))["ok"] is False

    bad_window = _rows(16)
    bad_window[16]["is_inject"] = True
    assert d17.ledger_structure_check(bad_window, 16, (2, 1, 0))["ok"] is False

    bad_injcount = d17.ledger_structure_check(_rows(16), 8, (2, 1, 0))
    assert bad_injcount["ok"] is False


def test_ledger_expected_counts():
    # §5.A.5 预检：2×128＝256 行、注入 32 行；§5.B.10 正式：4×128＝512 行、注入 32 行
    assert d17.PRECHECK_LEDGER_TOTAL == 256
    assert d17.PRECHECK_INJECT_TOTAL == 32
    assert d17.FORMAL_LEDGER_TOTAL == 512
    assert d17.FORMAL_INJECT_TOTAL == 32
    assert d17.PRECHECK_LEDGER_TOTAL == len(d17.PRECHECK_ARMS) * d17.STEPS
    assert d17.FORMAL_LEDGER_TOTAL == len(d17.ARMS) * d17.STEPS


# ---------- §1 afffirst 机制（逐字复用 0996 §1 / D16 驱动） ----------

def test_afffirst_verbatim_from_d16():
    # 逐字复用：D17 直接绑定 D16 驱动的 afffirst 纯函数对象
    assert d17.evidence_signals is d16.evidence_signals
    assert d17.rank_skel_afffirst is d16.rank_skel_afffirst
    assert d17.rank_candidates_lex is d16.rank_candidates_lex
    assert d17.inject_pool is d16.inject_pool
    assert d17.engagement_step is d16.engagement_step
    assert d17.TIER is d16.TIER and d17.BIG is d16.BIG
    assert d17.IDX == d16.IDX
    assert d17.TIER == {"unique": 0, "family": 1, "inconsistent": 2}
    assert d17.BIG == 10 ** 9


def test_rank_skel_afffirst_discriminates_from_lex():
    # 判别力：构造 w 使 lex=(-w,S) 与 afffirst=(rankmap,-w,S) 的有序 chosen 不同
    w = [0] * 23
    w[d17.IDX[(2, 1, 0)]] = 9
    w[d17.IDX[(4, 3, 0)]] = 1
    pool = ((4, 3, 0), (2, 1, 0), (4, 2, 0))
    rankmap = {tuple(S): i for i, S in enumerate(d17.SK)}
    chosen_aff = d17.rank_skel_afffirst(pool, tuple(w), rankmap, d17.K)
    chosen_lex = d17.rank_candidates_lex(pool, tuple(w), d17.K)
    assert chosen_aff[0] == (4, 3, 0)
    assert chosen_lex[0] == (2, 1, 0)
    assert chosen_aff != chosen_lex
    assert len(chosen_aff) == d17.K and len(chosen_lex) == d17.K
    assert d17.engagement_step(chosen_aff, chosen_lex) is True


def test_engagement_ordered_tuple_semantics():
    assert d17.engagement_step(((2, 1, 0), (4, 3, 0), (3, 1, 1)),
                               ((4, 3, 0), (2, 1, 0), (3, 1, 1))) is True
    assert d17.engagement_step(((2, 1, 0), (4, 3, 0), (3, 1, 1)),
                               ((2, 1, 0), (4, 3, 0), (3, 1, 1))) is False


def test_evidence_signals_deterministic():
    points = [(0, 0), (1, 4), (2, 8)]
    sig1, rankmap1 = d17.evidence_signals(points)
    sig2, rankmap2 = d17.evidence_signals(points)
    assert rankmap1 == rankmap2 and sig1 == sig2
    assert set(rankmap1) == {tuple(S) for S in d17.SK} and len(rankmap1) == 23
    assert sorted(rankmap1.values()) == list(range(23))


# ---------- §6 预算 ----------

def test_budget_frozen():
    b = d17.BUDGET_D17
    assert b["train"] == 512 == 4 * 128
    assert b["holdout_measure"] == 3200 == 4 * 800
    assert b["base"] == 800
    assert b["nf"] == 8
    assert b["formal_per_run"] == 4520
    assert b["formal_per_run"] == b["train"] + b["holdout_measure"] + b["base"] + b["nf"]
    assert b["formal_two_runs"] == 9040
    assert b["precheck"] == 2664 == 2 * 128 + 2 * 800 + 800 + 8
    assert b["independent_full_recompute"] == 9040
    assert b["planned_total_with_recompute"] == 20744


# ---------- 实现轴：封存件哈希绑定与产物路径 ----------

def test_sealed_driver_sha_binding():
    import hashlib
    for name, sha in d17.SEALED_DRIVER_SHA.items():
        got = hashlib.sha256((AUTO / name).read_bytes()).hexdigest()
        assert got == sha, name


def test_artifact_paths_and_schema():
    assert d17.SCHEMA == "causal-rsi-1000-d17-run-v1"
    assert d17.UNIT == "1000"
    assert d17.PRECHECK_PATH.name == "1000_d17_precheck_run1.json"
    assert d17.RUN_PATHS == {"run1": "1000_d17_run1.json", "run2": "1000_d17_run2.json"}
    assert d17.PRECHECK_PATH.parent == d17.RESULTS
    # 写盘必须走封存件的独占二进制写
    assert d17._write_exclusive is d17.ref._write_exclusive
    assert d17._encode is d17.ref._encode


def test_rule_dispatch():
    assert d17.rule_of("skel-none") == "lex"
    assert d17.rule_of("afffirst") == "afffirst"
    try:
        d17.rule_of("other")
    except d17.ApparatusError:
        pass
    else:
        raise AssertionError("未知规则必须抛 ApparatusError")


# ---------- 实现轴复审非阻断①②③：写盘本体、族归属、冻结产物 SHA ----------

def test_write_json_uses_exclusive_binary_write(tmp_path, monkeypatch):
    """钉住 _write_json 本体：必须恰好调用一次封存件 _write_exclusive（bytes），
    且不得产生其他文件。D16 独立重算器 v1 即因文本模式写 bytes 崩溃两次、产物 0 字节。"""
    calls = []
    real = d17.ref._write_exclusive

    def recorder(path, payload):
        calls.append((path, type(payload).__name__, len(payload)))
        return real(path, payload)

    monkeypatch.setattr(d17, "_write_exclusive", recorder)
    target = tmp_path / "x.json"
    payload = d17._write_json(target, {"a": 1, "b": "中"})
    assert len(calls) == 1
    assert calls[0][0] == target and calls[0][1] == "bytes"
    assert isinstance(payload, bytes)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.json"]
    assert target.read_bytes() == payload


def test_family_of_frozen_assignment():
    """§2 冻结的读数→(族, seed, tail) 归属；改动任一项本契约必须红。"""
    assert d17.family_of("I_aff") == ("x3", 920401, d17.TAIL_X3)
    assert d17.family_of("N0") == ("x3", 920402, d17.TAIL_X3)
    assert d17.family_of("cost") == ("x3", 920403, d17.TAIL_X3)
    for name in ("I0", "N_aff"):
        assert d17.family_of(name) == ("disclosure_only", 920002, d17.TAIL_SINGLE)
    assert d17.TAIL_X3 == Fraction(1, 120) and d17.TAIL_SINGLE == Fraction(1, 40)
    assert d17.CI_ENDPOINTS == {"x3": [84, 9916], "single": [250, 9750]}


def test_frozen_artifact_sha_binding():
    import hashlib
    for rel, sha in d17.FROZEN_ARTIFACT_SHA.items():
        got = hashlib.sha256((d17.ROOT / rel).read_bytes()).hexdigest()
        assert got == sha, rel
