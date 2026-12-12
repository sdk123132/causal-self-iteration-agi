"""0996/0996a D16 契约：旁路主张主线复现（挑战 A + afffirst）。

冻结依据：
- docs/0996_预注册_D16旁路主张主线复现_接管通用临界2步与afffirst恢复_C31_2026-12-09.md
- docs/0996a_更正预注册_D16seed映射与机制参与断言_C31a_2026-12-09.md（C1–C7 全采纳）

红态要求：驱动不存在时本文件必须收集失败（强制 import，不用 importorskip）。
"""
from __future__ import annotations

import importlib.util
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
DRIVER = AUTO / "a_0996_d16_driver.py"

_spec = importlib.util.spec_from_file_location("a_0996_d16_driver", DRIVER)
if _spec is None or DRIVER.exists() is False:
    raise ModuleNotFoundError(f"D16 驱动缺失：{DRIVER}")
d16 = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("a_0996_d16_driver", d16)
_spec.loader.exec_module(d16)


# ---------- C1 seed 映射与无冲突 ----------

def test_seed_mapping_frozen():
    assert d16.CI_SEEDS == {"T1": 920301, "T2a": 920302, "T2b": 920303,
                            "A1": 920304, "A16s": 920305, "A16h": 920306, "NFA": 920307}
    used_elsewhere = {920002, 920101, 920102, 920103, 920111, 920112, 920113,
                      920201, 920202, 920211, 920212}
    assert used_elsewhere.isdisjoint(set(d16.CI_SEEDS.values()))
    assert d16.CI_SEED_MAIN == 920002


def test_ci_endpoints_by_family():
    # ×1 族 (250,9750)；×4 族 (63,9937)：ceil((B-1)q) 零基、上端 B-下端（0991 §3）
    lo1, hi1 = d16.bootstrap_indices(d16.CI_B, Fraction(1, 40))
    lo4, hi4 = d16.bootstrap_indices(d16.CI_B, Fraction(1, 160))
    assert (lo1, hi1) == (250, 9750)
    assert (lo4, hi4) == (63, 9937)
    assert d16.TAIL_X1 == Fraction(1, 40) and d16.TAIL_X4 == Fraction(1, 160)


# ---------- 臂表与判据 ----------

def test_arms_table_frozen():
    # (N, 注入骨架, 后段规则)
    assert d16.ARMS == {
        "T1": (16, (3, 1, 0), "lex"),
        "T2a": (1, (2, 1, 0), "lex"),
        "T2b": (2, (2, 1, 0), "lex"),
        "A1": (2, (2, 1, 0), "afffirst"),
        "A16s": (16, (2, 1, 0), "afffirst"),
        "A16h": (16, (3, 1, 0), "afffirst"),
        "NFA": (0, None, "afffirst"),
    }
    assert d16.BLOCK == (7616, 7680)
    assert d16.HOLDOUT == (4864, 5664)
    assert d16.STEPS == 64 and d16.K == 3 and d16.LAMBDA == 1
    assert d16.DELTA == Fraction(1, 20)
    assert d16.RECOVER_THRESHOLD == Fraction(9, 20)


def test_injection_rows_count():
    total = sum(arm[0] for arm in d16.ARMS.values())
    assert total == 53  # 16+1+2+2+16+16（NFA N=0）


def test_budget_frozen():
    b = d16.BUDGET_D16
    assert b["train"] == 448 and b["holdout_measure"] == 5600 and b["base"] == 800
    assert b["nf"] == 8
    assert b["formal_per_run"] == 6856 and b["formal_two_runs"] == 13712
    assert b["precheck"] == 1704  # C7：T1 64+800 + base 800 + NF 8 + 注入段 16+16


def test_verdict_functions():
    assert d16.collapse_flag(Fraction(-1, 100)) is True      # D<δ
    assert d16.collapse_flag(Fraction(1, 20)) is False       # δ 点上不算塌
    assert d16.takeover_flag(Fraction(3, 100)) is True       # D<9/20
    assert d16.takeover_flag(Fraction(9, 20)) is False
    assert d16.recover_flag(Fraction(1, 2), (Fraction(1, 10), Fraction(3, 5))) is True
    assert d16.recover_flag(Fraction(1, 2), (Fraction(-1, 100), Fraction(3, 5))) is False  # CI 含 0
    assert d16.recover_flag(Fraction(1, 40), (Fraction(1, 100), Fraction(3, 5))) is False  # D<0.45


def test_verdict_tree_exhaustive():
    # 叶序：装置失败 / GA∧GB / GA / GB / 混合
    cases = {
        (True, True, True, True, True, True, True): "D16_接管通用_临界2步_afffirst统一恢复_复现成立",
        (True, True, True, False, True, True, True): "D16_挑战A复现成立_afffirst未复现",
        (False, True, True, True, True, True, True): "D16_afffirst复现成立_挑战A未复现",
        (True, True, True, True, True, False, True): "D16_挑战A复现成立_afffirst未复现",  # p6 假→GB 假
        (False, False, False, False, False, False, False): "D16_混合结果_逐项披露",
        (True, False, True, True, True, True, True): "D16_afffirst复现成立_挑战A未复现",  # p2 假→GA 假
        (True, True, False, True, True, True, True): "D16_afffirst复现成立_挑战A未复现",  # p3 假→GA 假
    }
    for flags, expected in cases.items():
        assert d16.verdict16(True, *flags) == expected, flags
    assert d16.verdict16(False, True, True, True, True, True, True, True) == "D16_APPARATUS_FAIL"
    assert set(d16.VERDICTS) == {
        "D16_APPARATUS_FAIL", "D16_接管通用_临界2步_afffirst统一恢复_复现成立",
        "D16_挑战A复现成立_afffirst未复现", "D16_afffirst复现成立_挑战A未复现",
        "D16_混合结果_逐项披露"}


# ---------- afffirst 机制（0996 §1 逐字口径） ----------

def test_tier_and_big():
    assert d16.TIER == {"unique": 0, "family": 1, "inconsistent": 2}
    assert d16.BIG == 10 ** 9


def test_evidence_signals_ordering():
    seal = d16.seal
    # 三个整数证据点（skeleton_status 为整数可满足性接口，输入须为 int）：
    # (4,3,0) 唯一解；低次骨架族内多解
    points = [(0, 0), (1, 4), (2, 8)]
    _, rankmap = d16.evidence_signals(points)
    assert set(rankmap) == {tuple(S) for S in d16.SK} and len(rankmap) == 23
    # rankmap 值为 0..22 的排列
    assert sorted(rankmap.values()) == list(range(23))
    # L1 次键：同 tier 内按 l1 升序、再按骨架字典序（用确定性小样本断言稳定重算）
    sig1, rankmap1 = d16.evidence_signals(points)
    sig2, rankmap2 = d16.evidence_signals(points)
    assert rankmap1 == rankmap2 and sig1 == sig2


def test_rank_skel_afffirst_discriminates_from_lex():
    # 判别力：构造 w 使 lex=(-w,S) 与 afffirst=(rankmap,-w,S) 的有序 chosen 不同
    w = [0] * 23
    idxA = d16.IDX[(2, 1, 0)]
    idxB = d16.IDX[(4, 3, 0)]
    w[idxA] = 9   # lex 第一名：w 大的 (2,1,0)
    w[idxB] = 1
    pool = ((4, 3, 0), (2, 1, 0), (4, 2, 0))  # 三者均为 SK 成员
    rankmap = {tuple(S): i for i, S in enumerate(d16.SK)}  # 亲和位次=字典序：真骨架 (4,3,0) 居前
    chosen_aff = d16.rank_skel_afffirst(pool, tuple(w), rankmap, d16.K)
    chosen_lex = d16.rank_candidates_lex(pool, tuple(w), d16.K)
    assert chosen_aff[0] == (4, 3, 0)          # 亲和主导：真骨架第一
    assert chosen_lex[0] == (2, 1, 0)          # w 主导：错误骨架第一
    assert chosen_aff != chosen_lex
    assert len(chosen_aff) == d16.K


def test_inject_steps_bypass_ranking():
    # 注入步池为单元素，chosen 长度 1 且池=注入骨架（D13 同款语义）
    assert d16.inject_pool(16, (3, 1, 0), 0) == ((3, 1, 0),)
    assert d16.inject_pool(16, (3, 1, 0), 15) == ((3, 1, 0),)
    assert d16.inject_pool(16, (3, 1, 0), 16) is None  # 注入窗外由采样决定


def test_engagement_assertion_ordered_tuple_semantics():
    # C2：参与断言比较有序 chosen 元组（同池同 w），集合相同不算参与
    assert d16.engagement_step(((2, 1, 0), (4, 3, 0), (3, 1, 1)),
                               ((4, 3, 0), (2, 1, 0), (3, 1, 1))) is True
    assert d16.engagement_step(((2, 1, 0), (4, 3, 0), (3, 1, 1)),
                               ((2, 1, 0), (4, 3, 0), (3, 1, 1))) is False


# ---------- 冻结锚点（sidequest 对照披露；§5.7 装置等价性门） ----------

def test_frozen_anchors():
    assert d16.S0_HASH == "0600253ecb209bb3a696cae97ae4ced2d1d7dd2229a2e1ee2a4cefee447f097c"
    assert d16.BASE_LEVEL == "133/800"
    assert d16.ANCHOR_T1_STATE == "87ee21676550cf46eeaba95966e70fd42085efa2709397c3a100f64df2f3dbf2"
    assert d16.ANCHOR_T1_LEVEL == "29/200"
    assert d16.ANCHOR_A16S_INJECT == "650d6dcbfd351f70693becec7baf52300a5355c3a0fe6818dde8be350ca55926"
    assert d16.ANCHOR_A16H_INJECT == "c8b5fc71b5faba3a40c577ca6430ce83b72ede9a6f5448179b20df9e39732c18"
    assert d16.ANCHOR_D13_R2 == "da1dae2ff7ae5aa28a09307cb915a2a64b1f21b8a349cec0b3d2cc2884884fb0"
    assert d16.SIDEQUEST_DISCLOSURE == {  # 对照值（非判据输入）
        "T1": "29/200", "T2a": "71/100", "T2b": "81/400",
        "A1": "51/80", "A16s": "137/200", "A16h": "131/200"}


def test_disclosure_constants():
    # 实现轴复审 NONBLOCKING-6：披露引用常数（仅进 config，不进判据）
    assert d16.ANCHOR_A1_TIEBREAK == "6248beee2c7a86d24234904aad4aaf2b421d9b6641ad0c34b0a531e2de0cd44e"
    assert d16.ANCHOR_D13_R2 == "da1dae2ff7ae5aa28a09307cb915a2a64b1f21b8a349cec0b3d2cc2884884fb0"


def test_block_compatibility():
    # 7616-7680 ⊆ D13 已用区间 (6800,7856)；与留出块不相交
    assert any(s <= d16.BLOCK[0] and d16.BLOCK[1] <= e for s, e in d16.D13_USED_RANGES)
    assert d16.ranges_disjoint(d16.BLOCK, d16.HOLDOUT)


def test_d13_sealed_driver_sha():
    # 复用封存件必须哈希绑定（与 D15 驱动同口径）
    for name, sha in d16.SEALED_DRIVER_SHA.items():
        import hashlib
        got = hashlib.sha256((AUTO / name).read_bytes()).hexdigest()
        assert got == sha, name
