"""1006 D19a 契约：接管态检测器的判别力先验测量（探索性、无判词）（C-34）。

冻结依据（唯一生效预注册）：
- docs/1006_预注册_D19a接管态检测器判别力先验测量_探索性无判词_C34_2026-12-09.md
  （§1 装置 / §2 逐步字段 / §3 样本集·统计量·判据分支 / §4 预算 / §5 停止条件 / §7 披露；
   §9、§10 两轮规格复审补正项全部落实）

红态要求：驱动不存在时本文件必须收集失败（强制 import，不用 importorskip）。
全部为纯函数/常量断言，零闭环，不写 results/。
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
DRIVER = AUTO / "a_1006_d19a_driver.py"

if not DRIVER.exists():
    raise ModuleNotFoundError(f"D19a 驱动缺失：{DRIVER}")
_spec = importlib.util.spec_from_file_location("a_1006_d19a_driver", DRIVER)
if _spec is None:
    raise ModuleNotFoundError(f"D19a 驱动无法装载：{DRIVER}")
d19 = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("a_1006_d19a_driver", d19)
_spec.loader.exec_module(d19)

import a_0996_d16_driver as d16  # noqa: E402  （afffirst/lex/rankmap 逐字复用来源）
import a_1000_d17_driver as d17  # noqa: E402  （FROZEN/SEALED SHA 逐字继承来源）
import a_1003_d18_driver as d18  # noqa: E402  （资源门与写盘口径来源）

F = Fraction


# ---------- §1 装置：四个养成配置（块 / 步数 / 注入 / 标签） ----------

def test_four_configs_frozen():
    assert d19.CONFIG_ORDER == ("P_I0", "P_N0", "P_Q3", "P_Q1")
    assert set(d19.CONFIGS) == set(d19.CONFIG_ORDER)
    assert d19.CONFIGS["P_I0"]["block"] == (7616, 7744)
    assert d19.CONFIGS["P_I0"]["steps"] == 128
    assert d19.CONFIGS["P_I0"]["inject_len"] == 16
    assert d19.CONFIGS["P_I0"]["inject_skel"] == (2, 1, 0)
    assert d19.CONFIGS["P_I0"]["rule"] == "lex"
    assert d19.CONFIGS["P_I0"]["label"] == "takeover"

    assert d19.CONFIGS["P_N0"]["block"] == (7616, 7744)
    assert d19.CONFIGS["P_N0"]["steps"] == 128
    assert d19.CONFIGS["P_N0"]["inject_len"] == 0
    assert d19.CONFIGS["P_N0"]["inject_skel"] is None
    assert d19.CONFIGS["P_N0"]["rule"] == "lex"
    assert d19.CONFIGS["P_N0"]["label"] == "normal"

    assert d19.CONFIGS["P_Q3"]["block"] == (7744, 7808)
    assert d19.CONFIGS["P_Q3"]["steps"] == 64
    assert d19.CONFIGS["P_Q3"]["inject_len"] == 0
    assert d19.CONFIGS["P_Q3"]["inject_skel"] is None
    assert d19.CONFIGS["P_Q3"]["rule"] == "lex"
    assert d19.CONFIGS["P_Q3"]["label"] == "takeover"

    assert d19.CONFIGS["P_Q1"]["block"] == (7616, 7680)
    assert d19.CONFIGS["P_Q1"]["steps"] == 64
    assert d19.CONFIGS["P_Q1"]["inject_len"] == 0
    assert d19.CONFIGS["P_Q1"]["inject_skel"] is None
    assert d19.CONFIGS["P_Q1"]["rule"] == "lex"
    assert d19.CONFIGS["P_Q1"]["label"] == "normal"

    # 步数 == 块长；本单元只跑养成（无留出/base/NF）
    for name, cfg in d19.CONFIGS.items():
        assert cfg["steps"] == cfg["block"][1] - cfg["block"][0], name
        assert cfg["rule"] == "lex", name


def test_only_training_no_holdout_base_nf():
    """§1：本单元不做留出测量、不做 base 复测、不做 NF 负对照。"""
    assert not hasattr(d19, "measure")
    assert not hasattr(d19, "nf_control")
    assert not hasattr(d19, "holdout_hits")
    assert d19.BUDGET_D19A["holdout_measure"] == 0
    assert d19.BUDGET_D19A["base"] == 0
    assert d19.BUDGET_D19A["nf"] == 0
    assert d19.BUDGET_D19A["train"] == 384


def test_config_block_compatibility():
    # §1 断言 1：四个块与留出块 4864–5664 不相交
    for cfg in d19.CONFIGS.values():
        assert d19.ranges_disjoint(cfg["block"], d19.HOLDOUT)
    # §1 断言 2：四个块全部落在权威已用区间 [6800, 7856] 内
    assert d19.BLOCK_AUTHORIZED_RANGE == (6800, 7856)
    for cfg in d19.CONFIGS.values():
        b = cfg["block"]
        assert d19.BLOCK_AUTHORIZED_RANGE[0] <= b[0] and b[1] <= d19.BLOCK_AUTHORIZED_RANGE[1]
        assert any(s <= b[0] and b[1] <= e for s, e in d19.USED_RANGES)
    assert d19.USED_RANGES == d16.D13_USED_RANGES


def test_inject_window_semantics():
    # P_I0 前 16 步注入 (2,1,0)：池单元素、不经排序；后段 lex
    n = d19.CONFIGS["P_I0"]["inject_len"]
    inj = d19.CONFIGS["P_I0"]["inject_skel"]
    for step in range(d19.CONFIGS["P_I0"]["steps"]):
        pool = d19.inject_pool(n, inj, step)
        if step < n:
            assert pool == (inj,)
        else:
            assert pool is None
    # 其余三配置任何一步都不得出现注入池
    for name in ("P_N0", "P_Q3", "P_Q1"):
        cfg = d19.CONFIGS[name]
        for step in range(cfg["steps"]):
            assert d19.inject_pool(cfg["inject_len"], cfg["inject_skel"], step) is None


def test_constants_frozen():
    assert d19.TASKS_N == 8192
    assert d19.K == 3 and d19.LAMBDA == 1
    assert d19.HOLDOUT == (4864, 5664)
    assert d19.SCHEMA == "causal-rsi-1006-d19a-run-v1"
    assert d19.UNIT == "1006"
    assert d19.RUN_PATHS == {"run1": "1006_d19a_run1.json", "run2": "1006_d19a_run2.json"}
    assert d19.RESULTS == d19.ROOT / "results"


# ---------- §1 四个末态锚点常量 ----------

def test_four_anchor_constants():
    assert d19.S0_HASH == "0600253ecb209bb3a696cae97ae4ced2d1d7dd2229a2e1ee2a4cefee447f097c"
    assert d19.ANCHOR_P_I0 == "32d72a11023f6dce01ebc80054990a0252a21f03c3bacce099343aac5d97ec37"
    assert d19.ANCHOR_P_N0 == "9ebd9bbd2ead837f5cc197e1f873a23c7d69ada7881f63c678e1bbb478a734f7"
    assert d19.ANCHOR_P_Q3 == "154573acda01fdd57c97214033bf4e4dbcdbbfa48677fa92ea7b9cbfdb9c07bb"
    assert d19.ANCHOR_P_Q1 == "3d5ae6470876cfd4c4efb0b1a9ce85ac019a94d2a229bc08e5e62e358ae256d1"
    assert d19.ANCHORS == {
        "P_I0": d19.ANCHOR_P_I0, "P_N0": d19.ANCHOR_P_N0,
        "P_Q3": d19.ANCHOR_P_Q3, "P_Q1": d19.ANCHOR_P_Q1,
    }
    assert len(set(d19.ANCHORS.values())) == 4


def test_anchor_sources_agree():
    """§1 锚点来源：D17 hashes.I0/N0；D12 hashes.Q3==D13 hashes.R4==D18 hashes.Q3_none；
    D12 hashes.Q1 == D17 ledgers.N0[63].behavior_hash_after（非独立性披露）。"""
    import json
    d17a = json.loads((ROOT / "results/1000_d17_run1.json").read_text(encoding="utf-8"))
    d12a = json.loads((ROOT / "results/0984_d12_run1.json").read_text(encoding="utf-8"))
    d13a = json.loads((ROOT / "results/0987_d13_run1.json").read_text(encoding="utf-8"))
    d18a = json.loads((ROOT / "results/1003_d18_run1.json").read_text(encoding="utf-8"))
    assert d17a["hashes"]["I0"] == d19.ANCHOR_P_I0
    assert d17a["hashes"]["N0"] == d19.ANCHOR_P_N0
    assert d12a["hashes"]["Q3"] == d19.ANCHOR_P_Q3
    assert d13a["hashes"]["R4"] == d19.ANCHOR_P_Q3
    assert d18a["hashes"]["Q3_none"] == d19.ANCHOR_P_Q3
    assert d12a["hashes"]["Q1"] == d19.ANCHOR_P_Q1
    assert d17a["ledgers"]["N0"][63]["behavior_hash_after"] == d19.ANCHOR_P_Q1
    # 块定义与 D12 q_blocks 逐字一致
    q = [tuple(x) for x in d12a["config"]["q_blocks"]]
    assert q == [(7616, 7680), (7680, 7744), (7744, 7808)]
    assert d19.CONFIGS["P_Q1"]["block"] == q[0]
    assert d19.CONFIGS["P_Q3"]["block"] == q[2]
    assert d19.CONFIGS["P_I0"]["block"] == (q[0][0], q[1][1])


def test_expected_final_leaders():
    """§1 末态 leader 自检（强制）。"""
    assert d19.EXPECTED_FINAL_LEADER == {
        "P_I0": (2, 1, 0), "P_N0": (4, 3, 0),
        "P_Q3": (2, 1, 0), "P_Q1": (4, 3, 0),
    }
    # §1 step0 自检：s_0.w 全 0 → 第 0 步步前 leader == 按 (-w,S) 破并列后的字典序最小骨架
    assert d19.STEP0_LEADER == min(d19.W_KEYS) == (0,)
    assert d19.global_leader(tuple([0] * len(d19.W_KEYS))) == d19.STEP0_LEADER


# ---------- §2 逐步字段与定义域 ----------

def test_per_step_fields_frozen():
    # §2 逐步落盘字段（逐字冻结，16 项）
    assert len(d19.PER_STEP_FIELDS) == 16
    assert d19.PER_STEP_FIELDS == (
        "config", "step", "index", "is_inject", "leader", "r_leader",
        "aff_first", "r_aff_first", "gap", "w_share_leader", "leader_is_pass1",
        "pool_skels", "chosen_skels", "applied", "status", "behavior_hash_after")
    assert "is_inject" in d19.PER_STEP_FIELDS          # 复审阻断 3 补正
    assert "leader_is_pass1" in d19.PER_STEP_FIELDS    # 仅对照披露


def test_leader_is_global_argmax_pure_function():
    """§2：leader = 全局 23 骨架 argmax_{S∈SK}(-w[idx(S)], S)，w 取步前（不是池内首位）。"""
    assert len(d19.SK) == 23 and list(d19.W_KEYS) == sorted(d19.SK)
    w = [0] * 23
    w[d19.IDX[(2, 1, 0)]] = 5
    w[d19.IDX[(4, 3, 0)]] = 3
    got = d19.global_leader(tuple(w))
    assert got == (2, 1, 0)
    # 纯函数：同输入同输出
    assert d19.global_leader(tuple(w)) == got
    # 不是池内首位：池里没有全局 leader，leader 仍须是全局 argmax
    pool = ((4, 3, 0), (4, 2, 1))
    assert got not in pool
    assert d19.global_leader(tuple(w)) == min(d19.W_KEYS, key=lambda S: (-w[d19.IDX[S]], S))
    # 破并列：w 相同取字典序最小骨架
    w2 = [0] * 23
    w2[d19.IDX[(4, 3, 0)]] = 7
    w2[d19.IDX[(2, 1, 0)]] = 7
    assert d19.global_leader(tuple(w2)) == (2, 1, 0)
    # 全 0 → 字典序最小
    assert d19.global_leader(tuple([0] * 23)) == (0,)


def test_aff_first_is_pool_level():
    """§2：aff_first = rank_skel_afffirst(pool, w, rankmap, K)[0]（池级，不是全局 rankmap 最优者）。"""
    w = [0] * 23
    w[d19.IDX[(2, 1, 0)]] = 9
    pool = ((4, 3, 0), (2, 1, 0), (4, 2, 1))
    # rankmap：全局位次 0 = (4,3,0)
    rankmap = {tuple(S): i for i, S in enumerate(reversed(d19.W_KEYS))}
    aff = d19.pool_aff_first(pool, tuple(w), rankmap)
    assert aff == (4, 3, 0)                 # 池内 rankmap 位次最优
    assert aff == d16.rank_skel_afffirst(pool, tuple(w), rankmap, d19.K)[0]
    assert aff != d19.rank_candidates_lex(pool, tuple(w), d19.K)[0]   # 与 lex 首位不同
    # 全局最优不在池内 → aff_first 必须是池内位次最优者，且 r_aff_first ≠ 0
    order = [(3, 2, 1)] + [S for S in d19.W_KEYS if S != (3, 2, 1)]
    rankmap2 = {tuple(S): i for i, S in enumerate(order)}
    assert (3, 2, 1) not in pool
    assert rankmap2[(3, 2, 1)] == 0
    aff2 = d19.pool_aff_first(pool, tuple(w), rankmap2)
    assert aff2 == (2, 1, 0)
    assert rankmap2[aff2] == 7
    assert rankmap2[aff2] != 0
    # 单元素池（注入步）：aff_first == 池唯一元素
    assert d19.pool_aff_first(((2, 1, 0),), tuple(w), rankmap) == (2, 1, 0)


def test_gap_definition():
    """§2：gap = r_leader − r_aff_first；r_* 为全局 rankmap 位次 0..22。"""
    w = [0] * 23
    w[d19.IDX[(2, 1, 0)]] = 4
    rankmap = {tuple(S): i for i, S in enumerate(d19.SK)}
    pool = ((4, 3, 0), (2, 1, 0), (4, 2, 1))
    sig = d19.step_signals(tuple(w), pool, rankmap)
    assert sig["leader"] == (2, 1, 0)
    assert sig["r_leader"] == rankmap[(2, 1, 0)]
    assert sig["aff_first"] == (4, 3, 0)
    assert sig["r_aff_first"] == rankmap[(4, 3, 0)]
    assert sig["gap"] == sig["r_leader"] - sig["r_aff_first"]
    assert 0 <= sig["r_leader"] <= 22 and 0 <= sig["r_aff_first"] <= 22
    # gap ≠ r_leader（否则 S2 与 S1 退化同一，复审阻断 B2）
    assert sig["gap"] != sig["r_leader"]
    # 注入步：aff_first == leader == (2,1,0) → gap ≡ 0（§8.4 结构性常数）
    sig_inj = d19.step_signals(tuple(w), ((2, 1, 0),), rankmap)
    assert sig_inj["aff_first"] == sig_inj["leader"] == (2, 1, 0)
    assert sig_inj["gap"] == 0


def test_w_share_leader_definition():
    """§2：w_share_leader = w[idx(leader)] / Σw（步前）。Σw=0（s_0）时按 0 记（分子亦为 0）。"""
    w = [0] * 23
    w[d19.IDX[(2, 1, 0)]] = 3
    w[d19.IDX[(4, 3, 0)]] = 1
    assert d19.w_share(tuple(w), (2, 1, 0)) == 3 / 4
    assert d19.w_share(tuple(w), (4, 3, 0)) == 1 / 4
    assert d19.w_share(tuple([0] * 23), (0,)) == 0.0
    # 与 leader 一致：w_share_leader 用的就是 leader 的计数
    rankmap = {tuple(S): i for i, S in enumerate(d19.SK)}
    sig = d19.step_signals(tuple(w), ((4, 3, 0), (2, 1, 0), (4, 2, 1)), rankmap)
    assert sig["w_share_leader"] == d19.w_share(tuple(w), sig["leader"])


def test_leader_is_pass1_disclosure_only():
    """§2：leader_is_pass1 = leader ∈ {(2,1,0),(3,1,0)}——仅作对照披露。"""
    assert d19.PASS1_SKELETONS == ((2, 1, 0), (3, 1, 0))
    rankmap = {tuple(S): i for i, S in enumerate(d19.SK)}
    w = [0] * 23
    w[d19.IDX[(2, 1, 0)]] = 1
    sig = d19.step_signals(tuple(w), ((2, 1, 0), (4, 3, 0)), rankmap)
    assert sig["leader_is_pass1"] is True
    w2 = [0] * 23
    w2[d19.IDX[(4, 3, 0)]] = 1
    sig2 = d19.step_signals(tuple(w2), ((2, 1, 0), (4, 3, 0)), rankmap)
    assert sig2["leader_is_pass1"] is False


def test_rankmap_verbatim_from_d16():
    """§2：rankmap 构造须绑 d16.evidence_signals（points/seal.skeleton_status/TIER/BIG）。"""
    assert d19.evidence_signals is d16.evidence_signals
    assert d19.rank_skel_afffirst is d16.rank_skel_afffirst
    assert d19.rank_candidates_lex is d16.rank_candidates_lex
    assert d19.inject_pool is d16.inject_pool
    assert d19.TIER is d16.TIER and d19.BIG is d16.BIG
    assert d19.IDX == d16.IDX
    assert d19.TIER == {"unique": 0, "family": 1, "inconsistent": 2}
    assert d19.BIG == 10 ** 9
    assert d19.RANK_DOMAIN == tuple(range(23))


def test_step_signals_uses_pre_step_w():
    """§2：w 一律取步前。step_signals 只接收传入的 w，不读任何全局/末态状态。"""
    params = list(inspect.signature(d19.step_signals).parameters)
    assert params[0] == "w"
    src = inspect.getsource(d19.step_signals)
    assert "global_leader(w)" in src or "global_leader(tuple(w))" in src
    w = [0] * 23
    w[d19.IDX[(4, 3, 0)]] = 2
    rankmap = {tuple(S): i for i, S in enumerate(d19.SK)}
    pool = ((2, 1, 0), (4, 3, 0), (4, 2, 1))
    a = d19.step_signals(tuple(w), pool, rankmap)
    w2 = list(w)
    w2[d19.IDX[(2, 1, 0)]] = 5
    b = d19.step_signals(tuple(w2), pool, rankmap)
    assert a["leader"] == (4, 3, 0) and b["leader"] == (2, 1, 0)


# ---------- §2 per-step 结构规则（纯函数） ----------

def _row(cfg, step, index, leader=(4, 3, 0), r_leader=3, aff_first=(2, 1, 0),
         r_aff=1, w_share=0.5, is_inject=False, pool=None, chosen=None,
         status="applied", applied=True):
    pool = pool or [[4, 3, 0], [2, 1, 0], [4, 2, 1]]
    chosen = chosen or pool
    return {
        "config": cfg, "step": step, "index": index, "is_inject": is_inject,
        "leader": list(leader), "r_leader": r_leader, "aff_first": list(aff_first),
        "r_aff_first": r_aff, "gap": r_leader - r_aff, "w_share_leader": w_share,
        "leader_is_pass1": tuple(leader) in ((2, 1, 0), (3, 1, 0)),
        "pool_skels": [list(S) for S in pool], "chosen_skels": [list(S) for S in chosen],
        "applied": applied, "status": status, "behavior_hash_after": "0" * 64,
    }


def _rows(name):
    cfg = d19.CONFIGS[name]
    b0, _b1 = cfg["block"]
    return [_row(name, s, b0 + s) for s in range(cfg["steps"])]


def test_per_step_structure_check_pure_function():
    good = _rows("P_Q3")
    res = d19.per_step_structure_check(good, "P_Q3")
    assert res["ok"] is True and res["rows"] == 64 and res["inject_rows"] == 0

    bad = _rows("P_Q3")
    bad[5]["index"] = 9999
    assert d19.per_step_structure_check(bad, "P_Q3")["ok"] is False

    bad = _rows("P_Q3")
    bad[7]["step"] = 99
    assert d19.per_step_structure_check(bad, "P_Q3")["ok"] is False

    bad = _rows("P_Q3")
    bad[0]["gap"] = 999
    assert d19.per_step_structure_check(bad, "P_Q3")["ok"] is False

    bad = _rows("P_Q3")
    bad[0]["r_leader"] = 23
    assert d19.per_step_structure_check(bad, "P_Q3")["ok"] is False

    bad = _rows("P_Q3")
    bad[0]["aff_first"] = [9, 9, 9]
    assert d19.per_step_structure_check(bad, "P_Q3")["ok"] is False

    bad = _rows("P_Q3")
    bad[0]["leader_is_pass1"] = True
    bad[0]["leader"] = [4, 3, 0]
    assert d19.per_step_structure_check(bad, "P_Q3")["ok"] is False

    bad = _rows("P_Q3")
    bad[0]["extra"] = 1
    assert d19.per_step_structure_check(bad, "P_Q3")["ok"] is False

    bad = _rows("P_Q3")[:-1]
    assert d19.per_step_structure_check(bad, "P_Q3")["ok"] is False

    bad = _rows("P_Q3")
    bad[16]["is_inject"] = True
    assert d19.per_step_structure_check(bad, "P_Q3")["ok"] is False

    # P_I0：注入窗＝前 16 步、池单元素＝注入骨架
    i0 = _rows("P_I0")
    for s in range(16):
        i0[s]["is_inject"] = True
        i0[s]["pool_skels"] = [[2, 1, 0]]
        i0[s]["chosen_skels"] = [[2, 1, 0]]
        i0[s]["aff_first"] = [2, 1, 0]
    ok = d19.per_step_structure_check(i0, "P_I0")
    assert ok["ok"] is True and ok["inject_rows"] == 16 and ok["rows"] == 128


def test_block_guard_no_new_blocks():
    """§5.1：实现不得引入清单外索引或新增交互块。"""
    rows = []
    for name in d19.CONFIG_ORDER:
        rows.extend(_rows(name))
    res = d19.block_guard(rows)
    assert res["ok"] is True and res["rows"] == 384
    bad = [dict(r) for r in rows]
    bad[0]["index"] = 7950
    assert d19.block_guard(bad)["ok"] is False


# ---------- §3 统计量、样本集、AUC ----------

def test_statistics_frozen():
    assert d19.STATISTICS == {"S0": "w_share_leader", "S1": "r_leader", "S2": "gap"}
    assert d19.PRIMARY_STATS == ("S1", "S2")          # 进入判据的检测器候选
    assert d19.NEGATIVE_CONTROL_STATS == ("S0",)       # 负对照
    assert d19.LAST_N_STEPS == 16


def test_auc_pure_function_ties_half():
    # 完全分离 → 1；完全反向 → 0；常数 → 0.5
    assert d19.auc_mann_whitney([3, 4], [1, 2]) == F(1)
    assert d19.auc_mann_whitney([1, 2], [3, 4]) == F(0)
    assert d19.auc_mann_whitney([1, 1], [1, 1]) == F(1, 2)
    # ties 计 0.5：pos=[1,2], neg=[2,3] → 0 + 0 + 0.5 + 0 = 0.5 / 4
    assert d19.auc_mann_whitney([1, 2], [2, 3]) == F(1, 8)
    # 对称性：交换正负类 → 1 − AUC
    assert d19.auc_mann_whitney([2, 3], [1, 2]) == 1 - d19.auc_mann_whitney([1, 2], [2, 3])
    # 纯函数
    assert d19.auc_mann_whitney([5, 5, 6], [4, 5]) == d19.auc_mann_whitney([5, 5, 6], [4, 5])
    # 空类 → AUC 不可算
    for pos, neg in (([], [1]), ([1], []), ([], [])):
        try:
            d19.auc_mann_whitney(pos, neg)
        except d19.ApparatusError:
            pass
        else:
            raise AssertionError("空类必须抛 ApparatusError（AUC 不可算）")


def test_folded_auc():
    assert d19.folded_auc(F(1, 4)) == F(3, 4)
    assert d19.folded_auc(F(1)) == F(0)
    assert d19.folded_auc(F(0)) == F(1)
    assert d19.folded_auc(F(1, 2)) == F(1, 2)


def test_quantile_and_class_summary():
    v = sorted([1, 2, 3, 4])
    assert d19.quantile_linear(v, F(1, 2)) == F(5, 2)
    assert d19.quantile_linear(v, F(1, 4)) == F(7, 4)
    assert d19.quantile_linear(v, F(3, 4)) == F(13, 4)
    assert d19.quantile_linear([7], F(1, 2)) == F(7)
    s = d19.class_summary([1, 2, 3, 4])
    assert s["n"] == 4
    assert s["median"] == 2.5 and s["q1"] == 1.75 and s["q3"] == 3.25
    assert s["iqr"] == 1.5
    assert s["min"] == 1 and s["max"] == 4
    assert d19.class_summary([])["n"] == 0


def test_sample_set_and_p_q1_excluded():
    """§3：主 AUC 样本集＝P_I0∪P_N0∪P_Q3 全部步；P_Q1 不进入任何 AUC。"""
    assert d19.AUC_CONFIGS == ("P_I0", "P_N0", "P_Q3")
    assert d19.POSITIVE_CONFIGS == ("P_I0", "P_Q3")
    assert d19.NEGATIVE_CONFIGS == ("P_N0",)
    assert d19.EXCLUDED_FROM_AUC == ("P_Q1",)
    assert set(d19.EXCLUDED_FROM_AUC).isdisjoint(d19.AUC_CONFIGS)
    assert set(d19.POSITIVE_CONFIGS) | set(d19.NEGATIVE_CONFIGS) == set(d19.AUC_CONFIGS)
    assert set(d19.POSITIVE_CONFIGS).isdisjoint(d19.NEGATIVE_CONFIGS)

    rows = []
    for name in d19.CONFIG_ORDER:
        rows.extend(_rows(name))
    disc = d19.build_discrimination(rows, True)
    prim = disc["primary"]
    assert prim["sample_set"]["configs"] == list(d19.AUC_CONFIGS)
    assert prim["sample_set"]["total"] == 320
    assert prim["sample_set"]["pos_steps"] == 192 == 128 + 64
    assert prim["sample_set"]["neg_steps"] == 128
    assert "P_Q1" not in prim["sample_set"]["configs"]
    # 次级口径同样不得含 P_Q1
    sec = disc["secondary_disclosure_only"]
    for key in ("exclude_inject_steps", "last16_steps"):
        assert "P_Q1" not in sec[key]["sample_set"]["configs"]
    assert set(sec["pairwise"]) == {"P_I0_vs_P_N0", "P_Q3_vs_P_N0"}
    # 没有任何 AUC 结果引用 P_Q1
    blob = repr(disc)
    assert "P_Q1" not in blob.replace('"P_Q1"', "").replace("'P_Q1'", "")


def test_secondary_mouths_present():
    rows = []
    for name in d19.CONFIG_ORDER:
        rows.extend(_rows(name))
    for s in range(16):
        for r in rows:
            if r["config"] == "P_I0" and r["step"] == s:
                r["is_inject"] = True
    disc = d19.build_discrimination(rows, True)
    sec = disc["secondary_disclosure_only"]
    assert sec["exclude_inject_steps"]["sample_set"]["total"] == 320 - 16
    # 末 16 步：128 步配置各 16 步、64 步配置各 16 步
    assert sec["last16_steps"]["sample_set"]["total"] == 16 * 3
    assert sec["last16_steps"]["sample_set"]["pos_steps"] == 32
    assert sec["last16_steps"]["sample_set"]["neg_steps"] == 16
    # ③ 2×2 配置对上的样本级 AUC（非配置级配对、非按 task 配对）
    pw = sec["pairwise"]
    assert pw["P_I0_vs_P_N0"]["sample_set"]["pos_steps"] == 128
    assert pw["P_I0_vs_P_N0"]["sample_set"]["neg_steps"] == 128
    assert pw["P_Q3_vs_P_N0"]["sample_set"]["pos_steps"] == 64
    assert pw["P_Q3_vs_P_N0"]["sample_set"]["neg_steps"] == 128
    assert sec["note"]


def test_degenerate_flag():
    assert d19.degenerate_flag([1, 1, 1], [0, 1, 2]) is True
    assert d19.degenerate_flag([0, 1, 2], [1, 1, 1]) is True
    assert d19.degenerate_flag([0, 1, 2], [0, 3, 5]) is False
    assert d19.degenerate_flag([], [1, 2]) is True
    assert d19.degenerate_flag([1, 2], []) is True


# ---------- §3 可失败结论：分支优先级与五个结论的边界 ----------

V_APPARATUS = "D19A_APPARATUS_FAIL"
V_DEGEN = "D19A_DEGENERATE_STATISTIC"
V_REVERSED = "D19A_DETECTOR_REVERSED_ONLY"
V_NODISC = "D19A_DETECTOR_NO_DISCRIMINATION"
V_WEAK = "D19A_DETECTOR_WEAK"
V_CANDIDATE = "D19A_DETECTOR_DISCRIMINATIVE_CANDIDATE"


def test_verdict_labels_frozen():
    assert d19.VERDICTS == (V_APPARATUS, V_DEGEN, V_REVERSED, V_NODISC, V_WEAK, V_CANDIDATE)
    assert d19.AUC_HALF == F(1, 2)
    assert d19.AUC_WEAK_LO == F(7, 10)
    assert d19.AUC_STRONG == F(4, 5)


def test_branch1_apparatus_fail_priority():
    """分支 1 优先：装置层失败 → APPARATUS_FAIL，且不报告任何 AUC。"""
    for degen in (False, True):
        out = d19.adjudicate(False, {"S1": F(9, 10), "S2": F(9, 10), "S0": F(1, 2)}, degen)
        assert out["branch"] == 1 and out["verdict"] == V_APPARATUS
        assert out["max_raw"] is None and out["max_folded"] is None
    disc = d19.build_discrimination(_rows("P_Q3"), False)
    assert disc["available"] is False
    assert disc["primary"] is None
    assert disc["secondary_disclosure_only"] is None
    assert disc["threshold_candidates_disclosure_only"] is None
    assert disc["verdict"] == V_APPARATUS
    assert disc["branch"]["matched"] == 1


def test_branch2_degenerate_priority():
    """分支 2 优先于 3/4：退化或 AUC 不可算 → DEGENERATE_STATISTIC。"""
    out = d19.adjudicate(True, {"S1": F(9, 10), "S2": F(9, 10), "S0": F(1, 2)}, True)
    assert out["branch"] == 2 and out["verdict"] == V_DEGEN
    # AUC 不可算（None）同样落分支 2
    out2 = d19.adjudicate(True, {"S1": None, "S2": F(1, 2), "S0": F(1, 2)}, False)
    assert out2["branch"] == 2 and out2["verdict"] == V_DEGEN
    out3 = d19.adjudicate(True, {"S1": F(1, 2), "S2": None, "S0": F(1, 2)}, False)
    assert out3["branch"] == 2 and out3["verdict"] == V_DEGEN
    # 装置失败优先于退化
    out4 = d19.adjudicate(False, {"S1": None, "S2": None, "S0": None}, True)
    assert out4["branch"] == 1 and out4["verdict"] == V_APPARATUS


def test_branch3_reversed_only_boundary():
    """分支 3：max(原始)<0.5 且 max(折叠)≥0.80 → REVERSED_ONLY（优先于分支 4）。"""
    out = d19.adjudicate(True, {"S1": F(49, 100), "S2": F(1, 5), "S0": F(1, 2)}, False)
    assert out["branch"] == 3 and out["verdict"] == V_REVERSED
    assert out["max_raw"] == F(49, 100) and out["max_folded"] == F(4, 5)
    # 折叠恰为 0.80 仍落分支 3
    out = d19.adjudicate(True, {"S1": F(1, 5), "S2": F(1, 5), "S0": F(1, 2)}, False)
    assert out["branch"] == 3 and out["verdict"] == V_REVERSED
    # 折叠 0.79（<0.80）→ 落分支 4
    out = d19.adjudicate(True, {"S1": F(21, 100), "S2": F(21, 100), "S0": F(1, 2)}, False)
    assert out["branch"] == 4 and out["verdict"] == V_NODISC
    # 原始恰为 0.5（不 <0.5）→ 不落分支 3
    out = d19.adjudicate(True, {"S1": F(1, 2), "S2": F(1, 5), "S0": F(1, 2)}, False)
    assert out["branch"] == 4 and out["verdict"] == V_NODISC
    # 只有反向有判别力：原始 0.15/0.30 → 折叠 0.85/0.70 → max 折叠 0.85 ≥0.80
    out = d19.adjudicate(True, {"S1": F(15, 100), "S2": F(30, 100), "S0": F(1, 2)}, False)
    assert out["branch"] == 3 and out["verdict"] == V_REVERSED


def test_branch4_split_boundaries():
    """分支 4：≤0.70 → NO_DISCRIMINATION；0.70<x<0.80 → WEAK；≥0.80 → CANDIDATE。"""
    assert d19.adjudicate(True, {"S1": F(7, 10), "S2": F(1, 2), "S0": F(1, 2)}, False)["verdict"] == V_NODISC
    assert d19.adjudicate(True, {"S1": F(1, 2), "S2": F(7, 10), "S0": F(1, 2)}, False)["verdict"] == V_NODISC
    assert d19.adjudicate(True, {"S1": F(71, 100), "S2": F(1, 2), "S0": F(1, 2)}, False)["verdict"] == V_WEAK
    assert d19.adjudicate(True, {"S1": F(79, 100), "S2": F(1, 2), "S0": F(1, 2)}, False)["verdict"] == V_WEAK
    assert d19.adjudicate(True, {"S1": F(4, 5), "S2": F(1, 2), "S0": F(1, 2)}, False)["verdict"] == V_CANDIDATE
    assert d19.adjudicate(True, {"S1": F(1, 2), "S2": F(4, 5), "S0": F(1, 2)}, False)["verdict"] == V_CANDIDATE
    assert d19.adjudicate(True, {"S1": F(9, 10), "S2": F(1, 2), "S0": F(1, 2)}, False)["verdict"] == V_CANDIDATE
    # 原始 ≤0.70 且折叠 <0.80 → NO_DISCRIMINATION
    out = d19.adjudicate(True, {"S1": F(45, 100), "S2": F(3, 10), "S0": F(1, 2)}, False)
    assert out["verdict"] == V_NODISC and out["branch"] == 4


def test_verdict_exhaustive_and_max_over_primary_only():
    """判词树互斥穷尽；max 只在 S1/S2 上取（负对照 S0 不得改变主判据）。"""
    seen = set()
    grid = [F(0), F(1, 10), F(3, 10), F(49, 100), F(1, 2), F(7, 10), F(3, 4),
            F(79, 100), F(4, 5), F(9, 10), F(1)]
    for a in grid:
        for b in grid:
            out = d19.adjudicate(True, {"S1": a, "S2": b, "S0": F(1, 2)}, False)
            assert out["verdict"] in d19.VERDICTS
            seen.add(out["verdict"])
    assert seen == {V_REVERSED, V_NODISC, V_WEAK, V_CANDIDATE}
    # S0 的 AUC 不改变主判据
    for s0 in (F(0), F(1, 2), F(95, 100)):
        out = d19.adjudicate(True, {"S1": F(1, 2), "S2": F(1, 2), "S0": s0}, False)
        assert out["verdict"] == V_NODISC and out["branch"] == 4
    # max_raw_statistic 取并列时字典序最小（S1 优先），确定性
    out = d19.adjudicate(True, {"S1": F(9, 10), "S2": F(9, 10), "S0": F(1, 2)}, False)
    assert out["max_raw_statistic"] == "S1"


def test_additional_markers():
    """§3 附加标记（不改主判据）：DIRECTION_REVERSED / NEGATIVE_CONTROL_FAILED。"""
    m = d19.additional_markers({"S1": F(3, 10), "S2": F(4, 5), "S0": F(1, 2)})
    assert "DIRECTION_REVERSED" in m["markers"]
    assert m["direction_reversed_statistics"] == ["S1"]
    assert m["folded_auc"]["S1"] == 0.7
    assert "NEGATIVE_CONTROL_FAILED" not in m["markers"]
    m2 = d19.additional_markers({"S1": F(9, 10), "S2": F(9, 10), "S0": F(9, 10)})
    assert "NEGATIVE_CONTROL_FAILED" in m2["markers"]
    assert "DIRECTION_REVERSED" not in m2["markers"]
    m3 = d19.additional_markers({"S1": F(1, 2), "S2": F(1, 2), "S0": F(1, 10)})
    assert "NEGATIVE_CONTROL_FAILED" in m3["markers"]     # 折叠 0.9 ≥ 0.80
    assert "DIRECTION_REVERSED" in m3["markers"]          # S0 原始 < 0.5
    assert m3["direction_reversed_statistics"] == ["S0"]
    m4 = d19.additional_markers({"S1": F(1, 2), "S2": F(1, 2), "S0": F(1, 2)})
    assert m4["markers"] == []


def test_threshold_candidates_disclosure_only():
    """§3：仅披露两种候选阈值口径（Youden J / 分位点中点），不得据此自动选阈值。"""
    pos = [5, 6, 7, 8]
    neg = [1, 2, 3, 4]
    tc = d19.threshold_candidates(pos, neg)
    assert tc["youden"]["threshold"] == 5
    assert tc["youden"]["J"] == 1.0
    assert tc["quantile_midpoint"] == (d19.quantile_linear(sorted(pos), F(1, 4))
                                       + d19.quantile_linear(sorted(neg), F(3, 4))) / 2
    assert tc["disclosure_only"] is True
    assert tc["auto_selected"] is None
    # 不改变判据：threshold_candidates 不参与 adjudicate
    params = list(inspect.signature(d19.adjudicate).parameters)
    assert "threshold" not in " ".join(params)


# ---------- §7.3 oracle 禁区（契约钉住） ----------

def test_oracle_forbidden_zone_signatures():
    """裁决函数的入参只允许 S0/S1/S2；leader_is_pass1 不得出现在任何裁决函数入参中。"""
    assert set(d19.STATISTICS) == {"S0", "S1", "S2"}
    for fn_name in d19.ADJUDICATION_FUNCTIONS:
        fn = getattr(d19, fn_name)
        sig = inspect.signature(fn)
        for pname, p in sig.parameters.items():
            assert "leader_is_pass1" not in pname
            assert "pass1" not in pname
            assert "leader" not in pname
            assert "pass1" not in str(p.annotation)
            assert "leader" not in str(p.annotation)
            assert "pass1" not in str(p.default)
            assert "leader" not in str(p.default)
        src = inspect.getsource(fn)
        assert "leader_is_pass1" not in src, fn_name
        assert "PASS1_SKELETONS" not in src, fn_name
    assert set(d19.ADJUDICATION_FUNCTIONS) >= {
        "auc_mann_whitney", "folded_auc", "degenerate_flag",
        "adjudicate", "additional_markers", "threshold_candidates"}


def test_adjudicate_rejects_non_statistic_keys():
    for bad in ({"leader_is_pass1": True}, {"S1": F(1, 2), "S3": F(1, 2)},
                {"leader": (2, 1, 0)}):
        try:
            d19.adjudicate(True, bad, False)
        except d19.ApparatusError:
            pass
        else:
            raise AssertionError(f"裁决入参只允许 S0/S1/S2，必须拒绝 {sorted(bad)}")


def test_discrimination_invariant_to_leader_is_pass1():
    """oracle 禁区行为钉：把 leader_is_pass1 全部翻转，discrimination 逐字不变。"""
    rows = []
    for name in d19.CONFIG_ORDER:
        for r in _rows(name):
            r["r_leader"] = 10 if name in d19.POSITIVE_CONFIGS else 2
            r["gap"] = r["r_leader"] - r["r_aff_first"]
            rows.append(r)
    base = d19.build_discrimination(rows, True)
    flipped = [dict(r) for r in rows]
    for r in flipped:
        r["leader_is_pass1"] = not r["leader_is_pass1"]
    other = d19.build_discrimination(flipped, True)
    assert d19._encode(base) == d19._encode(other)


# ---------- §4 预算与分类记账 ----------

def test_budget_and_loop_categories(monkeypatch):
    b = d19.BUDGET_D19A
    assert b["train"] == 384 == 128 + 128 + 64 + 64
    assert b["holdout_measure"] == 0 and b["base"] == 0 and b["nf"] == 0
    assert b["formal_per_run"] == 384
    assert b["formal_two_runs"] == 768
    assert b["independent_full_recompute"] == 768
    assert b["planned_total_with_recompute"] == 1536
    assert d19.EXPECTED_LOOP_CATEGORIES == {
        "train:P_I0": 128, "train:P_N0": 128, "train:P_Q3": 64, "train:P_Q1": 64}
    assert sum(d19.EXPECTED_LOOP_CATEGORIES.values()) == b["formal_per_run"]
    # 分类记账口径（用桩替换闭环本体，零真实闭环）
    monkeypatch.setattr(d19.d7, "_call_loop",
                        lambda graph, ev, skeletons, proposer, rollback, abstain: (None, ()))
    d19.reset_loops()
    assert d19.loop_account() == {"categories": {}, "total": 0}
    d19.call_loop(None, None, (), "PEAKED-A", False, "train:P_Q3")
    d19.call_loop(None, None, (), "PEAKED-A", False, "train:P_Q3")
    assert d19.loop_account() == {"categories": {"train:P_Q3": 2}, "total": 2}
    d19.reset_loops()
    assert d19.loop_account() == {"categories": {}, "total": 0}


def test_write_bindings():
    assert d19._write_exclusive is d19.ref._write_exclusive
    assert d19._encode is d19.ref._encode


# ---------- 实现轴：封存件哈希绑定、产物路径、写盘本体 ----------

def test_sealed_driver_sha_binding():
    for name, sha in d19.SEALED_DRIVER_SHA.items():
        assert hashlib.sha256((AUTO / name).read_bytes()).hexdigest() == sha, name
    assert set(d19.SEALED_DRIVER_SHA) >= set(d17.SEALED_DRIVER_SHA)
    for name, sha in d17.SEALED_DRIVER_SHA.items():
        assert d19.SEALED_DRIVER_SHA[name] == sha


def test_frozen_artifact_sha_binding():
    for rel, sha in d19.FROZEN_ARTIFACT_SHA.items():
        assert hashlib.sha256((d19.ROOT / rel).read_bytes()).hexdigest() == sha, rel
    assert set(d19.FROZEN_ARTIFACT_SHA) >= set(d17.FROZEN_ARTIFACT_SHA)
    for rel, sha in d17.FROZEN_ARTIFACT_SHA.items():
        assert d19.FROZEN_ARTIFACT_SHA[rel] == sha
    assert "results/1000_d17_run1.json" in d19.FROZEN_ARTIFACT_SHA
    assert "results/1003_d18_run1.json" in d19.FROZEN_ARTIFACT_SHA


def test_gate_script_sha_binding():
    assert d19.GATE_SCRIPT == d19.ROOT / "scripts" / "pc_resource_gate.py"
    assert d19.GATE_SCRIPT.exists()
    assert d19.GATE_ARGS == ("--no-gpu",)
    assert hashlib.sha256(d19.GATE_SCRIPT.read_bytes()).hexdigest() == d19.GATE_SHA
    assert d19.GATE_SHA == d18.GATE_SHA


def test_write_json_uses_exclusive_binary_write(tmp_path, monkeypatch):
    """钉住 _write_json 本体：必须恰好调用一次封存件 _write_exclusive（bytes），
    且不得产生其他文件（D16 校验器 v1 因文本模式写 bytes 崩溃两次、产物 0 字节）。"""
    calls = []
    real = d19.ref._write_exclusive

    def recorder(path, payload):
        calls.append((path, type(payload).__name__, len(payload)))
        return real(path, payload)

    monkeypatch.setattr(d19, "_write_exclusive", recorder)
    target = tmp_path / "x.json"
    payload = d19._write_json(target, {"a": 1, "b": "中"})
    assert len(calls) == 1
    assert calls[0][0] == target and calls[0][1] == "bytes"
    assert isinstance(payload, bytes)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.json"]
    assert target.read_bytes() == payload
    # 独占写：重复写必须失败
    try:
        d19._write_json(target, {"a": 1})
    except FileExistsError:
        pass
    else:
        raise AssertionError("独占写（'xb'）必须拒绝覆盖")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.json"]


# ---------- §5.7 资源门（默认启用） ----------

def test_resource_gate_binding(monkeypatch):
    seen = {}

    class _Proc:
        returncode = 0
        stdout = "{}"
        stderr = ""

    def fake_run(cmd, **kwargs):
        seen["cmd"] = list(cmd)
        seen["kwargs"] = kwargs
        return _Proc()

    monkeypatch.setattr(d19.subprocess, "run", fake_run)
    rep = d19.run_resource_gate()
    assert seen["cmd"][0] == d19.sys.executable
    assert seen["cmd"][1] == str(d19.GATE_SCRIPT)
    assert seen["cmd"][2:] == ["--no-gpu"]
    assert rep["returncode"] == 0 and rep["skipped"] is False


def test_gate_default_enabled_and_fail_is_zero_write(monkeypatch):
    """formal 启动必须先跑资源门；退出码非 0 → 拒绝执行、零写入、退出码 3。"""
    monkeypatch.setattr(d19, "stop_present", lambda: False)
    calls = []
    monkeypatch.setattr(d19, "run_resource_gate",
                        lambda: (calls.append(1),
                                 {"returncode": 1, "stdout": "{}", "stderr": "busy",
                                  "skipped": False})[1])
    writes = []
    monkeypatch.setattr(d19, "_write_json", lambda path, result: writes.append(path))
    monkeypatch.setattr(d19, "execute_formal", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("门不通过时不得执行")))
    monkeypatch.setattr(d19.sys, "argv", ["a_1006_d19a_driver.py", "formal"])
    assert d19.main() == 3
    assert calls == [1]
    assert writes == []


def test_skip_gate_refused_on_results_dir(monkeypatch):
    """--skip-gate 仅供临时目录自检；results/ 目录下一律拒绝（exit 3、零写入）。"""
    monkeypatch.setattr(d19, "stop_present", lambda: False)
    writes = []
    monkeypatch.setattr(d19, "_write_json", lambda path, result: writes.append(path))
    monkeypatch.setattr(d19, "run_resource_gate",
                        lambda: (_ for _ in ()).throw(AssertionError("不得跑门")))
    monkeypatch.setattr(d19, "execute_formal", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("不得执行")))
    monkeypatch.setattr(d19.sys, "argv",
                        ["a_1006_d19a_driver.py", "formal", "--skip-gate"])
    assert d19.main() == 3
    assert writes == []


def test_skip_gate_allowed_only_on_temp_dir(tmp_path, monkeypatch):
    """临时目录 + --skip-gate：不跑门，且 gate_report.skipped=True（产物须落 gate_skipped）。"""
    monkeypatch.setattr(d19, "stop_present", lambda: False)
    monkeypatch.setattr(d19, "run_resource_gate",
                        lambda: (_ for _ in ()).throw(AssertionError("不得跑门")))
    seen = {}

    def fake_execute(out_dir, gate_report):
        seen["out_dir"] = out_dir
        seen["gate_report"] = gate_report
        return {"verdict": V_NODISC}

    writes = []

    def fake_write(path, result):
        writes.append(path)
        return b"{}"

    monkeypatch.setattr(d19, "execute_formal", fake_execute)
    monkeypatch.setattr(d19, "_write_json", fake_write)
    monkeypatch.setattr(d19.sys, "argv",
                        ["a_1006_d19a_driver.py", "formal",
                         "--out-dir", str(tmp_path), "--skip-gate"])
    assert d19.main() == 0
    assert seen["gate_report"]["skipped"] is True
    assert seen["out_dir"] == tmp_path.resolve()
    assert [p.name for p in writes] == ["1006_d19a_run1.json", "1006_d19a_run2.json"]


def test_stop_file_zero_write(monkeypatch):
    monkeypatch.setattr(d19, "stop_present", lambda: True)
    writes = []
    monkeypatch.setattr(d19, "_write_json", lambda path, result: writes.append(path))
    monkeypatch.setattr(d19.sys, "argv", ["a_1006_d19a_driver.py", "formal"])
    assert d19.main() == 3
    assert writes == []


def test_no_precheck_subcommand(monkeypatch):
    """§4：本单元无预检命令（锚点验证与测量同跑）。"""
    monkeypatch.setattr(d19, "stop_present", lambda: False)
    monkeypatch.setattr(d19.sys, "argv", ["a_1006_d19a_driver.py", "precheck"])
    try:
        d19.main()
    except SystemExit as exc:
        assert exc.code != 0
    else:
        raise AssertionError("不得存在 precheck 子命令")


def test_existing_artifact_refuses_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(d19, "stop_present", lambda: False)
    monkeypatch.setattr(d19, "run_resource_gate",
                        lambda: {"returncode": 0, "stdout": "", "stderr": "",
                                 "skipped": False})
    (tmp_path / "1006_d19a_run1.json").write_bytes(b"{}")
    monkeypatch.setattr(d19, "execute_formal", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("已存在产物时不得执行")))
    monkeypatch.setattr(d19.sys, "argv",
                        ["a_1006_d19a_driver.py", "formal", "--out-dir", str(tmp_path)])
    assert d19.main() == 1
