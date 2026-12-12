"""0967/0968 契约：D7 采样通道——`w` 参与加权采样（先红后绿）。

冻结依据：
- `docs/0967_预注册_D7采样通道_w参与加权采样_C21_2026-12-08.md`（C-21）
- `docs/0968_更正预注册_D7预检判据变异自检与分离对照_C21a_2026-12-08.md`（C-21a）

本契约只检查**装置性质**，不产出科学判词、不跑正式双跑、不改 `src/`、不改封存件。
覆盖：
- 驱动缺失即红（契约先于实现）；
- 16 项复用对象的 `is`-同一性（经 `a_0916_d1_driver`，其本身复用 `a_0872_driver`）；
- 冻结常数：`λ=1`、`S_neg=(0,)`、块、清单规模、`K=3`、`abstain=False`、`δ=ε=1/20`、CI 参数与五个 seed、预算 5600/6432、分离臂块；
- base 复现断言常量与 D6 产物逐字一致（`81/160`、`73/400`、`157/800`）；
- 倾斜权重：`w=0` 时与原分布逐项相等；权重比恰为 `(1+λ·w[S])`；`λ=0` 为恒等；
- 倾斜采样：`w=0` 时与 `sample_skels` 逐项同序同值（回归）、确定性、无放回、确实把候选池推向已计数骨架；
- 行为哈希排除 `t`（防恒真）；状态转移规则；排序键与 D1e/D6 同构；
- 判据双向可失败：PC1/PC2/PC3/A4/A0b/A1(vi)；
- 判词树 13 名齐备且叶序正确（装置 → 预检 → A0a → A0b → 同格 → 负迁移 → 归因 → 保持/部分 → 衰减 → 为零 → 不确定）；
- 历史驱动与信任根未被本单元改动（硬规则 3「新机制默认关闭、不改基线」）。

驱动缺失或性质不符即红（pytest 非 0）；实现后转绿。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

AUTO = ROOT / "logs" / "automation"
DRIVER_PATH = AUTO / "a_0967_d7_driver.py"
REF_PATH = AUTO / "a_0916_d1_driver.py"
BASE_PATH = AUTO / "a_0872_driver.py"
D6_ARTIFACT = ROOT / "results" / "0964_d6_run1.json"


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
    return _load(DRIVER_PATH, "a_0967_d7_driver")


@pytest.fixture(scope="module")
def ref():
    return _load(REF_PATH, "a_0916_d1_driver")


@pytest.fixture(scope="module")
def base():
    return _load(BASE_PATH, "a_0872_driver")


# ---------- 1. 复用同一性（不重新定义） ----------

def test_c21_reuse_identity(d, ref, base):
    for name in ("PROPOSERS", "SK", "consistent_functions", "gen_tasks", "sample_skels",
                 "task_seed", "PROBES", "CONFIG", "EVIDENCE", "WORLDS", "SCORE",
                 "TASK_SEEDS", "_score", "DECISION_FIELDS", "integer_coeffs", "body"):
        assert getattr(d, name) is getattr(ref, name), f"{name} 不是同一对象"
        assert getattr(d, name) is getattr(base, name), f"{name} 未复用 a_0872_driver"


# ---------- 2. 冻结常数 ----------

def test_c21_frozen_constants(d):
    assert d.LAMBDA == 1
    assert d.D7_K == 3 and d.D7_ABSTAIN is False
    assert d.D7_BLOCK == (6800, 6816)
    assert d.D7_SEP_BLOCK == (6800, 6816)
    assert d.D7_SAME_HOLDOUT == (6816, 7616)
    assert d.D7_B_HOLDOUT == (800, 1600)
    assert d.D7_TASKS_A == 8420 and d.D7_TASKS_B == 1600
    assert d.D7_ORACLE_COUNT == 16
    # S_neg 冻结为 SK 中除 (4,3,0) 外字典序最小者
    assert d.D7_NEG_SKELETON == min(S for S in d.SK if S != (4, 3, 0))
    assert d.D7_NEG_SKELETON == (0,)
    assert d.D7_TRUTH_A == (4, 3, 0)
    crit = d.CRITERIA_D7
    assert crit["delta"] == Fraction(1, 20) and crit["epsilon"] == Fraction(1, 20)
    assert crit["ci_B"] == 10000 and crit["percentile_idx"] == (250, 9750)
    assert crit["ci_seed_a3"] == 920002
    assert crit["ci_seed_pc_12"] == 920003 and crit["ci_seed_pc_13"] == 920004
    assert crit["ci_seed_a4"] == 920005
    assert crit["holdout_n_formal"] == 800 and crit["resample_bound_formal"] == 800
    assert crit["K"] == 3
    assert d.BUDGET_D7["closed_loops_precheck"] == 5600
    assert d.BUDGET_D7["closed_loops_formal"] == 6432
    assert d.BUDGET_D7["pool_size"] == 3


def test_c21_base_replication_constants_match_d6(d):
    art = json.loads(D6_ARTIFACT.read_text(encoding="utf-8"))
    for name, key in (("same", "same"), ("switch", "switch"), ("cross", "cross")):
        assert d.D7_BASE_LEVELS[name] == art["conditions"][key]["level_base"]
    assert d.D7_BASE_LEVELS == {"same": "81/160", "switch": "73/400", "cross": "157/800"}


# ---------- 3. 倾斜权重性质 ----------

def test_c21_tilted_probs_degenerate_at_zero(d):
    w0 = d.empty_w()
    for name in ("UNIFORM", "PEAKED-A"):
        probs = d.PROPOSERS[name]
        tilted = d.tilted_probs(probs, w0)
        assert list(tilted) == list(probs)
        for S in d.SK:
            assert tilted[S] == probs[S]


def test_c21_tilted_probs_ratio_is_one_plus_lambda_w(d):
    w = d.bump_n(d.empty_w(), (4, 3, 0), 7)
    w = d.bump_n(w, (3, 2, 0), 2)
    probs = d.PROPOSERS["UNIFORM"]
    tilted = d.tilted_probs(probs, w)
    for S in d.SK:
        assert tilted[S] == probs[S] * (1 + d.LAMBDA * w[d._index(S)])
    assert tilted[(4, 3, 0)] > tilted[(3, 2, 0)] > tilted[(0,)]
    assert sum(tilted.values()) > sum(probs.values())


def test_c21_tilted_probs_lambda_zero_is_identity(d):
    w = d.bump_n(d.empty_w(), (4, 3, 0), 16)
    probs = d.PROPOSERS["UNIFORM"]
    tilted = d.tilted_probs(probs, w, lam=0)
    for S in d.SK:
        assert tilted[S] == probs[S]


# ---------- 4. 倾斜采样性质 ----------

def test_c21_sample_tilted_matches_reference_when_w_zero(d, ref):
    w0 = d.empty_w()
    for name in ("UNIFORM", "PEAKED-A"):
        probs = d.PROPOSERS[name]
        for seed in (11, 12345, 987654321, 2 ** 61 + 7):
            assert d.sample_skels_tilted(probs, w0, seed) == ref.sample_skels(probs, seed)


def test_c21_sample_tilted_deterministic_and_without_replacement(d):
    w = d.bump_n(d.empty_w(), (4, 3, 0), 16)
    probs = d.PROPOSERS["UNIFORM"]
    for seed in (5, 77, 424242):
        a = d.sample_skels_tilted(probs, w, seed)
        b = d.sample_skels_tilted(probs, w, seed)
        assert a == b
        assert len(a) == 3
        assert len(set(a)) == 3
        assert all(S in d.SK for S in a)


def test_c21_sample_tilted_shifts_pool_toward_counted_skeleton(d):
    """装置判别力（操纵检查）：倾斜必须真的改变候选池分布。"""
    probs = d.PROPOSERS["UNIFORM"]
    w0 = d.empty_w()
    w = d.bump_n(w0, (4, 3, 0), d.D7_ORACLE_COUNT)
    rng = random.Random(20261208)
    seeds = [rng.randrange(2 ** 62) for _ in range(2000)]
    rate0 = sum(1 for s in seeds if (4, 3, 0) in d.sample_skels_tilted(probs, w0, s)) / len(seeds)
    rate1 = sum(1 for s in seeds if (4, 3, 0) in d.sample_skels_tilted(probs, w, s)) / len(seeds)
    assert rate1 - rate0 >= Fraction(1, 5)
    assert rate0 < Fraction(1, 5) < rate1


def test_c21_lambda_zero_disables_channel(d):
    """变异自检 S1 的装置侧前提：λ=0 时倾斜采样与无倾斜采样逐项相同。"""
    w = d.bump_n(d.empty_w(), (4, 3, 0), d.D7_ORACLE_COUNT)
    w0 = d.empty_w()
    probs = d.PROPOSERS["UNIFORM"]
    for seed in (3, 31, 314159):
        assert d.sample_skels_tilted(probs, w, seed, lam=0) == d.sample_skels_tilted(probs, w0, seed)


# ---------- 5. 状态、哈希与排序 ----------

def test_c21_behavior_hash_excludes_t(d):
    g = d.gen_tasks("A", 4, d.TASK_SEEDS["A"])[0]["wrong"]
    w = d.bump_n(d.empty_w(), (4, 3, 0), 2)
    assert d.behavior_hash(g, w) == d.behavior_hash(g, w)
    assert d.behavior_hash(g, w) != d.behavior_hash(g, d.bump_n(w, (3, 2, 0), 1))
    assert d.snapshot((g, w, 0))["behavior_hash"] == d.snapshot((g, w, 9))["behavior_hash"]
    assert d.snapshot((g, w, 0))["event_hash"] != d.snapshot((g, w, 9))["event_hash"]


def test_c21_transition_rules(d):
    g = d.gen_tasks("A", 4, d.TASK_SEEDS["A"])[0]["wrong"]
    g2 = d.gen_tasks("A", 4, d.TASK_SEEDS["A"])[1]["wrong"]
    s0 = (g, d.empty_w(), 3)
    applied = d.transition(s0, g2, (4, 3, 0))
    assert applied[0] is g2 and applied[2] == 4
    assert d.bump(d.empty_w(), (4, 3, 0)) == applied[1]
    held = d.transition(s0, None, None)
    assert held[0] is g and held[1] == s0[1] and held[2] == 4
    with pytest.raises(Exception):
        d.transition(s0, g2, None)


def test_c21_rank_key_matches_reference(d, ref):
    w = d.bump_n(d.bump_n(d.empty_w(), (3, 2, 0), 5), (4, 3, 0), 1)
    pool = [(4, 3, 0), (3, 2, 0), (0,)]
    assert d.rank_candidates(pool, w, 3) == ref.rank_candidates(pool, w, 3)
    assert d.rank_candidates(pool, w, 3)[0] == (3, 2, 0)
    assert d.rank_candidates(pool, w, 2) == ((3, 2, 0), (4, 3, 0))


def test_c21_rank_at_zero_weight_is_tuple_ascending(d):
    """base 复现断言的前提：w=0 时排序键退化为按骨架元组升序。"""
    pool = [(4, 3, 0), (3, 2, 0), (0,)]
    assert d.rank_candidates(pool, d.empty_w(), 3) == ((0,), (3, 2, 0), (4, 3, 0))


# ---------- 6. 判词树 ----------

def test_c21_verdict_names_complete(d):
    assert len(d.D7_VERDICTS) == 13
    assert set(d.D7_VERDICTS) == {
        "D7_APPARATUS_FAIL", "D7_采样通道不可达", "D7_负对照不成立", "D7_采样偏置未生效",
        "D7_同格未复现", "D7_采样负迁移", "D7_增益不可归因于采样通道", "D7_采样迁移保持",
        "D7_采样迁移_仅换出题器", "D7_采样迁移_仅换世界", "D7_采样迁移衰减",
        "D7_采样迁移为零", "D7_采样迁移不确定"}


def test_c21_verdict_tree_order(d):
    ok = {"apparatus_ok": True, "pc1_ok": True, "pc2_ok": True, "pc3_ok": True,
          "a0a": True, "a0b": True, "a4_ok": True,
          "same_pass": True, "switch_pass": False, "cross_pass": False,
          "negative": False, "decay": False, "zero": False}
    assert d._verdict_d7({**ok, "apparatus_ok": False}) == "D7_APPARATUS_FAIL"
    assert d._verdict_d7({**ok, "pc1_ok": False}) == "D7_采样通道不可达"
    assert d._verdict_d7({**ok, "pc3_ok": False}) == "D7_采样通道不可达"
    assert d._verdict_d7({**ok, "pc2_ok": False}) == "D7_负对照不成立"
    assert d._verdict_d7({**ok, "a0a": False}) == "D7_APPARATUS_FAIL"
    assert d._verdict_d7({**ok, "a0b": False}) == "D7_采样偏置未生效"
    assert d._verdict_d7({**ok, "same_pass": False}) == "D7_同格未复现"
    assert d._verdict_d7({**ok, "negative": True, "switch_pass": True,
                          "cross_pass": True}) == "D7_采样负迁移"
    assert d._verdict_d7({**ok, "switch_pass": True, "cross_pass": True,
                          "a4_ok": False}) == "D7_增益不可归因于采样通道"
    assert d._verdict_d7({**ok, "switch_pass": True, "cross_pass": True}) == "D7_采样迁移保持"
    assert d._verdict_d7({**ok, "switch_pass": True}) == "D7_采样迁移_仅换出题器"
    assert d._verdict_d7({**ok, "cross_pass": True}) == "D7_采样迁移_仅换世界"
    assert d._verdict_d7({**ok, "decay": True}) == "D7_采样迁移衰减"
    assert d._verdict_d7({**ok, "zero": True}) == "D7_采样迁移为零"
    assert d._verdict_d7(ok) == "D7_采样迁移不确定"


# ---------- 7. 判据双向可失败（防恒真） ----------

def test_c21_pc1_can_fail_both_ways(d):
    crit = d.CRITERIA_D7
    assert d.pc1({"D": "1/10", "ci": ["1/100", "3/20"]}, crit) is True
    assert d.pc1({"D": "1/100", "ci": ["1/1000", "3/200"]}, crit) is False
    assert d.pc1({"D": "1/10", "ci": ["-1/100", "3/20"]}, crit) is False


def test_c21_pc2_pc3_a4_are_ci_above_zero(d):
    crit = d.CRITERIA_D7
    for fn in (d.pc2, d.pc3, d.a4):
        assert fn(("1/20", "1/4"), crit) is True
        assert fn(("-1/20", "1/4"), crit) is False
        assert fn(("0", "1/4"), crit) is False
        assert fn(("-1/4", "-1/20"), crit) is False


def test_c21_a0b_can_fail_both_ways(d):
    assert d.a0b(Fraction(1, 2), Fraction(1, 5)) is True
    assert d.a0b(Fraction(3, 20), Fraction(1, 5)) is False
    assert d.a0b(Fraction(1, 10), Fraction(1, 5)) is False


def test_c21_a1_vi_can_fail_both_ways(d):
    good = [{"pool": 3, "chosen": 3, "abstain": False, "passed": [1, 2], "applied_index": 1},
            {"pool": 3, "chosen": 3, "abstain": False, "passed": [], "applied_index": None}]
    assert d.a1_vi(good) is True
    assert d.a1_vi([{**good[0], "pool": 2}]) is False
    assert d.a1_vi([{**good[0], "chosen": 2}]) is False
    assert d.a1_vi([{**good[0], "abstain": True}]) is False
    assert d.a1_vi([{**good[0], "applied_index": 2}]) is False
    assert d.a1_vi([{**good[0], "passed": [1], "applied_index": None}]) is False


def test_c21_identity_check_can_fail(d):
    a = [{"hit": 1}, {"hit": 0}, {"hit": 1}]
    assert d.identity_ok(a, [{"hit": 1}, {"hit": 0}, {"hit": 1}]) is True
    assert d.identity_ok(a, [{"hit": 1}, {"hit": 1}, {"hit": 1}]) is False


# ---------- 8. 不改基线（硬规则 3） ----------

def test_c21_history_driver_and_trust_roots_untouched(d, ref):
    artifact = json.loads(D6_ARTIFACT.read_text(encoding="utf-8"))
    assert hashlib.sha256(REF_PATH.read_bytes()).hexdigest() == \
        artifact["implementation"]["driver_sha256"], "历史驱动 a_0916_d1_driver.py 被改动"
    assert ref.trust_roots() == artifact["trust_root"], "信任根或 src/ 被改动"


def test_c21_new_mechanism_not_wired_into_old_driver(ref):
    assert not hasattr(ref, "LAMBDA")
    assert not hasattr(ref, "sample_skels_tilted")
    assert not hasattr(ref, "tilted_probs")
    assert not hasattr(ref, "D7_K")
