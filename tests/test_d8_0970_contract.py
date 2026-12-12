"""0970 契约：D8 特征类采样倾斜——补齐「按类加权重采样」（先红后绿）。

冻结依据：
- `docs/0970_预注册_D8特征类采样倾斜_C22_2026-12-08.md`（C-22）
- `docs/0968_更正预注册_D7预检判据变异自检与分离对照_C21a_2026-12-08.md`（C-21a，结构已内建）

本契约只检查**装置性质**，不产出科学判词、不跑正式双跑、不改 `src/`、不改封存件。
覆盖：
- 驱动缺失即红（契约先于实现）；
- 16 项复用对象的 `is`-同一性；D6 特征函数与 `FEATURES` 复用（不重新定义）；
- 冻结常数：`λ=1`、真类 `(3,1,1)`、负对照类 `(1,0,0)`、块、清单规模、`K=3`、`abstain=False`、`δ=ε=1/20`、CI 参数与四个 seed、预算 5600/6432；
- 类别结构：`f((4,3,0)) == f((3,2,0)) == (3,1,1)`（跨世界构造性）、11 类按字典序；
- 倾斜权重（类级）：`w_f=0` 与原分布逐项相等；权重比恰为 `(1+λ·w_f[f(S)])`；`λ=0` 为恒等；
- 倾斜采样（类级）：`w_f=0` 时与 `sample_skels` 逐项同值、确定性、无放回、确实抬高真类与真骨架的池含率；
- 行为哈希（类级）排除 `t`；状态转移规则；排序键与 D6 `rank_f` 同构；
- 判据双向可失败：PC1/PC2/PC3/A4/A0b/A1(vi)/identity；
- 判词树 13 名齐备且叶序正确；
- 历史驱动（`a_0916_d1_driver.py`、`a_0967_d7_driver.py`）与信任根未被本单元改动。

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
DRIVER_PATH = AUTO / "a_0970_d8_driver.py"
REF_PATH = AUTO / "a_0916_d1_driver.py"
D7_PATH = AUTO / "a_0967_d7_driver.py"
BASE_PATH = AUTO / "a_0872_driver.py"
D6_ARTIFACT = ROOT / "results" / "0964_d6_run1.json"
D7_ARTIFACT = ROOT / "results" / "0967_d7_run1.json"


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
    assert DRIVER_PATH.exists(), f"驱动未实现：{DRIVER_PATH}"
    return _load(DRIVER_PATH, "a_0970_d8_driver")


@pytest.fixture(scope="module")
def ref():
    return _load(REF_PATH, "a_0916_d1_driver")


@pytest.fixture(scope="module")
def base():
    return _load(BASE_PATH, "a_0872_driver")


# ---------- 1. 复用同一性 ----------

def test_c22_reuse_identity(d, ref, base):
    for name in ("PROPOSERS", "SK", "consistent_functions", "gen_tasks", "sample_skels",
                 "task_seed", "PROBES", "CONFIG", "EVIDENCE", "WORLDS", "SCORE",
                 "TASK_SEEDS", "_score", "DECISION_FIELDS", "integer_coeffs", "body"):
        assert getattr(d, name) is getattr(ref, name), f"{name} 不是同一对象"
        assert getattr(d, name) is getattr(base, name), f"{name} 未复用 a_0872_driver"
    for name in ("_feat", "FEATURES", "empty_wf", "bump_f", "behavior_hash_f",
                 "rank_f", "transition_f", "snapshot_f", "_call_loop_f"):
        assert getattr(d, name) is getattr(ref, name), f"{name} 未复用 D6 特征实现"


# ---------- 2. 冻结常数与类别结构 ----------

def test_c22_frozen_constants(d):
    assert d.LAMBDA == 1
    assert d.D8_K == 3 and d.D8_ABSTAIN is False
    assert d.D8_BLOCK == (6800, 6816) and d.D8_SEP_BLOCK == (6800, 6816)
    assert d.D8_SAME_HOLDOUT == (6816, 7616) and d.D8_B_HOLDOUT == (800, 1600)
    assert d.D8_TASKS_A == 8420 and d.D8_TASKS_B == 1600
    assert d.D8_ORACLE_COUNT == 16
    assert d.D8_TRUTH_A == (4, 3, 0)
    assert d.D8_TRUTH_CLASS == (3, 1, 1)
    assert d.D8_NEG_CLASS == (1, 0, 0)
    assert d.D8_WATCH == ((2,), (2, 1, 0), (3, 2, 0), (4,), (4, 1, 0), (4, 3, 0))
    crit = d.CRITERIA_D8
    assert crit["delta"] == Fraction(1, 20) and crit["epsilon"] == Fraction(1, 20)
    assert crit["ci_B"] == 10000 and crit["percentile_idx"] == (250, 9750)
    assert crit["ci_seed_a3"] == 920002
    assert crit["ci_seed_pc_12"] == 920003 and crit["ci_seed_pc_13"] == 920004
    assert crit["ci_seed_a4"] == 920005
    assert crit["holdout_n_formal"] == 800 and crit["resample_bound_formal"] == 800
    assert crit["K"] == 3
    assert d.BUDGET_D8["closed_loops_precheck"] == 5600
    assert d.BUDGET_D8["closed_loops_formal"] == 6432
    assert d.BUDGET_D8["pool_size"] == 3


def test_c22_class_structure(d):
    assert len(d.FEATURES) == 11
    assert d.FEATURES == tuple(sorted(d.FEATURES))
    assert d._feat((4, 3, 0)) == d._feat((3, 2, 0)) == d.D8_TRUTH_CLASS
    assert d.D8_TRUTH_CLASS in d.FEATURES
    assert d.D8_NEG_CLASS == min(f for f in d.FEATURES if f != d.D8_TRUTH_CLASS)
    members = [S for S in d.SK if d._feat(S) == d.D8_TRUTH_CLASS]
    assert len(members) == 4
    assert (4, 3, 0) in members and (3, 2, 0) in members


def test_c22_base_replication_constants_match_d6(d):
    art = json.loads(D6_ARTIFACT.read_text(encoding="utf-8"))
    for name in ("same", "switch", "cross"):
        assert d.D8_BASE_LEVELS[name] == art["conditions"][name]["level_base"]
    assert d.D8_BASE_LEVELS == {"same": "81/160", "switch": "73/400", "cross": "157/800"}


# ---------- 3. 类级倾斜权重 ----------

def test_c22_tilted_probs_f_degenerate_at_zero(d):
    w0 = d.empty_wf()
    for name in ("UNIFORM", "PEAKED-A"):
        probs = d.PROPOSERS[name]
        tilted = d.tilted_probs_f(probs, w0)
        assert list(tilted) == list(probs)
        for S in d.SK:
            assert tilted[S] == probs[S]


def test_c22_tilted_probs_f_ratio_is_one_plus_lambda_wf(d):
    wf = d.bump_n_f(d.empty_wf(), d.D8_TRUTH_CLASS, 7)
    probs = d.PROPOSERS["UNIFORM"]
    tilted = d.tilted_probs_f(probs, wf)
    for S in d.SK:
        assert tilted[S] == probs[S] * (1 + d.LAMBDA * wf[d.FEATURES.index(d._feat(S))])
    # 同类成员共享同一权重
    assert tilted[(4, 3, 0)] == tilted[(3, 2, 0)]
    assert tilted[(4, 3, 0)] > tilted[(0,)]


def test_c22_tilted_probs_f_lambda_zero_is_identity(d):
    wf = d.bump_n_f(d.empty_wf(), d.D8_TRUTH_CLASS, 16)
    probs = d.PROPOSERS["UNIFORM"]
    tilted = d.tilted_probs_f(probs, wf, lam=0)
    for S in d.SK:
        assert tilted[S] == probs[S]


# ---------- 4. 类级倾斜采样 ----------

def test_c22_sample_tilted_f_matches_reference_when_wf_zero(d, ref):
    w0 = d.empty_wf()
    for name in ("UNIFORM", "PEAKED-A"):
        probs = d.PROPOSERS[name]
        for seed in (11, 12345, 987654321, 2 ** 61 + 7):
            assert d.sample_skels_tilted_f(probs, w0, seed) == ref.sample_skels(probs, seed)


def test_c22_sample_tilted_f_deterministic_and_without_replacement(d):
    wf = d.bump_n_f(d.empty_wf(), d.D8_TRUTH_CLASS, 16)
    probs = d.PROPOSERS["UNIFORM"]
    for seed in (5, 77, 424242):
        a = d.sample_skels_tilted_f(probs, wf, seed)
        assert a == d.sample_skels_tilted_f(probs, wf, seed)
        assert len(a) == 3 and len(set(a)) == 3
        assert all(S in d.SK for S in a)


def test_c22_sample_tilted_f_shifts_pool_toward_truth_class(d):
    """装置判别力：类级倾斜必须抬高真类与真骨架的池含率（且因类内稀释而低于骨架级）。"""
    probs = d.PROPOSERS["UNIFORM"]
    w0 = d.empty_wf()
    wf = d.bump_n_f(w0, d.D8_TRUTH_CLASS, d.D8_ORACLE_COUNT)
    rng = random.Random(20261208)
    seeds = [rng.randrange(2 ** 62) for _ in range(2000)]

    def rate(w, pred):
        return sum(1 for s in seeds if pred(d.sample_skels_tilted_f(probs, w, s))) / len(seeds)

    truth0 = rate(w0, lambda pool: (4, 3, 0) in pool)
    truth1 = rate(wf, lambda pool: (4, 3, 0) in pool)
    cls1 = rate(wf, lambda pool: any(d._feat(S) == d.D8_TRUTH_CLASS for S in pool))
    assert truth1 - truth0 >= Fraction(1, 10)
    assert truth0 < truth1 < cls1          # 类内稀释：真骨架含率低于真类含率


def test_c22_lambda_zero_disables_channel(d):
    wf = d.bump_n_f(d.empty_wf(), d.D8_TRUTH_CLASS, d.D8_ORACLE_COUNT)
    w0 = d.empty_wf()
    probs = d.PROPOSERS["UNIFORM"]
    for seed in (3, 31, 314159):
        assert d.sample_skels_tilted_f(probs, wf, seed, lam=0) == \
            d.sample_skels_tilted_f(probs, w0, seed)


# ---------- 5. 状态、哈希与排序 ----------

def test_c22_behavior_hash_f_excludes_t(d):
    g = d.gen_tasks("A", 4, d.TASK_SEEDS["A"])[0]["wrong"]
    wf = d.bump_n_f(d.empty_wf(), d.D8_TRUTH_CLASS, 2)
    assert d.behavior_hash_f(g, wf) == d.behavior_hash_f(g, wf)
    assert d.behavior_hash_f(g, wf) != d.behavior_hash_f(g, d.bump_n_f(wf, d.D8_NEG_CLASS, 1))
    assert d.snapshot_f((g, wf, 0))["behavior_hash"] == d.snapshot_f((g, wf, 9))["behavior_hash"]


def test_c22_transition_f_rules(d):
    g = d.gen_tasks("A", 4, d.TASK_SEEDS["A"])[0]["wrong"]
    g2 = d.gen_tasks("A", 4, d.TASK_SEEDS["A"])[1]["wrong"]
    s0 = (g, d.empty_wf(), 3)
    applied = d.transition_f(s0, g2, (4, 3, 0))
    assert applied[0] is g2 and applied[2] == 4
    assert d.bump_f(d.empty_wf(), (4, 3, 0)) == applied[1]
    held = d.transition_f(s0, None, None)
    assert held[0] is g and held[1] == s0[1] and held[2] == 4
    with pytest.raises(Exception):
        d.transition_f(s0, g2, None)


def test_c22_rank_key_matches_d6(d, ref):
    wf = d.bump_n_f(d.bump_n_f(d.empty_wf(), d.D8_NEG_CLASS, 5), d.D8_TRUTH_CLASS, 1)
    pool = [(4, 3, 0), (3, 2, 0), (0,)]
    assert d.rank_f(pool, wf, 3) == ref.rank_f(pool, wf, 3)
    # 同类内按元组升序（0965 已披露的偏置）
    assert d.rank_f(pool, wf, 3)[0] == (3, 2, 0)


def test_c22_rank_at_zero_weight_is_tuple_ascending(d):
    pool = [(4, 3, 0), (3, 2, 0), (0,)]
    assert d.rank_f(pool, d.empty_wf(), 3) == ((0,), (3, 2, 0), (4, 3, 0))


# ---------- 6. 判词树 ----------

def test_c22_verdict_names_complete(d):
    assert len(d.D8_VERDICTS) == 13
    assert set(d.D8_VERDICTS) == {
        "D8_APPARATUS_FAIL", "D8_采样通道不可达", "D8_负对照不成立", "D8_采样偏置未生效",
        "D8_同格未复现", "D8_采样负迁移", "D8_增益不可归因于采样通道", "D8_采样迁移保持",
        "D8_采样迁移_仅换出题器", "D8_采样迁移_仅换世界", "D8_采样迁移衰减",
        "D8_采样迁移为零", "D8_采样迁移不确定"}


def test_c22_verdict_tree_order(d):
    ok = {"apparatus_ok": True, "pc1_ok": True, "pc2_ok": True, "pc3_ok": True,
          "a0a": True, "a0b": True, "a4_ok": True,
          "same_pass": True, "switch_pass": False, "cross_pass": False,
          "negative": False, "decay": False, "zero": False}
    assert d._verdict_d8({**ok, "apparatus_ok": False}) == "D8_APPARATUS_FAIL"
    assert d._verdict_d8({**ok, "pc1_ok": False}) == "D8_采样通道不可达"
    assert d._verdict_d8({**ok, "pc3_ok": False}) == "D8_采样通道不可达"
    assert d._verdict_d8({**ok, "pc2_ok": False}) == "D8_负对照不成立"
    assert d._verdict_d8({**ok, "a0a": False}) == "D8_APPARATUS_FAIL"
    assert d._verdict_d8({**ok, "a0b": False}) == "D8_采样偏置未生效"
    assert d._verdict_d8({**ok, "same_pass": False}) == "D8_同格未复现"
    assert d._verdict_d8({**ok, "negative": True, "switch_pass": True,
                          "cross_pass": True}) == "D8_采样负迁移"
    assert d._verdict_d8({**ok, "switch_pass": True, "cross_pass": True,
                          "a4_ok": False}) == "D8_增益不可归因于采样通道"
    assert d._verdict_d8({**ok, "switch_pass": True, "cross_pass": True}) == "D8_采样迁移保持"
    assert d._verdict_d8({**ok, "switch_pass": True}) == "D8_采样迁移_仅换出题器"
    assert d._verdict_d8({**ok, "cross_pass": True}) == "D8_采样迁移_仅换世界"
    assert d._verdict_d8({**ok, "decay": True}) == "D8_采样迁移衰减"
    assert d._verdict_d8({**ok, "zero": True}) == "D8_采样迁移为零"
    assert d._verdict_d8(ok) == "D8_采样迁移不确定"


# ---------- 7. 判据双向可失败 ----------

def test_c22_pc1_can_fail_both_ways(d):
    crit = d.CRITERIA_D8
    assert d.pc1({"D": "1/10", "ci": ["1/100", "3/20"]}, crit) is True
    assert d.pc1({"D": "1/100", "ci": ["1/1000", "3/200"]}, crit) is False
    assert d.pc1({"D": "1/10", "ci": ["-1/100", "3/20"]}, crit) is False


def test_c22_pc2_pc3_a4_are_ci_above_zero(d):
    crit = d.CRITERIA_D8
    for fn in (d.pc2, d.pc3, d.a4):
        assert fn(("1/20", "1/4"), crit) is True
        assert fn(("-1/20", "1/4"), crit) is False
        assert fn(("0", "1/4"), crit) is False
        assert fn(("-1/4", "-1/20"), crit) is False


def test_c22_a0b_can_fail_both_ways(d):
    assert d.a0b(Fraction(1, 2), Fraction(1, 5)) is True
    assert d.a0b(Fraction(3, 20), Fraction(1, 5)) is False
    assert d.a0b(Fraction(1, 10), Fraction(1, 5)) is False


def test_c22_a1_vi_can_fail_both_ways(d):
    good = [{"pool": 3, "chosen": 3, "abstain": False, "passed": [1, 2], "applied_index": 1},
            {"pool": 3, "chosen": 3, "abstain": False, "passed": [], "applied_index": None}]
    assert d.a1_vi(good) is True
    assert d.a1_vi([{**good[0], "pool": 2}]) is False
    assert d.a1_vi([{**good[0], "chosen": 2}]) is False
    assert d.a1_vi([{**good[0], "abstain": True}]) is False
    assert d.a1_vi([{**good[0], "applied_index": 2}]) is False
    assert d.a1_vi([{**good[0], "passed": [1], "applied_index": None}]) is False


def test_c22_identity_check_can_fail(d):
    a = [{"hit": 1}, {"hit": 0}, {"hit": 1}]
    assert d.identity_ok(a, [{"hit": 1}, {"hit": 0}, {"hit": 1}]) is True
    assert d.identity_ok(a, [{"hit": 1}, {"hit": 1}, {"hit": 1}]) is False


def test_c22_watch_set_covers_both_classes(d):
    assert d.D8_WATCH == tuple(sorted({S for S in d.SK
                                       if d._feat(S) in (d.D8_TRUTH_CLASS, d.D8_NEG_CLASS)}))
    assert len(d.D8_WATCH) == 6
    assert d.D8_TRUTH_A in d.D8_WATCH and (3, 2, 0) in d.D8_WATCH


def test_c22_carrier_identity_can_fail_both_ways(d):
    """C1/C2/C3（0971 §2）：类级载体的定义性执行断言，双向可失败。"""
    def mk(counts, n=100):
        return [{"hit": 0, "watch": [1 if k < counts[i] else 0 for i in range(len(counts))]}
                for k in range(n)]

    base = mk([10, 10, 10, 10, 10, 10])
    good_o1 = mk([10, 50, 50, 10, 50, 50])   # 真类四成员升
    good_o2 = mk([50, 10, 10, 50, 10, 10])   # 负类两成员升、真类不升
    ok = d.carrier_identity(base, good_o1, good_o2)
    assert ok == {"c1": True, "c2": True, "c3": True}
    assert d.carrier_identity_ok(base, good_o1, good_o2) is True

    # 退化为骨架级倾斜（只抬 (4,3,0)）→ C1 必红
    bad_o1 = mk([10, 10, 10, 10, 10, 50])
    assert d.carrier_identity(base, bad_o1, good_o2)["c1"] is False
    assert d.carrier_identity_ok(base, bad_o1, good_o2) is False

    # 负对照类未抬升 → C2 红
    assert d.carrier_identity(base, good_o1, mk([10, 10, 10, 10, 10, 10]))["c2"] is False
    # 真类被错误抬高 → C3 红
    assert d.carrier_identity(base, good_o1, mk([50, 50, 10, 50, 10, 10]))["c3"] is False
    # 完全无变化 → 三条全红
    assert d.carrier_identity_ok(base, base, base) is False


# ---------- 8. 不改基线 ----------

def test_c22_history_drivers_and_trust_roots_untouched(d, ref):
    art6 = json.loads(D6_ARTIFACT.read_text(encoding="utf-8"))
    art7 = json.loads(D7_ARTIFACT.read_text(encoding="utf-8"))
    assert hashlib.sha256(REF_PATH.read_bytes()).hexdigest() == \
        art6["implementation"]["driver_sha256"], "历史驱动 a_0916_d1_driver.py 被改动"
    assert hashlib.sha256(D7_PATH.read_bytes()).hexdigest() == \
        art7["implementation"]["driver_sha256"], "D7 驱动 a_0967_d7_driver.py 被改动"
    assert ref.trust_roots() == art6["trust_root"], "信任根或 src/ 被改动"


def test_c22_new_mechanism_not_wired_into_old_drivers(ref):
    for name in ("LAMBDA", "sample_skels_tilted_f", "tilted_probs_f", "D8_K"):
        assert not hasattr(ref, name)
