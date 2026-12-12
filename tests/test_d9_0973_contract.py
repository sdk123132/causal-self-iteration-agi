"""0973 契约：D9 跨代复测——采样通道下的跨代复合（先红后绿）。

冻结依据：
- `docs/0973_预注册_D9跨代复测_采样通道_C23_2026-12-08.md`（C-23）

本契约只检查**装置性质**，不产出科学判词、不跑正式双跑、不改 `src/`、不改封存件。
覆盖：
- 驱动缺失即红（契约先于实现）；
- 16 项复用对象与 D7 采样实现（`run_steps`/`measure_holdout`/`sample_skels_tilted`）的 `is`-同一性；
- 冻结常数：块与清单**逐字等于 D5**（`D5_BLOCKS`/`D5_CONTROL`/`D5_TASKS`）、预算 8128/3200、`λ=1`、`K=3`、`abstain=False`、`δ=ε=1/20`、seeds 920002/920003/920004、读数条件 `UNIFORM`、oracle 计数 16/64；
- 判据双向可失败：PC1、PC2、S1（恒等）、S2（差异）、预检/正式 base 一致性；
- 判词树 9 名齐备且叶序正确；
- 历史驱动（`a_0916_d1_driver.py`、`a_0967_d7_driver.py`）与信任根未被本单元改动。

驱动缺失或性质不符即红（pytest 非 0）；实现后转绿。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

AUTO = ROOT / "logs" / "automation"
DRIVER_PATH = AUTO / "a_0973_d9_driver.py"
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
    return _load(DRIVER_PATH, "a_0973_d9_driver")


@pytest.fixture(scope="module")
def ref():
    return _load(REF_PATH, "a_0916_d1_driver")


@pytest.fixture(scope="module")
def d7():
    return _load(D7_PATH, "a_0967_d7_driver")


@pytest.fixture(scope="module")
def base():
    return _load(BASE_PATH, "a_0872_driver")


# ---------- 1. 复用同一性 ----------

def test_c23_reuse_identity(d, ref, d7, base):
    for name in ("PROPOSERS", "SK", "consistent_functions", "gen_tasks", "sample_skels",
                 "task_seed", "PROBES", "CONFIG", "EVIDENCE", "WORLDS", "SCORE",
                 "TASK_SEEDS", "_score", "DECISION_FIELDS", "integer_coeffs", "body"):
        assert getattr(d, name) is getattr(ref, name), f"{name} 不是同一对象"
        assert getattr(d, name) is getattr(base, name)
    for name in ("run_steps", "measure_holdout", "sample_skels_tilted", "tilted_probs"):
        assert getattr(d, name) is getattr(d7, name), f"{name} 未复用 D7 采样实现"
    for name in ("bootstrap_ci", "bootstrap_diff", "_gen_stats", "trust_roots"):
        assert getattr(d, name) is getattr(ref, name)


# ---------- 2. 冻结常数 ----------

def test_c23_blocks_identical_to_d5(d, ref):
    assert d.D9_TASKS == ref.D5_TASKS == 6540
    assert d.D9_BLOCKS == ref.D5_BLOCKS
    assert d.D9_CONTROL == ref.D5_CONTROL
    assert d.D9_START == 2400
    assert d.D9_BLOCKS == (((2400, 2416), (2416, 3216)), ((3216, 3232), (3232, 4032)),
                           ((4032, 4048), (4048, 4848)), ((4848, 4864), (4864, 5664)))
    assert d.D9_CONTROL == ((5664, 5728), (5728, 6528))
    # 养成交互块与留出块不得相交（防泄漏）
    interacts = [b[0] for b in d.D9_BLOCKS] + [d.D9_CONTROL[0]]
    holdouts = [b[1] for b in d.D9_BLOCKS] + [d.D9_CONTROL[1]]
    for i in interacts:
        for h in holdouts:
            assert i[1] <= h[0] or h[1] <= i[0], f"交互块 {i} 与留出块 {h} 相交"


def test_c23_frozen_constants(d):
    assert d.LAMBDA == 1
    assert d.D9_K == 3 and d.D9_ABSTAIN is False
    assert d.D9_SWITCH_PROPOSER == "UNIFORM"
    assert d.D9_TRUTH_A == (4, 3, 0)
    assert d.D9_ORACLE_16 == 16 and d.D9_ORACLE_64 == 64
    crit = d.CRITERIA_D9
    assert crit["delta"] == Fraction(1, 20) and crit["epsilon"] == Fraction(1, 20)
    assert crit["ci_B"] == 10000 and crit["percentile_idx"] == (250, 9750)
    assert crit["ci_seed_a3"] == 920002
    assert crit["ci_seed_delta"] == 920003 and crit["ci_seed_delta_step"] == 920004
    assert crit["holdout_n_formal"] == 800 and crit["resample_bound_formal"] == 800
    assert crit["K"] == 3
    assert d.BUDGET_D9["closed_loops_formal"] == 11328
    assert d.BUDGET_D9["closed_loops_precheck"] == 4000
    assert d.BUDGET_D9["precheck_arms"] == 5
    # 预算算式核对（0974 §5.1）：128 养成 + 6400 四代 UNIFORM + 1600 对照 + 3200 同格 = 11328
    assert (4 * 16 + 64) + 4 * 2 * 800 + 2 * 800 + 2 * 2 * 800 == d.BUDGET_D9["closed_loops_formal"]


# ---------- 3. 判据双向可失败 ----------

def test_c23_pc1_can_fail_both_ways(d):
    crit = d.CRITERIA_D9
    assert d.pc1({"D": "1/10", "ci": ["1/100", "3/20"]}, crit) is True
    assert d.pc1({"D": "1/100", "ci": ["1/1000", "3/200"]}, crit) is False
    assert d.pc1({"D": "1/10", "ci": ["-1/100", "3/20"]}, crit) is False


def test_c23_pc2_can_fail_both_ways(d):
    crit = d.CRITERIA_D9
    assert d.pc2(("1/50", "1/10"), crit) is True
    assert d.pc2(("-1/50", "1/10"), crit) is False
    assert d.pc2(("0", "1/10"), crit) is False
    assert d.pc2(("-1/10", "-1/50"), crit) is False


def test_c23_identity_and_differs_can_fail_both_ways(d):
    a = [{"hit": 1}, {"hit": 0}, {"hit": 1}]
    same = [{"hit": 1}, {"hit": 0}, {"hit": 1}]
    other = [{"hit": 1}, {"hit": 1}, {"hit": 1}]
    assert d.identity_ok(a, same) is True
    assert d.identity_ok(a, other) is False
    assert d.differs_ok(a, other) is True
    assert d.differs_ok(a, same) is False
    assert d.differs_ok(a, [{"hit": 1}, {"hit": 0}]) is False   # 长度不同不算「差异成立」


def test_c23_precheck_formal_base_equal_can_fail(d):
    assert d.base_levels_equal("73/400", "73/400") is True
    assert d.base_levels_equal("73/400", "37/200") is False


# ---------- 4. 判词树 ----------

def test_c23_verdict_names_complete(d):
    assert len(d.D9_VERDICTS) == 11
    assert set(d.D9_VERDICTS) == {
        "D9_APPARATUS_FAIL", "D9_增长不可检测", "D9_APPARATUS_NO_STATE_EVOLUTION",
        "D9_采样偏置未生效", "D9_首代未复现_换出题器", "D9_单代饱和_换出题器",
        "D9_跨代增长_换出题器", "D9_跨代增益等于步数_换出题器", "D9_跨代衰减_换出题器",
        "D9_跨代稳定_换出题器", "D9_跨代不确定"}
    # 判词名一律带 _换出题器 后缀，禁止与 D5_*_格级 并置（0974 §2）
    for name in d.D9_VERDICTS:
        assert "格级" not in name


def test_c23_verdict_tree_order(d):
    ok = {"apparatus_ok": True, "pc_ok": True, "a0a": True, "a0b_ok": True,
          "first_fail": False, "later_fail": False, "growth": False,
          "gain_equals_steps": False, "decay": False, "stable": False}
    assert d._verdict_d9({**ok, "apparatus_ok": False}) == "D9_APPARATUS_FAIL"
    assert d._verdict_d9({**ok, "pc_ok": False}) == "D9_增长不可检测"
    assert d._verdict_d9({**ok, "a0a": False}) == "D9_APPARATUS_NO_STATE_EVOLUTION"
    assert d._verdict_d9({**ok, "a0b_ok": False}) == "D9_采样偏置未生效"
    assert d._verdict_d9({**ok, "first_fail": True}) == "D9_首代未复现_换出题器"
    assert d._verdict_d9({**ok, "later_fail": True}) == "D9_单代饱和_换出题器"
    assert d._verdict_d9({**ok, "growth": True, "later_fail": True}) == "D9_单代饱和_换出题器"
    assert d._verdict_d9({**ok, "growth": True}) == "D9_跨代增长_换出题器"
    assert d._verdict_d9({**ok, "gain_equals_steps": True}) == "D9_跨代增益等于步数_换出题器"
    assert d._verdict_d9({**ok, "decay": True}) == "D9_跨代衰减_换出题器"
    assert d._verdict_d9({**ok, "stable": True}) == "D9_跨代稳定_换出题器"
    assert d._verdict_d9(ok) == "D9_跨代不确定"


def test_c23_a0b_and_a1vi_reused_from_d7(d, d7):
    assert d.a0b is d7.a0b
    assert d.a1_vi is d7.a1_vi
    assert d.a0b(Fraction(1, 2), Fraction(1, 5)) is True
    assert d.a0b(Fraction(3, 20), Fraction(1, 5)) is False


# ---------- 5. 不改基线 ----------

def test_c23_history_drivers_and_trust_roots_untouched(d, ref):
    art6 = json.loads(D6_ARTIFACT.read_text(encoding="utf-8"))
    art7 = json.loads(D7_ARTIFACT.read_text(encoding="utf-8"))
    assert hashlib.sha256(REF_PATH.read_bytes()).hexdigest() == \
        art6["implementation"]["driver_sha256"], "历史驱动 a_0916_d1_driver.py 被改动"
    assert hashlib.sha256(D7_PATH.read_bytes()).hexdigest() == \
        art7["implementation"]["driver_sha256"], "D7 驱动 a_0967_d7_driver.py 被改动"
    assert ref.trust_roots() == art6["trust_root"], "信任根或 src/ 被改动"


def test_c23_new_mechanism_not_wired_into_old_drivers(ref, d7):
    for name in ("D9_K", "D9_BLOCKS", "_verdict_d9"):
        assert not hasattr(ref, name)
    for name in ("D9_K", "D9_BLOCKS", "_verdict_d9"):
        assert not hasattr(d7, name)
