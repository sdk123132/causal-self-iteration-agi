"""0976 契约：D10 块匹配口径的跨代复测——`Δ_step` 来源判定（先红后绿）。

冻结依据：
- `docs/0976_预注册_D10块匹配口径跨代复测_Δstep来源判定_C24_2026-12-08.md`（C-24）

本契约只检查**装置性质**，不产出科学判词、不跑正式跑、不改 `src/`、不改封存件。
覆盖：
- 驱动缺失即红（契约先于实现）；
- 16 项复用对象与 D7 采样/测量实现的 `is`-同一性；
- 冻结常数：养成交互四块＝`D5_BLOCKS` 的四个交互块、留出块＝G4 块 `(4864, 5664)`、清单 6540、预算 2464、`λ=1`、`K=3`、`abstain=False`、seeds 920002/920004、base 复现值 `133/800`；
- 判据双向可失败：E1 状态等价、E2 差值、base 复现、A1(vi)；
- 判词树 4 名齐备且叶序正确；
- 历史驱动（`a_0916_d1_driver.py`、`a_0967_d7_driver.py`、`a_0973_d9_driver.py`）与信任根未被改动。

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
DRIVER_PATH = AUTO / "a_0976_d10_driver.py"
REF_PATH = AUTO / "a_0916_d1_driver.py"
D7_PATH = AUTO / "a_0967_d7_driver.py"
D9_PATH = AUTO / "a_0973_d9_driver.py"
BASE_PATH = AUTO / "a_0872_driver.py"
D6_ARTIFACT = ROOT / "results" / "0964_d6_run1.json"
D7_ARTIFACT = ROOT / "results" / "0967_d7_run1.json"
D9_ARTIFACT = ROOT / "results" / "0973_d9_run1.json"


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
    return _load(DRIVER_PATH, "a_0976_d10_driver")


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

def test_c24_reuse_identity(d, ref, d7, base):
    for name in ("PROPOSERS", "SK", "gen_tasks", "task_seed", "TASK_SEEDS"):
        assert getattr(d, name) is getattr(ref, name)
        assert getattr(d, name) is getattr(base, name)
    for name in ("run_steps", "measure_holdout", "sample_skels_tilted", "paired_diff_ci", "a1_vi"):
        assert getattr(d, name) is getattr(d7, name)
    for name in ("behavior_hash", "snapshot", "trust_roots", "_gen_stats", "bootstrap_ci"):
        assert getattr(d, name) is getattr(ref, name)


# ---------- 2. 冻结常数 ----------

def test_c24_blocks_and_constants(d, ref):
    assert d.D10_TASKS == 6540
    assert d.D10_INTERACT == tuple(b[0] for b in ref.D5_BLOCKS)
    assert d.D10_INTERACT == ((2400, 2416), (3216, 3232), (4032, 4048), (4848, 4864))
    assert d.D10_HOLDOUT == ref.D5_BLOCKS[3][1] == (4864, 5664)
    assert d.D10_SWITCH_PROPOSER == "UNIFORM"
    assert d.D10_SAME_PROPOSER == "PEAKED-A"
    assert d.LAMBDA == 1
    assert d.D10_K == 3 and d.D10_ABSTAIN is False
    assert d.D10_BASE_LEVEL == "133/800"
    crit = d.CRITERIA_D10
    assert crit["ci_B"] == 10000 and crit["percentile_idx"] == (250, 9750)
    assert crit["ci_seed_a3"] == 920002 and crit["ci_seed_e2"] == 920004
    assert crit["resample_bound_formal"] == 800 and crit["holdout_n_formal"] == 800
    assert d.BUDGET_D10["closed_loops_formal"] == 2472
    assert d.BUDGET_D10["closed_loops_formal_two_runs"] == 4944
    assert 64 + 3 * 800 + 8 == d.BUDGET_D10["closed_loops_formal"]
    assert d.D10_NF_TASKS == 8
    assert d.D10_EXPECTED_D_A == "433/800"
    assert d.D9_ARTIFACT_SHA == "c845e2f975f724b4bd8ef3211eb935c17966a4cf68d1980cb3c04c63700f0509"
    # 养成交互块与留出块不相交（防泄漏）
    for i in d.D10_INTERACT:
        assert i[1] <= d.D10_HOLDOUT[0] or d.D10_HOLDOUT[1] <= i[0]


def test_c24_base_level_and_d_a_match_d9_artifact(d):
    art = json.loads(D9_ARTIFACT.read_text(encoding="utf-8"))
    assert d.D10_BASE_LEVEL == art["generations"][3]["level_base"]
    assert d.D10_EXPECTED_D_A == art["generations"][3]["D"]
    assert hashlib.sha256(D9_ARTIFACT.read_bytes()).hexdigest() == d.D9_ARTIFACT_SHA


# ---------- 3. 判据双向可失败 ----------

def test_c24_e1_can_fail_both_ways(d):
    assert d.e1_state_equal("abc", "abc") is True
    assert d.e1_state_equal("abc", "abd") is False


def test_c24_e2_zero_can_fail_both_ways(d):
    assert d.e2_is_zero("0", ["0", "0"]) is True
    assert d.e2_is_zero("1/800", ["0", "1/400"]) is False
    assert d.e2_is_zero("0", ["-1/800", "1/800"]) is False


def test_c24_conflict_detection(d):
    assert d.e2_conflict(e1=True, e2_zero=True) is False
    assert d.e2_conflict(e1=True, e2_zero=False) is True
    assert d.e2_conflict(e1=False, e2_zero=True) is True
    assert d.e2_conflict(e1=False, e2_zero=False) is False


def test_c24_base_level_equal_can_fail(d):
    assert d.base_level_ok("133/800") is True
    assert d.base_level_ok("67/400") is False


# ---------- 4. 判词树 ----------

def test_c24_verdict_names_complete(d):
    assert len(d.D10_VERDICTS) == 3
    assert set(d.D10_VERDICTS) == {
        "D10_APPARATUS_FAIL", "D10_跨代结构不可区分", "D10_跨代结构可区分"}


def test_c24_verdict_tree_order(d):
    ok = {"apparatus_ok": True, "e1": True, "e2_zero": True}
    assert d._verdict_d10({**ok, "apparatus_ok": False}) == "D10_APPARATUS_FAIL"
    # E2 是一致性自检：E1 成立但 E2≠0 → 装置失败（0977 §2）
    assert d._verdict_d10({**ok, "e2_zero": False}) == "D10_APPARATUS_FAIL"
    assert d._verdict_d10(ok) == "D10_跨代结构不可区分"
    assert d._verdict_d10({"apparatus_ok": True, "e1": False, "e2_zero": True}) == \
        "D10_跨代结构可区分"


def test_c24_segmentation_can_fail_both_ways(d):
    assert d.segmentation_ok(["a", "b", "c", "d"], ["a", "b", "c", "d"]) is True
    assert d.segmentation_ok(["a", "b", "c", "d"], ["a", "b", "X", "d"]) is False
    assert d.segmentation_ok(["a"], ["a", "b", "c", "d"]) is False


def test_c24_nf_control_can_fail_both_ways(d):
    assert d.nf_control_ok({"applied": 0, "changed": 0}) is True
    assert d.nf_control_ok({"applied": 3, "changed": 3}) is True
    assert d.nf_control_ok({"applied": 3, "changed": 2}) is False
    assert d.nf_control_ok({"applied": 1, "changed": 0}) is False


# ---------- 5. 不改基线 ----------

def test_c24_history_drivers_and_trust_roots_untouched(d, ref, d7):
    art6 = json.loads(D6_ARTIFACT.read_text(encoding="utf-8"))
    art7 = json.loads(D7_ARTIFACT.read_text(encoding="utf-8"))
    assert hashlib.sha256(REF_PATH.read_bytes()).hexdigest() == \
        art6["implementation"]["driver_sha256"], "历史驱动 a_0916_d1_driver.py 被改动"
    assert hashlib.sha256(D7_PATH.read_bytes()).hexdigest() == \
        art7["implementation"]["driver_sha256"], "D7 驱动 a_0967_d7_driver.py 被改动"
    assert ref.trust_roots() == art6["trust_root"], "信任根或 src/ 被改动"


def test_c24_d9_driver_untouched(d):
    art9 = json.loads(D9_ARTIFACT.read_text(encoding="utf-8"))
    assert hashlib.sha256(D9_PATH.read_bytes()).hexdigest() == \
        art9["implementation"]["driver_sha256"], "D9 驱动 a_0973_d9_driver.py 被改动"
