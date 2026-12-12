"""0981/0982 契约：D11 交互块效应测量（先红后绿）。

冻结依据：
- `docs/0981_预注册_D11交互块效应测量_C26_2026-12-08.md`（C-26）
- `docs/0982_更正预注册_D11未用区间判别力对照与判词树_C26a_2026-12-08.md`（C-26a）

本契约只检查**装置性质**，不产出科学判词、不跑正式跑、不改 `src/`、不改封存件。
覆盖：
- 驱动缺失即红（契约先于实现）；
- 16 项复用对象与 D7 采样/测量实现的 `is`-同一性；
- 冻结常数：清单 6720、三新交互块（6528–6592／6592–6656／6656–6720）、S16 块（6592–6608）、留出块（4864,5664）、预算 5816/11632、状态哈希字面值、D1–D10 已用区间表；
- 块集合交集断言可失败；NF 负对照 `applied ≥ 1 且 changed == applied` 可失败；
- 判词树 5 名齐备且叶序正确；
- 历史驱动（`a_0916`／`a_0967`／`a_0973`／`a_0976`）与信任根未被改动。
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
DRIVER_PATH = AUTO / "a_0981_d11_driver.py"
REF_PATH = AUTO / "a_0916_d1_driver.py"
D7_PATH = AUTO / "a_0967_d7_driver.py"
D9_PATH = AUTO / "a_0973_d9_driver.py"
D10_PATH = AUTO / "a_0976_d10_driver.py"
BASE_PATH = AUTO / "a_0872_driver.py"
D6_ARTIFACT = ROOT / "results" / "0964_d6_run1.json"
D7_ARTIFACT = ROOT / "results" / "0967_d7_run1.json"
D9_ARTIFACT = ROOT / "results" / "0973_d9_run1.json"
D10_ARTIFACT = ROOT / "results" / "0976_d10_run1.json"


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
    return _load(DRIVER_PATH, "a_0981_d11_driver")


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

def test_c26_reuse_identity(d, ref, d7, base):
    for name in ("PROPOSERS", "SK", "gen_tasks", "task_seed", "TASK_SEEDS"):
        assert getattr(d, name) is getattr(ref, name)
        assert getattr(d, name) is getattr(base, name)
    for name in ("run_steps", "measure_holdout", "sample_skels_tilted", "paired_diff_ci", "a1_vi"):
        assert getattr(d, name) is getattr(d7, name)
    for name in ("behavior_hash", "snapshot", "trust_roots", "_gen_stats", "bootstrap_ci"):
        assert getattr(d, name) is getattr(ref, name)


# ---------- 2. 冻结常数 ----------

def test_c26_blocks_and_constants(d):
    assert d.D11_TASKS == 6720
    assert d.D11_NEW_BLOCKS == ((6528, 6592), (6592, 6656), (6656, 6720))
    assert d.D11_S16_BLOCK == (6592, 6608)
    assert d.D11_HOLDOUT == (4864, 5664)
    assert d.D11_SWITCH_PROPOSER == "UNIFORM"
    assert d.D11_SAME_PROPOSER == "PEAKED-A"
    assert d.LAMBDA == 1
    assert d.D11_K == 3 and d.D11_ABSTAIN is False
    assert d.D11_BASE_LEVEL == "133/800"
    assert d.D11_EXPECTED_D_RG4 == "433/800"
    assert d.D11_EXPECTED_D_RC == "417/800"
    assert d.D11_NF_TASKS == 8
    assert d.D9_ARTIFACT_SHA == "c845e2f975f724b4bd8ef3211eb935c17966a4cf68d1980cb3c04c63700f0509"
    assert d.D11_HASH_S0 == "0600253ecb209bb3a696cae97ae4ced2d1d7dd2229a2e1ee2a4cefee447f097c"
    assert d.D11_HASH_GEN4 == "17a5d9172267707a3282586cf5e166340fa32dd966323ece66c5ded9671ce71e"
    assert d.D11_HASH_CONTROL == "f3c93cf55fb425ee48ea1a9c8e65176f955c18a2f4662ee2e82414f6469f39f3"
    crit = d.CRITERIA_D11
    assert crit["ci_B"] == 10000 and crit["percentile_idx"] == (250, 9750)
    assert crit["ci_seed_a3"] == 920002 and crit["ci_seed_pair"] == 920002
    assert crit["resample_bound_formal"] == 800 and crit["holdout_n_formal"] == 800
    assert d.BUDGET_D11["closed_loops_formal"] == 5816
    assert d.BUDGET_D11["closed_loops_formal_two_runs"] == 11632
    assert (3 * 64 + 16) + 7 * 800 + 8 == d.BUDGET_D11["closed_loops_formal"]


def test_c26_used_ranges_table(d):
    assert d.D11_USED_RANGES == ((0, 1740), (1800, 2124), (2200, 2216),
                                 (2400, 6528), (6800, 7616))
    # 本单元块与已用区间、留出块均不相交
    assert d.blocks_disjoint_ok() is True


def test_c26_hashes_match_d9_artifact(d):
    art = json.loads(D9_ARTIFACT.read_text(encoding="utf-8"))
    assert d.D11_HASH_S0 == art["states"]["s0"]["behavior_hash"]
    assert d.D11_HASH_GEN4 == art["states"]["gen4"]["behavior_hash"]
    assert d.D11_HASH_CONTROL == art["states"]["control"]["behavior_hash"]
    assert hashlib.sha256(D9_ARTIFACT.read_bytes()).hexdigest() == d.D9_ARTIFACT_SHA


# ---------- 3. 判据双向可失败 ----------

def test_c26_blocks_disjoint_can_fail(d):
    assert d.ranges_disjoint((6528, 6592), (6800, 7616)) is True
    assert d.ranges_disjoint((6528, 6592), (2400, 6528)) is True      # 相邻不算重叠
    assert d.ranges_disjoint((6528, 6592), (6500, 6600)) is False     # 真重叠
    assert d.ranges_disjoint((2400, 2416), (2416, 3216)) is True
    assert d.ranges_disjoint((2400, 2416), (2415, 3216)) is False


def test_c26_nf_control_can_fail_both_ways(d):
    assert d.nf_control_ok({"applied": 3, "changed": 3}) is True
    assert d.nf_control_ok({"applied": 3, "changed": 2}) is False
    assert d.nf_control_ok({"applied": 0, "changed": 0}) is False   # applied 必须 ≥ 1


def test_c26_pair_significant_can_fail_both_ways(d):
    crit = d.CRITERIA_D11
    assert d.pair_significant("1/10", ["1/100", "3/20"], crit) is True
    assert d.pair_significant("1/100", ["1/1000", "3/200"], crit) is False
    assert d.pair_significant("1/10", ["-1/100", "3/20"], crit) is False
    assert d.pair_significant("-1/10", ["-3/20", "-1/100"], crit) is True


def test_c26_pd_can_fail_both_ways(d):
    crit = d.CRITERIA_D11
    assert d.pd_ok("1/10", ["1/100", "3/20"], crit) is True
    assert d.pd_ok("1/100", ["1/1000", "3/200"], crit) is False
    assert d.pd_ok("1/10", ["-1/100", "3/20"], crit) is False


# ---------- 4. 判词树 ----------

def test_c26_verdict_names_complete(d):
    assert len(d.D11_VERDICTS) == 5
    assert set(d.D11_VERDICTS) == {
        "D11_APPARATUS_FAIL", "D11_交互块效应显著", "D11_判别力不足",
        "D11_交互块效应不显著", "D11_交互块效应不确定"}


def test_c26_verdict_tree_order(d):
    ok = {"apparatus_ok": True, "any_pair_significant": False, "pd_ok": True,
          "all_pairs_below_delta": True}
    assert d._verdict_d11({**ok, "apparatus_ok": False}) == "D11_APPARATUS_FAIL"
    assert d._verdict_d11({**ok, "any_pair_significant": True}) == "D11_交互块效应显著"
    assert d._verdict_d11({**ok, "pd_ok": False}) == "D11_判别力不足"
    assert d._verdict_d11(ok) == "D11_交互块效应不显著"
    assert d._verdict_d11({**ok, "all_pairs_below_delta": False}) == "D11_交互块效应不确定"


# ---------- 5. 不改基线 ----------

def test_c26_history_drivers_and_trust_roots_untouched(d, ref):
    art6 = json.loads(D6_ARTIFACT.read_text(encoding="utf-8"))
    art7 = json.loads(D7_ARTIFACT.read_text(encoding="utf-8"))
    art9 = json.loads(D9_ARTIFACT.read_text(encoding="utf-8"))
    art10 = json.loads(D10_ARTIFACT.read_text(encoding="utf-8"))
    assert hashlib.sha256(REF_PATH.read_bytes()).hexdigest() == art6["implementation"]["driver_sha256"]
    assert hashlib.sha256(D7_PATH.read_bytes()).hexdigest() == art7["implementation"]["driver_sha256"]
    assert hashlib.sha256(D9_PATH.read_bytes()).hexdigest() == art9["implementation"]["driver_sha256"]
    assert hashlib.sha256(D10_PATH.read_bytes()).hexdigest() == art10["implementation"]["driver_sha256"]
    assert ref.trust_roots() == art6["trust_root"]
