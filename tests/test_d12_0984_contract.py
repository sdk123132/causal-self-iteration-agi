"""0984/0985 契约：D12 块组成效应测量（先红后绿）。

冻结依据：
- `docs/0984_预注册_D12块组成效应测量_C27_2026-12-08.md`（C-27）
- `docs/0985_更正预注册_D12区间断言判别力门与抽样数_C27a_2026-12-08.md`（C-27a）

本契约只检查**装置性质**，不产出科学判词、不跑正式跑、不改 `src/`、不改封存件。
覆盖：
- 驱动缺失即红（契约先于实现）；
- 复用对象与 D7 采样/测量实现的 `is`-同一性；
- 冻结常数：清单 8192、Q1–Q3／F1–F3／S16 区块、留出块（4864,5664）、
  D1–D11 已用区间表（含 D11 的 2400–6720 合并）、预算 6808/13616；
- 块集合交集断言可失败（留出块不参与已用表检查；S16≡F1 首块排除）；
- NF 负对照、显著判据、CI 定界判据均可双向失败；
- 账本 index 序列断言独立可失败；
- 判词树 5 名齐备、叶序正确（含 CI 定界的「不显著」叶）；
- 历史驱动（`a_0916`／`a_0967`／`a_0973`／`a_0976`／`a_0981`）与信任根未被改动。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

AUTO = ROOT / "logs" / "automation"
DRIVER_PATH = AUTO / "a_0984_d12_driver.py"
REF_PATH = AUTO / "a_0916_d1_driver.py"
D7_PATH = AUTO / "a_0967_d7_driver.py"
D9_PATH = AUTO / "a_0973_d9_driver.py"
D10_PATH = AUTO / "a_0976_d10_driver.py"
D11_PATH = AUTO / "a_0981_d11_driver.py"
BASE_PATH = AUTO / "a_0872_driver.py"
D6_ARTIFACT = ROOT / "results" / "0964_d6_run1.json"
D7_ARTIFACT = ROOT / "results" / "0967_d7_run1.json"
D9_ARTIFACT = ROOT / "results" / "0973_d9_run1.json"
D10_ARTIFACT = ROOT / "results" / "0976_d10_run1.json"
D11_ARTIFACT = ROOT / "results" / "0981_d11_run1.json"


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
    return _load(DRIVER_PATH, "a_0984_d12_driver")


@pytest.fixture(scope="module")
def ref():
    return _load(REF_PATH, "a_0916_d1_driver")


@pytest.fixture(scope="module")
def d7():
    return _load(D7_PATH, "a_0967_d7_driver")


# ---------- 1. 复用同一性 ----------

def test_c27_reuse_identity(d, ref, d7):
    for name in ("PROPOSERS", "SK", "gen_tasks", "task_seed", "TASK_SEEDS"):
        assert getattr(d, name) is getattr(ref, name)
    for name in ("run_steps", "measure_holdout", "sample_skels_tilted", "paired_diff_ci", "a1_vi"):
        assert getattr(d, name) is getattr(d7, name)
    for name in ("behavior_hash", "snapshot", "trust_roots", "_gen_stats", "bootstrap_ci"):
        assert getattr(d, name) is getattr(ref, name)


# ---------- 2. 冻结常数 ----------

def test_c27_blocks_and_constants(d):
    assert d.D12_TASKS == 8192
    assert d.D12_Q_BLOCKS == ((7616, 7680), (7680, 7744), (7744, 7808))
    assert d.D12_F_BLOCKS == (
        ((7808, 7824), (7920, 7936), (8032, 8048), (8144, 8160)),
        ((7824, 7840), (7936, 7952), (8048, 8064), (8160, 8176)),
        ((7840, 7856), (7952, 7968), (8064, 8080), (8176, 8192)),
    )
    assert d.D12_S16_BLOCK == (7808, 7824)
    assert d.D12_HOLDOUT == (4864, 5664)
    assert d.D12_SWITCH_PROPOSER == "UNIFORM"
    assert d.D12_SAME_PROPOSER == "PEAKED-A"
    assert d.D12_GROWTH_SIDE == 3
    assert d.LAMBDA == 1
    assert d.D12_K == 3 and d.D12_ABSTAIN is False
    assert d.D12_BASE_LEVEL == "133/800"
    assert d.D12_NF_TASKS == 8
    assert d.D9_ARTIFACT_SHA == "c845e2f975f724b4bd8ef3211eb935c17966a4cf68d1980cb3c04c63700f0509"
    assert d.D12_HASH_S0 == "0600253ecb209bb3a696cae97ae4ced2d1d7dd2229a2e1ee2a4cefee447f097c"
    crit = d.CRITERIA_D12
    assert crit["ci_B"] == 10000 and crit["percentile_idx"] == (250, 9750)
    assert crit["ci_seed_pair"] == 920002 and crit["ci_seed_a3"] == 920002
    assert crit["resample_bound_formal"] == 800 and crit["holdout_n_formal"] == 800
    assert d.BUDGET_D12["closed_loops_formal"] == 6808
    assert d.BUDGET_D12["closed_loops_formal_two_runs"] == 13616
    assert (6 * 64 + 16) + 8 * 800 + 8 == d.BUDGET_D12["closed_loops_formal"]


def test_c27_used_ranges_table(d):
    assert d.D12_USED_RANGES == ((0, 1740), (1800, 2124), (2200, 2216),
                                 (2400, 6720), (6800, 7616))
    assert d.blocks_disjoint_ok() is True


def test_c27_blocks_cover_and_max_index(d):
    all_blocks = list(d.D12_Q_BLOCKS) + [b for arm in d.D12_F_BLOCKS for b in arm]
    flat = sorted(all_blocks)
    for i, a in enumerate(flat):
        for b in flat[i + 1:]:
            assert d.ranges_disjoint(a, b) is True, (a, b)
    assert max(b[1] for b in flat) <= d.D12_TASKS
    assert d.D12_S16_BLOCK == d.D12_F_BLOCKS[0][0]


def test_c27_hashes_match_d9_artifact(d):
    art = json.loads(D9_ARTIFACT.read_text(encoding="utf-8"))
    assert d.D12_HASH_S0 == art["states"]["s0"]["behavior_hash"]
    assert hashlib.sha256(D9_ARTIFACT.read_bytes()).hexdigest() == d.D9_ARTIFACT_SHA


# ---------- 3. 判据双向可失败 ----------

def test_c27_blocks_disjoint_can_fail(d):
    assert d.ranges_disjoint((7616, 7680), (7680, 7744)) is True      # 相邻不算重叠
    assert d.ranges_disjoint((7808, 7824), (7824, 7840)) is True
    assert d.ranges_disjoint((7808, 7824), (7800, 7830)) is False     # 真重叠
    assert d.ranges_disjoint((7616, 7680), (6800, 7616)) is True
    assert d.ranges_disjoint((7616, 7680), (7616, 7680)) is False
    assert d.ranges_disjoint((8144, 8160), (8160, 8176)) is True


def test_c27_nf_control_can_fail_both_ways(d):
    assert d.nf_control_ok({"applied": 3, "changed": 3}) is True
    assert d.nf_control_ok({"applied": 3, "changed": 2}) is False
    assert d.nf_control_ok({"applied": 0, "changed": 0}) is False


def test_c27_significant_can_fail_both_ways(d):
    crit = d.CRITERIA_D12
    assert d.significant("1/10", ["1/100", "3/20"], crit) is True
    assert d.significant("1/100", ["1/1000", "3/200"], crit) is False
    assert d.significant("1/10", ["-1/100", "3/20"], crit) is False
    assert d.significant("-1/10", ["-3/20", "-1/100"], crit) is True


def test_c27_ci_contained_can_fail_both_ways(d):
    crit = d.CRITERIA_D12
    assert d.ci_contained(["-1/50", "1/100"], crit) is True
    assert d.ci_contained(["-1/25", "-1/800"], crit) is True
    assert d.ci_contained(["-1/20", "1/20"], crit) is False          # 边界不算包含
    assert d.ci_contained(["-3/50", "1/100"], crit) is False
    assert d.ci_contained(["-1/100", "3/50"], crit) is False


def test_c27_ledger_indices_match_can_fail_both_ways(d):
    expected = {"Q1": tuple(range(7616, 7680))}
    good = {"Q1": tuple({"index": i} for i in range(7616, 7680))}
    bad = {"Q1": tuple({"index": i} for i in range(7616, 7679)) + ({"index": 9999},)}
    assert d.ledger_indices_match(good, expected) is True
    assert d.ledger_indices_match(bad, expected) is False


# ---------- 4. 判词树 ----------

def test_c27_verdict_names_complete(d):
    assert len(d.D12_VERDICTS) == 5
    assert set(d.D12_VERDICTS) == {
        "D12_APPARATUS_FAIL", "D12_块组成效应显著", "D12_块组成效应不显著",
        "D12_块组成效应不确定", "D12_判别力不足"}


def test_c27_verdict_tree_order(d):
    base = {"apparatus_ok": True, "significant": False, "ci_contained": True,
            "mean_ge_delta": False}
    assert d._verdict_d12({**base, "apparatus_ok": False}) == "D12_APPARATUS_FAIL"
    assert d._verdict_d12({**base, "significant": True, "ci_contained": False,
                           "mean_ge_delta": True}) == "D12_块组成效应显著"
    assert d._verdict_d12(base) == "D12_块组成效应不显著"
    assert d._verdict_d12({**base, "ci_contained": False, "mean_ge_delta": True}) == "D12_块组成效应不确定"
    assert d._verdict_d12({**base, "ci_contained": False, "mean_ge_delta": False}) == "D12_判别力不足"


# ---------- 5. 不改基线 ----------

def test_c27_history_drivers_and_trust_roots_untouched(d, ref):
    art6 = json.loads(D6_ARTIFACT.read_text(encoding="utf-8"))
    art7 = json.loads(D7_ARTIFACT.read_text(encoding="utf-8"))
    art9 = json.loads(D9_ARTIFACT.read_text(encoding="utf-8"))
    art10 = json.loads(D10_ARTIFACT.read_text(encoding="utf-8"))
    art11 = json.loads(D11_ARTIFACT.read_text(encoding="utf-8"))
    assert hashlib.sha256(REF_PATH.read_bytes()).hexdigest() == art6["implementation"]["driver_sha256"]
    assert hashlib.sha256(D7_PATH.read_bytes()).hexdigest() == art7["implementation"]["driver_sha256"]
    assert hashlib.sha256(D9_PATH.read_bytes()).hexdigest() == art9["implementation"]["driver_sha256"]
    assert hashlib.sha256(D10_PATH.read_bytes()).hexdigest() == art10["implementation"]["driver_sha256"]
    assert hashlib.sha256(D11_PATH.read_bytes()).hexdigest() == art11["implementation"]["driver_sha256"]
    assert ref.trust_roots() == art6["trust_root"]
    assert ref.trust_roots() == art11["trust_root"]
