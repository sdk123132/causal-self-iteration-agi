"""1018/1020/1021 A-OSP D2 稳定性契约（C-38）。

冻结依据：
- docs/1018 预注册（装置/判据/判词树/预算/停止条件）
- docs/1020 更正预注册（B1 bootstrap base 钉死、B2 S2 改 seed 层口径、N1–N6 处置）
- docs/1021 登记与放行（7 非阻断处置、1019 强制披露清单 9 项、判词文本更正）
- 冻结输入 results/1013_osp_frozen_inputs_v5.json（生效版）

红态要求：驱动不存在时本文件必须收集失败（强制 import，不用 importorskip）。
全部为纯函数/常量断言，零闭环，不写 results/。
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
DRIVER = AUTO / "a_1018_osp_driver.py"

_spec = importlib.util.spec_from_file_location("a_1018_osp_driver", DRIVER)
if _spec is None or DRIVER.exists() is False:
    raise ModuleNotFoundError(f"1018 驱动缺失：{DRIVER}")
osp = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("a_1018_osp_driver", osp)
_spec.loader.exec_module(osp)

FROZEN = ROOT / "results" / "1013_osp_frozen_inputs_v5.json"
PRECHECK_PRODUCT = ROOT / "results" / "1018_osp_stability_precheck_v2.json"
GATE_SCRIPT = ROOT / "scripts" / "pc_resource_gate.py"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------- §1 冻结输入绑定与零 src 改动 ----------

def test_frozen_inputs_bound():
    assert osp.FROZEN_PATH == FROZEN
    assert osp.FROZEN_SHA == _sha(FROZEN)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert frozen["schema"] == "a_1013_osp_frozen_inputs_v5"


def test_source_sha_matches_disk_zero_src_change():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    for key, rel in (("nn_propose_py", "src/causal_rsi/modify/nn_propose.py"),
                     ("validate_py", "src/causal_rsi/modify/validate.py"),
                     ("polyreach_py", "src/causal_rsi/concepts/polyreach.py")):
        assert frozen["source_sha256"][key] == _sha(ROOT / rel), key


def test_frozen_protocol_nc_consistent():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    proto = frozen["frozen_protocol"]
    assert "nc_seed_transform.rule" in proto["arm_seed_derivation"]["nc"]
    assert "第 3 位" in proto["nc_seed_transform"]["rule"]
    for base, expected in proto["nc_seed_transform"]["examples"].items():
        assert osp.nc_base_seed(int(base)) == int(expected), base


def test_nc_properties():
    for base in (921101, 921102, 921103, 100000, 999999):
        a, b = str(base), str(osp.nc_base_seed(base))
        assert len(a) == len(b)
        assert sum(1 for x, y in zip(a, b) if x != y) == 1


# ---------- §2 装置 ----------

def test_pool_and_grammar_frozen():
    assert len(osp.POOL) == 25
    assert (5, 0) in osp.POOL and (3, 2, 1, 0) in osp.POOL and (0,) in osp.POOL
    assert len(osp.GRAMMAR_GENERATABLE) == 254
    assert len(set(osp.GRAMMAR_GENERATABLE)) == 254
    assert all(max(s) >= 1 for s in osp.GRAMMAR_GENERATABLE)


def test_probe_points_frozen():
    assert tuple(osp.PROBE4) == (3, 4, 5, 6)
    assert not set(osp.PROBE4) & set(osp.OBS)


def test_families_frozen():
    assert len(osp.FAMILY_NAMES) == 9
    for i, name in enumerate(osp.FAMILY_NAMES):
        spec = osp.FAMILIES[name]
        assert (spec["t"], spec["u"], spec["v"], spec["w"], spec["y1"]) == \
            (7 + 2 * i, -(14 + 3 * i), 1 + i, -(1 + i), 1)
        assert spec["truth_exponents"] == [4, 3, 2, 1, 0]
        assert len(spec["evidence_points"]) == 6


# ---------- §3 常量 ----------

def test_sampling_constants_frozen():
    assert osp.N_TEMPLATES == 400
    assert osp.REJECT_CAP == 64
    assert tuple(osp.ARMS) == ("osp", "c2")
    assert osp.ARM_OFFSET == {"osp": 0, "c2": 2}
    assert tuple(osp.SEEDS) == (921101, 921102, 921103)
    assert osp.K_SEEDS == 3
    assert osp.BOOT_B == 10000
    assert osp.BOOT_BASE_PINNED == 921101
    assert osp.S1_THRESHOLD == 2


def test_t_crit_closed_form():
    assert abs(osp.T_CRIT_DF2_975 - 4.302652729911275) < 1e-9
    assert abs(osp.T_CRIT_DF2_975 - math.sqrt(2 * 0.95 ** 2 / (1 - 0.95 ** 2))) < 1e-12


def test_budget_frozen():
    assert osp.PLANNED_EVAL_LOOPS == 2400
    assert osp.PLANNED_REPLAY_LOOPS == 800
    assert osp.PLANNED_RECOMPUTE_LOOPS == 4800
    assert osp.BUDGET_CAP == 9000
    total = (osp.PLANNED_EVAL_LOOPS + osp.PLANNED_REPLAY_LOOPS
             + osp.PLANNED_RECOMPUTE_LOOPS)
    assert total == 8000 <= osp.BUDGET_CAP


def test_verdicts_frozen():
    assert tuple(osp.VERDICTS) == (
        "OSP_P0_APPARATUS_FAIL",
        "OSP_P0_REJECTION_GAIN_STABLE_SCOPED",
        "OSP_P0_REJECTION_DIRECTION_STABLE_SIGNIFICANCE_NOT",
        "OSP_P0_REJECTION_NO_STABLE_GAIN",
    )


def test_mandatory_disclosures_frozen():
    assert len(osp.MANDATORY_DISCLOSURES) == 9
    assert all(isinstance(x, str) and x for x in osp.MANDATORY_DISCLOSURES)


# ---------- §4 隔离与生成器 ----------

def test_generator_signature_isolated():
    assert list(inspect.signature(osp.generate).parameters) == ["pool_list", "seed"]


def test_generator_deterministic_and_pool_outside():
    seed = osp.SEEDS[0] * 10 + osp.ARM_OFFSET["osp"]
    a = osp.generate(list(osp.POOL), seed)
    b = osp.generate(list(osp.POOL), seed)
    assert a == b
    assert len(a) == osp.N_TEMPLATES
    assert all(s is None or tuple(s) not in set(osp.POOL) for s in a)


def test_rejection_overflow_branch_with_small_cap():
    original = osp.REJECT_CAP
    try:
        osp.REJECT_CAP = 1
        out = osp.generate(list(osp.POOL), osp.SEEDS[0] * 10)
        assert any(s is None for s in out)
    finally:
        osp.REJECT_CAP = original


# ---------- §5 四关 ----------

def test_gate_g1():
    pts = [tuple(p) for p in osp.FAMILIES[osp.FAMILY_NAMES[0]]["evidence_points"]]
    assert osp.fit((4, 3, 0), pts) is not None
    assert osp.gate_g1((0,), osp.fit((0,), pts)) is False
    assert osp.gate_g1((4, 3, 0), osp.fit((4, 3, 0), pts)) is True


def test_gate_g2_threshold_is_pool_best():
    name = osp.FAMILY_NAMES[0]
    best, best_struct = osp.pool_best(name)
    assert best == 150 and best_struct == (4, 3, 0)
    pts = [tuple(p) for p in osp.FAMILIES[name]["evidence_points"]]
    assert osp.gate_g2(best_struct, osp.fit(best_struct, pts), name) is True


def test_gate_g3_and_h3_semantics():
    name = osp.FAMILY_NAMES[0]
    pts = [tuple(p) for p in osp.FAMILIES[name]["evidence_points"]]
    pool_fit = {s: osp.fit(s, pts) for s in osp.POOL}
    pool_fit = {s: c for s, c in pool_fit.items() if c is not None}
    assert osp.gate_g3((4, 3, 0), pool_fit[(4, 3, 0)], name) is False
    assert osp.gate_h3((4, 3), pool_fit[(4, 3)], name) is False
    coeffs = osp.fit((4, 3, 2, 1), pts)
    assert osp.gate_g3((4, 3, 2, 1), coeffs, name) is True
    assert osp.gate_h3((4, 3, 2, 1), coeffs, name) is True


def test_g4_determinism():
    pts = [tuple(p) for p in osp.FAMILIES[osp.FAMILY_NAMES[0]]["evidence_points"]]
    a = osp.fit((4, 3, 2, 1), pts)
    assert osp.gate_g4((4, 3, 2, 1), a, osp.fit((4, 3, 2, 1), pts)) is True


# ---------- §6 S1/S2、合并披露读数与裁决 ----------

def test_seed_level_s2_semantics():
    ok, mean, sd, lo = osp.seed_level_s2([2, 2, 2])
    assert ok is True and mean == 2.0 and sd == 0.0 and lo == 2.0
    ok2, _m, _s, _l = osp.seed_level_s2([1, 2, -1])
    assert ok2 is False


def test_s2_implies_s1_structurally():
    rng = random.Random(1018)
    for _ in range(300):
        ds = [rng.randint(-4, 8) for _ in range(3)]
        ok, _m, _s, _l = osp.seed_level_s2(ds)
        if ok:
            assert all(d > 0 for d in ds)


def test_pooled_reading_uses_pinned_base():
    recs = [[(4, 3, 2, 1) if i % 7 == 0 else None for i in range(20)] for _ in range(3)]
    a = osp.pooled_reading(recs, recs)
    b = osp.pooled_reading(recs, recs)
    assert a == b
    assert "delta_pooled" in a and "ci_2p5" in a


def test_adjudicate_tree():
    assert osp.adjudicate(False, True, True) == osp.VERDICTS[0]
    assert osp.adjudicate(True, True, False) == osp.VERDICTS[0]
    assert osp.adjudicate(True, True, True) == osp.VERDICTS[1]
    assert osp.adjudicate(True, False, True) == osp.VERDICTS[2]
    assert osp.adjudicate(False, False, True) == osp.VERDICTS[3]


# ---------- §7 硬门冻结值、产物路径与写盘 ----------

def test_hard_gate_frozen_values_match_precheck_v2():
    product = json.loads(PRECHECK_PRODUCT.read_text(encoding="utf-8"))
    fr = product["frozen_range"]
    hg = osp.HARD_GATE_FROZEN
    assert hg["p_s1"] == fr["p_s1"]
    assert hg["p_s2"] == fr["p_s2"]
    assert hg["p_s1_and_s2"] == fr["p_s1_and_s2"]
    assert hg["leaf2"] == fr["leaf_reachability"]["leaf2_s1_and_s2"]
    assert hg["leaf3"] == fr["leaf_reachability"]["leaf3_s1_and_not_s2"]
    assert hg["leaf4"] == fr["leaf_reachability"]["leaf4_not_s1"]
    assert hg["per_seed_delta_mean"] == fr["per_seed_delta"]["mean"]
    assert hg["per_seed_delta_p_gt_0"] == fr["per_seed_delta"]["p_gt_0"]
    anchors = product["apparatus_anchors"]
    assert hg["anchors_pool_best_sse"] == [anchors["per_family"][n]["pool_best_sse"]
                                           for n in osp.FAMILY_NAMES]
    assert hg["anchors_reachable"] == [anchors["per_family"][n]["reachable_count"]
                                       for n in osp.FAMILY_NAMES]
    assert hg["anchors_union"] == anchors["union_reachable_count"] == 17
    assert hg["anchors_union_ratio_pct"] == anchors["union_ratio_pct"]
    assert product["hard_gate"]["verdict"] == "DISCRIMINATION_GATE_PASS"


def test_hard_gate_rule_frozen():
    assert osp.HARD_GATE_RULE_FROZEN is True


def test_product_paths_separated():
    assert osp.PRECHECK_PATH.name == "1018_osp_precheck_run1.json"
    assert osp.FORMAL_PATH.name == "1018_osp_formal.json"
    assert osp.PRECHECK_PATH.name != osp.FORMAL_PATH.name


def test_sealed_writer_used():
    import a_0916_d1_driver as ref
    assert osp._encode is ref._encode
    assert osp._write_exclusive is ref._write_exclusive


def test_resource_gate_binding():
    assert osp.GATE_SCRIPT == GATE_SCRIPT
    assert tuple(osp.GATE_ARGS) == ("--no-gpu",)
    assert osp.GATE_SHA == _sha(GATE_SCRIPT)


def test_stop_and_skip_gate_guards():
    assert callable(osp.stop_present)
    assert callable(osp.run_resource_gate)
    assert callable(osp.precheck_gate)
