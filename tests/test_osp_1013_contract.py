"""1013/1015/1016 A-OSP 契约：判别力探针重设计（C-37）。

冻结依据：
- docs/1013 预注册（装置/判据/判词树/预算/停止条件）
- docs/1015 更正预注册（硬门分母与双口径、读数改述、契约阶段冻结口径）
- docs/1016 第二轮复审放行登记（契约阶段必办项 N1/N6/N7）
- 冻结输入 results/1013_osp_frozen_inputs_v4.json（生效版）

红态要求：驱动不存在时本文件必须收集失败（强制 import，不用 importorskip）。
全部为纯函数/常量断言，零闭环，不写 results/。
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
DRIVER = AUTO / "a_1013_osp_driver.py"

_spec = importlib.util.spec_from_file_location("a_1013_osp_driver", DRIVER)
if _spec is None or DRIVER.exists() is False:
    raise ModuleNotFoundError(f"1013 驱动缺失：{DRIVER}")
osp = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("a_1013_osp_driver", osp)
_spec.loader.exec_module(osp)

FROZEN = ROOT / "results" / "1013_osp_frozen_inputs_v4.json"
PRECHECK_PRODUCT = ROOT / "results" / "1013_osp_discrimination_precheck_v4.json"
GATE_SCRIPT = ROOT / "scripts" / "pc_resource_gate.py"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------- §1 冻结输入绑定与零 src 改动 ----------

def test_frozen_inputs_bound():
    assert osp.FROZEN_PATH == FROZEN
    assert osp.FROZEN_SHA == _sha(FROZEN)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert frozen["schema"] == "a_1013_osp_frozen_inputs_v4"


def test_source_sha_matches_disk_zero_src_change():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    for key in ("nn_propose_py", "validate_py", "polyreach_py"):
        rel = {"nn_propose_py": "src/causal_rsi/modify/nn_propose.py",
               "validate_py": "src/causal_rsi/modify/validate.py",
               "polyreach_py": "src/causal_rsi/concepts/polyreach.py"}[key]
        assert frozen["source_sha256"][key] == _sha(ROOT / rel), key


def test_frozen_protocol_n1_n6_n7_present():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    proto = frozen["frozen_protocol"]
    assert "c1_sampling" in proto and "nc_seed_transform" in proto
    assert frozen["fitting_choice"]["tie_break"].startswith("int(round(Fraction))")
    assert "PROBE4" in frozen["gates_semantics_frozen"]["G3_可证伪"]
    assert "预检 v4" in frozen["readouts"]["U_arm"]


# ---------- §2 池、文法、探针点、族集 ----------

def test_pool_and_grammar_frozen():
    assert len(osp.POOL) == 25
    assert (5, 0) in osp.POOL and (3, 2, 1, 0) in osp.POOL and (0,) in osp.POOL
    assert len(osp.GRAMMAR_GENERATABLE) == 254
    assert all(max(s) >= 1 for s in osp.GRAMMAR_GENERATABLE)
    assert len(set(osp.GRAMMAR_GENERATABLE)) == 254


def test_probe_points_frozen():
    assert tuple(osp.PROBE4) == (3, 4, 5, 6)
    assert not set(osp.PROBE4) & set(osp.OBS)


def test_families_frozen():
    assert len(osp.FAMILY_NAMES) == 9
    assert len(osp.FAMILIES) == 9
    for i, name in enumerate(osp.FAMILY_NAMES):
        spec = osp.FAMILIES[name]
        assert (spec["t"], spec["u"], spec["v"], spec["w"], spec["y1"]) == \
            (7 + 2 * i, -(14 + 3 * i), 1 + i, -(1 + i), 1)
        assert spec["truth_exponents"] == [4, 3, 2, 1, 0]
        assert len(spec["evidence_points"]) == 6


# ---------- §3 采样与预算常量 ----------

def test_sampling_constants_frozen():
    assert osp.N_TEMPLATES == 400
    assert osp.REJECT_CAP == 64
    assert tuple(osp.ARMS) == ("osp", "c1", "c2")
    assert osp.ARM_OFFSET == {"osp": 0, "c1": 1, "c2": 2}
    assert tuple(osp.SEEDS) == (921001, 921002)
    assert osp.BOOT_B == 10000


def test_budget_frozen():
    assert osp.PLANNED_EVAL_LOOPS == 2400
    assert osp.PLANNED_RECOMPUTE_LOOPS == 4800
    assert osp.BUDGET_CAP == 9000
    assert osp.PLANNED_EVAL_LOOPS + osp.PLANNED_RECOMPUTE_LOOPS <= osp.BUDGET_CAP


def test_verdicts_frozen():
    assert tuple(osp.VERDICTS) == (
        "OSP_P0_APPARATUS_FAIL",
        "OSP_P0_DISCRIMINATION_SCOPED",
        "OSP_P0_REJECTION_NO_MARGINAL_GAIN",
        "OSP_P0_NO_EFFECTIVE_POOL_OUTSIDE",
    )


# ---------- §4 N1：C1 采样与 NC seed 变换 ----------

def test_nc_seed_transform_matches_frozen():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    examples = frozen["frozen_protocol"]["nc_seed_transform"]["examples"]
    assert examples, "冻结输入须给出 NC 变换示例"
    for base, expected in examples.items():
        assert osp.nc_base_seed(int(base)) == int(expected), base
    for base in (921001, 921002, 100000, 999999):
        a, b = str(base), str(osp.nc_base_seed(base))
        assert len(a) == len(b)
        assert sum(1 for x, y in zip(a, b) if x != y) == 1


def test_c1_sampling_is_pool_uniform():
    import random
    r = random.Random(921001 * 10 + 1)
    draws = [osp.sample_c1(r) for _ in range(200)]
    assert all(d in set(osp.POOL) for d in draws)
    assert len(set(draws)) > 1


# ---------- §5 隔离：生成器只接收 (pool_list, seed) ----------

def test_generator_signature_isolated():
    params = list(inspect.signature(osp.generate).parameters)
    assert params == ["pool_list", "seed"]


def test_generator_uses_only_pool_and_seed():
    out_a = osp.generate(list(osp.POOL), 921001 * 10)
    out_b = osp.generate(list(osp.POOL), 921001 * 10)
    assert out_a == out_b                      # 确定性
    assert len(out_a) == osp.N_TEMPLATES
    assert all(s is None or s not in set(osp.POOL) for s in out_a)


# ---------- §6 拒绝采样溢出分支（小上限红/绿） ----------

def test_rejection_overflow_branch_with_small_cap():
    original = osp.REJECT_CAP
    try:
        osp.REJECT_CAP = 1
        out = osp.generate(list(osp.POOL), 921001 * 10)
        assert any(s is None for s in out)     # propose_failed 分支必须可触发
    finally:
        osp.REJECT_CAP = original


# ---------- §7 四关与 H3 语义 ----------

def test_gate_g1_rejects_out_of_grammar_and_singular():
    pts = [tuple(p) for p in osp.FAMILIES[osp.FAMILY_NAMES[0]]["evidence_points"]]
    assert osp.fit((4, 3, 0), pts) is not None
    assert osp.gate_g1((0,), osp.fit((0,), pts)) is False        # K=0 不在文法
    assert osp.gate_g1((4, 3, 0), osp.fit((4, 3, 0), pts)) is True


def test_gate_g2_threshold_is_pool_best():
    name = osp.FAMILY_NAMES[0]
    pts = [tuple(p) for p in osp.FAMILIES[name]["evidence_points"]]
    best, best_struct = osp.pool_best(name)
    assert best == 150 and best_struct == (4, 3, 0)
    coeffs = osp.fit(best_struct, pts)
    assert osp.gate_g2(best_struct, coeffs, name) is True


def test_gate_g3_and_h3_semantics():
    name = osp.FAMILY_NAMES[0]
    pts = [tuple(p) for p in osp.FAMILIES[name]["evidence_points"]]
    pool_fit = {s: osp.fit(s, pts) for s in osp.POOL}
    pool_fit = {s: c for s, c in pool_fit.items() if c is not None}
    best_struct = (4, 3, 0)
    # 与池最优在 PROBE4 上完全重合 → G3 失败
    assert osp.gate_g3(best_struct, pool_fit[best_struct], name) is False
    # 候选与某个池模板在 PROBE4 上完全重合 → H3 失败（取池模板 (4,3) 自身作反例）
    assert osp.gate_h3((4, 3), pool_fit[(4, 3)], name) is False
    # 九族可达集交集 (4,3,2,1) 在本族应同时通过 G3 与 H3
    coeffs = osp.fit((4, 3, 2, 1), pts)
    assert osp.gate_g3((4, 3, 2, 1), coeffs, name) is True
    assert osp.gate_h3((4, 3, 2, 1), coeffs, name) is True


def test_g4_is_determinism_gate():
    assert callable(osp.gate_g4)
    pts = [tuple(p) for p in osp.FAMILIES[osp.FAMILY_NAMES[0]]["evidence_points"]]
    a = osp.fit((4, 3, 2, 1), pts)
    b = osp.fit((4, 3, 2, 1), pts)
    assert osp.gate_g4((4, 3, 2, 1), a, b) is True


# ---------- §8 读数与硬门冻结值 ----------

def test_readout_u_arm_definition():
    assert callable(osp.u_arm)
    assert osp.REACHABLE_UNION_COUNT == 17


def test_hard_gate_frozen_values_match_precheck():
    product = json.loads(PRECHECK_PRODUCT.read_text(encoding="utf-8"))
    assert osp.HARD_GATE_FROZEN["union_count"] == product["union_reachable_count"] == 17
    assert osp.HARD_GATE_FROZEN["union_ratio_pct"] == product["union_reachable_ratio_pct"]
    assert osp.HARD_GATE_FROZEN["p_d2"] == product["bootstrap_d2"]["p_d2_holds"]
    assert osp.HARD_GATE_FROZEN["per_family_below_band"] == product["band_eval"]["per_family_below_band"]
    assert product["hard_gate"]["verdict"] == "DISCRIMINATION_GATE_PASS"


def test_hard_gate_rule_frozen_from_v3():
    # docs/1016 §2：规则自 v3 冻结，实现阶段 FAIL 只许停机或如实落判
    assert osp.HARD_GATE_RULE_FROZEN is True


# ---------- §9 产物路径、资源门与写盘口径 ----------

def test_product_paths_separated():
    assert osp.PRECHECK_PATH.name == "1013_osp_precheck_run1.json"
    assert set(osp.RUN_PATHS) == {"run1", "run2"}
    names = {osp.PRECHECK_PATH.name} | {p for p in osp.RUN_PATHS.values()}
    assert len(names) == 3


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
