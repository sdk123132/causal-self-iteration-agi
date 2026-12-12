"""0342/0343：M7-3 装置契约（非重构族、交叉验证、完整扰动与随机逐条）。"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "logs" / "automation" / "m7_active_intervention.py"

spec = importlib.util.spec_from_file_location("m7_active_intervention", SCRIPT)
driver = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(driver)


@pytest.mark.parametrize("family,expected_edges", [("F1", 5), ("F2", 4)])
def test_families_have_distinct_frozen_skeletons(family, expected_edges):
    for kind in driver.ALL_KINDS:
        graph = driver.graph(family, kind, 2)
        assert len(graph.nodes) == 4
        assert sum(len(node.inputs) for node in graph.nodes) == expected_edges


def test_observational_equivalence_and_counterexample_hold():
    for family in ("F1", "F2"):
        for a in driver.COEFFICIENTS:
            sigs = {kind: driver.observations(family, kind, a) for kind in driver.ALL_KINDS}
            assert sigs["A"] == sigs["B"] == sigs["C"]
            assert sigs["D"] != sigs["A"]


def test_candidate_graphs_match_independent_world_values():
    for family in ("F1", "F2"):
        for a in driver.COEFFICIENTS:
            for kind in driver.WORLD_KINDS:
                candidate = driver.graph(family, kind, a)
                for sample in driver.observations(family, kind, a):
                    root = {name: sample[name] for name in driver.root_observation(family, kind, a, 0.0)}
                    assert driver.predict(candidate, root).values == sample


def test_full_frozen_device_is_green(tmp_path):
    out = tmp_path / "result.json"
    # 2026-12-01 修复：原子进程无 timeout，计算重载时无限等待导致完整回归挂起。
    # 超时按失败处理（pytest.fail），不改装置与判词；见 docs/B-4_独立复审_G4门状态确认_2026-12-01.md §4。
    try:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--out", str(out)],
            check=False, capture_output=True, text=True, cwd=ROOT, timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("m7_active_intervention.py exceeded 300s subprocess timeout")
    assert completed.returncode == 0, completed.stderr
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["verdict"] == "ACTIVE_INTERVENTION_PASS_CORE"
    assert all(result["checks"].values())
    assert len(result["random_records"]) == 1440
    assert result["tamper_matrix"]["cases"] == 240
    assert result["tamper_matrix"]["false_unique_after_tamper"] == 0
    assert len(result["tamper_detail"]) == 240
