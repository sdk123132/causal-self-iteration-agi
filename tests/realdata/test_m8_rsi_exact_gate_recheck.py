"""0789：b 推导与 initial graph-consistent exact h1 的少量契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_rsi_exact_gate_recheck.py"
SPEC = importlib.util.spec_from_file_location("m8_rsi_exact_gate_recheck", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_weak_quadratic_b_uses_float_a_and_literal_int_truncation():
    spec = {"a": 0.025, "c": 3, "hx": 2, "m": 2}
    b_math, b_literal = mod.derive_b(spec)
    # 0.025*2^2 + 3 - 2*2 = -0.9；0768 fixture 实际写入 int(-0.9)=0。
    assert b_math == pytest.approx(-0.9)
    assert b_literal == 0
    # 防止误用 base.truth_y 的 int(a)=0：那会得到 -1，而非本网格的 -0.9。
    assert mod.base.truth_y({**spec, "kind": "quadratic"}, 2) - 4 == -1
    assert b_math != -1


def test_first_real_fixture_detects_without_keyerror_and_keeps_noisy_c1_c2():
    source = mod.load_source()
    source_task = source["tasks"][0]
    spec = mod.source_spec(source_task)
    rows = mod.approx_rows(source_task)
    evidence, evidence_rows, fixture = mod.build_exact_evidence(spec, rows)

    assert fixture["b_literal"] == int(spec["b_math"])
    assert len(evidence) == 3
    h1, c1, c2 = evidence
    assert (h1.eid, h1.role) == ("h1", "history")
    assert h1.expected["y"] == fixture["initial_y_hx"]
    assert h1.expected["y"] == spec["m"] * spec["hx"] + spec["b"]
    assert h1.expected["y"] != source_task["evidence_y"][0]
    assert c1.expected["y"] == source_task["evidence_y"][1]
    assert c2.expected["y"] == source_task["evidence_y"][2]
    assert [row["equal_to_approx_y"] for row in evidence_rows] == [False, True, True]

    s = mod.base._src()
    graph, _, _ = mod.base.make_fixture(spec)
    gaps = s["detect"](graph, evidence)
    assert gaps
    assert all(gap.target == "y" for gap in gaps)

    for kind in ("affine", "quadratic"):
        record = mod.evaluate_candidate(spec, kind, evidence)
        assert record["status"] != "EXCEPTION" or record["exception_type"] != "KeyError"
        if record["status"] == "VALIDATED":
            assert len(record["gates"]) == 4
            assert record["passed"] is all(gate["passed"] for gate in record["gates"])
