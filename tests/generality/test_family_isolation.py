"""M5-190：冻结任务族载体的构造输入与公开导出隔离契约。"""
from __future__ import annotations

import json
from fractions import Fraction

import pytest

from causal_rsi.generality import (
    FamilySpec,
    TaskFamily,
    build_family,
    domain_distance,
)
from causal_rsi.ir import Lit, Op, Var


def _raw_family() -> dict:
    return json.loads(build_family(13).to_json())


def test_task_constructor_and_scalar_views_are_isolated():
    raw = _raw_family()
    task = TaskFamily.from_dict(raw).task("L1")
    raw["tasks"][0]["history"]["observations"]["x"] = 999
    history = task.history_observations
    expected = task.history_expected
    history["x"] = 999
    expected["y"] = 999
    assert task.history_observations == {"x": 1}
    assert task.history_expected == {"y": 3, "z": 6}


def test_task_to_dict_nested_exports_are_isolated():
    task = build_family(13).task("L1")
    before = task.to_json()
    exported = task.to_dict()
    exported["history"]["observations"]["x"] = 999
    exported["counterexample"]["expected"]["y"] = 999
    exported["body"]["args"][1]["value"] = 999
    assert task.to_json() == before
    assert task.history_observations == {"x": 1}
    assert task.counterexample_expected == {"y": 7, "z": 14}
    assert task.solution_body == Op(
        "add", (Op("mul", (Var("x"), Lit(2))), Lit(1))
    )


def test_spec_constructor_snapshots_nested_tasks():
    raw = _raw_family()
    spec = FamilySpec.from_dict(raw)
    before = spec.to_json()
    raw["tasks"][0]["history"]["observations"]["x"] = 999
    raw["tasks"][0]["body"]["args"][1]["value"] = 999
    raw["tasks"].append({"untrusted": True})
    assert spec.to_json() == before


def test_spec_to_dict_nested_exports_are_isolated():
    spec = build_family(13).spec
    before = spec.to_json()
    exported = spec.to_dict()
    exported["tasks"][0]["history"]["observations"]["x"] = 999
    exported["tasks"][0]["counterexample"]["expected"]["y"] = 999
    exported["tasks"][0]["body"]["args"][1]["value"] = 999
    exported["tasks"].clear()
    assert spec.to_json() == before


def test_taskfamily_spec_and_task_views_stay_consistent():
    family = build_family(13)
    before = family.to_json()
    exported_spec = family.spec.to_dict()
    exported_spec["tasks"][0]["history"]["observations"]["x"] = 999
    exported_spec["tasks"][0]["body"]["args"][1]["value"] = 999
    assert family.to_json() == before
    tasks_json = [task.to_json() for task in family.tasks]
    assert json.loads(family.to_json())["tasks"] == [json.loads(item) for item in tasks_json]


def test_json_roundtrip_and_original_input_are_isolated():
    raw = _raw_family()
    family = TaskFamily.from_dict(raw)
    restored = TaskFamily.from_json(family.to_json())
    raw["tasks"][0]["history"]["observations"]["x"] = 999
    assert family.to_json() == restored.to_json()
    assert family.to_json() == build_family(13).to_json()


def test_frozen_family_readings_survive_mutation_attempts():
    family = build_family(13)
    baseline = build_family(13)
    for exported in (family.to_dict(), family.spec.to_dict()):
        exported["tasks"][0]["body"] = {"type": "lit", "value": 999}
        exported["tasks"][0]["history"]["observations"]["x"] = 999
    assert family.to_json() == baseline.to_json()
    assert family.task_ids == baseline.task_ids
    for task_id in family.task_ids:
        assert family.task(task_id).solution_body == baseline.task(task_id).solution_body
    expected_omega = {
        "L1": Fraction(0), "L2": Fraction(0), "L3": Fraction(0),
        "M1": Fraction(2, 5), "M2": Fraction(2, 5), "M3": Fraction(2, 5),
        "H1": Fraction(1), "H2": Fraction(4, 7), "H3": Fraction(1),
    }
    assert {
        task_id: domain_distance(family.task(task_id), family)
        for task_id in family.task_ids
    } == expected_omega


def test_spec_preserves_canonical_tuple_array_compatibility():
    raw = _raw_family()
    raw["tasks"][0]["body"]["args"] = tuple(raw["tasks"][0]["body"]["args"])
    spec = FamilySpec.from_dict(raw)
    before = spec.to_json()
    raw["tasks"][0]["body"]["args"][0]["args"][1]["value"] = 999
    assert spec.to_json() == before
    assert TaskFamily.from_spec(spec).to_json() == before


@pytest.mark.parametrize("surface", ["task", "spec", "family"])
def test_non_json_nested_payload_is_rejected(surface):
    raw = _raw_family()
    raw["tasks"][0]["history"]["observations"]["x"] = object()
    with pytest.raises(TypeError, match="非 JSON"):
        if surface == "task":
            TaskFamily.from_dict(raw)
        elif surface == "spec":
            FamilySpec.from_dict(raw)
        else:
            TaskFamily.from_dict(raw)
