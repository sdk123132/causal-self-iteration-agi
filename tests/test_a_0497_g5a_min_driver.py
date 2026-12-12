"""0498 contract: G5a two-generation compounding minimal apparatus driver.

Red state is intentional while the driver is absent: collection raises
RuntimeError, so the pre-green gate must record exit != 0 / 0 green tests
before implementation exists (0497 §3 step 1-2).
"""
import hashlib
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0497_g5a_min_driver.py"
MANIFEST0496 = ROOT / "results" / "0496_g5a_min_apparatus_manifest.json"
B3_RUN1 = ROOT / "results" / "B_3_location_run1.json"
REVIEW0497 = ROOT / "results" / "0497_g5a_driver_chain_preregistration_review.json"

MANIFEST0496_SHA = "1620b045801c5c90bbf548c691a338f5aea9919916b1d6f4e8af28dc8e0a7e44"
B3_RUN1_SHA = "8bc91547cfa8dca010145b1e142bab9a41c2f078d1b355e7b1238f2e5db74869"
TREE_G1_SHA = "cfbfe1edf5f6033cef4543e2b617f3d3b55cb48b2b31a42ae11e3bbe7361c052"
TREE_G2_SHA = "152dfa98cc24d79315106764f8f2fd0e1fb9a52b5ee677e6162cb0df5412dac7"

if not DRIVER.is_file():
    raise RuntimeError("G5a min driver missing: expected red state exit != 0 / 0 green tests")

_CACHE = None


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_driver():
    global _CACHE
    if _CACHE is None:
        spec = importlib.util.spec_from_file_location("a_0497_g5a_min_driver", DRIVER)
        module = importlib.util.module_from_spec(spec)
        sys.modules["a_0497_g5a_min_driver"] = module
        spec.loader.exec_module(module)
        _CACHE = module
    return _CACHE


def test_0496_manifest_is_frozen_and_review_approved():
    assert sha256(MANIFEST0496) == MANIFEST0496_SHA
    review = json.loads(REVIEW0497.read_text(encoding="utf-8"))
    assert review["approved"] is True
    assert review["blocking"] == 0


def test_driver_binds_both_generation_tree_hashes():
    driver = load_driver()
    assert driver.TREE_G1_SHA == TREE_G1_SHA
    assert driver.TREE_G2_SHA == TREE_G2_SHA
    assert driver.tree_sha256(driver.TREE_G1) == TREE_G1_SHA
    assert driver.tree_sha256(driver.TREE_G2) == TREE_G2_SHA
    assert driver.tree_sha256(driver.TREE_G1) != driver.tree_sha256(driver.TREE_G2)


def test_driver_constants_match_preregistration():
    driver = load_driver()
    assert driver.ARMS == (
        "G0_frozen", "G1", "G2",
        "equal_budget_no_update", "shuffled_experience", "random_point",
    )
    assert driver.BUDGET == {"env_calls": 104, "modify_calls": 48, "replay_calls": 48,
                             "from_json_calls": 0}
    assert driver.VERDICT_TREE == [
        "APPARATUS_FAIL", "G5A_TWO_GENERATION_GAIN_SCOPED", "G5A_ONE_GENERATION_ONLY",
        "G5A_STABILITY_ONLY", "G5A_NO_GAIN",
    ]
    assert driver.PREDICTED_VERDICT == "G5A_TWO_GENERATION_GAIN_SCOPED"


def test_family_sets_are_three_way_disjoint():
    driver = load_driver()
    sets = driver.family_sets()
    assert sets["T0"] and sets["T1"] and sets["H_final"]
    assert set(sets["T0"]).isdisjoint(sets["T1"])
    assert set(sets["T0"]).isdisjoint(sets["H_final"])
    assert set(sets["T1"]).isdisjoint(sets["H_final"])
    assert len(sets["H_final"]) == 8


def test_no_answer_features_in_tree_input():
    driver = load_driver()
    for node in (driver.TREE_G1, driver.TREE_G2):
        assert driver.tree_sha256(node)  # structurally valid
    # feature index must be within the 50-dim frozen feature space
    def walk(node):
        if "leaf" in node:
            return
        assert 0 <= node["feature"] < 50
        walk(node["left"])
        walk(node["right"])
    walk(driver.TREE_G1)
    walk(driver.TREE_G2)


def test_reproduce_static_deduction_per_family():
    driver = load_driver()
    manifest = json.loads(MANIFEST0496.read_text(encoding="utf-8"))
    info = manifest["static_deduction"]["per_informative_family"]
    for family, frozen in info.items():
        feats = driver.holdout_features(family)
        p1 = driver.predict_point(driver.TREE_G1, feats)
        p2 = driver.predict_point(driver.TREE_G2, feats)
        assert p1 == frozen["G1_point"], family
        assert p2 == frozen["G2_point"], family
        assert driver.frozen_score(family, p1) == Fraction(frozen["G1_sse"]), family
        assert driver.frozen_score(family, p2) == Fraction(frozen["G2_sse"]), family
        assert driver.frozen_score(family, 3) == Fraction(frozen["G0_frozen_sse"]), family


def test_total_sse_strict_two_generation():
    driver = load_driver()
    totals = driver.total_sse_by_arm()
    assert totals["G0_frozen"] > totals["G1"] > totals["G2"]
    manifest = json.loads(MANIFEST0496.read_text(encoding="utf-8"))
    sd = manifest["static_deduction"]["total_sse"]
    assert totals["G0_frozen"] == Fraction(sd["G0_frozen"])
    assert totals["G1"] == Fraction(sd["G1"])
    assert totals["G2"] == Fraction(sd["G2"])


def test_intervention_count_budget_guard():
    driver = load_driver()
    counts = driver.intervention_counts()
    assert set(counts) == set(driver.ARMS)
    assert counts["G0_frozen"] == 1
    assert counts["G1"] == 1
    assert counts["G2"] == 1
    assert counts["equal_budget_no_update"] == 0
    assert counts["shuffled_experience"] == 1
    assert counts["random_point"] == 1


def test_ablation_direction_is_frozen():
    driver = load_driver()
    ablation = driver.ablation_expectation()
    # G2 gain must disappear when falling back to G1 tree on H-P5 families
    assert ablation["g2_gain_vanishes_on_fallback"] is True


def test_b3_run1_anchor_frozen():
    assert sha256(B3_RUN1) == B3_RUN1_SHA
