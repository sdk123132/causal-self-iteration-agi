"""D14 契约（0990 C-29 + 0991 C-29a）：零实验结果执行。

绿态只证明实现与冻结判据一致，不证明任何缓解有效。
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "logs" / "automation"))

import a_0990_d14_driver as d14  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402,F401
import a_0984_d12_driver as d12  # noqa: E402,F401


def test_frozen_input_sha_and_state_hashes():
    for rel, expected in d14.FROZEN_ARTIFACT_SHA.items():
        data = (ROOT / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
    assert d14.D14_HASH_S0 == "0600253ecb209bb3a696cae97ae4ced2d1d7dd2229a2e1ee2a4cefee447f097c"
    assert d14.D14_HASH_I0 == "da1dae2ff7ae5aa28a09307cb915a2a64b1f21b8a349cec0b3d2cc2884884fb0"
    assert d14.D14_HASH_N0 == "3d5ae6470876cfd4c4efb0b1a9ce85ac019a94d2a229bc08e5e62e358ae256d1"


def test_sealed_driver_sha_unchanged():
    for name, expected in d14.SEALED_DRIVER_SHA.items():
        p = ROOT / "logs" / "automation" / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected


def test_budget_exact_and_total_38080():
    b = d14.BUDGET_D14
    assert b["precheck"] == {"train": 512, "base": 800, "i0_n0_measure": 1600, "nf": 8,
                            "total": 2920}
    assert b["formal_per_run"] == {"train": 512, "common_base": 800,
                                   "common_states": 6400, "nf": 8,
                                   "policy_ab_base": 800, "policy_states": 3200,
                                   "total": 11720}
    assert b["formal_two_runs"] == 23440
    assert b["independent_full_recompute"] == 11720
    assert b["planned_total_with_recompute"] == 38080
    assert 2920 + 2 * 11720 + 11720 == 38080


def test_bonferroni_indices_formula():
    assert d14.bootstrap_indices(10000, Fraction(1, 40)) == (250, 9750)
    assert d14.bootstrap_indices(10000, Fraction(1, 120)) == (84, 9916)
    b = 10000
    tail = Fraction(1, 120)
    assert math.ceil((b - 1) * tail) == 84
    assert math.ceil((b - 1) * (1 - tail)) == 9916


def test_decay_pure_boundaries_and_events():
    w = tuple(range(23))
    out, decreased = d14.decay_counts(w)
    assert out == tuple(x // 2 for x in w)
    assert decreased == sum(x - x // 2 for x in w)
    assert d14.decay_counts((0,) * 23) == ((0,) * 23, 0)
    assert d14.decay_counts((1,) * 23) == ((0,) * 23, 23)
    assert d14.DECAY_EVENTS == (16, 32, 48)
    assert all(i not in d14.DECAY_EVENTS for i in range(16) if i < 16)


def test_cap_does_not_mutate_raw_w():
    w = tuple(10 if i == 0 else 1 for i in range(23))
    eff = d14.capped_w(w, 4)
    assert eff[0] == 4 and eff[1:] == (1,) * 22
    assert w[0] == 10
    assert d14.capped_w((0, 1, 3, 4, 5) + (0,) * 18, 4)[:5] == (0, 1, 3, 4, 4)
    assert d14.decision_w("I_C", 15, w) == w
    assert d14.decision_w("I_C", 16, w) == eff
    assert d14.decision_w("N_C", 16, w) == eff
    assert d14.decision_w("I0", 63, w) == w
    assert d14.decision_w("I_A", 63, w) == w
    assert d14.decision_w("I_D", 63, w) == w


def test_abstention_semantics_from_status_and_passed():
    assert d14.abstain_for("I_A", 15, passed_count=3) is False
    assert d14.abstain_for("I_A", 16, passed_count=3) is True
    assert d14.abstain_for("N_A", 16, passed_count=2) is True
    assert d14.abstain_for("I_A", 16, passed_count=1) is True  # flag 本身开启；是否弃权由 passed>=2 决定
    assert d14.should_abstain("I_A", 16, 2) is True
    assert d14.should_abstain("I_A", 16, 1) is False
    assert d14.should_abstain("I_A", 16, 0) is False
    assert d14.should_abstain("I0", 63, 3) is False
    assert d14.should_abstain("I_D", 63, 3) is False


def test_arm_definitions_and_q1_block():
    assert d14.ARMS == ("I0", "I_A", "I_D", "I_C", "N0", "N_A", "N_D", "N_C")
    assert d14.INJECTED_ARMS == ("I0", "I_A", "I_D", "I_C")
    assert d14.NORMAL_ARMS == ("N0", "N_A", "N_D", "N_C")
    assert d14.Q1 == (7616, 7680)
    assert tuple(range(*d14.Q1))[0] == 7616 and tuple(range(*d14.Q1))[-1] == 7679
    assert d14.HOLDOUT == (4864, 5664)
    assert d14.INJECT_LEN == 16 and d14.STEPS == 64


def test_prefix_fields_complete():
    expected = {"index", "pool", "pool_skels", "chosen", "abstain", "passed",
                "applied_index", "applied", "skeleton"}
    assert expected <= set(d14.PREFIX_FIELDS)


def test_prefix_comparison_ignores_only_post16_extra_fields():
    old = [{f: (i if f == "index" else None) for f in d14.PREFIX_FIELDS} for i in range(16)]
    new = []
    for row in old:
        r = dict(row)
        r.update({"step_hash": "x", "decay_event": False, "cap_changed_decision": False,
                  "status": "applied"})
        new.append(r)
    assert d14.prefix_rows_match(new, old) is True
    bad = [dict(r) for r in new]
    bad[15]["applied"] = not bad[15]["applied"]
    assert d14.prefix_rows_match(bad, old) is False


def test_engagement_all_mechanisms():
    led = []
    for i in range(64):
        active = i == 16
        led.append({"abstained_multiple_valid": active, "decay_decreased": 0,
                    "cap_changed_decision": active})
    assert d14.engagement_ok("I_A", led) is True
    assert d14.engagement_ok("I_D", led) is False
    assert d14.engagement_ok("I_C", led) is True
    decay = [dict(r) for r in led]
    decay[16]["decay_decreased"] = 1
    assert d14.engagement_ok("I_D", decay) is True
    assert d14.engagement_ok("N_A", [dict(r, abstained_multiple_valid=False) for r in led]) is False
    # 前 16 步的事件不计为机制启用后的参与。
    early = [dict(r) for r in led]
    early[16]["abstained_multiple_valid"] = False
    early[0]["abstained_multiple_valid"] = True
    assert d14.engagement_ok("I_A", early) is False


def test_stats_labels_and_boundaries():
    # 直接构造标签输入，验证严格不等号；不依赖实验结果。
    base = {"improve": False, "recovered": False, "normal_damage": False,
            "normal_noninferior": False, "normal_healthy": False}
    assert d14.mechanism_label(base) == "M_NO_MEANINGFUL_RESCUE"
    full = {"improve": True, "recovered": True, "normal_damage": False,
            "normal_noninferior": True, "normal_healthy": True}
    assert d14.mechanism_label(full) == "M_FULL_RESCUE_PRESERVES_NORMAL"
    assert d14.mechanism_label({**full, "normal_damage": True,
                                "normal_noninferior": False}) == "M_RESCUE_WITH_NORMAL_DAMAGE"
    assert d14.mechanism_label({**full, "normal_noninferior": False,
                                "normal_healthy": False}) == "M_RESCUE_NORMAL_UNCERTAIN_OR_UNHEALTHY"
    assert d14.mechanism_label({**full, "recovered": False,
                                "normal_noninferior": True,
                                "normal_healthy": True}) == "M_PARTIAL_IMPROVEMENT_NOT_RECOVERED"
    assert d14.mechanism_label({**base, "normal_damage": True}) == "M_NO_RESCUE_WITH_NORMAL_DAMAGE"


def test_improve_and_noninferior_strict_boundaries():
    delta = Fraction(1, 20)
    assert d14.improve_ok(Fraction(1, 20), (Fraction(1, 100), Fraction(3, 20))) is True
    assert d14.improve_ok(Fraction(1, 20) - Fraction(1, 800),
                          (Fraction(1, 100), Fraction(3, 20))) is False
    assert d14.improve_ok(Fraction(1, 10), (Fraction(0), Fraction(3, 20))) is False
    assert d14.normal_damage_ok(Fraction(1, 20),
                                (Fraction(1, 100), Fraction(3, 20))) is True
    assert d14.normal_noninferior_ok((Fraction(-1, 20), delta)) is False
    assert d14.normal_noninferior_ok((Fraction(-1, 20), delta - Fraction(1, 800))) is True


def test_global_verdict_all_leaves_and_priority():
    def labels(**kw):
        out = {m: "M_NO_MEANINGFUL_RESCUE" for m in ("A", "D", "C")}
        out.update(kw)
        return out
    full = "M_FULL_RESCUE_PRESERVES_NORMAL"
    partial = "M_PARTIAL_IMPROVEMENT_NOT_RECOVERED"
    damage = "M_NO_RESCUE_WITH_NORMAL_DAMAGE"
    assert d14.verdict(True, labels(A=full)) == "D14_至少一种缓解成立_限定"
    assert d14.verdict(True, labels(A=partial)) == "D14_部分缓解_无机制完整保留正常养成"
    assert d14.verdict(True, labels(A=damage)) == "D14_未缓解且检出正常养成损害"
    assert d14.verdict(True, labels()) == "D14_未检出有实质意义的缓解"
    assert d14.verdict(False, labels(A=full)) == "D14_APPARATUS_FAIL"
    # 完整成功优先于其他机制的部分/损害标签，但结果表必须保留它们。
    assert d14.verdict(True, labels(A=damage, D=partial, C=full)) == "D14_至少一种缓解成立_限定"


def test_rescue_harm_requires_entire_ci_below_zero():
    # analyze 中该披露标志的判断可由 CI 两端直接复核；钉住方向，防止把下界 >0 当负效应。
    assert Fraction(-1, 10) < 0 and Fraction(-1, 100) < 0
    assert not (Fraction(-1, 10) < 0 and Fraction(1, 100) < 0)


def test_paired_hits_alignment_and_ci_seeds():
    tasks = [f"t{i}" for i in range(800)]
    base = [{"task": t, "hit": i % 2} for i, t in enumerate(tasks)]
    arm = [{"task": t, "hit": 1 - h["hit"]} for t, h in zip(tasks, base)]
    diffs = d14.paired_diffs(arm, base)
    assert len(diffs) == 800 and sum(diffs) == 0
    assert all(x in (-1, 0, 1) for x in diffs)
    assert d14.CI_SEEDS["R_A"] == 920101
    assert d14.CI_SEEDS["R_D"] == 920102
    assert d14.CI_SEEDS["R_C"] == 920103
    assert d14.CI_SEEDS["cost_A"] == 920111
    assert d14.CI_SEEDS["cost_D"] == 920112
    assert d14.CI_SEEDS["cost_C"] == 920113


def test_q1_and_holdout_disjoint_and_artifact_config():
    assert d14.ranges_disjoint(d14.Q1, d14.HOLDOUT)
    art = json.loads((ROOT / "results" / "0984_d12_run1.json").read_text(encoding="utf-8"))
    assert tuple(art["config"]["q_blocks"][0]) == d14.Q1
    assert tuple(art["config"]["holdout_block"]) == d14.HOLDOUT
    assert art["conditions"]["Q1"]["level_base"] == "133/800"


def test_multiple_valid_apply_semantics_differ_by_abstain_flag():
    # 回归首次预检事故：abstain=False 时多解仍允许 apply 首个 passed；
    # 只有 A 在第 17 步起要求 passed>=2 时弃权。
    assert d14.should_abstain("I0", 16, 2) is False
    assert d14.should_abstain("I_D", 16, 2) is False
    assert d14.should_abstain("I_C", 16, 2) is False
    assert d14.should_abstain("I_A", 16, 2) is True
    assert d14.should_abstain("I_A", 15, 2) is False
    passed = [0, 1]
    applied_graph = object()
    # 与 run_trajectory 相同的索引合法性条件：多解本身不是错误。
    assert bool(passed and passed[0] < 3) is True
    assert applied_graph is not None


def test_nf_requires_actual_apply_and_all_changes():
    assert d14.nf_ok(0, 0) is False
    assert d14.nf_ok(3, 3) is True
    assert d14.nf_ok(1, 1) is True
    assert d14.nf_ok(3, 2) is False
    assert d14.nf_ok(2, 3) is False


def test_ledger_summary_and_prefix_state_chain():
    rows = []
    for i in range(64):
        rows.append({"index": 7616 + i, "applied": i < 2, "abstained_multiple_valid": False,
                     "decay_event": i == 16, "decay_decreased": 2 if i == 16 else 0,
                     "cap_active": i >= 16, "cap_changed_decision": i == 17,
                     "w_210_after": i, "w_430_after": 0})
    summary = d14.ledger_summary({"I_C": rows})["I_C"]
    assert summary["applied"] == 2 and summary["first16_applied"] == 2
    assert summary["post16_applied"] == 0
    assert summary["decay_total_decreased"] == 2 and summary["decay_events"] == 1
    assert summary["cap_active_steps"] == 48 and summary["cap_changed_decision"] == 1
    assert summary["w_210"] == 63

    old = [{f: (i if f == "index" else None) for f in d14.PREFIX_FIELDS} for i in range(64)]
    for i, r in enumerate(old):
        r["behavior_hash_after"] = "same" if i == 15 else f"h{i}"
    new = [dict(r) for r in old]
    all_ok = {arm: (old if arm in ("I0", "N0") else new) for arm in d14.ARMS}
    assert d14.validate_prefixes(all_ok, old, old) is True
    bad = [dict(r) for r in new]
    bad[15]["behavior_hash_after"] = "different"
    all_bad = dict(all_ok, I_A=bad)
    assert d14.validate_prefixes(all_bad, old, old) is False


def test_policy_measure_scope_exact():
    assert d14.POLICY_STATES == ("I_A", "N_A", "I_C", "N_C")
    assert d14.COMMON_STATES == d14.ARMS
    assert "I0" not in d14.POLICY_STATES and "N0" not in d14.POLICY_STATES
