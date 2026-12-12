"""D15 契约（0993 C-30 + 0994 C-30a）：零实验结果执行。

绿态只证明实现与冻结判据一致，不证明任何继承增益存在。
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "logs" / "automation"))

import a_0993_d15_driver as d15  # noqa: E402

CI_B_CONST = 10000


def test_frozen_inputs_and_sealed_drivers():
    assert d15.check_inputs() is True
    assert d15.S0_HASH == "0600253ecb209bb3a696cae97ae4ced2d1d7dd2229a2e1ee2a4cefee447f097c"


def test_budget_exact_27552():
    b = d15.BUDGET_D15
    assert b["precheck"] == {"gen1_train": 192, "gen1_measure": 800, "base": 800,
                             "nf": 8, "total": 1800}
    assert b["formal_per_run"] == {"train": 576, "states_measure": 7200, "base": 800,
                                   "nf": 8, "total": 8584}
    assert b["formal_two_runs"] == 17168
    assert b["independent_full_recompute"] == 8584
    assert b["planned_total_with_recompute"] == 27552
    assert 1800 + 2 * 8584 + 8584 == 27552


def test_bootstrap_indices_main_and_family():
    assert d15.bootstrap_indices() == (250, 9750)
    assert d15.bootstrap_indices(CI_B_CONST, Fraction(1, 80)) == (125, 9875)


def test_gaps_and_block_assertions():
    gaps = d15.compute_gaps(d15.USED_RANGES)
    assert gaps == d15.FROZEN_GAPS
    assert d15.blocks_ok() is True
    # 半开区间：块内索引逐行合法
    for a, b in (d15.B1, d15.B2, d15.B3):
        assert len(range(a, b)) == 64


def test_operators_pure_on_real_s0():
    s0 = d15.load_s0()
    full = d15.inherit_full(s0)
    assert full[1] == tuple(s0[1]) and full[2] == 0
    assert full[0].to_dict() == s0[0].to_dict()
    w0 = d15.inherit_w0(s0)
    assert w0[1] == (0,) * 23 and w0[2] == 0
    assert w0[0].to_dict() == s0[0].to_dict()
    assert sum(w0[1]) == 0
    s0b = d15.inherit_s0(s0)
    assert s0b[1] == tuple(s0[1]) and s0b[2] == s0[2]
    assert s0b[0].to_dict() == s0[0].to_dict()


def test_shadow_start_assertion():
    ref = {"a": 1, "b": {"c": 2}}
    assert d15.shadow_start_ok(ref, ref, (0,) * 23) is True
    assert d15.shadow_start_ok(ref, {"a": 1, "b": {"c": 3}}, (0,) * 23) is False
    assert d15.shadow_start_ok(ref, ref, (0, 1) + (0,) * 21) is False


def test_seed_mapping_and_state_keys():
    assert d15.CI_SEEDS == {"Inh_2": 920201, "Inh_3": 920202,
                            "InhW_2": 920211, "InhW_3": 920212}
    assert d15.CI_SEED_MAIN == 920002
    assert d15.STATE_KEYS == tuple(f"{a}:g{g}" for a in ("H_full", "H_w0", "H_s0")
                                   for g in (1, 2, 3))
    assert len(d15.STATE_KEYS) == 9


def test_pos_neg_flags_strict_boundaries():
    delta = Fraction(1, 20)
    assert d15.pos_flag(delta, (Fraction(1, 100), Fraction(1, 10))) is True
    assert d15.pos_flag(delta - Fraction(1, 800), (Fraction(1, 100), Fraction(1, 10))) is False
    assert d15.pos_flag(delta, (Fraction(-1, 100), Fraction(1, 10))) is False
    assert d15.neg_flag(-delta, (Fraction(-1, 10), Fraction(-1, 100))) is True
    assert d15.neg_flag(-delta + Fraction(1, 800), (Fraction(-1, 10), Fraction(-1, 100))) is False
    assert d15.neg_flag(-delta, (Fraction(-1, 10), Fraction(1, 100))) is False


def test_learning_gate_boundaries():
    nine = Fraction(9, 20)
    assert d15.learning_ok(nine, (Fraction(1, 10), Fraction(1, 2))) is True
    assert d15.learning_ok(nine - Fraction(1, 800), (Fraction(1, 10), Fraction(1, 2))) is False
    assert d15.learning_ok(nine, (Fraction(-1, 100), Fraction(1, 2))) is False


def test_verdict_tree_all_leaves_and_priority():
    assert d15.verdict15(False, True, True, False, False) == "D15_APPARATUS_FAIL"
    assert d15.verdict15(True, True, True, False, False) == "D15_跨代继承增益成立_限定"
    assert d15.verdict15(True, False, False, False, False) == "D15_继承无增益_格级确认"
    assert d15.verdict15(True, True, False, False, False) == "D15_部分继承增益"
    assert d15.verdict15(True, False, True, False, False) == "D15_部分继承增益"
    assert d15.verdict15(True, False, False, True, False) == "D15_负继承检出_限定"
    assert d15.verdict15(True, False, False, False, True) == "D15_负继承检出_限定"
    # 混合：一正一负，非双正 → 负继承检出叶（须并列披露正证据）
    assert d15.verdict15(True, True, False, False, True) == "D15_负继承检出_限定"
    assert d15.verdict15(True, False, True, True, False) == "D15_负继承检出_限定"
    # 双正优先于任何负（不可能同时同代，跨代可）
    assert d15.verdict15(True, True, True, True, False) == "D15_跨代继承增益成立_限定"


def test_identity_exact_fractions():
    inh = Fraction(53, 800)
    inhW = Fraction(19, 800)
    inhG = Fraction(34, 800)
    assert d15.identity_ok(inh, inhW, inhG) is True
    assert d15.identity_ok(inh, inhW, Fraction(35, 800)) is False
    assert inh == inhW + inhG


def test_paired_diffs_alignment_and_range():
    base = [{"task": f"t{i}", "hit": i % 2} for i in range(800)]
    arm = [{"task": h["task"], "hit": 1 - h["hit"]} for h in base]
    diffs = d15.paired_diffs(arm, base)
    assert len(diffs) == 800 and sum(diffs) == 0
    bad = base[:-1]
    try:
        d15.paired_diffs(arm, bad)
        raised = False
    except d15.ApparatusError:
        raised = True
    assert raised


def test_row_fields_and_single_base():
    assert {"index", "step", "status", "applied", "skeleton", "pool_skels", "chosen_skels",
            "passed", "applied_index", "w_210_after", "w_430_after",
            "behavior_hash_after"} <= set(d15.REQUIRED_ROW_FIELDS)
    # 每跑 base 仅测一次：预算表 formal base=800，且九个 D 共用（结构约束）
    assert d15.BUDGET_D15["formal_per_run"]["base"] == 800


def test_frozen_thresholds():
    assert d15.DELTA == Fraction(1, 20)
    assert d15.LEARNING == Fraction(9, 20)
    assert d15.BASE_LEVEL == "133/800"
    assert d15.B1 == (7856, 7920) and d15.B2 == (7968, 8032) and d15.B3 == (8080, 8144)
    assert d15.HOLDOUT == (4864, 5664)
    assert d15.D14_BLOCK == (7616, 7680)


def test_frozen_protocol_config():
    assert d15.LAMBDA == 1 and d15.K == 3 and d15.STEPS == 64
    assert len(d15.W_KEYS) == 23
    assert d15.ARMS == ("H_full", "H_w0", "H_s0")


def test_shadow_wiring_ok_discriminating():
    g_full_g1 = {"nodes": [1]}
    g_full_g2 = {"nodes": [2]}
    g_self = {"nodes": [99]}  # H_w0 自链图，必须被判 False
    s0_graph = {"nodes": [0]}
    s0 = (type("G", (), {"to_dict": staticmethod(lambda: s0_graph)})(), (0,) * 23, 0)
    full_dicts = {"g1": g_full_g1, "g2": g_full_g2}
    full_ws = {"g1": (1,) * 23, "g2": (2,) * 23}

    def mk(graph_dict, w):
        return {"graph_dict": graph_dict, "w": w, "t": 0}

    good = {
        ("H_full", "g1"): mk(s0_graph, (0,) * 23),
        ("H_full", "g2"): mk(g_full_g1, full_ws["g1"]),
        ("H_full", "g3"): mk(g_full_g2, full_ws["g2"]),
        ("H_w0", "g1"): mk(s0_graph, (0,) * 23),
        ("H_w0", "g2"): mk(g_full_g1, (0,) * 23),
        ("H_w0", "g3"): mk(g_full_g2, (0,) * 23),
        ("H_s0", "g1"): mk(s0_graph, (0,) * 23),
        ("H_s0", "g2"): mk(s0_graph, (0,) * 23),
        ("H_s0", "g3"): mk(s0_graph, (0,) * 23),
    }
    assert d15.shadow_wiring_ok(good, full_dicts, full_ws, s0) is True
    # H_w0 gen2 自链图 ≠ H_full 链图 → False（判别用例）
    bad = dict(good)
    bad[("H_w0", "g2")] = mk(g_self, (0,) * 23)
    assert d15.shadow_wiring_ok(bad, full_dicts, full_ws, s0) is False
    # w 未清零 → False
    bad = dict(good)
    bad[("H_w0", "g3")] = mk(g_full_g2, (1,) + (0,) * 22)
    assert d15.shadow_wiring_ok(bad, full_dicts, full_ws, s0) is False
    # H_full gen3 未继承 S_2 的 w → False
    bad = dict(good)
    bad[("H_full", "g3")] = mk(g_full_g2, (0,) * 23)
    assert d15.shadow_wiring_ok(bad, full_dicts, full_ws, s0) is False
    # t 未归零 → False
    bad = dict(good)
    bad[("H_s0", "g2")] = {"graph_dict": s0_graph, "w": (0,) * 23, "t": 64}
    assert d15.shadow_wiring_ok(bad, full_dicts, full_ws, s0) is False


def test_ledger_indices_ok_synthetic():
    ledgers = {f"{a}:{g}": [{"index": i} for i in range(*block)]
               for a in d15.ARMS for g, block in d15.BLOCKS.items()}
    assert d15.ledger_indices_ok(ledgers) is True
    bad = dict(ledgers)
    bad["H_w0:g2"] = ledgers["H_w0:g2"][:-1]
    assert d15.ledger_indices_ok(bad) is False
    bad = dict(ledgers)
    rows = [dict(r) for r in ledgers["H_s0:g3"]]
    rows[0]["index"] = 9999
    bad["H_s0:g3"] = rows
    assert d15.ledger_indices_ok(bad) is False
