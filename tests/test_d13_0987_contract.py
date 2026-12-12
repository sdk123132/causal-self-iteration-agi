"""D13 契约（0987 C-28 + 0988 C-28a + E1）：先红后绿；零判据执行。

红态判定标准：驱动缺失或任一断言失败。绿态 = 全部通过。
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys_driver = str(ROOT / "logs" / "automation")

import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, sys_driver)

d13 = pytest.importorskip("a_0987_d13_driver")
d12 = pytest.importorskip("a_0984_d12_driver")
d11 = pytest.importorskip("a_0981_d11_driver")
d9 = pytest.importorskip("a_0973_d9_driver")

D12_ART = ROOT / "results" / "0984_d12_run1.json"


# ---------- 区间与块（C-28a N1 / N3） ----------

def test_used_ranges_exact_table():
    assert d13.D13_USED_RANGES == ((0, 1740), (1800, 2124), (2200, 2216), (2400, 6720),
                                   (6800, 7856), (7920, 7968), (8032, 8080), (8144, 8192))


def test_used_ranges_derive_from_d12_artifact():
    art = json.loads(D12_ART.read_text(encoding="utf-8"))
    cfg = art["config"]
    all_used = [tuple(r) for r in cfg["used_ranges"]]
    all_used += [tuple(b) for b in cfg["q_blocks"]]
    all_used += [tuple(b) for arm in cfg["f_blocks"] for b in arm]
    all_used.append(tuple(cfg["s16_block"]))
    merged = []
    for a, b in sorted(all_used):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    assert tuple(merged) == d13.D13_USED_RANGES


def test_unused_gaps_disjoint_from_used():
    gaps = ((7856, 7920), (7968, 8032), (8080, 8144))
    for g in gaps:
        for u in d13.D13_USED_RANGES:
            assert d13.ranges_disjoint(g, u)


def test_arm_blocks_match_d12_and_disjoint():
    art = json.loads(D12_ART.read_text(encoding="utf-8"))
    cfg = art["config"]
    assert d13.D13_R_BLOCKS["R1"] == ((7744, 7808),)
    assert d13.D13_R_BLOCKS["R2"] == ((7616, 7680),)
    assert d13.D13_R_BLOCKS["R3"] == tuple(tuple(b) for b in cfg["f_blocks"][1])
    assert d13.D13_R_BLOCKS["R4"] == ((7744, 7808),)
    assert d13.blocks_disjoint_ok() is True


def test_map_block_table_matches_artifacts():
    art_d12 = json.loads(D12_ART.read_text(encoding="utf-8"))
    cfg12 = art_d12["config"]
    # Q 块来自 D12 冻结值（MAP_BLOCKS 值为区间 1 元组）；R3 已在 test_arm_blocks 中对 F2 核对
    q = [tuple(b) for b in cfg12["q_blocks"]]
    assert (d13.D13_MAP_BLOCKS["Q1"][0], d13.D13_MAP_BLOCKS["Q2"][0], d13.D13_MAP_BLOCKS["Q3"][0]) == tuple(q)
    # D11 N1–N3 与 D9 gen/ctrl 交互块来自各产物 config
    art_d11 = json.loads((ROOT / "results" / "0981_d11_run1.json").read_text(encoding="utf-8"))
    nb = art_d11["config"]["new_blocks"]
    assert [d13.D13_MAP_BLOCKS[k][0] for k in ("N1", "N2", "N3")] == [tuple(b) for b in nb]
    art_d9 = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    gen_blocks = [tuple(row[0]) for row in art_d9["config"]["blocks"]]
    got = [d13.D13_MAP_BLOCKS[k][0] for k in ("gen1", "gen2", "gen3", "gen4")]
    assert got == gen_blocks
    assert d13.D13_MAP_BLOCKS["ctrl"][0] == tuple(art_d9["config"]["control"][0])


# ---------- 判据与判词树 ----------

def test_recover_collapse_criteria():
    ok_stats = {"D": "109/200", "ci": ["101/200", "467/800"]}
    assert d13.recover_ok(ok_stats) is True
    low_stats = {"D": "1/50", "ci": ["-1/800", "33/800"]}
    assert d13.recover_ok(low_stats) is False
    collapsed = {"D": "11/800", "ci": ["-7/400", "9/200"]}
    assert d13.collapse_ok(collapsed) is True
    healthy = {"D": "109/200", "ci": ["101/200", "467/800"]}
    assert d13.collapse_ok(healthy) is False


def test_verdict_tree_exhaustive():
    f = lambda p2, p3, p4, app=True: {"p2_recover": p2, "p3_collapse": p3,
                                      "p4_collapse": p4, "apparatus_ok": app}
    assert d13._verdict_d13(f(True, True, True)) == "D13_先导竞赛成立"
    assert d13._verdict_d13(f(False, True, True)) == "D13_区段兼容成立"
    assert d13._verdict_d13(f(False, False, False)) == "D13_区段兼容成立"
    assert d13._verdict_d13(f(True, False, False)) == "D13_注入无效_机制待考"
    assert d13._verdict_d13(f(True, False, True)) == "D13_混合成因"
    assert d13._verdict_d13(f(True, True, False)) == "D13_混合成因"
    assert d13._verdict_d13(f(True, True, True, app=False)) == "D13_APPARATUS_FAIL"
    assert set(d13.D13_VERDICTS) == {
        "D13_APPARATUS_FAIL", "D13_先导竞赛成立", "D13_区段兼容成立",
        "D13_注入无效_机制待考", "D13_混合成因"}


# ---------- 账本记账（C-28a B1/B2） ----------

def _row(pool, skels, chosen=3, passed=(0,), abstain=False):
    return {"index": 0, "applied": bool(passed), "skeleton": list(skels[0]) if passed else None,
            "pool": pool, "pool_skels": [list(S) for S in skels], "chosen": chosen,
            "abstain": abstain, "passed": list(passed),
            "applied_index": (passed[0] if passed else None)}


def test_a1_vi_d13_valid_mixed_ledger():
    inj = (2, 1, 0)
    recs = {"R1": [_row(1, ((4, 3, 0),), 1) for _ in range(16)]
            + [_row(3, ((4, 3, 0), (2, 1, 0), (1,)), 3) for _ in range(48)],
            "R2": [_row(1, (inj,), 1) for _ in range(16)]
            + [_row(3, ((4, 3, 0), (2, 1, 0), (1,)), 3) for _ in range(48)],
            "R3": [_row(1, (inj,), 1) for _ in range(16)]
            + [_row(3, ((4, 3, 0), (2, 1, 0), (1,)), 3) for _ in range(48)],
            "R4": [_row(3, ((4, 3, 0), (2, 1, 0), (1,)), 3) for _ in range(64)]}
    assert d13.a1_vi_d13(recs, d13.D13_INJECT_SKEL) is True


def test_a1_vi_d13_rejects_pollution():
    inj = (2, 1, 0)
    bad_pool3 = {"R2": [_row(3, ((4, 3, 0), (2, 1, 0), (1,)), 3) for _ in range(16)]}
    assert d13.a1_vi_d13(bad_pool3, d13.D13_INJECT_SKEL) is False
    wrong_skel = {"R2": [_row(1, ((3, 1, 0),), 1) for _ in range(16)]}
    assert d13.a1_vi_d13(wrong_skel, d13.D13_INJECT_SKEL) is False
    normal_as_inj = {"R4": [_row(1, (inj,), 1) for _ in range(64)]}
    assert d13.a1_vi_d13(normal_as_inj, d13.D13_INJECT_SKEL) is False


# ---------- 注入路径与图谱互证（真实装置小样本） ----------

@pytest.fixture(scope="module")
def _apparatus():
    art9 = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    from causal_rsi.ir.graph import CausalIR
    s0 = (CausalIR.from_dict(art9["states"]["s0"]["graph"]),
          tuple(int(x) for x in art9["states"]["s0"]["w"]), 0)
    tasks = d13.gen_tasks("A", 8192, d13.TASK_SEEDS["A"])
    return s0, tasks


def test_injected_run_steps_pool_shape(_apparatus):
    s0, tasks = _apparatus
    st, recs = d13.run_steps_injected(tasks, range(7616, 7620), "A", "E3",
                                      d13.D13_SAME_PROPOSER, s0, (2, 1, 0), 2)
    assert len(recs) == 4
    for r in recs[:2]:
        assert r["pool"] == 1 and r["chosen"] == 1
        assert [tuple(S) for S in r["pool_skels"]] == [(2, 1, 0)]
    for r in recs[2:]:
        assert r["pool"] == 3


def test_compat_map_matches_d12_ledger(_apparatus):
    s0, tasks = _apparatus
    ps = d13.compat_passset(s0[0], tasks[7744])
    names = [d13.W_KEYS[i] for i in ps]
    # D12 账本 7744 行：passed=[0,2]（ranked 序）＝(3,2,0) 与 (4,3,0) 过、(4,1) 不过
    assert (4, 3, 0) in names and (3, 2, 0) in names
    assert (4, 1) not in names and (4, 1, 0) not in names


def test_compat_passset_index_order_is_wkeys_sorted(_apparatus):
    """E2 回归钉：compat_passset 索引必须基于 W_KEYS（sorted 序）；
    逐骨架独立 validate 与 passset 的 IDX 映射逐骨架一致。"""
    s0, tasks = _apparatus
    task = tasks[7744]
    ps = set(d13.compat_passset(s0[0], task))
    for S in d13.W_KEYS:
        j = d13.IDX[S]
        direct = d13.validate(
            s0[0],
            d13.CandidatePatch(f"xo_{j}", "m",
                               d13.expr_from_dict(d13.seal.body(S, d13.seal.integer_coeffs(
                                   S, [(d13.Fraction(e.observations["r"]), d13.Fraction(e.expected["m"]))
                                       for e in task["evidence"]["E3"]])))),
            tuple(d13.ref.Evidence(e.eid, "counterexample", dict(e.observations), dict(e.expected))
                  for e in task["evidence"]["E3"]),
            d13.PROBES, d13.CONFIG).passed
        assert (j in ps) == direct, f"skeleton {S} index-order mismatch"


def test_compat_map_small_block_rates(_apparatus):
    s0, tasks = _apparatus
    masks = []
    for t in tasks[:32]:
        ps = d13.compat_passset(s0[0], t)
        m = 0
        for j in ps:
            m |= 1 << j
        masks.append(m)
    table = d13.block_rate_table(masks, {"A": ((0, 16),), "B": ((16, 32),)})
    assert set(table) == {"A", "B"}
    assert set(table["A"]) == {str(S) for S in d13.SK}
    for name in ("A", "B"):
        for S in d13.SK:
            assert 0 <= Fraction(table[name][str(S)]) <= 1
    # (2,1,0) 位与率表一致：率 = 平均(掩码位)
    bits = [1 if m & (1 << d13.IDX[(2, 1, 0)]) else 0 for m in masks[:16]]
    assert Fraction(sum(bits), 16) == Fraction(table["A"]["(2, 1, 0)"])


# ---------- 冻结字面与预算（E1） ----------

def test_r4_hash_frozen_literal():
    art = json.loads(D12_ART.read_text(encoding="utf-8"))
    assert d13.D13_Q3_HASH == art["hashes"]["Q3"]
    assert d13.D13_HASH_S0 == art["hashes"]["s0"]
    assert d13.D9_ARTIFACT_SHA == "c845e2f975f724b4bd8ef3211eb935c17966a4cf68d1980cb3c04c63700f0509"


def test_budget_e1():
    b = d13.BUDGET_D13
    assert b["interact_steps_injected"] == 192
    assert b["interact_steps_replay"] == 64
    assert b["base_measure"] == 800
    assert b["arms_measured"] == 3
    assert b["holdout_per_arm"] == 800
    assert b["nf_control_tasks"] == 8
    assert b["closed_loops_formal"] == 192 + 64 + 800 * 3 + 800 + 8 == 3464
    assert b["closed_loops_formal_two_runs"] == 6928
    assert b["map_validates"] == 8192 * 23


def test_inject_constants_frozen():
    assert d13.D13_INJECT_LEN == 16
    assert d13.D13_INJECT_SKEL == {"R1": (4, 3, 0), "R2": (2, 1, 0),
                                   "R3": (2, 1, 0), "R4": None}
    assert d13.CRITERIA_D13["recover_threshold"] == "9/20"
    assert d13.CRITERIA_D13["delta"] == Fraction(1, 20)
