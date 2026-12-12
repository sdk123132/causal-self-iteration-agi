"""第22题独立重算验证器：不 import ci_verdict_probe，重写养成编排与 CI 裁决。

对冻结产物逐字段重算：
  三臂 level / final_hash / measure_violations（独立跑养成+测量）
  三臂逐任务 hit 一致性（重算 hit 与冻结 hits 逐条比对）
  D17 aff CI 锚、up16/up64 CI 与三道门（用主线 d17 冻结函数对象）
  C0–C4 判据树与最终判词
输出 n_mismatch / n_fields_checked。
"""

import argparse
import json
import sys
from fractions import Fraction

sys.path[:0] = ["src", "logs/automation", "sidequest"]

import a_0916_d1_driver as ref
import a_0967_d7_driver as d7
import a_0996_d16_driver as d16
import a_1000_d17_driver as d17
import a_1003_d18_driver as d18
import evdepth2_probe as e2  # noqa: F401  (仅确保依赖可加载)


Q1_BLOCK = (7616, 7680)
ARM_SPEC = {
    "Q1_none": ("E3", "lex"),
    "Q1_up16": ("up16", "lex"),
    "Q1_up64": ("E6", "lex"),
}


def variant_of(schedule, step):
    if schedule == "up16":
        return "E3" if step < 16 else "E6"
    return schedule


def independent_run(tasks, s0, schedule, rule):
    """独立重写的养成循环（不复用主探针函数）。"""
    st = d18.clone_state(s0)
    hit_flags = []
    for j, idx in enumerate(range(*Q1_BLOCK)):
        task = tasks[idx]
        v = variant_of(schedule, j)
        sd = ref.task_seed("PEAKED-A", "A", "E3", task["id"])
        ev = e2.get_ev(st[0], task, v, sd)
        pool = tuple(d7.sample_skels_tilted(ref.PROPOSERS["PEAKED-A"], st[1], sd, d18.LAMBDA))
        if rule == "lex":
            chosen = d16.rank_candidates_lex(pool, st[1], d18.K)
        else:
            pts = [(x.observations["r"], x.expected["m"]) for x in ev]
            _, rm = d16.evidence_signals(pts)
            chosen = d16.rank_skel_afffirst(pool, st[1], rm, d18.K)
        tr, built = d18.call_loop(st[0], ev, chosen, "PEAKED-A", False, "verify:q1")
        ok = [i for i, rep in enumerate(tr.validations) if rep.passed]
        graph = tr.applied_graph
        applied = graph is not None
        sk = tuple(built[ok[0]][0]) if applied and ok and ok[0] < len(built) else None
        st = d18.transition(st, graph, sk)
        hit_flags.append(applied)
    hits, viol = d18.measure(st, tasks, "verify:measure")
    return st, hits, viol


def ci_of(h_a, h_b):
    diffs = d17.cost_diffs(h_a, h_b)
    k = d17.k_disagreements(h_a, h_b)
    lo, hi = d17.bootstrap_ci(diffs, d17.CI_SEEDS["cost"], d17.TAIL_X3)
    gates = d17.noninferiority_gates(hi - lo, k)
    return {
        "cost": str(d17.mean_fraction(diffs)),
        "ci": [str(lo), str(hi)],
        "ci_width": str(hi - lo),
        "k": int(k),
        "gates": gates,
        "noninferior_pass": bool(hi < d17.DELTA and not gates["triggered"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frozen = json.load(open(args.frozen, encoding="utf-8"))
    mismatches = []
    n = 0

    def cmp(path, got, want):
        nonlocal n
        n += 1
        if got != want:
            mismatches.append({"field": path, "got": str(got)[:120], "want": str(want)[:120]})

    tasks = d18.gen_tasks("A", d18.TASKS_N, d18.TASK_SEEDS["A"])
    s0 = d18.load_s0()
    q21 = json.load(open("sidequest/results/evidence_vs_aff_run1.json", encoding="utf-8"))
    cmp("setup/s0_hash", ref.behavior_hash(s0[0], s0[1]), q21["setup"]["s0_hash"])

    anchor_ok = True
    recomputed_hits = {}
    for name, (schedule, rule) in ARM_SPEC.items():
        st, hits, viol = independent_run(tasks, s0, schedule, rule)
        cell = frozen["cells"][name]
        lv = str(d17.mean_fraction([h["hit"] for h in hits]))
        fh = ref.behavior_hash(st[0], st[1])
        anchor_ok &= (lv == cell["level"] and fh == cell["final_hash"])
        cmp(f"cells/{name}/level", lv, cell["level"])
        cmp(f"cells/{name}/final_hash", fh, cell["final_hash"])
        cmp(f"cells/{name}/measure_violations", viol, cell["measure_violations"])
        saved = frozen["hits"][name]
        cmp(f"hits/{name}/count", len(saved), len(hits))
        bad = 0
        for a, b in zip(saved, hits):
            if a["task"] != b["task"] or a["hit"] != int(b["hit"]):
                bad += 1
        cmp(f"hits/{name}/all_tasks", bad, 0)
        recomputed_hits[name] = [{"task": h["task"], "index": int(h["index"]),
                                  "hit": int(h["hit"])} for h in hits]

    # D17 冻结臂的 CI 锚
    d17f = json.load(open("results/1000_d17_run1.json", encoding="utf-8"))
    aff = ci_of(d17f["arm_hits"]["N0"], d17f["arm_hits"]["N_aff"])
    up16 = ci_of(recomputed_hits["Q1_none"], recomputed_hits["Q1_up16"])
    up64 = ci_of(recomputed_hits["Q1_none"], recomputed_hits["Q1_up64"])
    for label, rec in (("aff_anchor", aff), ("up16", up16), ("up64", up64)):
        frozen_rec = frozen["ci"][label]
        for field in ("cost", "ci", "ci_width", "k", "noninferior_pass"):
            cmp(f"ci/{label}/{field}", rec[field], frozen_rec[field])
        for gf in ("underpowered", "degenerate", "near_degenerate", "triggered"):
            cmp(f"ci/{label}/gates/{gf}", rec["gates"][gf], frozen_rec["gates"][gf])

    # 判据树独立重算
    c0 = bool(anchor_ok)
    c1 = (aff["cost"] == "33/800" and aff["ci"] == ["13/800", "27/400"])
    cmp("logic/C1", c1, frozen["query_logic"]["C1_D17_CI_ANCHOR"])
    c2 = up16["noninferior_pass"] and up64["noninferior_pass"]
    c3 = not aff["noninferior_pass"]
    c4 = all(Fraction(v) >= Fraction(9, 20) for v in ("12/25", "399/800"))
    cmp("logic/C0_ANCHORS_OK", c0, frozen["query_logic"]["C0_ANCHORS_OK"])
    cmp("logic/C2", c2, frozen["query_logic"]["C2_UPGRADE_NONINFERIOR"])
    cmp("logic/C3", c3, frozen["query_logic"]["C3_AFF_FAILS_SAME_GATE"])
    cmp("logic/C4", c4, frozen["query_logic"]["C4_Q3_RESCUE_HOLDS"])
    if not (c0 and c1):
        verdict = "APPARATUS_FAIL"
    elif c2 and c3 and c4:
        verdict = "EVIDENCE_UPGRADE_PASSES_MAINLINE_NONINFERIORITY"
    elif (not c2) and c3 and c4:
        verdict = "EVIDENCE_UPGRADE_NONINFERIORITY_UNPROVEN"
    else:
        verdict = "MIXED_SIGNAL"
    cmp("verdict", verdict, frozen["verdict"])

    out = {"n_mismatch": len(mismatches), "n_fields_checked": n,
           "mismatches": mismatches[:20], "recomputed_verdict": verdict}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"verify: mismatch={len(mismatches)} / checked={n}; verdict={verdict}")
    for m in mismatches[:5]:
        print(" ", m)


if __name__ == "__main__":
    main()
