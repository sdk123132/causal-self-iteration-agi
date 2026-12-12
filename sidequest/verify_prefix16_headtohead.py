"""第23题独立重算验证器：不 import prefix16_headtohead，独立重写六臂养成/测量与 CI 裁决。"""

import argparse
import json
import sys
from fractions import Fraction

sys.path[:0] = ["src", "logs/automation", "sidequest"]

import a_0916_d1_driver as ref
import a_0967_d7_driver as d7
import a_0996_d16_driver as d16
import a_1000_d17_driver as d17
import a_1008_d20_driver as d20
import evdepth2_probe as e2

ARMS = {
    "Q1_none":   ("Q1", "none", "lex"),
    "Q1_p16aff": ("Q1", "p16aff", "prefix"),
    "Q1_p16ev":  ("Q1", "p16ev", "lex"),
    "Q3_none":   ("Q3", "none", "lex"),
    "Q3_p16aff": ("Q3", "p16aff", "prefix"),
    "Q3_p16ev":  ("Q3", "p16ev", "lex"),
}
GATES = d17.noninferiority_gates


def independent_arm(name):
    block_name, sched, rule = ARMS[name]
    st = d20.clone_state(d20.load_s0())
    tasks = d20.gen_tasks("A", d20.TASKS_N, d20.TASK_SEEDS["A"])
    ev0 = []
    affdiff = 0
    for j, idx in enumerate(range(*d20.BLOCKS[block_name])):
        t = tasks[idx]
        sd = d20.task_seed("PEAKED-A", "A", "E3", t["id"])
        variant = ("E6" if j < d20.PREFIX else "E3") if sched == "p16ev" else "E3"
        ev = e2.get_ev(st[0], t, variant, sd)
        if sched == "p16ev" and j < d20.PREFIX:
            ev0.append(len(ev))
        pool = tuple(d7.sample_skels_tilted(ref.PROPOSERS["PEAKED-A"], st[1], sd, d20.LAMBDA))
        lex = d16.rank_candidates_lex(pool, st[1], d20.K)
        if rule == "prefix" and j < d20.PREFIX:
            pts = [(x.observations["r"], x.expected["m"]) for x in ev]
            chosen = d16.rank_skel_afffirst(pool, st[1], d16.evidence_signals(pts)[1], d20.K)
            if d20.engagement_step(chosen, lex):
                affdiff += 1
        else:
            chosen = lex
        tr, built = d20.call_loop(st[0], ev, chosen, "PEAKED-A", False, "verify:arm")
        passed = [i for i, rep in enumerate(tr.validations) if rep.passed]
        graph = tr.applied_graph
        skel = tuple(built[passed[0]][0]) if graph is not None and passed and passed[0] < len(built) else None
        st = d20.transition(st, graph, skel)
    hits, viol = d20.measure(st, tasks, "verify:measure")
    return {
        "final_hash": ref.behavior_hash(st[0], st[1]),
        "level": str(d20.mean_fraction([h["hit"] for h in hits])),
        "aff_diff": affdiff, "ev_points_first16": ev0, "viol": viol,
        "hits": [{"task": h["task"], "index": int(h["index"]), "hit": int(h["hit"])} for h in hits],
    }


def ci_rec(h_arm, h_base, seed):
    diffs = d20.paired_diffs(h_arm, h_base)
    lo, hi = d20.bootstrap_ci(diffs, seed, d20.TAIL_X2)
    return {"D": str(d20.mean_fraction(diffs)), "ci": [str(lo), str(hi)],
            "excludes_zero": bool(d20.excludes_zero([lo, hi]))}


def cost_rec(h_none, h_arm):
    diffs = d20.paired_diffs(h_none, h_arm)
    lo, hi = d20.bootstrap_ci(diffs, d20.CI_SEEDS["cost"], d20.TAIL_X2)
    dc = sum(1 for a, b in zip(h_none, h_arm) if a["hit"] != b["hit"])
    g = GATES(hi - lo, dc)
    return {"cost": str(d20.mean_fraction(diffs)), "ci": [str(lo), str(hi)],
            "dcount": dc, "gates": g,
            "noninferior": bool(hi < d20.DELTA and not g["triggered"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    f = json.load(open(args.frozen, encoding="utf-8"))
    mm, n = [], 0

    def cmp(path, got, want):
        nonlocal n
        n += 1
        if got != want:
            mm.append({"field": path, "got": str(got)[:100], "want": str(want)[:100]})

    recomputed = {}
    for name in ARMS:
        r = independent_arm(name)
        recomputed[name] = r
        c = f["cells"][name]
        cmp(f"cells/{name}/level", r["level"], c["level"])
        cmp(f"cells/{name}/final_hash", r["final_hash"], c["final_hash"])
        cmp(f"cells/{name}/aff_diff", r["aff_diff"], c["aff_diff"])
        cmp(f"cells/{name}/ev_points_first16", r["ev_points_first16"], c["ev_points_first16"])
        bad = sum(1 for a, b in zip(f["hits"][name], r["hits"])
                  if a["task"] != b["task"] or a["hit"] != b["hit"])
        cmp(f"hits/{name}/count", len(r["hits"]), len(f["hits"][name]))
        cmp(f"hits/{name}/all", bad, 0)

    # CI 锚 + 新臂
    d20f = json.load(open("results/1008_d20_run1.json", encoding="utf-8"))
    sci = d20f["science"]
    d_anchor = ci_rec(d20f["arm_hits"]["Q3_p16"], d20f["arm_hits"]["base"],
                      d20.CI_SEEDS["D_Q3_p16"])
    c_anchor = cost_rec(d20f["arm_hits"]["Q1_none"], d20f["arm_hits"]["Q1_p16"])
    cmp("anchor/D20_D_point", d_anchor["D"], sci["D_Q3_p16"]["point"])
    cmp("anchor/D20_D_ci", d_anchor["ci"], sci["D_Q3_p16"]["ci"])
    cmp("anchor/D20_cost_point", c_anchor["cost"], sci["cost"]["point"])
    cmp("anchor/D20_cost_ci", c_anchor["ci"], sci["cost"]["ci"])
    cmp("anchor/D20_cost_dcount", c_anchor["dcount"], sci["cost"]["dcount"])

    ev_rec = ci_rec(recomputed["Q3_p16ev"]["hits"], d20f["arm_hits"]["base"],
                    d20.CI_SEEDS["D_Q3_p16"])
    ev_cost = cost_rec(recomputed["Q1_none"]["hits"], recomputed["Q1_p16ev"]["hits"])
    for label, got, want in (
        ("ev_rec/D", ev_rec["D"], f["ci"]["ev_rec"]["D"]),
        ("ev_rec/ci", ev_rec["ci"], f["ci"]["ev_rec"]["ci"]),
        ("ev_cost/cost", ev_cost["cost"], f["ci"]["ev_cost"]["cost"]),
        ("ev_cost/ci", ev_cost["ci"], f["ci"]["ev_cost"]["ci"]),
        ("ev_cost/dcount", ev_cost["dcount"], f["ci"]["ev_cost"]["dcount"]),
        ("ev_cost/noninferior", ev_cost["noninferior"], f["ci"]["ev_cost"]["noninferior"]),
    ):
        cmp(label, got, want)

    c2 = Fraction(ev_rec["D"]) >= d20.RECOVER_THRESHOLD and ev_rec["excludes_zero"]
    c3 = ev_cost["noninferior"]
    c4 = all(x == 6 for x in recomputed["Q3_p16ev"]["ev_points_first16"])
    l = f["query_logic"]
    cmp("logic/C2", bool(c2), l["C2_EV_RECOVERS"])
    cmp("logic/C3", bool(c3), l["C3_EV_NONINFERIOR"])
    cmp("logic/C4", bool(c4), l["C4_EV_ENGAGES"])
    out = {"n_mismatch": len(mm), "n_fields_checked": n, "mismatches": mm[:10],
           "recomputed_logic": {"C2": bool(c2), "C3": bool(c3), "C4": bool(c4)}}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"verify: mismatch={len(mm)} / checked={n}")
    for m in mm[:5]:
        print(" ", m)


if __name__ == "__main__":
    main()
