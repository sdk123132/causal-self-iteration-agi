"""独立重算：不 import gap_probe，用主线 driver 独立实现五臂三层诊断。

对 gap_probe_s100_run1.json 的 10 个细胞逐项比对 level / pool_has_truth /
chosen_has_truth / applied_true / applied_family，防自驱 bug。
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO))

import a_0916_d1_driver as ref
import a_0967_d7_driver as d7
import a_0970_d8_driver as d8
import a_0872_driver as r

TRUTH_B = (3, 2, 0)
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}


def rank_mdl_indep(skeletons, wf, points, k=3):
    def key(raw):
        S = tuple(raw)
        cw = wf[d8.FEATURES.index(d8._feat(S))]
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        return (-cw, TIER[st], l1, S)
    return tuple(sorted((tuple(S) for S in skeletons), key=key)[:k])


def measure_one(graph, w, kind, task, proposer, arm):
    seed = ref.task_seed(proposer, task["world"], "E3", task["id"])
    ev, _ = ref.interaction_evidence(graph, task, "E3", "adaptive", seed)
    points = [(e.observations["r"], e.expected["m"]) for e in ev]
    if kind == "skel":
        pool = d7.sample_skels_tilted(d7.PROPOSERS[proposer], w, seed, d7.LAMBDA)
        chosen = ref.rank_candidates(pool, w, d7.D7_K)
    else:
        pool = d8.sample_skels_tilted_f(d8.PROPOSERS[proposer], w, seed, d7.LAMBDA)
        if arm == "class-force" and TRUTH_B not in [tuple(S) for S in pool]:
            i = next(j for j, S in enumerate(pool) if tuple(S) != TRUTH_B)
            pool = list(pool); pool[i] = TRUTH_B; pool = tuple(pool)
        chosen = d8.rank_f(pool, w, d8.D8_K) if arm in ("class-lex", "class-force") \
            else rank_mdl_indep(pool, w, points, d8.D8_K)
    state = (graph, w, 0)
    if kind == "skel":
        snap = ref.holdout_snapshot(state)
        trace, built = ref._call_loop(snap["state"][0], ev, chosen, proposer, True, d7.D7_ABSTAIN)
    else:
        snap = d8.holdout_snapshot_f(state)
        trace, built = d8._call_loop_f(snap["state"][0], ev, chosen, proposer, True, d8.D8_ABSTAIN)
    desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
    wins = [j for j, rep in enumerate(trace.validations) if rep.passed]
    applied = tuple(built[wins[0]][0]) if (trace.applied_graph is not None and wins) else None
    pset = {tuple(S) for S in pool}
    cset = {tuple(S) for S in chosen}
    return (
        ref.quality_of(desc, task["truths"]),
        int(TRUTH_B in pset), int(TRUTH_B in cset),
        int(applied == TRUTH_B), int(applied == (2, 1, 0)),
    )


def main():
    src = ROOT / "sidequest" / "results" / "gap_probe_s100_run1.json"
    frozen = json.loads(src.read_text(encoding="utf-8"))
    tasks_a, tasks_b = d7._tasks()
    idx = list(range(*d7.D7_B_HOLDOUT))
    BLOCK = d7.D7_BLOCK

    s0 = (tasks_a[BLOCK[0]]["wrong"], ref.empty_w(), 0)
    st_skel, _ = d7.run_steps(tasks_a, range(*BLOCK), "A", "E3", "PEAKED-A", s0, lam=d7.LAMBDA)
    w_skel = st_skel[1]
    w_align = list(w_skel)
    c = w_align[ref._index((4, 3, 0))]
    w_align[ref._index((4, 3, 0))] = 0
    w_align[ref._index(TRUTH_B)] += c
    w_align = tuple(w_align)

    s0f = (tasks_a[BLOCK[0]]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    st_f, _ = d8.run_steps_f(tasks_a, range(*BLOCK), "A", "E3", "PEAKED-A", s0f, lam=d7.LAMBDA)
    g_f, wf = st_f[0], st_f[1]

    configs = {
        "skel-base": (g_f, ref.empty_w(), "skel"),
        "skel-Baligned": (g_f, w_align, "skel"),
        "class-lex": (g_f, wf, "class"),
        "class-mdl": (g_f, wf, "class"),
        "class-force": (g_f, wf, "class"),
    }

    mismatches = []
    checked = 0
    fields = ("level", "pool_has_truth", "chosen_has_truth", "applied_true", "applied_family")
    for prop in ("PEAKED-A", "UNIFORM"):
        for arm, (g, w, kind) in configs.items():
            name = f"{prop}|{arm}"
            acc = [0, 0, 0, 0, 0]
            for i in idx:
                vals = measure_one(g, w, kind, tasks_b[i], prop, arm)
                for j, v in enumerate(vals):
                    acc[j] += v
            n = len(idx)
            got = {
                "level": Fraction(acc[0], n),
                "pool_has_truth": Fraction(acc[1], n),
                "chosen_has_truth": Fraction(acc[2], n),
                "applied_true": acc[3], "applied_family": acc[4],
            }
            for f in fields:
                checked += 1
                # 统一字符串化比较：level/pool 存 Fraction 字符串，applied 存 int
                g = str(got[f])
                z = str(frozen["cells"][name][f])
                if g != z:
                    mismatches.append({"cell": name, "field": f,
                                       "frozen": z, "recomputed": g})

    out = ROOT / "sidequest" / "results" / "gap_probe_verify.json"
    out.write_text(json.dumps({
        "schema": "sidequest-gap-verify-v1",
        "fields_checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "trust_root": ref.trust_roots(),
    }, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "GAP_VERIFY_WRITTEN", "fields": checked,
                      "mismatch_count": len(mismatches)}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
