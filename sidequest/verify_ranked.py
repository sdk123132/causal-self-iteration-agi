"""独立重算：不 import ranked_probe，用主线 driver 独立实现三档排序 + 命中。

防止自驱 bug 造成假阳性：rank key 逻辑在本文件内联重写（不走 rank_ranked），
measurement 用主线 d8/ref 组件。对 ranked_probe_s100_run1.json 的 cells 逐项比对。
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
STATUS_TIER = {"unique": 0, "family": 1, "inconsistent": 2}
BIG = 10 ** 9


def rank_independent(skeletons, wf, points, mode):
    """独立重写排序键（不调用 ranked_probe.rank_ranked）。"""
    def key(raw):
        S = tuple(raw)
        cw = wf[d8.FEATURES.index(d8._feat(S))]
        if mode == "lex":
            return (-cw, S)
        st, co = r.skeleton_status(points, S)
        tier = STATUS_TIER[st]
        if mode == "cred":
            return (-cw, tier, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        return (-cw, tier, l1, S)
    return tuple(sorted((tuple(S) for S in skeletons), key=key)[:d8.D8_K])


def measure(state, tasks, indices, proposer, mode):
    hits = []
    for idx in indices:
        task = tasks[idx]
        seed = ref.task_seed(proposer, task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        points = [(e.observations["r"], e.expected["m"]) for e in ev]
        pool = d8.sample_skels_tilted_f(d8.PROPOSERS[proposer], state[1], seed, d7.LAMBDA)
        chosen = rank_independent(pool, state[1], points, mode)
        snap = d8.holdout_snapshot_f(state)
        trace, built = d8._call_loop_f(snap["state"][0], ev, chosen, proposer, True, d8.D8_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        wins = [j for j, rep in enumerate(trace.validations) if rep.passed]
        applied = tuple(built[wins[0]][0]) if (trace.applied_graph is not None and wins) else None
        hits.append((ref.quality_of(desc, task["truths"]), applied))
    return hits


def main():
    src = ROOT / "sidequest" / "results" / "ranked_probe_s100_run1.json"
    frozen = json.loads(src.read_text(encoding="utf-8"))
    tasks_a, tasks_b = d7._tasks()
    idx = range(*d7.D7_B_HOLDOUT)

    BLOCK = d7.D7_BLOCK
    s0f = (tasks_a[BLOCK[0]]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    st_f, _ = d8.run_steps_f(tasks_a, range(*BLOCK), "A", "E3", "PEAKED-A", s0f, lam=d7.LAMBDA)
    g_Af, wf = st_f[0], st_f[1]
    base_state = (g_Af, tuple(0 for _ in d8.FEATURES), 0)
    arm_state = (g_Af, wf, 0)

    mismatches = []
    checked = 0
    for prop in ("PEAKED-A", "UNIFORM"):
        specs = [(f"{prop}|base", base_state, "lex")]
        for mode in ("lex", "cred", "mdl"):
            specs.append((f"{prop}|{mode}", arm_state, mode))
        for name, state, mode in specs:
            hits = measure(state, tasks_b, idx, prop, mode)
            lvl = Fraction(sum(h for h, _ in hits), len(hits))
            fz = Fraction(frozen["cells"][name]["level"])
            checked += 1
            if lvl != fz:
                mismatches.append({"cell": name, "frozen": str(fz), "recomputed": str(lvl)})
            if name != f"{prop}|base":
                applied_true = sum(1 for _, a in hits if a == TRUTH_B)
                if applied_true != frozen["cells"][name]["applied_true"]:
                    mismatches.append({"cell": name + ".applied_true",
                                       "frozen": frozen["cells"][name]["applied_true"],
                                       "recomputed": applied_true})

    out = ROOT / "sidequest" / "results" / "ranked_probe_verify.json"
    out.write_text(json.dumps({
        "schema": "sidequest-ranked-verify-v1",
        "cells_checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "trust_root": ref.trust_roots(),
    }, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "RANKED_VERIFY_WRITTEN", "cells": checked,
                      "mismatch_count": len(mismatches)}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
