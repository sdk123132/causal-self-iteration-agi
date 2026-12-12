"""独立重算 evidence_depth_probe 的全部 20 格：不 import evidence_depth_probe。

重写证据截断/排序/注入/养成/测量；逐格比对 level（+非 base 格的 state_hash）。
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}


def trunc_ev(task, variant):
    if variant == "E3sub2":
        return task["evidence"]["E3"][:2]
    if variant == "E3sub1":
        return task["evidence"]["E3"][:1]
    raise ValueError(variant)


def get_ev(graph, task, variant, seed):
    if variant in ("E3", "E6"):
        ev, _ = ref.interaction_evidence(graph, task, variant, "adaptive", seed)
        return ev
    ev = trunc_ev(task, variant)
    return tuple(ref.Evidence(e.eid, "counterexample", dict(e.observations), dict(e.expected))
                 for e in ev)


def rankmap_of(points):
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    return {S: i for i, S in enumerate(order)}


def run_arm(tasks, r2idx, s0, variant, rule, inj_skel, N):
    state = s0
    for step, idx in enumerate(r2idx[:64]):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        if step < N:
            chosen = d7.rank_candidates((inj_skel,), state[1], d13.D13_K)
        else:
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            if rule == "lex":
                chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            else:
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                rm = rankmap_of(points)
                def key(raw, rm=rm, w=state[1]):
                    S = tuple(raw)
                    if rule == "aff":
                        return (-w[ref._index(S)], rm[S], S)
                    return (rm[S], -w[ref._index(S)], S)
                chosen = tuple(sorted((tuple(S) for S in pool), key=key)[:d13.D13_K])
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
    return state


def measure(state, tasks, variant):
    hits = []
    for idx in range(*d13.D13_HOLDOUT):
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stored = json.loads((ROOT / args.result).read_text(encoding="utf-8"))
    tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == stored["setup"]["s0_hash"], "s0 hash mismatch"
    r2idx = list(d13.arm_indices()["R2"])

    mismatches = []
    checked = 0
    for variant in stored["setup"]["variants"]:
        for arm in stored["setup"]["arms"]:
            key = f"{variant}-{arm}"
            row = stored["cells"][key]
            if arm == "base":
                lv = measure(s0, tasks, variant)
                checked += 1
                if str(lv) != str(row["level"]):
                    mismatches.append({"cell": key, "field": "level",
                                       "stored": row["level"], "recomputed": lv})
            else:
                if arm == "rescue16":
                    st = run_arm(tasks, r2idx, s0, variant, "lex", TRUTH, 16)
                elif arm == "none16":
                    st = run_arm(tasks, r2idx, s0, variant, "lex", BAD, 16)
                else:
                    st = run_arm(tasks, r2idx, s0, variant, arm[:-2], BAD, 16)
                lv = measure(st, tasks, variant)
                h = ref.behavior_hash(st[0], st[1])
                for f, got in (("level", lv), ("state_hash", h)):
                    checked += 1
                    if str(got) != str(row[f]):
                        mismatches.append({"cell": key, "field": f,
                                           "stored": str(row[f]), "recomputed": str(got)})

    out = {
        "schema": "sidequest-evdepth-verify-v1",
        "note": "独立重算（不 import evidence_depth_probe）；20 格 level + state_hash。",
        "result_file": args.result,
        "fields_checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VERIFY", "fields=", checked, "mismatch=", len(mismatches), flush=True)
    for m in mismatches[:20]:
        print(" ", m, flush=True)
    print("WRITTEN", args.out, flush=True)


if __name__ == "__main__":
    main()
