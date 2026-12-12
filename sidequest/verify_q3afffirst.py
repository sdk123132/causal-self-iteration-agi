"""独立重算 q3_afffirst_probe 的两个新臂：不 import q3_afffirst_probe。

独立重写 afffirst/aff 排序、Q3 养成与留出测量（复用封存驱动）。
锚点五臂不重算——run1 中它们逐字复现阶段六冻结值即为验证。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0984_d12_driver as d12  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH_A = (4, 3, 0)
BAD = (2, 1, 0)
Q3 = range(7744, 7808)
HOLDOUT = range(4864, 5664)
LAM = d7.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}


def evidence_signals(points):
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    return {S: i for i, S in enumerate(order)}


def rank_by_rule(pool, w, rule, rankmap):
    def key(raw):
        S = tuple(raw)
        if rule == "skel-afffirst":
            return (rankmap[S], -w[ref._index(S)], S)
        if rule == "skel-aff":
            return (-w[ref._index(S)], rankmap[S], S)
        raise ValueError(rule)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d7.D7_K])


def train(arm, tasks, s0):
    apply_skel = []
    state = s0
    for idx in Q3:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        points = [(e.observations["r"], e.expected["m"]) for e in ev]
        rankmap = evidence_signals(points)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
        chosen = rank_by_rule(pool, state[1], arm, rankmap)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d7.D7_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        if skel is not None:
            apply_skel.append(skel)
    return state, apply_skel


def measure(state, tasks):
    hits = []
    pool_hits = 0
    for idx in HOLDOUT:
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = ref.rank_candidates(pool, state[1], d7.D7_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = ref._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
        pool_hits += int(TRUTH_A in {tuple(S) for S in pool})
    n = len(hits)
    return {"level": str(Fraction(sum(hits), n)), "pool_has_truth": str(Fraction(pool_hits, n)),
            "n": n}


def canon_top(cnt):
    return [[list(S), c] for S, c in cnt.most_common(6)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stored = json.loads((ROOT / args.result).read_text(encoding="utf-8"))
    tasks = d12.gen_tasks("A", d12.D12_TASKS, d12.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d12._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == stored["setup"]["s0_hash"], "s0 hash mismatch"

    mismatches = []
    checked = 0
    recomputed = {}
    for arm in ("skel-afffirst", "skel-aff"):
        row = stored["cells"][arm]
        state, apply_log = train(arm, tasks, s0)
        cnt = Counter(S for S in apply_log if S is not None)
        got = measure(state, tasks)
        got["apply_n"] = len(apply_log)
        got["apply_bad"] = cnt[BAD]
        got["apply_true"] = cnt[TRUTH_A]
        got["apply_top"] = canon_top(cnt)
        got["state_hash"] = ref.behavior_hash(state[0], state[1])
        recomputed[arm] = got
        for f in got:
            checked += 1
            if str(got[f]) != str(row[f]):
                mismatches.append({"arm": arm, "field": f,
                                   "stored": str(row[f]), "recomputed": str(got[f])})

    out = {
        "schema": "sidequest-q3aff-verify-v1",
        "note": "独立重算（不 import q3_afffirst_probe）；重算 skel-afffirst/skel-aff 两臂全字段。",
        "result_file": args.result,
        "fields_checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "recomputed": recomputed,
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
