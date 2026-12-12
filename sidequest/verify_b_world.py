"""独立重算 b_world_probe（part1）与 b_world_evguide_probe（part2）的全部格。

不 import 两个主探针；重写注入/普查/采样（evguide）/排序/养成/测量。
"""
from __future__ import annotations

import argparse
import json
import random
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
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH_A = (4, 3, 0)
TRUTH_B = (3, 2, 0)
BAD = (2, 1, 0)
HET = (3, 1, 0)
B_BLOCK = range(64, 128)
B_HOLDOUT = range(800, 1600)
LAM = d7.LAMBDA
LAM_E = 12
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}


def evidence_signals(points):
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    rankmap = {S: i for i, S in enumerate(order)}
    aff = {S: Fraction(1, 1 + i) for i, S in enumerate(order)}
    return rankmap, aff


def sample_evguide_skel(probs, aff, seed):
    left = {S: probs[S] * (1 + LAM_E * float(aff[S])) for S in r.SK}
    rng = random.Random(seed)
    out = []
    n_draws = min(d13.D13_K * 8, len(left))
    for _ in range(n_draws):
        if not left:
            break
        x = rng.random() * sum(left.values())
        pick = None
        for S in left:
            x -= left[S]
            if x <= 0:
                pick = S
                break
        if pick is None:
            pick = list(left)[-1]
        out.append(pick)
        del left[pick]
    return out


def rank_key(rule):
    def key(raw, w=None, rankmap=None):
        S = tuple(raw)
        if rule in ("none", "lex", "evguide"):
            return (-w[ref._index(S)], S)
        if rule == "aff":
            return (-w[ref._index(S)], rankmap[S], S)
        if rule in ("afffirst", "evgaff"):
            return (rankmap[S], -w[ref._index(S)], S)
        raise ValueError(rule)
    return key


def run_arm(tasks_b, s0, inj_skel, N, rule):
    state = s0
    apply_log = []
    for step, idx in enumerate(B_BLOCK):
        task = tasks_b[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        if step < N:
            chosen = d7.rank_candidates((inj_skel,), state[1], d7.D7_K)
        else:
            if rule == "none":
                pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
                chosen = d7.rank_candidates(pool, state[1], d7.D7_K)
            elif rule in ("aff", "afffirst"):
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                rankmap, _ = evidence_signals(points)
                pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
                keyfn = rank_key(rule)
                chosen = tuple(sorted((tuple(S) for S in pool),
                                      key=lambda S: keyfn(S, w=state[1], rankmap=rankmap))[:d7.D7_K])
            elif rule in ("evguide", "evgaff"):
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                rankmap, aff = evidence_signals(points)
                pool = sample_evguide_skel(d7.PROPOSERS["PEAKED-A"], aff, seed)
                keyfn = rank_key(rule)
                chosen = tuple(sorted((tuple(S) for S in pool),
                                      key=lambda S: keyfn(S, w=state[1], rankmap=rankmap))[:d7.D7_K])
            else:
                raise ValueError(rule)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d7.D7_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        apply_log.append(skel)
    return state, apply_log


def measure(state, tasks_b):
    hits = []
    for idx in B_HOLDOUT:
        task = tasks_b[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d7.D7_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def w_readout(state):
    w = state[1]
    return {"w_210": int(w[ref._index(BAD)]), "w_310": int(w[ref._index(HET)]),
            "w_320": int(w[ref._index(TRUTH_B)]), "w_430": int(w[ref._index(TRUTH_A)]),
            "w_total": int(sum(w))}


def canon_top(cnt):
    return [[list(S), c] for S, c in cnt.most_common(6)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result1", required=True)
    ap.add_argument("--result2", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    s1 = json.loads((ROOT / args.result1).read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / args.result2).read_text(encoding="utf-8"))
    tasks_a, tasks_b = d7._tasks()
    s0 = (tasks_b[B_BLOCK[0]]["wrong"], ref.empty_w(), 0)
    assert ref.behavior_hash(s0[0], s0[1]) == s1["setup"]["s0_hash"], "s0 hash mismatch"

    mismatches = []
    checked = 0

    def check_cell(row, arm, inj, rule):
        nonlocal checked
        state, log = run_arm(tasks_b, s0, inj, 16, rule)
        cnt = Counter(S for S in log if S is not None)
        got = {"level": measure(state, tasks_b),
               "state_hash": ref.behavior_hash(state[0], state[1]),
               "w_readout": w_readout(state),
               "apply_inj": cnt[inj],
               "apply_top": canon_top(cnt)}
        for f, g in got.items():
            checked += 1
            if str(g) != str(row[f]):
                mismatches.append({"cell": arm, "field": f,
                                   "stored": str(row[f]), "recomputed": str(g)})

    for inj, inj_l in ((BAD, "[2, 1, 0]"), (HET, "[3, 1, 0]"), (TRUTH_B, "[3, 2, 0]")):
        for rule in ("none", "aff", "afffirst"):
            check_cell(s1["cells"][f"inj{inj_l}-{rule}"], f"p1-inj{inj_l}-{rule}", inj, rule)
    for inj, inj_l in ((BAD, "[2, 1, 0]"), (HET, "[3, 1, 0]")):
        for rule in ("none", "evguide", "evgaff"):
            check_cell(s2["cells"][f"inj{inj_l}-{rule}"], f"p2-inj{inj_l}-{rule}", inj, rule)

    for tag, stored in (("p1", s1), ("p2", s2)):
        lv = measure(s0, tasks_b)
        checked += 1
        if str(lv) != str(stored["base"]["level"]):
            mismatches.append({"cell": f"{tag}-base", "field": "level",
                               "stored": stored["base"]["level"], "recomputed": lv})

    out = {
        "schema": "sidequest-bworld-verify-v1",
        "note": "独立重算（不 import 两主探针）；part1 九格 + part2 六格 + 双 base。",
        "result_files": [args.result1, args.result2],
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
