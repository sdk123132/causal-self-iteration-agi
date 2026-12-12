"""独立重算 unified_antidote_probe 的结果：不 import unified_antidote_probe。

复用已验证的 z1_mitigation_probe 机器（阶段7 经独立重算），重写 afffirst 排序、
臂分派与混合装置逻辑。逐臂比对 state_hash（skel 臂）/ level / w_readout /
apply_inj / apply_top + base level + 两场景注入末态 hash。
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
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402
import z1_mitigation_probe as z1  # noqa: E402

TRUTH = (4, 3, 0)
SAME = (2, 1, 0)
HETERO = (3, 1, 0)
LAM = z1.LAM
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
    return sig, rankmap


def rank_skel_afffirst(pool, w, rankmap):
    def key(raw):
        S = tuple(raw)
        return (rankmap[S], -w[ref._index(S)], S)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d13.D13_K])


def rank_class_afffirst(pool, wf, rankmap):
    def key(raw):
        S = tuple(raw)
        return (rankmap[S], -wf[d8.FEATURES.index(d8._feat(S))], S)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d8.D8_K])


def run_post(arm, tasks, indices, state_inj):
    """独立重写臂分派（与 unified_antidote_probe 同口径）。"""
    apply_skel = []
    state = state_inj
    for idx in indices[z1.INJ_LEN:]:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)

        if arm.startswith("skel-"):
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            if arm == "skel-afffirst":
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                _, rankmap = evidence_signals(points)
                chosen = rank_skel_afffirst(pool, state[1], rankmap)
            else:
                chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
            applied = trace.applied_graph
            wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
            skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
            state = d7.transition(state, applied, skel)
            if skel is not None:
                apply_skel.append(skel)
        elif arm == "class-mdl":
            return z1.run_post(arm, tasks, indices, state_inj)
        else:  # class-evgaff
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            aff = z1.evidence_aff(points)
            pool = z1.sample_evguide(d8.PROPOSERS["PEAKED-A"], state[1], aff, seed)
            _, rankmap = evidence_signals(points)
            chosen = rank_class_afffirst(pool, state[1], rankmap)
            snap = d8.holdout_snapshot_f(state)
            trace, built = d8._call_loop_f(snap["state"][0], ev, chosen, "PEAKED-A", False, d8.D8_ABSTAIN)
            applied = trace.applied_graph
            wins = [j for j, rep in enumerate(trace.validations) if rep.passed]
            skel = None
            if applied is not None and wins:
                skel = tuple(built[wins[0]][0])
                apply_skel.append(skel)
            state = d8.transition_f(state, applied, skel)
    return state, apply_skel


def measure(arm, state, tasks):
    hits = []
    for idx in range(*d13.D13_HOLDOUT):
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        if arm.startswith("skel-"):
            pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            snap = ref.holdout_snapshot(state)
            trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
            desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        else:
            pool = d8.sample_skels_tilted_f(d8.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            chosen = z1.rank_mdl(pool, state[1], points)
            snap = d8.holdout_snapshot_f(state)
            trace, _ = d8._call_loop_f(snap["state"][0], ev, chosen, "UNIFORM", True, d8.D8_ABSTAIN)
            desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def w_readout(arm, state):
    if arm.startswith("skel-"):
        w = state[1]
        return {"w_210": int(w[ref._index(SAME)]), "w_310": int(w[ref._index(HETERO)]),
                "w_430": int(w[ref._index(TRUTH)]), "w_total": int(sum(w))}
    return {"wf_same_class": int(state[1][d8.FEATURES.index(d8._feat(SAME))]),
            "wf_hetero_class": int(state[1][d8.FEATURES.index(d8._feat(HETERO))]),
            "wf_true_class": int(state[1][d8.FEATURES.index(d8._feat(TRUTH))])}


def canon_top(cnt):
    return [[list(S), c] for S, c in cnt.most_common(6)]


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
    recomputed = {}

    base_lv = measure("skel-none", s0, tasks)
    checked += 1
    if str(base_lv) != str(stored["base"]["level"]):
        mismatches.append({"arm": "base", "field": "level",
                           "stored": stored["base"]["level"], "recomputed": base_lv})

    for scen, inj in (("same", SAME), ("hetero", HETERO)):
        s_inj = z1.run_inject(tasks, r2idx, s0, inj)
        inj_hash = ref.behavior_hash(s_inj[0], s_inj[1])
        checked += 1
        if inj_hash != stored["anchors_observed"][f"{scen}-inject_hash"]:
            mismatches.append({"arm": f"{scen}-inject", "field": "hash",
                               "stored": stored["anchors_observed"][f"{scen}-inject_hash"],
                               "recomputed": inj_hash})
        for arm in stored["setup"]["arms"]:
            key = f"{scen}-{arm}"
            row = stored["cells"][key]
            if arm == "skel-rescue":
                s_true = z1.run_inject(tasks, r2idx, s0, TRUTH)
                state, apply_log = run_post("skel-none", tasks, r2idx, s_true)
            elif arm.startswith("class-"):
                state = (s_inj[0], z1.skel_to_class(s_inj[1]), s_inj[2])
                state, apply_log = run_post(arm, tasks, r2idx, state)
            else:
                state, apply_log = run_post(arm, tasks, r2idx, s_inj)
            cnt = Counter(S for S in apply_log if S is not None)
            got = {"level": measure(arm, state, tasks),
                   "w_readout": w_readout(arm, state),
                   "apply_inj": cnt[inj],
                   "apply_top": canon_top(cnt)}
            if arm.startswith("skel-"):
                got["state_hash"] = ref.behavior_hash(state[0], state[1])
            recomputed[key] = got
            for f in got:
                checked += 1
                if str(got[f]) != str(row[f]):
                    mismatches.append({"arm": key, "field": f,
                                       "stored": str(row[f]), "recomputed": str(got[f])})

    out = {
        "schema": "sidequest-unified-verify-v1",
        "note": "独立重算（不 import unified_antidote_probe，重写 afffirst/臂分派/混合装置）。",
        "result_file": args.result,
        "fields_checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "recomputed": recomputed,
        "base_level": base_lv,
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
