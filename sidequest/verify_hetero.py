"""独立重算 hetero_mitigation_probe：不 import 主驱动，重写注入/七臂/测量/类折算。

逐臂比对 level / w_readout / apply_inj / apply_true / apply_top 五字段 + base + 注入末态。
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
import a_0987_d13_driver as d13  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
LAM_E = 12
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
ARMS = ("skel-none", "skel-abstain", "skel-decay", "skel-cap",
        "class-mdl", "class-evguide", "skel-rescue")


def evidence_aff(points):
    sc = []
    for S in d8.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sc.append((TIER[st], l1, S))
    sc.sort()
    return {S: Fraction(1, 1 + i) for i, (_, _, S) in enumerate(sc)}


def sample_evguide(probs, wf, aff, seed):
    left = {S: probs[S] * (1 + LAM * wf[d8.FEATURES.index(d8._feat(S))]) * (1 + LAM_E * float(aff[S]))
            for S in d8.SK}
    rng = __import__("random").Random(seed)
    out = []
    for _ in range(d8.BUDGET_D8["pool_size"]):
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


def rank_mdl(pool, wf, points):
    def key(raw):
        S = tuple(raw)
        cw = wf[d8.FEATURES.index(d8._feat(S))]
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        return (-cw, TIER[st], l1, S)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d8.D8_K])


def decay_w(w):
    import math
    return tuple(max(0, math.floor(x * 0.85)) for x in w)


def cap_w(w):
    import math
    total = sum(w)
    if total <= 0:
        return w
    out = list(w)
    limit = math.ceil(0.25 * total)
    for i, x in enumerate(out):
        if x > limit:
            out[i] = limit
    return tuple(out)


def skel_to_class(w):
    wf = [0 for _ in d8.FEATURES]
    for S in d8.SK:
        wf[d8.FEATURES.index(d8._feat(S))] += w[ref._index(S)]
    return tuple(wf)


def run_inject(tasks, indices, s0, inj_skel):
    state = s0
    for idx in indices[:16]:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        chosen = d7.rank_candidates((inj_skel,), state[1], d13.D13_K)
        tr, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        ap = tr.applied_graph
        wins = [i for i, rep in enumerate(tr.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (ap is not None and wins) else None
        state = d7.transition(state, ap, skel)
    return state


def run_post(arm, tasks, indices, state_inj, inj_skel):
    apply_log = []
    state = state_inj
    for idx in indices[16:]:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        if arm.startswith("skel-"):
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            tr, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, arm == "skel-abstain")
            ap = tr.applied_graph
            wins = [i for i, rep in enumerate(tr.validations) if rep.passed]
            skel = tuple(built[wins[0]][0]) if (ap is not None and wins) else None
            state = d7.transition(state, ap, skel)
            if arm == "skel-decay":
                g, w, t = state
                state = (g, decay_w(w), t)
            elif arm == "skel-cap":
                g, w, t = state
                state = (g, cap_w(w), t)
        else:
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            if arm == "class-evguide":
                aff = evidence_aff(points)
                pool = sample_evguide(d8.PROPOSERS["PEAKED-A"], state[1], aff, seed)
            else:
                pool = d8.sample_skels_tilted_f(d8.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = rank_mdl(pool, state[1], points)
            snap = d8.holdout_snapshot_f(state)
            tr, built = d8._call_loop_f(snap["state"][0], ev, chosen, "PEAKED-A", False, d8.D8_ABSTAIN)
            ap = tr.applied_graph
            wins = [j for j, rep in enumerate(tr.validations) if rep.passed]
            skel = None
            if ap is not None and wins:
                skel = tuple(built[wins[0]][0])
            state = d8.transition_f(state, ap, skel)
        if skel is not None:
            apply_log.append(skel)
    return state, apply_log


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
            tr, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
            desc = tr.applied_graph if tr.applied_graph is not None else snap["state"][0]
        else:
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            if arm == "class-evguide":
                aff = evidence_aff(points)
                pool = sample_evguide(d8.PROPOSERS["UNIFORM"], state[1], aff, seed)
            else:
                pool = d8.sample_skels_tilted_f(d8.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            chosen = rank_mdl(pool, state[1], points)
            snap = d8.holdout_snapshot_f(state)
            tr, _ = d8._call_loop_f(snap["state"][0], ev, chosen, "UNIFORM", True, d8.D8_ABSTAIN)
            desc = tr.applied_graph if tr.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def w_readout(arm, state):
    w = state[1]
    if arm.startswith("skel-"):
        return {"w_210": int(w[ref._index(BAD)]), "w_430": int(w[ref._index(TRUTH)])}
    c_bad = d8.FEATURES.index(d8._feat(BAD))
    return {"wf_shared_class": int(w[c_bad])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stored = json.loads((ROOT / args.result).read_text(encoding="utf-8"))
    inj_skel = tuple(stored["setup"]["inject_skel"])
    tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    r2idx = list(d13.arm_indices()["R2"])

    s_inj = run_inject(tasks, r2idx, s0, inj_skel)
    inj_hash = ref.behavior_hash(s_inj[0], s_inj[1])
    inj_w = w_readout("skel-none", s_inj)

    fields = ("level", "w_readout", "apply_inj", "apply_true", "apply_top")
    mismatch = []
    checked = 0
    for arm in ARMS:
        if arm == "skel-rescue":
            state, log = run_post("skel-none", tasks, r2idx, run_inject(tasks, r2idx, s0, TRUTH), inj_skel)
        elif arm.startswith("class-"):
            state = (s_inj[0], skel_to_class(s_inj[1]), s_inj[2])
            state, log = run_post(arm, tasks, r2idx, state, inj_skel)
        else:
            state, log = run_post(arm, tasks, r2idx, s_inj, inj_skel)
        cnt = Counter(S for S in log if S is not None)
        got = {
            "level": measure(arm, state, tasks),
            "w_readout": w_readout(arm, state),
            "apply_inj": cnt[inj_skel],
            "apply_true": cnt[TRUTH],
            "apply_top": [[list(S), c] for S, c in cnt.most_common(6)],
        }
        for f in fields:
            checked += 1
            if str(got[f]) != str(stored["cells"][arm][f]):
                mismatch.append({"arm": arm, "field": f,
                                 "stored": str(stored["cells"][arm][f]), "recomputed": str(got[f])})
    # 注入末态哈希
    checked += 1
    if inj_hash != stored["setup"]["inject_hash"]:
        mismatch.append({"arm": "inject", "field": "hash",
                         "stored": stored["setup"]["inject_hash"], "recomputed": inj_hash})
    # base
    base_lv = measure("skel-none", s0, tasks)
    checked += 1
    if base_lv != stored["base"]["level"]:
        mismatch.append({"arm": "base", "field": "level",
                         "stored": stored["base"]["level"], "recomputed": base_lv})

    out = {"schema": "sidequest-hetero-verify-v1", "result_file": args.result,
           "fields_checked": checked, "mismatch_count": len(mismatch),
           "mismatches": mismatch, "inject_hash_recomputed": inj_hash,
           "inject_w_recomputed": inj_w, "base_level": base_lv}
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VERIFY fields=", checked, "mismatch=", len(mismatch), "inject_hash=", inj_hash[:16], flush=True)
    for m in mismatch[:20]:
        print(" ", m, flush=True)


if __name__ == "__main__":
    main()
