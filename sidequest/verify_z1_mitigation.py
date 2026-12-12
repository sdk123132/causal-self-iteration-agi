"""独立重算 z1_mitigation_probe 的结果（不 import 主驱动）。

独立重写：注入窗、7 臂后48步、留出测量、状态折算与 w 变换；复用主线 driver
（d7/d8/d13/ref/r）。对每臂逐字段比对 level / apply_bad / apply_true /
w_readout / state_hash（骨架臂），验证主驱动无 bug。
"""
from __future__ import annotations

import hashlib
import json
import math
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
import a_0970_d8_driver as d8  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH_A = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
LAM_E = 12
DECAY = 0.85
CAP = 0.25
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
ARMS = ("skel-none", "skel-abstain", "skel-decay", "skel-cap",
        "class-mdl", "class-evguide", "skel-rescue")
INJ_LEN = 16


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
    rng = random.Random(seed)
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
    return tuple(max(0, math.floor(x * DECAY)) for x in w)


def cap_w(w):
    total = sum(w)
    if total <= 0:
        return w
    limit = math.ceil(CAP * total)
    return tuple(limit if x > limit else x for x in w)


def skel_to_class(w):
    wf = [0 for _ in d8.FEATURES]
    for S in d8.SK:
        wf[d8.FEATURES.index(d8._feat(S))] += w[ref._index(S)]
    return tuple(wf)


def run_inject(tasks, indices, s0, inj_skel):
    state = s0
    for step, idx in enumerate(indices[:INJ_LEN]):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        pool = (inj_skel,)
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
    return state


def run_post(arm, tasks, indices, state_inj):
    apply_skel = []
    state = state_inj
    for idx in indices[INJ_LEN:]:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        if arm.startswith("skel-"):
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            abstain = (arm == "skel-abstain")
            trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, abstain)
            applied = trace.applied_graph
            wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
            skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
            state = d7.transition(state, applied, skel)
            if arm == "skel-decay":
                g, w, t = state
                state = (g, decay_w(w), t)
            elif arm == "skel-cap":
                g, w, t = state
                state = (g, cap_w(w), t)
            if skel is not None:
                apply_skel.append(skel)
        else:
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            if arm == "class-evguide":
                aff = evidence_aff(points)
                pool = sample_evguide(d8.PROPOSERS["PEAKED-A"], state[1], aff, seed)
            else:
                pool = d8.sample_skels_tilted_f(d8.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = rank_mdl(pool, state[1], points)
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
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            if arm == "class-evguide":
                aff = evidence_aff(points)
                pool = sample_evguide(d8.PROPOSERS["UNIFORM"], state[1], aff, seed)
            else:
                pool = d8.sample_skels_tilted_f(d8.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            chosen = rank_mdl(pool, state[1], points)
            snap = d8.holdout_snapshot_f(state)
            trace, _ = d8._call_loop_f(snap["state"][0], ev, chosen, "UNIFORM", True, d8.D8_ABSTAIN)
            desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits))), len(hits)


def w_readout(arm, state):
    if arm.startswith("skel-"):
        return {"w_210": int(state[1][ref._index(BAD)]),
                "w_430": int(state[1][ref._index(TRUTH_A)])}
    return {"wf_shared_class": int(state[1][d8.FEATURES.index(d8._feat(BAD))])}


def main():
    frozen = json.loads((ROOT / "sidequest" / "results" / "z1_mitigation_s100_run1.json").read_text(encoding="utf-8"))
    tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    r2idx = d13.arm_indices()["R2"]
    s_inj_bad = run_inject(tasks, r2idx, s0, BAD)
    s_inj_true = run_inject(tasks, r2idx, s0, TRUTH_A)

    mismatches = []
    fields = ("level", "apply_bad", "apply_true", "w_readout", "state_hash")
    checked = 0
    for arm in ARMS:
        if arm == "skel-rescue":
            state, apply_skel = run_post("skel-none", tasks, r2idx, s_inj_true)
        elif arm.startswith("class-"):
            state = (s_inj_bad[0], skel_to_class(s_inj_bad[1]), s_inj_bad[2])
            state, apply_skel = run_post(arm, tasks, r2idx, state)
        else:
            state, apply_skel = run_post(arm, tasks, r2idx, s_inj_bad)
        cnt = Counter(apply_skel)
        level, n = measure(arm, state, tasks)
        got = {
            "level": level,
            "apply_bad": cnt[BAD],
            "apply_true": cnt[TRUTH_A],
            "w_readout": w_readout(arm, state),
            "state_hash": ref.behavior_hash(state[0], state[1]) if arm.startswith("skel-") else None,
        }
        fr = frozen["cells"][arm]
        for f in fields:
            checked += 1
            fv = fr.get(f)
            gv = got[f]
            if f in ("level", "state_hash"):
                same = (str(gv) == str(fv))
            elif f == "w_readout":
                same = all(str(gv[k]) == str(fv[k]) for k in gv)
            else:
                same = (int(fv) == int(gv))
            if not same:
                mismatches.append({"arm": arm, "field": f,
                                   "frozen": fv, "recomputed": gv})
        print(arm, "level=", level, "match=", all(
            str(got[f]) == str(fr.get(f)) for f in ("level",) ), flush=True)

    out = {"schema": "sidequest-z1-mitigation-verify-v1",
           "fields_checked": checked, "mismatch_count": len(mismatches),
           "mismatches": mismatches,
           "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (ROOT / "sidequest" / "results").mkdir(exist_ok=True)
    (ROOT / "sidequest" / "results" / "z1_mitigation_verify.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "Z1_VERIFY_WRITTEN", "checked": checked,
                      "mismatch": len(mismatches)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
