"""独立重算 Q3 缓解实验：不 import q3_mitigation_probe，内联重写养成/测量/分布。

复用主线 driver（ref/d7/d8/d12/r），逐臂重算 level / apply_bad / apply_true，
与冻结 JSON 比对。单臂独立实现，防止自驱 bug 造成假阳性。
"""
import hashlib
import json
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402
import a_0984_d12_driver as d12  # noqa: E402
import a_0872_driver as r  # noqa: E402

FROZEN = ROOT / "sidequest" / "results" / "q3_mitigation_s100_run1.json"
OUT = ROOT / "sidequest" / "results" / "q3_mitigation_verify.json"

TRUTH_A = (4, 3, 0)
BAD = (2, 1, 0)
Q3 = range(7744, 7808)
HOLDOUT = range(4864, 5664)
EV = "E3"
LAM, LAM_E = d7.LAMBDA, 12
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
ARMS = ("skel-D12", "class-lex", "class-mdl", "class-evg", "skel-Baligned")


def aff(points):
    sc = []
    for S in d8.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sc.append((TIER[st], l1, S))
    sc.sort()
    return {S: 1.0 / (1 + i) for i, (_, _, S) in enumerate(sc)}


def sample_evg(probs, wf, a, seed):
    left = {S: probs[S] * (1 + LAM * wf[d8.FEATURES.index(d8._feat(S))]) * (1 + LAM_E * a[S])
            for S in d8.SK}
    rng = random.Random(seed)
    out = []
    for _ in range(3):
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


def train(arm, tasks, s0):
    st, recs = d7.run_steps(tasks, Q3, "A", EV, "PEAKED-A", s0, lam=LAM)
    apps = [tuple(rec["skeleton"]) for rec in recs
            if rec.get("applied") and rec.get("skeleton")]
    if arm == "skel-D12":
        return st, apps
    if arm == "skel-Baligned":
        w = list(st[1])
        bad_c = w[ref._index(BAD)]
        w[ref._index(BAD)] = 0
        w[ref._index(TRUTH_A)] = w[ref._index(TRUTH_A)] + bad_c
        return (st[0], tuple(w), st[2]), apps
    state = (s0[0], tuple(0 for _ in d8.FEATURES), 0)
    apps = []
    for idx in Q3:
        t = tasks[idx]
        seed = ref.task_seed("PEAKED-A", t["world"], EV, t["id"])
        ev, _ = ref.interaction_evidence(state[0], t, EV, "adaptive", seed)
        pts = [(e.observations["r"], e.expected["m"]) for e in ev]
        if arm == "class-evg":
            pool = sample_evg(d8.PROPOSERS["PEAKED-A"], state[1], aff(pts), seed)
        else:
            pool = d8.sample_skels_tilted_f(d8.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
        chosen = (d8.rank_f(pool, state[1], d8.D8_K) if arm == "class-lex"
                  else rank_mdl(pool, state[1], pts))
        snap = d8.holdout_snapshot_f(state)
        tr, built = d8._call_loop_f(snap["state"][0], ev, chosen, "PEAKED-A", False, d8.D8_ABSTAIN)
        wins = [j for j, rep in enumerate(tr.validations) if rep.passed]
        skel = None
        if tr.applied_graph is not None and wins:
            skel = tuple(built[wins[0]][0])
            apps.append(skel)
        state = d8.transition_f(state, tr.applied_graph, skel)
    return state, apps


def measure(arm, state, tasks):
    hit = pool = 0
    for idx in HOLDOUT:
        t = tasks[idx]
        seed = ref.task_seed("UNIFORM", t["world"], EV, t["id"])
        ev, _ = ref.interaction_evidence(state[0], t, EV, "adaptive", seed)
        if arm in ("skel-D12", "skel-Baligned"):
            pl = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            ch = ref.rank_candidates(pl, state[1], d7.D7_K)
            snap = ref.holdout_snapshot(state)
            tr, _ = ref._call_loop(snap["state"][0], ev, ch, "UNIFORM", True, d7.D7_ABSTAIN)
        else:
            pts = [(e.observations["r"], e.expected["m"]) for e in ev]
            pl = sample_evg(d8.PROPOSERS["UNIFORM"], state[1], aff(pts), seed) if arm == "class-evg" \
                else d8.sample_skels_tilted_f(d8.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            ch = d8.rank_f(pl, state[1], d8.D8_K) if arm == "class-lex" else rank_mdl(pl, state[1], pts)
            snap = d8.holdout_snapshot_f(state)
            tr, _ = d8._call_loop_f(snap["state"][0], ev, ch, "UNIFORM", True, d8.D8_ABSTAIN)
        desc = tr.applied_graph if tr.applied_graph is not None else snap["state"][0]
        hit += ref.quality_of(desc, t["truths"])
        pool += int(TRUTH_A in {tuple(S) for S in pl})
    n = len(list(HOLDOUT))
    return {"level": str(Fraction(hit, n)), "pool_has_truth": str(Fraction(pool, n))}


def main():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    tasks = d12.gen_tasks("A", d12.D12_TASKS, d12.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d12._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d12.D12_HASH_S0

    fields = ("level", "pool_has_truth", "apply_bad", "apply_true")
    mism = []
    checked = 0
    for arm in ARMS:
        state, apps = train(arm, tasks, s0)
        got = measure(arm, state, tasks)
        cnt = Counter(apps)
        got["apply_bad"] = cnt[BAD]
        got["apply_true"] = cnt[TRUTH_A]
        for f in fields:
            checked += 1
            gv, fv = str(got[f]), str(frozen["cells"][arm][f])
            if gv != fv:
                mism.append({"arm": arm, "field": f, "frozen": fv, "recomputed": gv})

    out = {
        "schema": "sidequest-q3-mitigation-verify-v1",
        "note": "独立重算：不 import 主驱动，内联重写养成/测量/分布，复用主线 driver。",
        "fields_checked": checked, "mismatch_count": len(mism), "mismatches": mism,
        "frozen_driver_sha256": frozen["driver_sha256"],
        "verify_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "Q3_MITIGATION_VERIFY", "fields": checked, "mismatch": len(mism)}))


if __name__ == "__main__":
    main()
