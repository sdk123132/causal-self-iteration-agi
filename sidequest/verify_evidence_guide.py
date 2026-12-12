"""独立重算第五阶段结果：不 import evidence_guide_probe，独立重写采样/亲和度/闭环。

复用主线 driver（ref/d7/d8/r），但采样逆CDF、亲和度、排序键、闭环调用全部内联重写。
逐 (proposer, arm) 重算 level / pool_has_truth / applied_true，与冻结 JSON 比对。
"""
import hashlib
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402
import a_0872_driver as r  # noqa: E402

FROZEN = ROOT / "sidequest" / "results" / "evidence_guide_s100_run1.json"
OUT = ROOT / "sidequest" / "results" / "evidence_guide_verify.json"

TRUTH_A = (4, 3, 0)
TRUTH_B = (3, 2, 0)
BLOCK, HOLDOUT_B, EVNAME, LAM = d7.D7_BLOCK, d7.D7_B_HOLDOUT, "E3", d7.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
POOL = d8.BUDGET_D8["pool_size"]
ARMS = ("class-mdl", "evguide-2", "evguide-6", "evguide-12", "evguide-pure", "skel-Baligned")
LAMBDA_E = {"class-mdl": 0, "evguide-2": 2, "evguide-6": 6, "evguide-12": 12, "evguide-pure": None}


def aff_of(points):
    sc = []
    for S in d8.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sc.append((TIER[st], l1, S))
    sc.sort()
    return {S: Fraction(1, 1 + i) for i, (_, _, S) in enumerate(sc)}


def sample(probs, wf, aff, seed, lam_e, pure):
    if pure:
        left = {S: float(aff[S]) for S in d8.SK}
    else:
        left = {S: probs[S] * (1 + LAM * wf[d8.FEATURES.index(d8._feat(S))]) * (1 + lam_e * float(aff[S]))
                for S in d8.SK}
    rng = random.Random(seed)
    out = []
    for _ in range(POOL):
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


def recalc(g, w, arm, tasks, idx, prop, aff_cache):
    hit = pool_n = app_t = n = 0
    for i in idx:
        t = tasks[i]
        seed = ref.task_seed(prop, t["world"], EVNAME, t["id"])
        ev, _ = ref.interaction_evidence(g, t, EVNAME, "adaptive", seed)
        pts = [(e.observations["r"], e.expected["m"]) for e in ev]
        if arm == "skel-Baligned":
            pl = d7.sample_skels_tilted(d7.PROPOSERS[prop], w, seed, LAM)
            ch = ref.rank_candidates(pl, w, d7.D7_K)
            snap = ref.holdout_snapshot((g, w, 0))
            tr, built = ref._call_loop(snap["state"][0], ev, ch, prop, True, d7.D7_ABSTAIN)
        else:
            aff = aff_cache[(prop, t["id"])]
            pl = sample(d8.PROPOSERS[prop], w, aff, seed, LAMBDA_E[arm], arm == "evguide-pure")
            ch = rank_mdl(pl, w, pts)
            snap = d8.holdout_snapshot_f((g, w, 0))
            tr, built = d8._call_loop_f(snap["state"][0], ev, ch, prop, True, d8.D8_ABSTAIN)
        desc = tr.applied_graph if tr.applied_graph is not None else snap["state"][0]
        wins = [j for j, rep in enumerate(tr.validations) if rep.passed]
        applied = tuple(built[wins[0]][0]) if (tr.applied_graph is not None and wins) else None
        hit += ref.quality_of(desc, t["truths"])
        pool_n += int(TRUTH_B in {tuple(S) for S in pl})
        app_t += int(applied == TRUTH_B)
        n += 1
    return {"level": str(Fraction(hit, n)), "pool_has_truth": str(Fraction(pool_n, n)),
            "applied_true": app_t}


def main():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    ta, tb = d7._tasks()
    idx = list(range(*HOLDOUT_B))

    s0f = (ta[BLOCK[0]]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    st_f, _ = d8.run_steps_f(ta, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0f, lam=LAM)
    g_f, wf = st_f[0], st_f[1]
    s0 = (ta[BLOCK[0]]["wrong"], ref.empty_w(), 0)
    st_skel, _ = d7.run_steps(ta, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0, lam=LAM)
    w_skel = st_skel[1]
    w_align = list(w_skel)
    c = w_align[ref._index(TRUTH_A)]
    w_align[ref._index(TRUTH_A)] = 0
    w_align[ref._index(TRUTH_B)] = w_align[ref._index(TRUTH_B)] + c
    w_align = tuple(w_align)

    aff_cache = {}
    for prop in ("PEAKED-A", "UNIFORM"):
        for i in idx:
            t = tb[i]
            seed = ref.task_seed(prop, t["world"], EVNAME, t["id"])
            ev, _ = ref.interaction_evidence(g_f, t, EVNAME, "adaptive", seed)
            pts = [(e.observations["r"], e.expected["m"]) for e in ev]
            aff_cache[(prop, t["id"])] = aff_of(pts)

    fields = ("level", "pool_has_truth", "applied_true")
    mismatches = []
    checked = 0
    for prop in ("PEAKED-A", "UNIFORM"):
        for arm in ARMS:
            w = w_align if arm == "skel-Baligned" else wf
            got = recalc(g_f, w, arm, tb, idx, prop, aff_cache)
            name = f"{prop}|{arm}"
            for f in fields:
                checked += 1
                gv, fv = str(got[f]), str(frozen["cells"][name][f])
                if gv != fv:
                    mismatches.append({"cell": name, "field": f, "frozen": fv, "recomputed": gv})

    out = {
        "schema": "sidequest-evidence-guide-verify-v1",
        "note": "独立重算：不 import 主驱动，内联重写采样/亲和度/排序/闭环，复用主线 driver。",
        "fields_checked": checked, "mismatch_count": len(mismatches), "mismatches": mismatches,
        "frozen_driver_sha256": frozen["driver_sha256"],
        "verify_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "EVIDENCE_GUIDE_VERIFY", "fields": checked,
                      "mismatch": len(mismatches)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
