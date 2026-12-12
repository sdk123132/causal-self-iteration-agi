"""第十九题独立重算：不 import cworld_probe，重写 C 世界整套编排并逐字段比对。

用法：python verify_cworld.py run --frozen <run1.json> --out <verify.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0872_driver as r  # noqa: E402
import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402

BAD = (2, 1, 0)
TA = (4, 3, 0)
TB = (3, 2, 0)
TC = (4, 2, 0)
LAM = 1
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
BLOCK = range(64, 128)
HOLD = range(800, 1600)
EV = "E3"


def peaked(peak):
    rest = [S for S in ref.SK if S != peak]
    p_rest = (Fraction(1) - Fraction(9, 10)) / len(rest)
    return {S: (Fraction(9, 10) if S == peak else p_rest) for S in ref.SK}


PC = peaked(TC)


def rankmap_of(ev):
    sig = {}
    for S in ref.SK:
        st, co = r.skeleton_status([(e.observations["r"], e.expected["m"]) for e in ev], S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    return {S: i for i, S in enumerate(sorted(sig, key=lambda S: (sig[S][0], sig[S][1], S)))}


def skel_arm(tasks, prop, rule, inj=None):
    state = (tasks[64]["wrong"], ref.empty_w(), 0)
    log = []
    for step, idx in enumerate(BLOCK):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], EV, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EV, "adaptive", seed)
        if inj is not None and step < 16:
            cand = ref.rank_candidates((inj,), state[1], 3)
        else:
            pool = d7.sample_skels_tilted(prop, state[1], seed, LAM)
            if rule == "lex":
                cand = ref.rank_candidates(pool, state[1], 3)
            else:
                rm = rankmap_of(ev)
                cand = tuple(sorted(pool, key=lambda S: (rm[S], -state[1][ref._index(S)], S))[:3])
        trace, built = ref._call_loop(state[0], ev, cand, "PEAKED-A", False, d7.D7_ABSTAIN)
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (trace.applied_graph is not None and wins) else None
        state = ref.transition(state, trace.applied_graph, skel)
        log.append(skel)
    return state, log


def class_arm(tasks, prop, rule, inj=None):
    state = (tasks[64]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    log = []
    for step, idx in enumerate(BLOCK):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], EV, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EV, "adaptive", seed)
        if inj is not None and step < 16:
            cand = d8.rank_f((inj,), state[1], 3)
        else:
            pool = d8.sample_skels_tilted_f(prop, state[1], seed, LAM)
            if rule == "lex":
                cand = d8.rank_f(pool, state[1], 3)
            else:
                rm = rankmap_of(ev)
                cand = tuple(sorted(pool, key=lambda S: (rm[S], -state[1][d8.FEATURES.index(d8._feat(S))], S))[:3])
        trace, built = ref._call_loop_f(state[0], ev, cand, "PEAKED-A", False, d8.D8_ABSTAIN)
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (trace.applied_graph is not None and wins) else None
        state = d8.transition_f(state, trace.applied_graph, skel)
        log.append(skel)
    return state, log


def lvl_skel(state, tasks, prop="UNIFORM"):
    hits = d7.measure_holdout(state, tasks, HOLD, EV, prop, lam=LAM)
    return str(Fraction(sum(h["hit"] for h in hits), len(hits)))


def lvl_class(state, tasks, prop="UNIFORM"):
    hits = d8.measure_holdout_f(state, tasks, HOLD, EV, prop, lam=LAM)
    return str(Fraction(sum(h["hit"] for h in hits), len(hits)))


def skel_fields(state, log, inj, truth):
    cnt = Counter(S for S in log if S is not None)
    return {
        "state_hash": ref.behavior_hash(state[0], state[1]),
        "w_readout": {"w_BAD": int(state[1][ref._index(BAD)]),
                      "w_A": int(state[1][ref._index(TA)]),
                      "w_C": int(state[1][ref._index(TC)]),
                      "w_total": int(sum(state[1]))},
        "apply_n": sum(cnt.values()), "apply_inj": cnt[inj] if inj else 0,
        "apply_true": cnt[truth] if truth else 0,
        "apply_top": [[list(S), c] for S, c in cnt.most_common(6)],
    }


def class_fields(state, log, inj, truth):
    cnt = Counter(S for S in log if S is not None)
    return {
        "state_hash": ref.behavior_hash_f(state[0], state[1]),
        "wf_readout": {"wf_BA_class": int(state[1][d8.FEATURES.index(d8._feat(BAD))]),
                       "wf_C_class": int(state[1][d8.FEATURES.index(d8._feat(TC))]),
                       "wf_total": int(sum(state[1]))},
        "apply_n": sum(cnt.values()), "apply_inj": cnt[inj] if inj else 0,
        "apply_true": cnt[truth] if truth else 0,
        "apply_top": [[list(S), c] for S, c in cnt.most_common(6)],
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--frozen", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    frozen = json.loads((ROOT / args.frozen).read_text(encoding="utf-8"))
    r.WORLDS["C"] = TC
    ta, tb = d7._tasks()
    tc = r.gen_tasks("C", 1600, 872003)

    s0a = (ta[6800]["wrong"], ref.empty_w(), 0)
    st_a, _ = d7.run_steps(ta, range(6800, 6816), "A", EV, "PEAKED-A", s0a, lam=LAM)
    s0af = (ta[6800]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    st_af, _ = d8.run_steps_f(ta, range(6800, 6816), "A", EV, "PEAKED-A", s0af, lam=LAM)
    wfor = list(st_af[1])
    wfor[d8.FEATURES.index(d8._feat(TC))] += 13
    st_or = (st_af[0], tuple(wfor), st_af[2])

    recomputed = {}
    st, log = skel_arm(tb, d7.PROPOSERS["PEAKED-A"], "lex", BAD)
    recomputed["B|skel-inj-none(anchor)"] = {"level": lvl_skel(st, tb), **skel_fields(st, log, BAD, TB)}
    recomputed["B|class-A-native(anchor)"] = {
        "level": lvl_class(st_af, tb, "PEAKED-A"),
        "state_hash": ref.behavior_hash_f(st_af[0], st_af[1]),
        "wf_readout": class_fields(st_af, [], None, None)["wf_readout"],
    }

    s0c = (tc[64]["wrong"], ref.empty_w(), 0)
    recomputed["C|skel-base"] = {"level": lvl_skel(s0c, tc),
                                 "state_hash": ref.behavior_hash(s0c[0], s0c[1])}
    recomputed["C|skel-A-native"] = {"level": lvl_skel(st_a, tc),
                                     "state_hash": ref.behavior_hash(st_a[0], st_a[1])}
    st, log = skel_arm(tc, PC, "lex")
    recomputed["C|peakedC-base"] = {"level": lvl_skel(st, tc), **skel_fields(st, log, None, None)}
    for name, rule, inj in (("C|skel-inj-none", "lex", BAD),
                            ("C|skel-inj-afffirst", "aff", BAD),
                            ("C|skel-rescue", "lex", TC)):
        st, log = skel_arm(tc, d7.PROPOSERS["PEAKED-A"], rule, inj)
        recomputed[name] = {"level": lvl_skel(st, tc), **skel_fields(st, log, inj, TC)}

    s0cf = (tc[64]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    recomputed["C|class-base"] = {"level": lvl_class(s0cf, tc),
                                  "state_hash": ref.behavior_hash_f(s0cf[0], s0cf[1])}
    recomputed["C|class-A-native"] = {"level": lvl_class(st_af, tc),
                                      "state_hash": ref.behavior_hash_f(st_af[0], st_af[1])}
    recomputed["C|class-oracle"] = {"level": lvl_class(st_or, tc),
                                    "state_hash": ref.behavior_hash_f(st_or[0], st_or[1])}
    st, log = class_arm(tc, d7.PROPOSERS["PEAKED-A"], "lex", BAD)
    recomputed["C|class-inj-none"] = {"level": lvl_class(st, tc), **class_fields(st, log, BAD, TC)}

    n_checked = 0
    mismatches = []
    for key, fields in recomputed.items():
        if key not in frozen["cells"]:
            mismatches.append({"cell": key, "field": "<missing-cell>", "frozen": None, "recomputed": None})
            continue
        for field, value in fields.items():
            n_checked += 1
            got = frozen["cells"][key].get(field)
            if got != value:
                mismatches.append({"cell": key, "field": field, "frozen": got, "recomputed": value})
    out = {"schema": "sidequest-cworld-verify-v1", "frozen": args.frozen,
           "n_fields_checked": n_checked, "n_mismatch": len(mismatches),
           "mismatches": mismatches[:50],
           "recomputed_levels": {k: v["level"] for k, v in recomputed.items()},
           "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VERIFY", out["n_fields_checked"], "fields,", out["n_mismatch"], "mismatch", flush=True)
    for m in mismatches[:10]:
        print("MISMATCH", m, flush=True)


if __name__ == "__main__":
    main()
