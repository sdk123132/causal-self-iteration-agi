"""第二十题独立重算：不 import cworld2_probe，逐字段比对。"""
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

BAD = (2, 1, 0)
TB = (3, 2, 0)
TC = (4, 2, 0)
BLOCK = range(64, 128)
HOLD = range(800, 1600)
EV = "E3"
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}


def peaked(peak):
    rest = [S for S in ref.SK if S != peak]
    return {S: (Fraction(9, 10) if S == peak
                else Fraction(1, 10) / len(rest)) for S in ref.SK}


PC = peaked(TC)


def rm_of(ev):
    sig = {}
    for S in ref.SK:
        st, co = r.skeleton_status([(e.observations["r"], e.expected["m"]) for e in ev], S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    return {S: i for i, S in enumerate(sorted(sig, key=lambda S: (sig[S][0], sig[S][1], S)))}


def arm(tasks, prop, rule, inj, N):
    state = (tasks[64]["wrong"], ref.empty_w(), 0)
    log = []
    for step, idx in enumerate(BLOCK):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], EV, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EV, "adaptive", seed)
        if step < N:
            cand = ref.rank_candidates((inj,), state[1], 3)
        else:
            pool = d7.sample_skels_tilted(prop, state[1], seed, d7.LAMBDA)
            if rule == "lex":
                cand = ref.rank_candidates(pool, state[1], 3)
            else:
                rm = rm_of(ev)
                cand = tuple(sorted(pool, key=lambda S: (rm[S], -state[1][ref._index(S)], S))[:3])
        trace, built = ref._call_loop(state[0], ev, cand, "PEAKED-A", False, d7.D7_ABSTAIN)
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (trace.applied_graph is not None and wins) else None
        state = ref.transition(state, trace.applied_graph, skel)
        log.append(skel)
    return state, log


def fields(tasks, state, log, inj, truth):
    hits = d7.measure_holdout(state, tasks, HOLD, EV, "UNIFORM", lam=d7.LAMBDA)
    cnt = Counter(S for S in log if S is not None)
    w = state[1]
    return {
        "level": str(Fraction(sum(h["hit"] for h in hits), len(hits))),
        "state_hash": ref.behavior_hash(state[0], state[1]),
        "w_readout": {"w_BAD": int(w[ref._index(BAD)]),
                      "w_A": int(w[ref._index((4, 3, 0))]),
                      "w_C": int(w[ref._index(TC)]), "w_total": int(sum(w))},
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
    _, tb = d7._tasks()
    tc = r.gen_tasks("C", 1600, 872003)
    plan = [
        ("B|pkA-inj-none(anchor)", tb, d7.PROPOSERS["PEAKED-A"], "lex", BAD, 16, BAD, TB),
        ("C|pkA-inj-afffirst(anchor)", tc, d7.PROPOSERS["PEAKED-A"], "aff", BAD, 16, BAD, TC),
        ("C|pkC-base(anchor)", tc, PC, "lex", None, 0, None, None),
        ("C|pkC-rescue(anchor)", tc, d7.PROPOSERS["PEAKED-A"], "lex", TC, 16, TC, TC),
        ("C|pkC-inj-none", tc, PC, "lex", BAD, 16, BAD, TC),
        ("C|pkC-inj-afffirst", tc, PC, "aff", BAD, 16, BAD, TC),
    ]
    rec = {}
    for name, tasks, prop, rule, inj, N, a_inj, truth in plan:
        st, log = arm(tasks, prop, rule, inj, N)
        rec[name] = fields(tasks, st, log, a_inj, truth)
    n = 0
    bad = []
    for k, f in rec.items():
        for field, val in f.items():
            n += 1
            if frozen["cells"][k].get(field) != val:
                bad.append({"cell": k, "field": field,
                            "frozen": frozen["cells"][k].get(field), "recomputed": val})
    out = {"schema": "sidequest-cworld2-verify-v1", "frozen": args.frozen,
           "n_fields_checked": n, "n_mismatch": len(bad), "mismatches": bad[:30],
           "recomputed_levels": {k: v["level"] for k, v in rec.items()},
           "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VERIFY", n, "fields,", len(bad), "mismatch", flush=True)
    for m in bad[:10]:
        print("MISMATCH", m, flush=True)


if __name__ == "__main__":
    main()
