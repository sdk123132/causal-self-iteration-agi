"""独立重算第十六题（不 import 主探针）：6 格全字段重算，PEAKED-B 独立构造。

用法：python verify_bworld3.py --result sidequest/results/bworld3_s100_run1.json --out sidequest/results/bworld3_verify.json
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

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0872_driver as r  # noqa: E402

BAD = (2, 1, 0)
TRUTH_B = (3, 2, 0)
LAM = d7.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
B_BLOCK = range(64, 128)
B_HOLDOUT = range(800, 1600)


# PEAKED-B 独立构造（写法不同、分布相同：峰 0.9，其余 22 骨架各 1/220）
def peaked_b():
    probs = {}
    for S in r.SK:
        probs[S] = Fraction(9, 10) if S == TRUTH_B else Fraction(1, 220)
    return probs


def ev_signals(points):
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        sig[S] = (TIER[st], sum(abs(c) for c in co) if co is not None else BIG)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    return {S: i for i, S in enumerate(order)}


def rank_rule(pool, w, rule, rankmap):
    def key(raw):
        S = tuple(raw)
        if rule == "afffirst":
            return (rankmap[S], -w[ref._index(S)], S)
        return (-w[ref._index(S)], S)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d7.D7_K])


def run_arm(tasks_b, s0, probs, rule, inj, N):
    state = s0
    log = []
    for step, idx in enumerate(B_BLOCK):
        task = tasks_b[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        if step < N:
            chosen = d7.rank_candidates((inj,), state[1], d7.D7_K)
        else:
            pool = d7.sample_skels_tilted(probs, state[1], seed, LAM)
            if rule == "lex":
                chosen = d7.rank_candidates(pool, state[1], d7.D7_K)
            else:
                rankmap = ev_signals([(e.observations["r"], e.expected["m"]) for e in ev])
                chosen = rank_rule(pool, state[1], rule, rankmap)
        tr, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d7.D7_ABSTAIN)
        ap = tr.applied_graph
        wins = [i for i, rep in enumerate(tr.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (ap is not None and wins) else None
        state = d7.transition(state, ap, skel)
        log.append(skel)
    return state, log


def measure(state, tasks_b):
    hits = []
    for idx in B_HOLDOUT:
        task = tasks_b[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d7.D7_K)
        snap = ref.holdout_snapshot(state)
        tr, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = tr.applied_graph if tr.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = json.loads(Path(args.result).read_text(encoding="utf-8"))
    cells_ref = res["cells"]

    _, tasks_b = d7._tasks()
    s0 = (tasks_b[B_BLOCK[0]]["wrong"], ref.empty_w(), 0)

    probs_b = peaked_b()
    # 分布等价断言：与主探针的 (0.9, 其余均摊) 逐键相同
    assert probs_b[TRUTH_B] == Fraction(9, 10)
    assert all(v == Fraction(1, 220) for S, v in probs_b.items() if S != TRUTH_B)
    assert float(sum(probs_b.values())) == 1.0

    plan = [
        ("pkB-none", probs_b, "lex", None, 0),
        ("pkB-inj-none", probs_b, "lex", BAD, 16),
        ("pkB-inj-afffirst", probs_b, "afffirst", BAD, 16),
        ("pkB-rescue", probs_b, "lex", TRUTH_B, 16),
        ("pkA-inj-none(anchor)", d7.PROPOSERS["PEAKED-A"], "lex", BAD, 16),
        ("pkA-inj-afffirst(anchor)", d7.PROPOSERS["PEAKED-A"], "afffirst", BAD, 16),
    ]

    mismatches = []
    checked = 0
    for key, probs, rule, inj, N in plan:
        st, log = run_arm(tasks_b, s0, probs, rule, inj, N)
        w = st[1]
        cnt = Counter(S for S in log if S is not None)
        got = {
            "level": measure(st, tasks_b),
            "state_hash": ref.behavior_hash(st[0], st[1]),
            "w_readout": {"w_210": int(w[ref._index(BAD)]), "w_320": int(w[ref._index(TRUTH_B)]),
                          "w_430": int(w[ref._index((4, 3, 0))]), "w_total": int(sum(w))},
            "apply_n": sum(cnt.values()), "apply_inj": cnt[inj] if inj else 0,
            "apply_true": cnt[TRUTH_B],
        }
        ref_cell = cells_ref[key]
        for f, v in got.items():
            checked += 1
            gv = ref_cell.get(f)
            if isinstance(v, dict):
                ok = all(str(gv.get(k2)) == str(v2) for k2, v2 in v.items())
            else:
                ok = str(gv) == str(v)
            if not ok:
                mismatches.append({"cell": key, "field": f, "expect": str(v), "got": str(gv)})
        print(key, "verified", flush=True)

    out = {"schema": "sidequest-bworld3-verify-v1", "fields_checked": checked,
           "mismatch_count": len(mismatches), "mismatches": mismatches,
           "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "result_sha256": hashlib.sha256(Path(args.result).read_bytes()).hexdigest()}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VERIFY", "checked", checked, "mismatch", len(mismatches), flush=True)
    print("WRITTEN", args.out, flush=True)


if __name__ == "__main__":
    main()
