"""独立重算 tiebreak_probe 的结果：不 import tiebreak_probe，重写规则排序/注入/养成/测量。

复用封存驱动 a_0872/a_0916/a_0967/a_0987（与主线 D7-D13 独立性口径一致）。
逐臂比对 state_hash / level / w_readout / apply_inj / apply_top 五字段 + base level。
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
import a_0872_driver as r  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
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


def rule_key(rule):
    def key(S, w, sig, rankmap):
        S = tuple(S)
        tier, l1 = sig[S]
        if rule == "lex":
            return (-w[ref._index(S)], S)
        if rule == "aff":
            return (-w[ref._index(S)], rankmap[S], S)
        if rule == "affr":
            return (-w[ref._index(S)], -rankmap[S], S)
        if rule == "afffirst":
            return (rankmap[S], -w[ref._index(S)], S)
        if rule == "mdl":
            return (-w[ref._index(S)], tier, l1, S)
        raise ValueError(rule)
    return key


def one_step(state, tasks, idx, mode, inj_skel, N, keyfn):
    """mode='inject'（step<N 注入窗）或 'grow'（后段倾斜采样+规则排序）。"""
    task = tasks[idx]
    seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
    ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
    if mode == "inject":
        chosen = d7.rank_candidates((inj_skel,), state[1], d13.D13_K)
    else:
        points = [(e.observations["r"], e.expected["m"]) for e in ev]
        sig, rankmap = evidence_signals(points)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
        chosen = tuple(sorted((tuple(S) for S in pool), key=lambda S: keyfn(S, state[1], sig, rankmap))[:d13.D13_K])
    trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
    applied = trace.applied_graph
    wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
    skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
    return d7.transition(state, applied, skel), skel


def run_arm(tasks, r2idx, s0, inj_skel, N, rule):
    keyfn = rule_key(rule)
    state = s0
    apply_log = []
    for step, idx in enumerate(r2idx[:64]):
        state, skel = one_step(state, tasks, idx,
                               "inject" if step < N else "grow",
                               inj_skel, N, keyfn)
        apply_log.append(skel)
    return state, apply_log


def measure(state, tasks):
    hits = []
    for idx in range(*d13.D13_HOLDOUT):
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def w_readout(state):
    w = state[1]
    return {"w_210": int(w[ref._index(BAD)]), "w_430": int(w[ref._index(TRUTH)]),
            "w_total": int(sum(w))}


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

    fields = ("state_hash", "level", "w_readout", "apply_inj", "apply_top")
    mismatches = []
    checked = 0
    recomputed = {}
    for arm, row in sorted(stored["cells"].items()):
        inj = tuple(row["inject_skel"])
        N = int(row["inject_len"])
        rule = row["rule"]
        state, apply_log = run_arm(tasks, r2idx, s0, inj, N, rule)
        cnt = Counter(S for S in apply_log if S is not None)
        got = {
            "state_hash": ref.behavior_hash(state[0], state[1]),
            "level": measure(state, tasks),
            "w_readout": w_readout(state),
            "apply_inj": cnt[inj],
            "apply_top": canon_top(cnt),
        }
        recomputed[arm] = got
        for f in fields:
            checked += 1
            if str(got[f]) != str(row[f]):
                mismatches.append({"arm": arm, "field": f,
                                   "stored": str(row[f]), "recomputed": str(got[f])})
    base_lv = measure(s0, tasks)
    checked += 1
    if str(base_lv) != str(stored["base"]["level"]):
        mismatches.append({"arm": "base", "field": "level",
                           "stored": stored["base"]["level"], "recomputed": base_lv})

    out = {
        "schema": "sidequest-tiebreak-verify-v1",
        "note": "独立重算（不 import tiebreak_probe）；逐臂 5 字段 + base level + s0 hash。",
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
