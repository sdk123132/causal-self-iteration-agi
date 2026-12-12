"""独立重算第十五题（不 import 主探针）：18 格 level/hash/w/apply 全字段重算。

用法：python verify_evdepth2.py --result sidequest/results/evdepth2_s100_run1.json --out sidequest/results/evdepth2_verify.json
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
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402
import q3_mitigation_probe as q3  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
B_BLOCK = range(64, 128)
B_HOLDOUT = range(800, 1600)


def task_with_evidence(task, variant):
    if variant in ("E3", "E6"):
        return task
    src = "E6" if variant.startswith("E6sub") else "E3"
    n = int(variant.replace("E6sub", "").replace("E3sub", ""))
    t2 = dict(task)
    t2["evidence"] = {variant: task["evidence"][src][:n]}
    return t2


def get_ev(graph, task, variant, seed):
    ev, _ = ref.interaction_evidence(graph, task_with_evidence(task, variant), variant, "adaptive", seed)
    return ev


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
        if rule == "aff":
            return (-w[ref._index(S)], rankmap[S], S)
        return (-w[ref._index(S)], S)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d13.D13_K])


def grow(state, tasks, idxs, variant, rule, inj, N, K, abstain):
    log = []
    for step, idx in enumerate(idxs):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        if step < N:
            chosen = d7.rank_candidates((inj,), state[1], K)
        else:
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            if rule == "lex":
                chosen = d7.rank_candidates(pool, state[1], K)
            else:
                rankmap = ev_signals([(e.observations["r"], e.expected["m"]) for e in ev])
                chosen = rank_rule(pool, state[1], rule, rankmap)
        tr, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, abstain)
        ap = tr.applied_graph
        wins = [i for i, rep in enumerate(tr.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (ap is not None and wins) else None
        state = d7.transition(state, ap, skel)
        log.append(skel)
    return state, log


def hold(state, tasks, idxs, variant, K):
    hits = []
    for idx in idxs:
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], K)
        snap = ref.holdout_snapshot(state)
        tr, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = tr.applied_graph if tr.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def readout(state, log, inj, truth):
    w = state[1]
    cnt = Counter(S for S in log if S is not None)
    return {"level": None, "state_hash": ref.behavior_hash(state[0], state[1]),
            "w_readout": {"w_210": int(w[ref._index(BAD)]), "w_430": int(w[ref._index(TRUTH)]),
                          "w_320": int(w[ref._index((3, 2, 0))]), "w_total": int(sum(w))},
            "apply_n": sum(cnt.values()), "apply_inj": cnt[inj], "apply_true": cnt[truth],
            "apply_top": [[list(S), c] for S, c in cnt.most_common(6)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = json.loads(Path(args.result).read_text(encoding="utf-8"))
    cells_ref = res["cells"]

    tasks_a = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    _, tasks_b = d7._tasks()
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d13.D13_HASH_S0
    r2idx = list(d13.arm_indices()["R2"])
    s0b = (tasks_b[B_BLOCK[0]]["wrong"], ref.empty_w(), 0)

    mismatches = []
    checked = 0

    def cmp(key, fields):
        nonlocal checked
        got = cells_ref[key]
        for f, v in fields.items():
            checked += 1
            gv = got.get(f)
            if isinstance(v, dict):
                ok = all(str(gv.get(k2)) == str(v2) for k2, v2 in v.items())
            else:
                ok = str(gv) == str(v)
            if not ok:
                mismatches.append({"cell": key, "field": f, "expect": str(v), "got": str(gv)})

    # Part A：E6sub5 / E6sub4
    # 口径对齐主探针：apply_inj 一律数 BAD（rescue 臂里它是"塌陷骨架被应用次数"诊断值），
    # apply_true 数 TRUTH；注入骨架由臂定义决定，不影响计数口径。
    for variant in ("E6sub5", "E6sub4"):
        lv = hold(s0, tasks_a, range(*d13.D13_HOLDOUT), variant, d13.D13_K)
        cmp(f"{variant}-base", {"level": lv})
        for arm, rule, inj in (("none16", "lex", BAD), ("aff16", "aff", BAD),
                               ("afffirst16", "afffirst", BAD), ("rescue16", "lex", TRUTH)):
            st, log = grow(s0, tasks_a, r2idx[:64], variant, rule, inj, 16, d13.D13_K, d13.D13_ABSTAIN)
            rd = readout(st, log, BAD, TRUTH)
            rd["level"] = hold(st, tasks_a, range(*d13.D13_HOLDOUT), variant, d13.D13_K)
            cmp(f"{variant}-{arm}", rd)
        print("partA", variant, "done", flush=True)

    # Part B：B 世界
    lv = hold(s0b, tasks_b, B_HOLDOUT, "E6", d7.D7_K)
    cmp("B-E6-base", {"level": lv})
    for arm, rule, inj in (("none16", "lex", BAD), ("afffirst16", "afffirst", BAD)):
        st, log = grow(s0b, tasks_b, B_BLOCK, "E6", rule, inj, 16, d7.D7_K, d7.D7_ABSTAIN)
        rd = readout(st, log, inj, (3, 2, 0))
        rd["level"] = hold(st, tasks_b, B_HOLDOUT, "E6", d7.D7_K)
        cmp(f"B-E6-{arm}", rd)
    st, log = grow(s0b, tasks_b, B_BLOCK, "E6", "lex", (3, 2, 0), 16, d7.D7_K, d7.D7_ABSTAIN)
    rd = readout(st, log, BAD, (3, 2, 0))
    rd["level"] = hold(st, tasks_b, B_HOLDOUT, "E6", d7.D7_K)
    cmp("B-E6-rescue16", rd)
    st, log = grow(s0b, tasks_b, B_BLOCK, "E3", "lex", BAD, 16, d7.D7_K, d7.D7_ABSTAIN)
    rd = readout(st, log, BAD, (3, 2, 0))
    rd["level"] = hold(st, tasks_b, B_HOLDOUT, "E3", d7.D7_K)
    cmp("B-none16-E3(anchor)", rd)
    print("partB done", flush=True)

    # Part C：Q3
    for variant, rule, key in (("E3", "lex", "q3-none-E3(anchor)"),
                               ("E6", "lex", "q3-none-E6"),
                               ("E6", "afffirst", "q3-afffirst-E6")):
        st, log = grow(s0, tasks_a, q3.Q3, variant, rule, BAD, 0, d7.D7_K, d7.D7_ABSTAIN)
        rd = readout(st, log, BAD, TRUTH)
        rd["level"] = hold(st, tasks_a, q3.HOLDOUT, variant, d7.D7_K)
        cmp(key, rd)
    print("partC done", flush=True)

    out = {"schema": "sidequest-evdepth2-verify-v1", "fields_checked": checked,
           "mismatch_count": len(mismatches), "mismatches": mismatches,
           "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "result_sha256": hashlib.sha256(Path(args.result).read_bytes()).hexdigest()}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VERIFY", "checked", checked, "mismatch", len(mismatches), flush=True)
    print("WRITTEN", args.out, flush=True)


if __name__ == "__main__":
    main()
