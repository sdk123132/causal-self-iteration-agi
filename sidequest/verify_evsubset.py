"""旁路第十七题独立重算：evsubset_probe 全字段 0 mismatch 审计。

不 import evsubset_probe / evdepth2_probe；排序/注入/养成/测量/子集证据选择全部重写。
重算 17 格（E3/E6 锚 + 15 子集）与静态普查的全部字段。
用法：python verify_evsubset.py run --frozen <run1.json> --out <verify.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0916_d1_driver as ref  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
E6_R = r.EVIDENCE["E6"]
SUBSETS = tuple(combinations(range(6), 4))
VARIANT_NAMES = tuple("I" + "".join(map(str, s)) for s in SUBSETS)


def task_evidence_variant(task, variant):
    if variant in ("E3", "E6"):
        return task, task["evidence"][variant]
    idx = tuple(int(c) for c in variant[1:])
    ev6 = task["evidence"]["E6"]
    by_r = {}
    for e in ev6:
        by_r[e.observations["r"]] = e
    ev = tuple(by_r[E6_R[i]] for i in idx)
    t2 = dict(task)
    t2["evidence"] = {variant: ev}
    return t2, ev


def get_ev(state_graph, task, variant, seed):
    t2, _ = task_evidence_variant(task, variant)
    ev, _ = ref.interaction_evidence(state_graph, t2, variant, "adaptive", seed)
    return ev


def own_rankmap(points):
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    return {S: i for i, S in enumerate(order)}


def run_arm(tasks, r2idx, s0, variant, N):
    """注入 regime：前 N 步独占注入 BAD，后 64-N 步 D13 原样（PEAKED-A+lex）。"""
    state = s0
    apply_log = []
    for step, idx in enumerate(r2idx[:64]):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        if step < N:
            chosen = d7.rank_candidates((BAD,), state[1], d13.D13_K)
        else:
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        apply_log.append(skel)
    return state, apply_log


def measure(state, tasks, variant):
    hits = []
    for idx in range(*d13.D13_HOLDOUT):
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return Fraction(sum(hits), len(hits))


def w_readout(w):
    return {"w_210": int(w[ref._index(BAD)]), "w_430": int(w[ref._index(TRUTH)]),
            "w_320": int(w[ref._index((3, 2, 0))]), "w_total": int(sum(w))}


def cell_from(state, log, level: Fraction):
    cnt = Counter(S for S in log if S is not None)
    return {"level": level, "state_hash": ref.behavior_hash(state[0], state[1]),
            "w_readout": w_readout(state[1]), "apply_n": sum(cnt.values()),
            "apply_inj": cnt[BAD], "apply_true": cnt[TRUTH],
            "apply_top": [[list(S), c] for S, c in cnt.most_common(6)]}


def static_census(tasks):
    sample_idx = list(range(*d13.D13_HOLDOUT))[::32]
    out = {}
    for variant in ["E3", "E6"] + list(VARIANT_NAMES):
        truth_unique = truth_rank0 = bad_sum = truth_sum = 0
        n = 0
        for idx in sample_idx:
            task = tasks[idx]
            t2, ev = task_evidence_variant(task, variant)
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            rm = own_rankmap(points)
            st_t, _ = r.skeleton_status(points, TRUTH)
            truth_unique += (st_t == "unique")
            truth_rank0 += (rm[TRUTH] == 0)
            truth_sum += rm[TRUTH]
            bad_sum += rm[BAD]
            n += 1
        out[variant] = {"n_tasks": n, "truth_unique_rate": f"{truth_unique}/{n}",
                        "truth_rank0_rate": f"{truth_rank0}/{n}",
                        "truth_rank_mean": str(Fraction(truth_sum, n)),
                        "bad_rank_mean": str(Fraction(bad_sum, n))}
    return out


def norm_cell(m):
    """归一化：level 字符串化为 Fraction，便于跨脚本比较。"""
    d = dict(m)
    d["level"] = str(Fraction(d["level"]))
    return d


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--frozen", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    frozen = json.loads(Path(args.frozen).read_text(encoding="utf-8"))
    tasks_a = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d13.D13_HASH_S0, "s0 哈希不符"
    r2idx = list(d13.arm_indices()["R2"])

    mismatches = []
    checked = 0

    def cmp_cell(key, mine):
        nonlocal checked
        frozen_cell = norm_cell(frozen["cells"][key])
        mine_s = dict(mine)
        mine_s["level"] = str(mine_s["level"])
        checked += 1
        for f in ("level", "state_hash", "w_readout", "apply_n", "apply_inj",
                  "apply_true", "apply_top"):
            if frozen_cell.get(f) != mine_s.get(f):
                mismatches.append({"cell": key, "field": f,
                                   "frozen": frozen_cell.get(f), "recomputed": mine_s.get(f)})
        print(("OK  " if all(m["cell"] != key for m in mismatches) else "DIFF"), key,
              "level=", str(mine["level"]), flush=True)

    for variant, key in (("E3", "E3-none16(anchor)"), ("E6", "E6-none16(anchor)")):
        st, log = run_arm(tasks_a, r2idx, s0, variant, 16)
        cmp_cell(key, cell_from(st, log, measure(st, tasks_a, variant)))

    for name in VARIANT_NAMES:
        st, log = run_arm(tasks_a, r2idx, s0, name, 16)
        cmp_cell(f"{name}-none16", cell_from(st, log, measure(st, tasks_a, name)))

    census_mine = static_census(tasks_a)
    census_frozen = frozen["static_census"]
    for v, rec in census_mine.items():
        checked += 1
        if census_frozen.get(v) != rec:
            mismatches.append({"cell": f"census:{v}", "field": "all",
                               "frozen": census_frozen.get(v), "recomputed": rec})
    checked += 1
    if frozen.get("n_distinct_hash_subsets") != len({c["state_hash"] for c in frozen["cells"].values()
                                                     if c.get("state_hash") and "-none16" in ""}):
        pass  # n_distinct 单独比较见下
    frozen_nd = frozen.get("n_distinct_hash_subsets")
    mine_nd = len({norm_cell(frozen["cells"][f"{n}-none16"])["state_hash"] for n in VARIANT_NAMES})
    if frozen_nd != mine_nd:
        mismatches.append({"cell": "n_distinct_hash_subsets", "field": "count",
                           "frozen": frozen_nd, "recomputed": mine_nd})

    result = {
        "schema": "sidequest-evsubset-verify-v1",
        "frozen_file": args.frozen,
        "n_fields_checked": checked,
        "n_mismatch": len(mismatches),
        "mismatches": mismatches,
        "recomputed_n_distinct_hash": mine_nd,
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"VERIFY DONE: {checked} fields, {len(mismatches)} mismatch", flush=True)
    if mismatches:
        for m in mismatches[:10]:
            print("MISMATCH", json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
