"""旁路第十八题独立重算：evupgrade_probe 全字段 0 mismatch 审计。

不 import evupgrade_probe / evdepth2_probe；调度养成/双口径测量/读数全部重写。
重算 11 个 K 格的全部字段（level(E6)、level_e3_readout、state_hash、w_readout、
apply_n、apply_inj、apply_true、apply_top）。
用法：python verify_evupgrade.py run --frozen <run.json> --out <verify.json>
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
import a_0987_d13_driver as d13  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
KS = (0, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64)


def get_ev(state_graph, task, variant, seed):
    ev, _ = ref.interaction_evidence(state_graph, task, variant, "adaptive", seed)
    return ev


def run_arm(tasks, r2idx, s0, k_switch):
    state = s0
    apply_log = []
    for step, idx in enumerate(r2idx[:64]):
        task = tasks[idx]
        variant = "E3" if step < k_switch else "E6"
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        if step < 16:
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


def cell_from(state, log, level: Fraction):
    cnt = Counter(S for S in log if S is not None)
    w = state[1]
    return {"level": str(level),
            "level_e3_readout": None,  # 由调用方填
            "state_hash": ref.behavior_hash(state[0], state[1]),
            "w_readout": {"w_210": int(w[ref._index(BAD)]),
                          "w_430": int(w[ref._index(TRUTH)]),
                          "w_320": int(w[ref._index((3, 2, 0))]),
                          "w_total": int(sum(w))},
            "apply_n": sum(cnt.values()), "apply_inj": cnt[BAD], "apply_true": cnt[TRUTH],
            "apply_top": [[list(S), c] for S, c in cnt.most_common(6)]}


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
    n_fields = 0

    for k in KS:
        key = f"K{k}"
        st, log = run_arm(tasks_a, r2idx, s0, k)
        mine = cell_from(st, log, measure(st, tasks_a, "E6"))
        mine["level_e3_readout"] = str(measure(st, tasks_a, "E3"))
        fc = frozen["cells"][key]
        for f in ("level", "level_e3_readout", "state_hash", "w_readout", "apply_n",
                  "apply_inj", "apply_true", "apply_top"):
            n_fields += 1
            fv, mv = fc.get(f), mine.get(f)
            if f == "level":
                fv = str(Fraction(fv))
            if fv != mv:
                mismatches.append({"cell": key, "field": f, "frozen": fv, "recomputed": mv})
        print(("OK  " if all(m["cell"] != key for m in mismatches) else "DIFF"), key,
              "level=", mine["level"], "e3=", mine["level_e3_readout"], flush=True)

    result = {
        "schema": "sidequest-evupgrade-verify-v1",
        "frozen_file": args.frozen,
        "n_fields_checked": n_fields,
        "n_mismatch": len(mismatches),
        "mismatches": mismatches,
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"VERIFY DONE: {n_fields} fields, {len(mismatches)} mismatch", flush=True)
    if mismatches:
        for m in mismatches[:10]:
            print("MISMATCH", json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
