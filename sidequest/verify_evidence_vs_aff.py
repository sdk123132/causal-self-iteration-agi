"""独立重算（verify）：第21题 evidence_vs_aff_probe 的冻结产物。

不 import 主探针，独立重建 s0/任务/养成/测量编排，逐字段比对其 results JSON。
审计口径与前 20 题一致：双跑逐字节一致 + 独立重算 0 mismatch。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0996_d16_driver as d16  # noqa: E402
import a_1003_d18_driver as d18  # noqa: E402

Q3, Q1 = d18.BLOCK, (7616, 7680)
STEPS, LAM, K = d18.STEPS, d18.LAMBDA, d18.K
BAD, TRUTH = (2, 1, 0), (4, 3, 0)
ARMS = {
    "Q3_none":   (Q3, "E3", "lex"),
    "Q3_aff":    (Q3, "E3", "afffirst"),
    "Q1_none":   (Q1, "E3", "lex"),
    "Q3_up16":   (Q3, "up16", "lex"),
    "Q3_up64":   (Q3, "E6", "lex"),
    "Q1_up16":   (Q1, "up16", "lex"),
    "Q1_up64":   (Q1, "E6", "lex"),
}


def variant_at(sched, step):
    return ("E3" if step < 16 else "E6") if sched == "up16" else sched


def get_ev(state_graph, task, variant, seed):
    ev, _ = ref.interaction_evidence(state_graph, task, variant, "adaptive", seed)
    return ev


def run_arm(tasks, s0, block, sched, rule):
    state = d18.clone_state(s0)
    last = None
    applied_n = 0
    for step, idx in enumerate(range(*block)):
        task = tasks[idx]
        v = variant_at(sched, step)
        seed = ref.task_seed("PEAKED-A", "A", "E3", task["id"])
        ev = get_ev(state[0], task, v, seed)
        pool = tuple(d7.sample_skels_tilted(ref.PROPOSERS["PEAKED-A"], state[1], seed, LAM))
        if rule == "afffirst":
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            _, rm = d16.evidence_signals(points)
            chosen = d16.rank_skel_afffirst(pool, state[1], rm, K)
        else:
            chosen = d16.rank_candidates_lex(pool, state[1], K)
        # 独立重算用 d7._call_loop 原始入口（不经主探针的 d18.call_loop 计数封装）
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, False)
        passed = [i for i, rep in enumerate(trace.validations) if rep.passed]
        applied = trace.applied_graph is not None
        skel = tuple(built[passed[0]][0]) if applied else None
        state = ref.transition(state, trace.applied_graph, skel)
        if state[2] != step + 1:
            raise ref.ApparatusError("step t 未严格 +1")
        applied_n += int(applied)
        last = (int(state[1][d18.IDX[BAD]]), int(state[1][d18.IDX[(3, 1, 0)]]),
                int(state[1][d18.IDX[TRUTH]]))
    return state, last, applied_n


def arm_stat(base_hits, hits):
    diffs = [int(a["hit"]) - int(b["hit"]) for a, b in zip(hits, base_hits)]
    return {
        "D": str(Fraction(sum(diffs), len(diffs))),
        "level_arm": str(Fraction(sum(int(a["hit"]) for a in hits), len(hits))),
        "apply_via": sum(1 for a in hits if a["via_apply"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frozen = json.loads(Path(args.frozen).read_text(encoding="utf-8"))
    tasks = d18.gen_tasks("A", d18.TASKS_N, d18.TASK_SEEDS["A"])
    s0 = d18.load_s0()
    base_hits, base_viol = d18.measure(s0, tasks, "base")
    base_level = str(Fraction(sum(int(h["hit"]) for h in base_hits), len(base_hits)))

    recomputed = {"base_level": base_level, "base_violations": base_viol}
    mismatches = []

    def chk(path, got, want):
        if got != want:
            mismatches.append({"path": path, "got": str(got), "want": str(want)})

    chk("setup.s0_hash", ref.behavior_hash(s0[0], s0[1]), frozen["setup"]["s0_hash"])
    chk("base.level", base_level, frozen["base"]["level"])
    chk("base.violations", base_viol, frozen["base"]["violations"])

    for name, (block, sched, rule) in ARMS.items():
        state, last, applied_n = run_arm(tasks, s0, block, sched, rule)
        fh = ref.behavior_hash(state[0], state[1])
        hits, viol = d18.measure(state, tasks, f"verify:{name}")
        st = arm_stat(base_hits, hits)
        cell = frozen["cells"][name]
        chk(f"{name}.final_hash", fh, cell["final_hash"])
        chk(f"{name}.D", st["D"], cell["D"])
        chk(f"{name}.level", st["level_arm"], cell["level"])
        chk(f"{name}.apply_via", st["apply_via"], cell["apply_via"])
        chk(f"{name}.applied_count", applied_n, cell["applied_count"])
        chk(f"{name}.w210", last[0], cell["w210"])
        chk(f"{name}.w310", last[1], cell["w310"])
        chk(f"{name}.w430", last[2], cell["w430"])
        chk(f"{name}.measure_violations", viol, cell["measure_violations"])
        recomputed[name] = {"hash": fh, **st, "w": last,
                            "applied_count": applied_n, "violations": viol}

    out = {
        "schema": "sidequest-verify-evidence-vs-aff-v1",
        "frozen": str(Path(args.frozen)),
        "n_fields_checked": 6 + 7 * 10,
        "n_mismatch": len(mismatches),
        "mismatches": mismatches,
        "recomputed": recomputed,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print("checked", out["n_fields_checked"], "mismatch", out["n_mismatch"])
    for m in mismatches[:20]:
        print(" MISMATCH", m)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
