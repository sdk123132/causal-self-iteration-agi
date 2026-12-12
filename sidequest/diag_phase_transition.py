"""本地轻量诊断：为什么 N=1 不接管、N=2 就接管——追踪 w_210 逐步演化。

不占 S100（养成 64 步无留出，纯本地几秒）。逐步记录：
  - 注入步 w_210 值
  - 后 63/62 步每步 chosen 是否含 (2,1,0)、是否 apply
  - w_210 / w_430 演化轨迹
找出「(2,1,0) 从旁观者变垄断者」的精确步数，验证 D13「先导竞赛」的临界点。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402

BAD = (2, 1, 0)
TRUTH = (4, 3, 0)
LAM = d13.LAMBDA


def trace(N, inj_skel=BAD):
    tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    r2idx = list(d13.arm_indices()["R2"])
    state = s0
    rows = []
    for step, idx in enumerate(r2idx[:64]):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        if step < N:
            pool = (inj_skel,)
            phase = "INJECT"
        else:
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            phase = "POST"
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        trace_r, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace_r.applied_graph
        wins = [i for i, rep in enumerate(trace_r.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        w210 = int(state[1][ref._index(BAD)])
        w430 = int(state[1][ref._index(TRUTH)])
        rows.append({"step": step+1, "phase": phase, "bad_in_pool": BAD in pool,
                     "bad_in_chosen": BAD in chosen, "applied": str(skel),
                     "w210_before": w210, "w430_before": w430})
        state = d7.transition(state, applied, skel)
    return rows


def main():
    for N in (1, 2, 3):
        rows = trace(N)
        print(f"\n=== N={N} 注入 {BAD} ===")
        print("注入步: w210 初值 ->", [r["w210_before"] for r in rows[:N]])
        # 找 (2,1,0) 首次 apply、首次垄断
        applies = [r["step"] for r in rows if r["applied"] == str(BAD)]
        first_post_apply = [s for s in applies if s > N]
        print(f"(2,1,0) apply 步: 全部 {applies}")
        print(f"  注入外首次 apply: {first_post_apply[0] if first_post_apply else '无'}")
        # w210 轨迹关键点
        traj = [(r["step"], r["w210_before"]) for r in rows]
        print(f"w210 轨迹(step,val): {traj[::8]} ... final={state_w(rows)}")
        # 真骨架 w430 轨迹
        traj430 = [(r["step"], r["w430_before"]) for r in rows]
        print(f"w430 轨迹(step,val): {traj430[::8]}")


def state_w(rows):
    # 末态 w210 = 最后一步 before + 该步是否 apply
    last = rows[-1]
    return last["w210_before"] + (1 if last["applied"] == str(BAD) else 0)


if __name__ == "__main__":
    main()
