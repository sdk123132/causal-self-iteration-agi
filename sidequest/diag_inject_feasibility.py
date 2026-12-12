"""轻量静态诊断：为第八题（接管先导阈值 + 骨架通用性）选臂。

不占主线编号/锁/判词。只读复用 D13 冻结装置。
  1) R2 注入块 7616-7680（64 任务）上，s0 图的 23 骨架过门率；
  2) 每个骨架独占注入 16 步能否建立 w 先导（apply 计数）；
  3) 打印结果供 threshold_probe.py 选通用性轴骨架。
本地轻量跑（validate 64×23 ≈ 1472 次），不上 S100。
"""
from __future__ import annotations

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


def main():
    tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d13.D13_HASH_S0

    r2idx = d13.arm_indices()["R2"]  # range(7616,7680)
    idxs = list(r2idx)
    print(f"R2 block: {idxs[0]}..{idxs[-1]} n={len(idxs)}")

    # 1) 过门率（在 s0 图上，用每任务 E3 证据）
    passcnt = Counter()
    for i in idxs:
        ps = d13.compat_passset(s0[0], tasks[i])
        for j in ps:
            passcnt[d13.W_KEYS[j]] += 1
    n = len(idxs)
    print("\n=== s0 图 R2 块过门率（降序）===")
    for S, c in sorted(passcnt.items(), key=lambda kv: -kv[1]):
        print(f"  {str(S):14s} {c:3d}/{n} = {float(Fraction(c,n)):.3f}")
    zero = [S for S in d13.W_KEYS if passcnt[S] == 0]
    print(f"  过门率=0 骨架数: {len(zero)}")

    # 2) 每个骨架独占注入 16 步的 apply 计数（能否建先导）
    print("\n=== 独占注入 16 步 apply 次数（按 apply 降序）===")
    inj_results = []
    for S in d13.W_KEYS:
        state = s0
        applied = 0
        for idx in idxs[:d13.D13_INJECT_LEN]:
            task = tasks[idx]
            seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
            ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
            pool = (S,)
            chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
            ap = trace.applied_graph
            wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
            skel = tuple(built[wins[0]][0]) if (ap is not None and wins) else None
            if ap is not None and skel == S:
                applied += 1
            state = d7.transition(state, ap, skel)
        wS = int(state[1][ref._index(S)])
        inj_results.append((S, applied, wS))
    for S, applied, wS in sorted(inj_results, key=lambda x: -x[1]):
        print(f"  {str(S):14s} apply={applied:2d}/16  w_end={wS:3d}")

    out = {
        "schema": "sidequest-inject-feasibility-v1",
        "block": [idxs[0], idxs[-1] + 1],
        "pass_rate": {str(S): f"{passcnt[S]}/{n}" for S in d13.W_KEYS},
        "inject16": [{"skeleton": str(S), "apply": a, "w_end": w} for S, a, w in inj_results],
    }
    dst = ROOT / "sidequest" / "results" / "inject_feasibility.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
