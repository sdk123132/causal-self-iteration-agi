"""旁路第十七题静态诊断：skeleton_status 在 E6/E3 点上的逐任务形态（本地只读，不落正式产物）。"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "logs" / "automation"))
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)

tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
print("tasks generated", len(tasks), flush=True)

sample = list(range(*d13.D13_HOLDOUT))[::32][:8]
for idx in sample:
    task = tasks[idx]
    spec = task["spec"]
    sup, co = spec["support"], spec["coeffs"]
    for evname in ("E6", "E3"):
        ev = task["evidence"][evname]
        pts = [(e.observations["r"], e.expected["m"]) for e in ev]
        # 真值口径核对
        mism = [(rr, mm) for rr, mm in pts
                if mm != sum(c * rr ** p for c, p in zip(co, sup))]
        st_t, co_t = r.skeleton_status(pts, TRUTH)
        st_b, co_b = r.skeleton_status(pts, BAD)
        # 真多项式值 vs 观测
        print(f"--- task {idx} spec={list(sup)}x{co} ev={evname} npts={len(pts)}")
        print(f"    truth_vs_obs_mismatch={mism[:3]} status_truth={st_t} coeff_truth={co_t}")
        print(f"    status_bad={st_b} coeff_bad={co_b}")
        if st_t == "unique":
            l1 = sum(abs(c) for c in co_t)
        else:
            l1 = None
        # 谁是 unique
        uniques = []
        for S in r.SK:
            st, c2 = r.skeleton_status(pts, S)
            if st == "unique":
                uniques.append((S, sum(abs(c) for c in c2)))
        uniques.sort(key=lambda x: x[1])
        print(f"    n_unique={len(uniques)} top3={uniques[:3]}")
