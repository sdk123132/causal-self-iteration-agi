"""旁路第十七题补充诊断（修正普查口径）：按「任务自身 spec 骨架」与「坏骨架可满足率」重算静态信号。

机制修正假设（F9'' ）：
  E3→4 点相变的真正机制不是「真骨架变唯一」，而是「冒名骨架 (2,1,0) 的整数可满足性
  崩溃」：E3 三点秩亏 family 让 (2,1,0) 在多数任务上可满足（过门积累 w）；4 点过定后
  (2,1,0) 在多数任务上 inconsistent（被四关挡住），正反馈切断。
预测：
  P1 E3 下 BAD 可满足率（unique|family）显著高；15 个 4 点子集下显著低。
  P2 4 点子集间 BAD 可满足率差异可解释动态注入次数差（inj: 1 vs 3 vs 9）。
  P3 任务自身 spec 骨架在 E6/E6sub4 下 unique 率 ≈ 100%（真骨架识别无碍）。
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "logs" / "automation"))
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402
from evsubset_probe import SUBSETS, VARIANT_NAMES, task_with_evidence_ix  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)

tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
sample = list(range(*d13.D13_HOLDOUT))[::32]
print("tasks", len(tasks), "sample", len(sample), flush=True)

out = {}
variants = ["E3", "E6"] + list(VARIANT_NAMES)
for variant in variants:
    spec_unique = spec_satisf = bad_satisf = 0
    spec_rank_sum = bad_rank_sum = 0
    n = 0
    for idx in sample:
        task = tasks[idx]
        t2 = task_with_evidence_ix(task, variant)
        pts = [(e.observations["r"], e.expected["m"]) for e in t2["evidence"][variant]]
        spec = tuple(task["spec"]["support"])
        # 任务自身 spec 骨架
        st_s, _ = r.skeleton_status(pts, spec)
        if st_s == "unique":
            spec_unique += 1
        if st_s in ("unique", "family"):
            spec_satisf += 1
        # 坏骨架可满足率
        st_b, _ = r.skeleton_status(pts, BAD)
        if st_b in ("unique", "family"):
            bad_satisf += 1
        # 秩（tier, L1）排序
        sig = {}
        for S in r.SK:
            st, co = r.skeleton_status(pts, S)
            l1 = sum(abs(c) for c in co) if co is not None else 10 ** 9
            sig[S] = ({"unique": 0, "family": 1, "inconsistent": 2}[st], l1)
        order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
        rank = {S: i for i, S in enumerate(order)}
        spec_rank_sum += rank.get(spec, -1)
        bad_rank_sum += rank[BAD]
        n += 1
    out[variant] = {
        "n_tasks": n,
        "spec_unique_rate": f"{spec_unique}/{n}",
        "spec_satisfiable_rate": f"{spec_satisf}/{n}",
        "bad_satisfiable_rate": f"{bad_satisf}/{n}",
        "spec_rank_mean": round(spec_rank_sum / n, 2),
        "bad_rank_mean": round(bad_rank_sum / n, 2),
    }
    print(variant, out[variant], flush=True)

dst = ROOT / "sidequest" / "results" / "evsubset_static_census2.json"
dst.write_text(json.dumps({"schema": "sidequest-evsubset-census2-v1", "census": out},
                          ensure_ascii=False, indent=2), encoding="utf-8")
print("WRITTEN", dst, flush=True)
