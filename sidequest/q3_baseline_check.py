"""轻量复现 D12 Q3 塌陷：骨架级 w 在 7744-7808 养成后 D 是否塌到近 base。

只读复用 a_0984_d12_driver 的起点重建与流程，只跑 Q3 一个臂，留出取 200 任务快查方向。
不改主线任何文件。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0984_d12_driver as d12  # noqa: E402

tasks = d12.gen_tasks("A", d12.D12_TASKS, d12.TASK_SEEDS["A"])
art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
s0 = d12._state_from(art["states"]["s0"])
print("s0 hash ok =", ref.behavior_hash(s0[0], s0[1]) == d12.D12_HASH_S0)

q3 = range(7744, 7808)
st, recs = d7.run_steps(tasks, q3, "A", "E3", "PEAKED-A", s0, lam=d12.LAMBDA)
print("Q3 applied =", sum(1 for r in recs if r["applied"]), "/", len(recs))
from collections import Counter
skel_cnt = Counter(tuple(r["skeleton"]) for r in recs if r.get("skeleton"))
print("Q3 apply 骨架分布 top5:", skel_cnt.most_common(5))
print("Q3 末态 w[(2,1,0)] =", st[1][ref._index((2, 1, 0))],
      " w[(4,3,0)] =", st[1][ref._index((4, 3, 0))])

idx = range(4864, 5064)  # 200 任务快查
base = d7.measure_holdout(s0, tasks, idx, "E3", "UNIFORM")
arm = d7.measure_holdout(st, tasks, idx, "E3", "UNIFORM")
print("base level_base =", base["level_base"])
print("Q3   level_base =", arm["level_base"])
print("Q3   D =", arm.get("D", "(measure_holdout 无 D 字段，见 stats)"))
