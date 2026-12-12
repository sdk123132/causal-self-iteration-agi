"""静态前提验证：世界B证据下 legacy 同类 (3,1,1) 四骨架的 unique/family/inconsistent 分布。

用于决定"证据可解释性 + 可识别性关"类内重排的 tier 设计：
  unique（唯一整数解，可识别）> family（家族歧义）> inconsistent（不可解释）。
若真骨架 (3,2,0) 的 unique 率显著高于家族骨架 (2,1,0) 与 A 骨架 (4,3,0)，
则 tier 重排有望把类内命中从字典序的 0.1175 推向骨架 oracle 0.294。
"""
import sys
from pathlib import Path

AUTO = Path(__file__).resolve().parents[1] / "logs" / "automation"
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import a_0916_d1_driver as ref
import a_0967_d7_driver as d7
import a_0872_driver as r

PEERS = [(4, 3, 0), (4, 1, 0), (3, 2, 0), (2, 1, 0)]
ta, tb = d7._tasks()
idx = list(range(*d7.D7_B_HOLDOUT))[:80]

dist = {S: {"unique": 0, "family": 0, "inconsistent": 0} for S in PEERS}
n = 0
for i in idx:
    t = tb[i]
    seed = ref.task_seed("PEAKED-A", t["world"], "E3", t["id"])
    ev, _ = ref.interaction_evidence(t["wrong"], t, "E3", "adaptive", seed)
    points = [(e.observations["r"], e.expected["m"]) for e in ev]
    for S in PEERS:
        st, _ = r.skeleton_status(points, S)
        dist[S][st] += 1
    n += 1

print("世界B E3 证据下 legacy 同类四骨架 status 分布（共%d任务）:" % n)
for S in PEERS:
    d = dist[S]
    print("  %-10s unique=%-3d family=%-3d inconsistent=%-3d" %
          (str(S), d["unique"], d["family"], d["inconsistent"]))
print()
print("真骨架 (3,2,0) unique 率: %d/%d" % (dist[(3, 2, 0)]["unique"], n))
print("家族骨架 (2,1,0) unique 率: %d/%d" % (dist[(2, 1, 0)]["unique"], n))
print("A骨架 (4,3,0) 在世界B unique 率: %d/%d" % (dist[(4, 3, 0)]["unique"], n))
