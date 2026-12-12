"""探路前提验证：证据能否在世界B内区分 A/B 真骨架（同为 legacy 类 (3,1,1)）。

若 skeleton_status 在世界B任务证据下只让 (3,2,0) 过、让 (4,3,0) 不过，
则"类级经验跨世界对齐 + 证据类内接地"的方案可行。
"""
import sys
from pathlib import Path
AUTO = Path(__file__).resolve().parents[1] / "logs" / "automation"
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import a_0916_d1_driver as ref
import a_0967_d7_driver as d7
import a_0872_driver as r

PEERS = [(4, 3, 0), (4, 1, 0), (3, 2, 0), (2, 1, 0)]  # legacy 类 (3,1,1)
ta, tb = d7._tasks()
idx = list(range(*d7.D7_B_HOLDOUT))

# 取若干世界B任务，构造 E3 证据点，看每个 peer 骨架的 status
ok_count = {S: 0 for S in PEERS}
n = 0
for i in idx[:60]:
    t = tb[i]
    seed = ref.task_seed("PEAKED-A", t["world"], "E3", t["id"])
    ev, _ = ref.interaction_evidence(t["wrong"], t, "E3", "adaptive", seed)
    points = [(e.observations["r"], e.expected["m"]) for e in ev]
    for S in PEERS:
        st, _ = r.skeleton_status(points, S)
        if st in ("unique", "family"):
            ok_count[S] += 1
    n += 1

print("世界B任务 E3 证据下，legacy同类4骨架的可解释次数（共%d任务）:" % n)
for S in PEERS:
    print("  ", S, ok_count[S])
print("世界B真骨架 (3,2,0) 可解释率:", ok_count[(3, 2, 0)], "/", n)
print("世界A真骨架 (4,3,0) 可解释率:", ok_count[(4, 3, 0)], "/", n)
