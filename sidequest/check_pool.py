import sys
from pathlib import Path
AUTO = Path(__file__).resolve().parents[1] / "logs" / "automation"
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import a_0916_d1_driver as ref
import a_0967_d7_driver as d7

p = d7.PROPOSERS["PEAKED-A"]
print("sum p=", sum(p.values()), "p_320=", p[(3, 2, 0)], "p_430=", p[(4, 3, 0)], flush=True)
ta, tb = d7._tasks()
idx = list(range(*d7.D7_B_HOLDOUT))
print("task keys:", list(tb[idx[0]].keys()), flush=True)
print("task spec:", tb[idx[0]].get("spec"), flush=True)
cnt = 0
for i in idx:
    t = tb[i]
    s = ref.task_seed("PEAKED-A", t["world"], "E3", t["id"])
    pool = d7.sample_skels_tilted(p, ref.empty_w(), s, 1)
    cnt += int((3, 2, 0) in [tuple(x) for x in pool])
print("pool含(3,2,0)=", cnt, "/", len(idx), "=", round(cnt / len(idx), 4), flush=True)
sup = sum(1 for i in idx if tuple(tb[i]["spec"]["support"]) == (3, 2, 0))
print("B任务support==(3,2,0)比例=", sup, "/", len(idx), flush=True)
