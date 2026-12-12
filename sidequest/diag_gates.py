"""诊断：世界B证据下 legacy 同类 4 骨架的四关通过结构 + 拟合系数。

目的：确定"证据可解释性 + 可识别性关"类内重排的可行判据。
输出每任务：每个骨架的 skeleton_status/unique系数、四关 per-candidate passed、
最终 applied 骨架、是否命中。取 12 个世界B留出任务。
"""
import sys
from fractions import Fraction
from pathlib import Path

AUTO = Path(__file__).resolve().parents[1] / "logs" / "automation"
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import a_0916_d1_driver as ref
import a_0967_d7_driver as d7
import a_0970_d8_driver as d8
import a_0872_driver as r

PEERS = [(2, 1, 0), (3, 2, 0), (4, 1, 0), (4, 3, 0)]  # 字典序
ta, tb = d7._tasks()
idx = list(range(*d7.D7_B_HOLDOUT))[:12]

for i in idx:
    t = tb[i]
    seed = ref.task_seed("PEAKED-A", t["world"], "E3", t["id"])
    ev, _ = ref.interaction_evidence(t["wrong"], t, "E3", "adaptive", seed)
    points = [(Fraction(e.observations["r"]), Fraction(e.expected["m"])) for e in ev]
    line = ["task=%s truths=%s" % (t["id"], t["truths"])]
    for S in PEERS:
        st, co = r.skeleton_status(points, S)
        line.append("  %s status=%s co=%s" % (S, st, co))
    trace, built = d8._call_loop_f(t["wrong"], ev, PEERS, "PEAKED-A", True, False)
    pidx = [j for j, rep in enumerate(trace.validations) if rep.passed]
    applied_skel = None
    if trace.applied_graph is not None and pidx:
        applied_skel = tuple(built[pidx[0]][0])
    line.append("  passed_idx=%s applied_skel=%s" % (pidx, applied_skel))
    line.append("  quality=%s" % d8.quality_of(
        trace.applied_graph if trace.applied_graph is not None else t["wrong"], t["truths"]))
    print("\n".join(line))
