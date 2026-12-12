"""阶段5前提诊断：证据亲和度能否在世界B内不靠真值把真骨架(3,2,0)排前列。

对每任务的 E3 证据点，给骨架全集 SK 每个骨架算 (status, 系数L1)，
按 (tier, L1) 排序得到证据亲和度 rank。真骨架应稳定 rank 靠前，
家族骨架(2,1,0)虽恒 unique 但 L1 大应 rank 靠后。

指标：
  - 两骨架的平均 rank / 进 top3(top5) 比例
  - 证据亲和度 top-k 集合的"含真骨架"率（决定采样抬升哪些骨架）

用法：python check_affinity.py [--n 80]
"""
import argparse
import sys
from pathlib import Path

AUTO = Path(__file__).resolve().parents[1] / "logs" / "automation"
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH_B = (3, 2, 0)
FAMILY = (2, 1, 0)
TRUTH_A = (4, 3, 0)
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}


def affinity_rank(points):
    """按 (tier, L1) 给 SK 排序，返回 {S: rank}（rank 越小亲和度越高）。"""
    scored = []
    for S in d8.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        scored.append((TIER[st], l1, S))
    scored.sort()
    return {S: i for i, (_, _, S) in enumerate(scored)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    args = ap.parse_args()

    ta, tb = d7._tasks()
    idx = list(range(*d7.D7_B_HOLDOUT))[:args.n]
    ranks = {S: [] for S in (TRUTH_B, FAMILY, TRUTH_A)}
    top3 = {S: 0 for S in ranks}
    top5 = {S: 0 for S in ranks}
    n = 0
    for i in idx:
        t = tb[i]
        seed = ref.task_seed("PEAKED-A", t["world"], "E3", t["id"])
        ev, _ = ref.interaction_evidence(t["wrong"], t, "E3", "adaptive", seed)
        points = [(e.observations["r"], e.expected["m"]) for e in ev]
        ar = affinity_rank(points)
        n += 1
        for S in ranks:
            rk = ar[S]
            ranks[S].append(rk)
            top3[S] += int(rk < 3)
            top5[S] += int(rk < 5)

    print("世界B任务 E3 证据亲和度诊断（n=%d, SK=%d）:" % (n, len(d8.SK)))
    for S in (TRUTH_B, FAMILY, TRUTH_A):
        avg = sum(ranks[S]) / len(ranks[S])
        print("  %-10s avg_rank=%.2f  top3=%d/%d  top5=%d/%d" % (
            str(S), avg, top3[S], n, top5[S], n))
    print("关键：真骨架(3,2,0) avg_rank 应显著 < 家族骨架(2,1,0)")
    print("      (3,2,0) top3 率应 > (2,1,0) top3 率")


if __name__ == "__main__":
    main()
