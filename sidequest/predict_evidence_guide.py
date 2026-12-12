"""静态预测：证据亲和度 tilt 对真骨架(3,2,0)入池概率的理论影响。

用固定的亲和度样例（诊断实测：真B=0.5, 家族=0.1, A=0.043, 其余类按rank递减），
算 PEAKED-A / UNIFORM 出题器在不同 λ_e 下的入池概率（单次采样）。
只预测趋势与跨出题器差异，不代替全量实验。
"""
import sys
from pathlib import Path

AUTO = Path(__file__).resolve().parents[1] / "logs" / "automation"
sys.path.insert(0, str(AUTO))
import a_0970_d8_driver as d8  # noqa: E402

TRUTH_B = (3, 2, 0)
LAM = 1


def p_in_pool(probs, wf, aff, lam_e, pure=False):
    """逆CDF无放回取3，真骨架入池概率（蒙特卡洛近似）。"""
    import random
    if pure:
        w = {S: float(aff[S]) for S in d8.SK}
    else:
        w = {S: probs[S] * (1 + LAM * wf[d8.FEATURES.index(d8._feat(S))]) * (1 + lam_e * float(aff[S]))
             for S in d8.SK}
    tot = sum(w.values())
    hits = 0
    N = 20000
    for _ in range(N):
        left = dict(w)
        for _k in range(d8.BUDGET_D8["pool_size"]):
            x = random.random() * sum(left.values())
            pick = None
            for S in left:
                x -= left[S]
                if x <= 0:
                    pick = S
                    break
            if pick is None:
                pick = list(left)[-1]
            if pick == TRUTH_B:
                hits += 1
                break
            del left[pick]
    return hits / N


# 类级养成计数：共享类(3,1,1)=14（阶段4实测），其余=0
# FEATURES 本身是特征元组列表，直接比较特征，不要对特征再 _feat
wf = tuple(14 if F == (3, 1, 1) else 0 for F in d8.FEATURES)
# 亲和度样例：真B rank1=0.5, 家族 rank2=0.1, A rank3=0.043, 其余按rank衰减
# 用 rank 顺序：真B最优, 家族次, 第三为某骨架, A靠后(诊断 avg_rank=12.6)
scored = sorted(d8.SK, key=lambda S: ({(3,2,0):0,(2,1,0):1,(4,3,0):12}.get(S, 5), S))
aff = {S: 1.0 / (1 + i) for i, S in enumerate(scored)}
# 覆盖诊断实测的三个关键值
aff[(3, 2, 0)] = 0.5
aff[(2, 1, 0)] = 0.1
aff[(4, 3, 0)] = 1.0 / 13.64

print("静态预测：真骨架(3,2,0) 单次入池概率")
print("%-12s %-8s %-8s %-8s %-8s %-8s" % ("出题器", "λ_e=0", "λ_e=2", "λ_e=6", "λ_e=12", "pure"))
for prop in ("PEAKED-A", "UNIFORM"):
    probs = d8.PROPOSERS[prop]
    vals = [p_in_pool(probs, wf, aff, le) for le in (0, 2, 6, 12)]
    vals.append(p_in_pool(probs, wf, aff, 0, pure=True))
    print("%-12s %-8s %-8s %-8s %-8s %-8s" % (
        prop, *["%.4f" % v for v in vals]))
print()
print("预测：UNIFORM(中性先验) 增益应 > PEAKED-A(0.9压A骨架的强先验)")
