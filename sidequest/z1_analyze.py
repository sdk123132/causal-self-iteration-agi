import json
from fractions import Fraction as F

d = json.load(open("C:/Users/MR/Desktop/论文/13_因果自迭代AGI/sidequest/results/z1_mitigation_s100_run1.json", encoding="utf-8"))
c = d["cells"]
base = F(c["skel-none"]["level"])
resc = F(c["skel-rescue"]["level"])
b0 = F(133, 800)
print("塌陷=%.4f  base=%.4f  上界rescue=%.4f" % (float(base), float(b0), float(resc)))
print()
print("%-14s %-8s %-10s %-16s %-10s" % ("臂", "level", "vs塌陷", "救回(塌->rescue)", "vs base"))
for a in ("skel-none", "skel-abstain", "skel-decay", "skel-cap", "class-mdl", "class-evguide", "skel-rescue"):
    v = F(c[a]["level"])
    rec = float((v - base) / (resc - base)) * 100
    print("%-14s %-8.4f %-10.2f %-16s %-10s" % (
        a, float(v), float(v / base), ("%.1f%%" % rec),
        ("+%.3f" % float(v - b0)) if v >= b0 else ("%.3f" % float(v - b0))))
print()
print("=== Z-1 三候选 vs 我的工具（救回 塌陷->rescue 差距）===")
for a in ("skel-abstain", "skel-decay", "skel-cap", "class-mdl", "class-evguide"):
    v = F(c[a]["level"])
    print("  %-14s %.1f%%" % (a, float((v - base) / (resc - base)) * 100))
print()
print("=== apply_bad（后48步 (2,1,0) 被 apply 次数）===")
for a in c:
    print("  %-14s %d / %d" % (a, c[a]["apply_bad"], c[a]["apply_n"]))
