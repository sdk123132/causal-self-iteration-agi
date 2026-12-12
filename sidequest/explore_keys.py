"""旁路探路：枚举 23 骨架的结构不变量，看哪些键能区分 A/B 真骨架，
又能在世界间"自动对齐"（即两个世界真骨架落在同一键，但键内足够细）。"""
import sys
from pathlib import Path
AUTO = Path(__file__).resolve().parents[1] / "logs" / "automation"
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import a_0872_driver as ref

TA, TB = (4, 3, 0), (3, 2, 0)
SK = ref.SK
print("骨架全集 (23):")
for S in SK:
    print("  ", S, "len", len(S), "has0", int(0 in S), "sum", sum(S), "sum%2", sum(S) % 2)

print("\n=== 结构候选键：A/B 真骨架是否同键 ===")
def k_legacy(S): return (len(S), 1 if 0 in S else 0, sum(S) % 2)
def k_gap(S):  # 相邻元素差的多重集（排序后）
    d = sorted(abs(S[i] - S[i + 1]) for i in range(len(S) - 1))
    return tuple(d)
def k_shape(S):  # 归一化形状：减去最小元素
    m = min(S)
    return tuple(sorted(x - m for x in S))
def k_full_gap(S): return (len(S), k_gap(S), 1 if 0 in S else 0)
def k_rank_shape(S):  # 元素在 0..4 网格上的相对位置（平移不变）
    return k_shape(S)

cands = {
    "legacy(0965)": k_legacy,
    "gap_multiset": k_gap,
    "shape(平移不变)": k_shape,
    "len+gap+has0": k_full_gap,
}
for name, f in cands.items():
    ka, kb = f(TA), f(TB)
    same = ka == kb
    # 同键内有几个骨架（越接近 1 越能区分）
    peers = [S for S in SK if f(S) == ka]
    print(f"  {name:16s} A键={ka} B键={kb} 同键={same} A键内骨架数={len(peers)} 内容={peers}")

print("\n=== 世界证据结构 ===")
print("WORLDS:", ref.WORLDS)
print("EVIDENCE:", ref.EVIDENCE)
print("SCORE:", ref.SCORE)
