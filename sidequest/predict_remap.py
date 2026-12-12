"""静态预测：类级 w_f 跨世界应该发生什么（纯结构分析，不跑实验）。

legacy 类 (3,1,1) 含 4 骨架，类级计数 w_f 相同，rank_f 按 (-w_f, S) 升序，
即类内纯按 S 字典序。K=3 取前 3。看世界B真骨架 (3,2,0) 在类内排第几。
"""
import sys
from pathlib import Path
AUTO = Path(__file__).resolve().parents[1] / "logs" / "automation"
sys.path.insert(0, str(AUTO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import a_0872_driver as r

PEERS = sorted([(4, 3, 0), (4, 1, 0), (3, 2, 0), (2, 1, 0)])
print("legacy 类 (3,1,1) 内骨架按字典序（= rank_f 类内顺序）:")
for i, S in enumerate(PEERS):
    tag = "  <-- 世界B真骨架" if S == (3, 2, 0) else ("  <-- 世界A真骨架" if S == (4, 3, 0) else "")
    print(f"  {i+1}. {S}{tag}")
print("K=3 保留前3:", PEERS[:3])
print("世界B真骨架 (3,2,0) 在 top-3 内:", (3, 2, 0) in PEERS[:3])
print("世界A真骨架 (4,3,0) 在 top-3 内:", (4, 3, 0) in PEERS[:3])
print()
print("结论：类级 w_f 让共享类被采样倾斜抬高入池率，且 B 真骨架 (3,2,0) 类内字典序排第2")
print("      → 一旦入池就能进 top-3 → 可过四关 → 类级跨世界有天然优势（与 D8 同世界失败不同）")
