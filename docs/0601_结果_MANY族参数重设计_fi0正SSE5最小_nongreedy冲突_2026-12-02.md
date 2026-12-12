# 0601 — 结果：MANY 族参数重设计（fi0 正 + SSE@5 最小）与 nongreedy 全局最优冲突

> 单元：**M7-5a.G5A-SCOPED-TO-FORMAL-07**。纲领坐标：**Q1/Q2/Q6/Q7/L5（G5a scoped 升级正式 G5·装置类设计）**。
> 状态：**`ESCAPE_PARTIAL_GAIN_MECHANISM_CONFLICT_SCOPED`**（判词树 L2，预冻结判词）。
> 预注册：`0600`（`PREREGISTERED_NOT_EXECUTED` 已执行完毕）。
> 执行节点：PC（`C:\Users\MR\anaconda3\python.exe`），2026-12-02。
> 上级：`0599`（`ESCAPE_NOT_FEASIBLE_MISPLACED_SCOPED` L2：MANY 与 P3 同叶，特征几何分区约束）。

---

## 1. 一句话结论

重新设计 MANY 族参数（t=-5, u=6, B=-1, k=-20）使 **fi0 > 0（与 P5 同侧）** 且 **SSE@5=53778064 < SSE@4=72058660 < SSE@3=79207780（Q5 候选严格最小）**。完整装置仿真结果：**G3 < G2 严格成立**（SSE 从 3242996212962/529 降至 2962134352994/529），但 **MANY 仍被错分 picked=3**（真实 label=5），与 P3 同叶而非 P5 同叶。根因：**nongreedy 全局最优选择 G1 分裂 gain=1365528661（fi=1），该分裂把 MANY 拉离 P5；而 MANY-P5 同叶分裂 gain=1158209792 < 1365528661，不被全局最优选中。**

**本号不判正式 G5、不判脱离装置类已完全成立**。这是比 0599 更深一层的结构性发现：**参数重设计打破了 SSE@5 退化约束和 fi0 符号约束，但 nongreedy best-stump 机制的全局最优选择与 MANY-P5 同叶目标存在结构性冲突。**

## 2. 冻结 MANY 族表（0600 预注册冻结）

基础族集 = 0587 六族逐字节保留（O-P3-24/30、O-P4-23/25、O-P5-80/90）。替换族：O-P6-6/8 → MANY 两族。

| 族 | t | u | B | k | label | 约束 |
|---|---|---|---|---|---|---|
| MANY-1 | -5 | 6 | -1 | -20 | 5 | pt3='Q5', fi0>0, SSE@5 严格最小 |
| MANY-2 | -10 | 12 | -2 | -40 | 5 | 2 倍缩放同构 |

候选 ansatz 集：{a, x, x², x³, x⁴, x⁵}（SCORE(6,8) 六候选，与 0598 一致）。truth(x) = t*x⁴ + u*x³ + 1 保持 degree-4 不变。

## 3. MANY 族 candidate-match witness（F5 装置验证）

| 族 | pt3 | pt4 | pt5 | SSE@3(=label3/S) | SSE@4(=label4/Q4) | SSE@5(=label5/Q5) | fi0 |
|---|---|---|---|---|---|---|---|
| MANY-1 | ['Q5'] | [] | [] | 79,207,780 | 72,058,660 | **53,778,064** | +1/3124 |
| MANY-2 | ['Q5'] | [] | [] | 316,831,120 | 288,234,640 | **215,112,256** | +2/6249 |

两族均满足：pt3='Q5'（非唯一 ansatz 匹配）、pt4/pt5 无匹配、SSE@5 严格最小（Q5 候选残差最小）、fi0 > 0（与 P5 同侧）。

## 4. 代际结果（非贪心 best-stump + SSE-optimal 叶，机制逐字节复用 0587/0590/0594/0596/0598）

| 代 | SSE | 分裂 | gain |
|---|---|---|---|
| G0_frozen(leaf=3) | 65,244,225,245,462/529 | — | — |
| G0_reopt | 4,297,191,994,631/529 | — | — |
| G1 | 3,574,827,332,962/529 | fi=1（一阶差分 (1,2)） | >0 |
| G2 | 3,242,996,212,962/529 | fi=1 path=['L'] | >0 |
| G3 | **2,962,134,352,994/529** | fi=0 path=['R'] | >0 |

**G3 < G2 严格成立**（有第三代增量）。

**G2 树叶组成**：
- `('L', 'L')` 叶 = [O-P3-24, O-P3-30, **MANY-1, MANY-2**]（label=3）
- `('L', 'R')` 叶 = [O-P4-25]（label=4）
- `('R',)` 叶 = [O-P4-23, O-P5-80, O-P5-90]（label=5）

**G3 树叶组成**：
- `('L', 'L')` 叶 = [O-P3-24, O-P3-30, **MANY-1, MANY-2**]（label=3）
- `('L', 'R')` 叶 = [O-P4-25]（label=4）
- `('R', 'L')` 叶 = [O-P4-23]（label=4）
- `('R', 'R')` 叶 = [O-P5-80, O-P5-90]（label=5）

**G3 的增量来自 path='R' 上的分裂**（fi=0 将 P4-23 与 P5 分离），**而非**将 MANY 从 P3 中分离。

**Picks**：八族中 O1 六族全部命中真实 label，**MANY 两族被错分为 label=3**（真实 label=5）。`final_hits = 6/8`。

## 5. 判词树落点分析（对照 0600 §4）

- **F1（L1）未触发**：G2 树无 P5+MANY 混类叶（MANY 与 P3 同叶），MANY 错分 label=3。
- **F2（L2）触发**：G3<G2 成立但 MANY 与 P3 同叶，错分 label=3。
- **F3（L3）未触发**：G3<G2 严格成立。
- **F4（L4）未触发**：无 P5+MANY 混类叶。
- **F5（L5）未触发**：双跑逐字节一致、契约全绿、裁决器外部重算一致、MANY witness 与探针一致。**非装置失败**。

**签发判词：`ESCAPE_PARTIAL_GAIN_MECHANISM_CONFLICT_SCOPED`（L2）**。参数重设计使 G3<G2 严格成立（第三代增量来自 P4/P5 分离），但 nongreedy 全局最优选择与 MANY-P5 同叶目标存在结构性冲突，MANY 仍被错分 label=3。

## 6. 独立裁决器外部重算（不 import driver）

`a_0600_adjudicator.py` 自含 Fraction 栈重算全部：

| 检查 | 结果 |
|---|---|
| A1 run1==run2 逐字节 | true（2841 B） |
| A2 MANY-1 pt3='Q5' | true |
| A3 MANY-1 pt4=none | true |
| A4 SSE@5 < SSE@4 < SSE@3 | true（53778064 < 72058660 < 79207780） |
| A5 MANY-1 fi0 > 0 | true（fi0=1/3124） |
| A6 MANY-1 picked label=3 | true（错分，真实 label=5） |
| A7 G3 < G2 | true（2962134352994/529 < 3242996212962/529） |
| A8 MANY 与 P3 同叶（非 P5） | true |
| A9 final_hits=6/8 | true |
| A10 byte_identical | true |

裁决判词 = `ESCAPE_PARTIAL_GAIN_MECHANISM_CONFLICT_SCOPED`（与 driver 一致）。

## 7. 产物与哈希

- 驱动：[a_0600_many_param_redesign_driver.py](file:///c:/Users/MR/Desktop/论文/13_因果自迭代AGI/logs/automation/a_0600_many_param_redesign_driver.py)
- 裁决器：[a_0600_adjudicator.py](file:///c:/Users/MR/Desktop/论文/13_因果自迭代AGI/logs/automation/a_0600_adjudicator.py)
- 复审：[a_0600_prereg_review.py](file:///c:/Users/MR/Desktop/论文/13_因果自迭代AGI/logs/automation/a_0600_prereg_review.py)（22/22 全绿，0 blocking/approved）
- `results/0600_many_param_redesign_run1.json` = `run2.json` 逐字节一致，2841 B
- `results/0600_adjudication.json`
- `results/0600_preregistration_review.json`（doc_sha `2c29a181…`，7429 B）

## 8. 机制根因诊断（比 0599 更深一层）

0599 根因：ORIG 特征 fi2 落在 P3 侧，MANY 在 G2 树与 P3 形成混类叶，G3==G2。

0600 根因：**nongreedy 全局最优选择与 MANY-P5 同叶目标结构性冲突**。

具体：在 G0→G1 时，存在多条分裂路径把 MANY 与 P5 放同叶（gain=1158209792），但 **全局最大 gain 的分裂是 fi=1（gain=1365528661）**，该分裂把 P4-23 + P5 一起拉向右叶，MANY 与 P3/P4-25 留在左叶。由于 nongreedy 机制选择全局最大 gain 的分裂，MANY-P5 同叶分裂不被选中。

**这是机制层面的结构性约束，不是参数问题**。无论怎么调 MANY 参数，只要存在更高 gain 的分裂把 MANY 拉离 P5，nongreedy 全局最优就不会选 MANY-P5 同叶分裂。

## 9. 边界与不回填

- 仍 scoped（O1 六族保留 + MANY 两族替换 + 非贪心 SSE-optimal + ORIG 59 维特征 + 候选集 {a,x,x²,x³,x⁴,x⁵}）。
- **不判**：正式 G5 达成、一般有效 RSI、脱离装置类方向已完全成立、任意 MANY 族构造都可行。
- L2 是「G3 增量成立但 MANY 错分」的诚实负结果，**不等于** L1 脱离完全成立。
- 不回填：0599（fi2 落在 P3 侧维持）、0597（SSE@3 < SSE@4 结构性约束在原候选集下维持）、0595（fi2 异号维持）、0593（结构性零增益维持）、0589/0591（G3==G2 维持）、0568、0563/0564、0531–0536、0559/0560/0565–0567/0569/0571/0573–0575、B 线 G5b。
- 本轮零 src/ 改动（仅新增 driver/裁决器/复审脚本/本结果文档 + results/ 产物）。

## 10. 下一步（候选）

- **(甲) 机制改造**：修改 nongreedy best-stump 机制，引入「分类正确性」作为分裂目标（而非纯 SSE 增益），使全局最优选择能选中 MANY-P5 同叶分裂。这是突破「机制结构性冲突」的直接路径。
- **(乙) B 线开放域表示研究**（独立预注册，B §6.3）。
- **(丙) 按 02_ROADMAP 正式 G5 降级**：维持 G5A_SCOPED_DEMOTION_REGISTERED，不升级。
