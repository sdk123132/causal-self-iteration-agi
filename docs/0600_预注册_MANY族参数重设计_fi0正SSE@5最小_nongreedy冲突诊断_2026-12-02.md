# 0600 — 预注册：MANY 族参数重设计（fi0 正 + SSE@5 最小）与 nongreedy 全局最优冲突诊断

> 单元：**M7-5a.G5A-SCOPED-TO-FORMAL-07**。纲领坐标：**Q1/Q2/Q6/Q7/L5（G5a scoped 升级正式 G5·装置类设计）**。
> 状态：`PREREGISTERED_NOT_EXECUTED`。
> 上级：`0599`（`ESCAPE_NOT_FEASIBLE_MISPLACED_SCOPED` L2：MANY 与 P3 同叶，特征几何分区约束）。
> 触发：0599 §10(甲)——特征设计改造。但只读探针诊断发现问题比「特征设计」更深一层。
> 执行节点：PC（`C:\Users\MR\anaconda3\python.exe`），2026-12-02。
> 纪律：本号未通过双轴 0 blocking / approved 复审前，不得实现 driver、不得跑正式双跑、不得写 `results/0600_*`。

---

## 1. 本号性质（先讲清楚）

0599 已证：引入 x⁵ 候选后，MANY 族 SSE@5 数值层面 Q5 最优，但因 ORIG 特征 fi2 落在 P3 侧，MANY 在 G2 树与 P3 形成混类叶，G3==G2。

本号回答：**若重新设计 MANY 族参数，使 (a) fi0 > 0（与 P5 同侧）、(b) SSE@5 < SSE@4 < SSE@3（Q5 候选严格最小），脱离装置类方向是否在「分裂增益 + 分类正确性」双层成立？**

**本号不是正式 G5 达成宣告**。它冻结「MANY 族参数重设计」的装置规格与判词树，判别参数重设计能否打破 nongreedy 全局最优选择与 MANY-P5 同叶目标之间的冲突。

## 2. 已实测只读探针（写作本号前完成，如实登记）

- **探针 1–3（特征向量分析）**：在 0599 MANY 族（t=1, u=-2, B=1/9, k=0）上，MANY 的 fi0 = (tr[1]-tr[0])/sc = -9/3134 < 0（与 P3 同侧），而 P5 的 fi0 > 0。G2 树只用 fi=0 做两次分裂，MANY 与 P3 同叶。
- **探针 4（gain=0 根因）**：P3+MANY 混类叶上，大量特征维度能干净分离 MANY 与 P3，但分裂后两侧都选 label=3（Lm=3, Rm=3），gain=0。**根因：SCORE=(6,7) 上 SSE@5 = SSE@4 = 3687721（Q5 与 Q4 残差退化相等），且 SSE@3（S 候选）= 298396084/81 < 3687721，label=3 永远最小。**
- **探针 5（参数搜索）**：解联立方程 u = 9B - 3t（pt3='Q5' 匹配约束），枚举 1512 组参数使 SSE@5 < SSE@4 AND SSE@5 < SSE@3。最优：t=5, B=1, u=-6, k=10。
- **探针 6（fi0 正 MANY 仿真）**：用 t=-5, B=-1, u=6, k=-20（fi0_raw = t+u = 1 > 0），SSE@5=53778064 < SSE@4=72058660 < SSE@3=79207780。**G3 < G2 严格成立**（SSE 从 3242996212962/529 降至 2962134352994/529），但 **MANY 仍被错分 picked=3**（与 P3 同叶）。
- **探针 7（G1 分裂枚举）**：存在多条分裂路径把 MANY 与 P5 放同叶（gain=1158209792），但 **nongreedy 全局最优选择 G1 分裂 gain=1365528661（fi=1）**，该分裂把 MANY 拉离 P5。**结构性冲突：全局最大 gain 分裂 ≠ MANY-P5 同叶分裂。**

**结论**：参数重设计使 G3<G2 成立（第三代增量来自 P4/P5 分离），但 nongreedy 全局最优选择与 MANY-P5 同叶目标存在结构性冲突。MANY 仍被错分。

## 3. 假设（H）与对照

- **H（MANY 族参数重设计使脱离装置类双层成立）**：存在 MANY 族（fi0>0 + SSE@5 最小）使 G2 树形成 P5+MANY 混类叶、G3<G2 严格成立、且 MANY 被正确分类为真实 label=5。
- **对照（反 H）**：若参数重设计后 G3<G2 成立但 MANY 仍错分（nongreedy 全局最优选择与 MANY-P5 同叶目标冲突），则脱离装置类方向在当前 nongreedy best-stump 机制下不可行，须诊断机制本身的结构性约束。

## 4. 可失败判据（预冻结）

- F1（H 验证）：在冻结 MANY 族表（t=-5, u=6, B=-1, k=-20）上，G2 树存在 P5+MANY 混类叶、G3<G2 严格成立、且 MANY 被正确分类 label=5（picks MANY-1=5, MANY-2=5）。
- F2（H 证伪-a）：G3<G2 成立但 MANY 与 P3 同叶（非 P5+MANY 混类叶），MANY 错分 label=3。
- F3（H 证伪-b）：G3==G2（无第三代增量，gain=0）。
- F4（H 证伪-c）：G2 树有 P5+MANY 混类叶但 G3==G2。
- F5（装置失败）：双跑不一致、契约不绿、裁决器外部重算不一致、MANY 族参数与探针冻结不一致、O1 原六族与 0587 不一致。

## 5. 判词树（预冻结，双轴复审后不得改）

| 叶 | 条件 | 判词 |
|---|---|---|
| L1 | F1 成立（G3<G2 严格 + MANY 正确分类 label=5） | **`ESCAPE_APPARATUS_CLASS_FEASIBLE_FORMAL_G5_SCOPED`**（参数重设计使脱离装置类方向双层成立；scoped 于 nongreedy best-stump + fi0 正 MANY + 候选集 {a,x,x²,x³,x⁴,x⁵}；非正式 G5 达成，仅装置类可行性证明） |
| L2 | F2 触发（G3<G2 成立但 MANY 与 P3 同叶，错分 label=3） | `ESCAPE_PARTIAL_GAIN_MECHANISM_CONFLICT_SCOPED`（G3 增量来自 P4/P5 分离而非 MANY/P3 分离；nongreedy 全局最优选择与 MANY-P5 同叶目标结构性冲突；MANY 仍错分） |
| L3 | F3 触发（G3==G2，gain=0） | `ESCAPE_NOT_FEASIBLE_SCOPED`（与 0594 L3 同类） |
| L4 | F4 触发（P5+MANY 混类叶但 G3==G2） | `ESCAPE_FEASIBLE_BUT_NO_GAIN_SCOPED`（混类叶形成但无可增益分裂） |
| L5 | F5 触发 | `APPARATUS_FAIL` |

**预测**：基于探针 6–7，**预测命中 L2（G3<G2 成立但 MANY 与 P3 同叶，错分 label=3）**——探针已验证 nongreedy 全局最优选择（gain=1365528661）与 MANY-P5 同叶分裂（gain=1158209792）冲突。

## 6. 装置规格（driver 实现期冻结族表）

- **候选 ansatz 集**：{a, x, x², x³, x⁴, x⁵}（SCORE(6,8) 六候选，与 0598 一致）。
- **基础族集**：O1 原六族（O-P3-24/30、O-P4-23/25、O-P5-80/90）逐字节保留（与 0587 一致）。
- **替换族**：O-P6-6/8 替换为 MANY 两族（label=5）。MANY 族构造约束（预冻结）：
  - MANY-1: t=-5, u=6, B=-1, k=-20（fi0_raw=1>0, SSE@5=53778064 最小）；
  - MANY-2: 2 倍缩放同构: t=-10, u=12, B=-2, k=-40；
  - pt3='Q5' 匹配（非唯一 ansatz 匹配）；
  - pt4 != 'Q4' 匹配；
  - pt5 != 'S' 匹配；
  - 参数级与 T0/T1/T2/H/O2/O3/O4/MANY-1(0597)/MANY-2(0597)/MANY-1(0599)/MANY-2(0599) 全隔离。
- **修改器机制**：完全复用 0587/0590/0594/0597/0598（非贪心全局 best-stump + SSE-optimal 叶标签 + 后处理 pass），仅替换族表。
- **代际链**：G0_frozen→G0_reopt→G1→G2→G3（种子=G2）。

## 7. 边界与不回填

- 仍 scoped（O1 六族保留 + MANY 两族替换 + 非贪心 SSE-optimal + ORIG 59 维特征 + 候选集 {a,x,x²,x³,x⁴,x⁵}）。
- **不判**：正式 G5 达成、一般有效 RSI、脱离装置类方向已完全成立、任意 MANY 族构造都可行。
- L2 是「G3 增量成立但 MANY 错分」的诚实负结果，**不等于** L1 脱离完全成立。
- 不回填：0599（fi2 落在 P3 侧维持）、0597（SSE@3 < SSE@4 结构性约束在原候选集下维持）、0595（fi2 异号维持）、0593（结构性零增益维持）、0589/0591（G3==G2 维持）、0568、0563/0564、0531–0536、0559/0560/0565–0567/0569/0571/0573–0575、B 线 G5b。
- 本轮零 src/ 改动（仅新增本预注册文档）。

## 8. 执行计划（0601 分工）

- **0601a**：实现 `a_0600_many_param_redesign_driver.py`（冻结新 MANY 族表）→ 契约先红后绿 → 双跑逐字节一致 → 独立裁决器外部重算（含 pt3='Q5' 候选匹配 witness + SSE@5 最小 witness + G1 分裂 gain 对比 witness）→ 签发 L1/L2/L3/L4。
- 本号不预先执行 0601a，仅冻结装置规格与判词树。
