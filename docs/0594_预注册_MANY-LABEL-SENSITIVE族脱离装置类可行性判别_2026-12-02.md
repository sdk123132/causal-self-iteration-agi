# 0594 — 预注册：MANY-LABEL-SENSITIVE 族脱离当前装置类可行性判别

> 单元：**M7-5a.G5A-SCOPED-TO-FORMAL-04**。纲领坐标：**Q1/Q2/Q6/Q7/L5（G5a scoped 升级正式 G5·脱离装置类可行性）**。
> 状态：`PREREGISTERED_NOT_EXECUTED`。
> 上级：`0593`（`APPARATUS_CLASS_ZERO_GAIN_STRUCTURAL_SCOPED`：当前装置类 G3==G2 是候选 ansatz 唯一性的结构性必然）。
> 触发：0593 §下一步（甲）「构造 MANY-LABEL-SENSITIVE 族（truth 落入多候选一致区，对 ≥2 个 label 敏感），测分裂 gain>0 是否可达」。
> 执行节点：PC（`C:\Users\MR\anaconda3\python.exe`），2026-12-02。
> 纪律：本号未通过双轴 0 blocking / approved 复审前，不得实现 driver、不得跑正式双跑、不得写 `results/0594_*`。

---

## 1. 本号性质（先讲清楚）

本号冻结「脱离当前装置类」的最小可行装置规格与判词树。0593 已证明：当前装置类（候选 ansatz `q`/`a`/`S`/`Q4` 唯一性）下，每族只对恰好一个 label 敏感，故 G2 混类叶分裂 gain≡0（G3==G2）。本号回答：**若引入一族对 ≥2 个 label 敏感（MANY-LABEL-SENSITIVE），混类叶分裂 gain 是否变为 >0，从而 G3<G2 可达？**

**本号不是正式 G5 达成宣告**。它只判别「脱离装置类」的方向是否可行——若 MANY 族能使 gain>0，则正式 G5 的装置类设计方向 = 引入非唯一 ansatz 匹配族；若仍 gain=0，则当前装置类是更紧的约束。

## 2. 已实测只读探针（写作本号前完成，如实登记）

以下探针在写作本号前已只读执行（不写 docs、不改 src、不正式跑），结论如实登记为本号假设的依据：

- **探针 F（单族 label 敏感度机制）**：O1 各族在 POINTS(3,4,5) 上的候选匹配——P3 只在 pt3 匹配 'a'、P4 只在 pt4 匹配 'a'、P5 只在 pt5 匹配 'S'、P6 全不匹配。=> 这是「单 label 敏感」的根因：score() 只用匹配到的候选算 SSE。
- **探针 G（构造 MANY 族）**：解联立方程 pt3 匹配 q + pt4 匹配 a（不同候选），得 u = -3.7272t（pt3: 81t+27u=36B；pt4: 256t+64u=-32B）。取 t=-22, u=+82, B=+12, k=0：
  - pt3 匹配 'q'、pt4 匹配 'a'、pt5 无匹配；
  - SCORE(6,7) 上 SSE@3=888,545,088、SSE@4=681,682,752、SSE@5=726,532,416——**三个 label 三个不同 SSE，该族对 label 敏感且非单 label**。
- **探针 H（MANY 族与 P5 混类叶手动 gain）**：把 MANY 族（label=4）与 O-P5-80/90（label=5）混类叶手动合并，未分裂 SSE-optimal 单标签=5（SSE=4,473,223,114,320/529），分裂为 P5 纯(5) + MANY 纯(4) 后 SSE=4,354,595,753,040/529，**gain=224,248,320 > 0（非零）**。=> 脱离装置类方向概念可行。
- **探针 I（MANY 族特征定位待调参）**：当前 MANY 族（t=-22,u=82,B=12）fi0=60/8101（正，落 R 侧）但 fi2=904/8101（正），与 P5 的 fi2=-0.024（负）异号，故 gen1 fi=2 分裂把 MANY 与 P5 分到不同叶。=> **MANY 族参数须调至 fi2 为负（与 P5 同侧）**，这是 driver 实现期的冻结族表工作（本号冻结调参空间，不预先固定数值）。

## 3. 假设（H）与对照

- **H（脱离装置类可行）**：存在 MANY-LABEL-SENSITIVE 族（truth 在 pt_a 匹配候选 c_a、pt_b 匹配候选 c_b，c_a≠c_b），其 ORIG 特征落入 G2 树 P5 叶区，使 G2 树形成「P5(label=5) + MANY(label=4)」混类叶，且该混类叶分裂 gain>0（非零），从而 G3<G2。
- **对照（反 H）**：若所有候选 (t,u,B,k) 构造的 MANY 族要么 (a) 特征落入与 P5 不同叶（gen1 分裂把 MANY 与 P5 分开），要么 (b) 虽同叶但分裂 gain=0（MANY 族单 label 敏感退化），则脱离装置类方向不成立，G3==G2 约束比 ansatz 唯一性更紧。

## 4. 可失败判据（预冻结）

- F1（H 验证）：在冻结 MANY 族表上，G2 树存在「P5+MANY」混类叶，且该叶分裂 gain>0（严格非零），G3 树≠G2 树，G3 SSE<G2 SSE，最终命中数=8/8。
- F2（H 证伪-a）：MANY 族被 gen1 分裂分到与 P5 不同叶，G2 树无 P5+MANY 混类叶。
- F3（H 证伪-b）：G2 树有 P5+MANY 混类叶，但分裂 gain=0（MANY 族退化单 label 敏感）。
- F4（装置失败）：双跑不一致、契约不绿、裁决器外部重算不一致、MANY 族 pt3/pt4 候选匹配与探针 G 不一致（pt3≠'q' 或 pt4≠'a'）、O1 原六族与 0587 不一致。

## 5. 判词树（预冻结，双轴复审后不得改）

| 叶 | 条件 | 判词 |
|---|---|---|
| L1 | F1 成立（G3<G2 严格 + 8/8 不回归 + G3 树≠G2 树） | **`ESCAPE_APPARATUS_CLASS_FEASIBLE_SCOPED`**（脱离装置类方向成立；正式 G5 装置类设计方向 = 引入非唯一 ansatz 匹配族；当前装置类内 G3==G2 约束被打破） |
| L2 | F2 触发（MANY 族与 P5 异叶） | `ESCAPE_FEASIBLE_BUT_FEATURE_MISPLACED_SCOPED`（MANY 族概念可行但特征定位与 P5 叶区不兼容，须再调参） |
| L3 | F3 触发（混类叶 gain=0） | `ESCAPE_NOT_FEASIBLE_SCOPED`（脱离装置类方向不成立；G3==G2 约束比 ansatz 唯一性更紧） |
| L4 | F4 触发 | `APPARATUS_FAIL` |

**预测**：基于探针 G–I，**预测命中 L1（脱离装置类可行）**——MANY 族概念已验证（探针 H gain>0），剩余风险是探针 I 的特征定位（fi2 调参），driver 实现期冻结族表时解决。若调参失败则落 L2。

## 6. 装置规格（driver 实现期冻结族表）

- **基础族集**：O1 原六族（O-P3-24/30、O-P4-23/25、O-P5-80/90）逐字节保留（与 0587 一致）。
- **替换族**：O-P6-24/26（label=3、零敏感）替换为 MANY 两族（label=4、多敏感）。MANY 族构造约束（预冻结）：
  - pt3 匹配候选 c_a、pt4 匹配候选 c_b，c_a≠c_b（非唯一 ansatz 匹配）；
  - SCORE(6,7) 上 SSE@3、SSE@4、SSE@5 三者互不相等（多 label 敏感）；
  - ORIG 特征落入 G2 树 P5 叶区（fi0 正 + fi2 与 P5 同号，使 gen1/gen2 分裂不把 MANY 与 P5 分开）；
  - 参数级与 T0/T1/T2/H/O2/O3/O4 全隔离（t/u/B/k 不与既有族表重复）。
- **修改器机制**：完全复用 0587/0590（非贪心全局 best-stump + SSE-optimal 叶标签 + 后处理 pass），仅替换族表。
- **代际链**：G0_frozen→G0_reopt→G1→G2→G3（种子=G2）。

## 7. 边界与不回填

- 仍 scoped（O1 六族保留 + MANY 两族替换 + 非贪心 SSE-optimal + ORIG 50 维特征）。
- 不判正式 G5、一般有效 RSI、任意 MANY 族构造都可行、脱离装置类后开放域迁移成立。
- 不回填：0593（结构性零增益判词维持）、0589/0591（G3==G2 维持）、0568（含新类 G3<G2 维持）、0563/0564、0531–0536、0559/0560/0565/0566/0567/0569/0571/0573/0574/0575、B 线 G5b。
- 本轮零 src/ 改动（仅新增本预注册文档）。

## 8. 执行计划（0595 分工）

- **0595a**：实现 `a_0594_many_label_sensitive_driver.py`（冻结 MANY 族表，解决探针 I 的 fi2 调参）→ 契约先红后绿 → 双跑逐字节一致 → 独立裁决器外部重算（含 pt3/pt4 候选匹配 witness）→ 签发 L1/L2/L3。
- 本号不预先执行 0595a，仅冻结装置规格与判词树。
