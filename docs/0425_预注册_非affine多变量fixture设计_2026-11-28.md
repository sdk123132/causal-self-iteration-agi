# 0425 — 预注册：非 affine 多变量 fixture 设计（G5 域前置研究单元）

> 单元：M7-4i.45（pipeline 班次 22）。纲领坐标：**Q1/Q3/L4 前置＝G5 域机制前置**。
> 上级：`docs/0424`（`MULTIVAR_AFFINE_SATURATION`：多变量 affine 真律 V7 已饱和）；`docs/0419` Scan B（多变量判别需多维点——0419 边界发现）。
> 类型：机制设计预注册（设计＋判别力探针矩阵冻结；执行单元 0426 实现探针）。**不改 src/tests**。

---

## 1. 设计问题

0424 证实：多变量 affine 真律（V7 可表达）无竞争对——V7 Cramer fit 恰为真律。跨代增长需要**真律不在候选词汇表内**的 fixture，使得 V7 affine 候选成为错误插值对手，而某个驱动级非线性多变量候选为真律。

## 2. fixture 设计冻结

### 2.1 真律（非线性、V7 不可表达）

truth m＝x₁²−2·x₂（x₁ 二次＋x₂ 线性）；共享点 (x₁,x₂)＝(0,0)：truth(0,0)＝0＝wrong(0,0)；反例 (−2,1)：truth(−2)²−2·1＝4−2＝2、wrong(−2)+1＝−1 → gap（truth 2 ≠ wrong −1）。

### 2.2 误图（V7 可表达 affine）

wrong m＝x₁＋x₂＋0（V7 affine 形，共享点一致）。

### 2.3 候选集

- **V7 Cramer affine_fit**（经两点 Cramer 唯一确定）：a·x₁＋b·x₂——通过 (0,0,0) 与 (−2,1,2) 反解：det＝0·1−(−2)·0＝0 → **Cramer 退化**（x₁h＝x₂h＝0 使 det＝0）→ V7 propose raise → **修正共享点**：不取 (0,0) 而取 (1,1)：truth(1,1)＝1−2＝−1、wrong(1,1)＝1+1＝2 → 不一致 → 不是共享点。取 (2,2)：truth＝4−4＝0、wrong＝2+2＝4 ≠ 0 → 不一致。**取 (3,3)**：truth＝9−6＝3、wrong＝6 ≠ 3 → 不一致。
  → 改用 wrong＝x₁＋x₂−3（共享点 (0,0)：wrong(0,0)＝−3？不对）。
  → **修正**：wrong m＝x₁＋x₂＋c，truth m＝x₁²−2x₂；共享点条件 truth(a,b)＝wrong(a,b)＝a+b+c 且 a²−2b＝a+b+c → 取 a＝3, b＝0 → truth(3,0)＝9−0＝9、wrong(3,0)＝3+c → c＝6 → wrong＝x₁+x₂+6。共享点 (3,0)：truth＝9、wrong＝9 ✓。反例 (−2,1)：truth＝4−2＝2、wrong＝−2+1+6＝5 → gap ✓。锚点/证据更新：history obs (3,0) expected truth 值 {m:9,...}（but history must be V7 wrong graph prediction = wrong prediction = {m:9,...} ✓ because shared point means they agree）。

### 2.4 候选词汇表

- **V7 affine_fit**（Cramer 经 (3,0,9) 与 (−2,1,2) 两点）：det＝3·1−(−2)·0＝3；a＝(9·1−2·0)/3＝3；b＝(3·2−(−2)·9)/3＝(6+18)/3＝8 → affine_fit＝3x₁＋8x₂（错误插值——真律 x₁²−2x₂ 的 Cramer affine 逼近）；
- **驱动级真律候选 `x1sq_x2lin_fit`**：通过 (3,0,9) 与 (−2,1,2) 反解 x₁² 系数 p 和 x₂ 系数 q：p·9＋q·0＝9 → p＝1；p·4＋q·1＝2 → q＝−2 → x₁²−2x₂＝真律 ✓（与单变量斜率锚定同构：由两点唯一确定非线性候选）；
- **纪律**：真律候选由两点反解生成（非人工指定 body——与单变量 `x1sq_x2lin_fit` 同构），判别力探针证明 V7 候选为错误插值、非线性候选为真律。

## 3. 探针矩阵（0426 执行）

1. **Cartesian 网格**（x₁∈{0,5,−3}×x₂∈{0,4,−2}）：逐点验证「恰一匹配/全同/全异」分布——真律候选 x₁²−2x₂ 在非共享点上与 affine_fit 3x₁＋8x₂ 分歧（二次 vs 线性差曲面 3x₁＋10x₂−x₁²＋9＝0 为曲线非平面——网格点大概率非零）；
2. **M1 多维判别**（Cartesian 判别点逐点分离）→ 选真律或诚实回退；
3. **M2 迭代加深**（Cartesian 扫描 (5,4) 序列）→ 分离后选真律；
4. **真律可表达性验证**：x₁sq_x2lin_fit 经两点反解＝真律 ✓；V7 affine_fit ≠ 真律（非共享点上预测不同）✓。

## 4. 判词树

1. `APPARATUS_FAIL`（fixture/探针失配）　2. `NONAFFINE_DESIGN_INSUFFICIENT`（affine_fit 恰为真律或竞争对不分离——如实负结果）　3. **`NONAFFINE_MULTIVAR_DESIGN_PROOF_TRUE`**（V7 候选为错误插值＋非线性候选为真律＋多维判别分离成立）。

## 5. 诚实边界

- 设计限双输入＋一次 x₁ 二次锚定；更高阶/交叉项/3+输入属后续；
- 不改 src/tests（机制集成若 PROOF 走 0416/0417 v2→v3 架构另立预注册）；
- G5 域前置≠G5 启动（G4 复审缺口 2 仍待 owner）。

## 6. 下一断点

0426：实现探针（fixture＋Cartesian 网格＋M2 加深分离验证）→ 执行 → 按判词树落判 → 结果文档登记。
