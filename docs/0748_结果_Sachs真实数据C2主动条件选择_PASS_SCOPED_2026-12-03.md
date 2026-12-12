# 0748 — 结果：Sachs 真实干预数据接入与 C2 主动条件选择探针

> 纲领坐标：A1 / C2（真实数据接入 + 识别层主动条件选择）。
> 承 0747 预注册，owner 2026-12-03 指示「真实数据去网上爬，继续推进」。
> 性质：真实公开数据接入 + 只读识别层探针（零 `src/` 改动）。**C2 总门仍 `GATE_NOT_PASSED`**。

## 1. 判词

**`SACHS_C2_REAL_ACTIVE_PASS_SCOPED`** — 在 Sachs 真实干预条件池、5 条件等预算下，主动选择条件的边识别主指标显著优于 fixed/random；但需携带两项关键边界：

1. **主动方向变异未变红**：反置“最大歧义”选择与正向几乎持平（ΔAUROC=+0.0058），不能把收益单独归因给目标排序机制。
2. **辅助 test `delta_nll` 不支持**：active 0.448 < fixed 0.552 / random 0.532；主指标与辅助预测增益分账，不宣称全面优于对照。

## 2. 数据接入

- 来源：Zenodo record `7681811`，Sachs et al. Science 2005，许可 **CC BY 4.0**。
- `sachs.zip` SHA256：`42D3C5EEF7804CE065DEC7E16EDEBB606E0E5B4AE6298310E55E1CA053B959B2`。
- 本地缓存：`external_data/sachs/`；清单 `results/0747_sachs_manifest.json`。
- 纳入 **9 个真实条件**、**7466 个单细胞样本**、11 个蛋白变量；排除 5 个 `cd3cd28icam2_*` 模拟文件。
- 真值：`GroundTruth.csv` **20 条有向边**（110 个有序对，正例率 18.18%）。
- 数据未重新分发；仅本地研究使用。

## 3. 装置执行

- 初始条件：`cd3cd28` + `cd3cd28_icam2`。
- 查询池：其余 7 个真实条件；三臂均再选 **3 个条件**，合计 5 个条件。
- 每条件 train 上限 500 细胞、test 上限 300 细胞；三臂共用 test。
- 候选族：`constant/linear/tanh/cubic/bump`；BIC 后验，`p_edge=1-p(constant)`。
- 主指标：110 对 `p_edge` 对 20 条真值边的 AUROC。
- 种子：`83001..83005`；双跑 `run1/run2` **SHA256 逐字节一致**：
  `C8F317B15E38963BCC1628633609353DB4D769F78F5F1C890060D52BD06BA3D0`。

## 4. 主结果

| 臂 | AUROC | AUPRC | F1@0.5 | Brier |
|---|---:|---:|---:|---:|
| **active** | **0.6507** | **0.3052** | **0.3232** | **0.5650** |
| fixed | 0.5111 | 0.2162 | 0.3077 | 0.8182 |
| random | 0.5981 | 0.2951 | 0.3130 | 0.6459 |

- active − max(fixed,random) = **+0.0527**。
- 对 fixed：**5/5 种子胜**；对 random：**4/5 种子胜**。
- 对照随机边分类 AUPRC 基线约 0.182；三类臂均有高于基线的排序信号。

### 逐种子 AUROC

| seed | active | fixed | random | active 选择条件 |
|---|---:|---:|---:|---|
| 83001 | 0.666 | 0.511 | 0.624 | ly, u0126, b2camp |
| 83002 | 0.658 | 0.511 | 0.630 | u0126, ly, pma |
| 83003 | 0.624 | 0.511 | 0.655 | u0126, ly, psitect |
| 83004 | 0.652 | 0.511 | 0.472 | ly, u0126, b2camp |
| 83005 | 0.653 | 0.511 | 0.609 | u0126, ly, pma |

active 稳定偏好 `cd3cd28_u0126`（Mek 抑制）与 `cd3cd28_ly`（PIP3 抑制）；两个条件在 5 个种子均被选中。

## 5. 置换检验

- 对 active 五种子平均边分数，2000 次真值标签置换：observed AUROC **0.6417**，零分布 95 分位 **0.6134**，单侧 **p=0.0210**。
- 满足预注册装置有效门槛 `p<=0.05` 且 active AUROC `>=0.55`。

## 6. 变异与辅助指标

- M1 主动方向反置（选最小歧义）：正向 active 两seed均值 **0.6618**，反置 **0.6676**，Δ=**+0.0058**。
- 预注册失败线为反置高 `>0.02`；本结果未触发 `MUTATION_FAIL`，但 **`red_as_expected=false`**，不能把主动增益机制归因于“最大歧义”排序。
- 辅助 test `delta_nll` AUROC：active **0.4483** < random **0.5324** < fixed **0.5524**；与主指标方向不一致，说明“BIC 边分数排序”与“留出预测误差改善”不是同一读数。
- Brier 主动最低（0.565 vs 0.818/0.646），但绝对校准仍不理想。

## 7. 解释与边界（关键）

1. **这是真实数据接入成功**：Sachs 9 个真实条件、7466 细胞、20 条真值边进入可复现实验链；不再是“真实数据无源”。
2. **主指标 PASS 仅限**：pairwise edge ranking、5 条件预算、Sachs 条件池、固定候选族与 BIC 边分数装置。
3. **不证明**：
   - 神经权重内化、端到端 C2 神经门；
   - 任意真实数据 / 湿实验主动干预；
   - 因果机制族识别正确率（真值只有边，无机制族标签）；
   - 有效 RSI、开放域、G5；
   - 主动方向机制（M1 未红）。
4. **C2 总门维持 `GATE_NOT_PASSED`**；本单元只把真实数据从“无源”推进到“有源、有首个真实识别层读数”。
5. **固定装置风险**：条件靶点映射来自公开条件名称/文献语义；5 个模拟文件已排除，但真实条件仍含刺激/抑制复合效应，不能当成单变量 do(x) 的精确干预。
6. **多重比较**：仅一个预注册主指标；secondary 不用于翻判。

## 8. 产物与测试

- 数据下载：`logs/automation/m8_real_data_fetch.py`；清单 `results/0747_sachs_manifest.json`。
- 实验：`logs/automation/m8_c2_real_sachs.py`。
- 结果：`results/0747_sachs_c2_real_run{1,2}.json`、`results/0747_sachs_permutation_null.json`、`results/0747_sachs_c2_real_mutations.json`。
- 定向测试：`tests/realdata/test_m8_c2_real_sachs.py`，**4 passed**。
- 全量回归（PC 主执行节点，2026-12-03）：**982 passed / 2 skipped / 0 failed in 790.92s**；较 978 基线恰 +4，新增测试全绿，旧 skip 不变。
- 执行披露：正式跑在聚合对角全 NaN 时触发一次 `RuntimeWarning: Mean of empty slice`；只影响对角占位，不影响 110 个非对角读数，双跑结果仍逐字节一致。
- 日志：`logs/automation/m8_c2_real_sachs_run1.log`、`run2.log`、`mutation.log`、`m8_c2_real_sachs_full_regression.log`。

## 9. 下一最小动作

1. 修 0746 多变量装置：初始点 ≥5、cubic 条件数检查、多变量联合阈值预注册。
2. 把 Sachs 真实数据探针扩为**条件留出**（不是仅细胞留出），检验跨条件/跨干预泛化。
3. 对 M1 变异不红给出机制解释或替换主动评分；禁止用当前读数宣称“主动因果实验策略”已成立。
