# 0832 — 结果：C1 隐状态族信息探针（REPRESENTATION_FAIL）

> 日期：2026-12-04｜执行节点：PC｜对应预注册 0831。
> 判词：**`C1_HIDDEN_REPRESENTATION_FAIL`**。C2 总门仍 `GATE_NOT_PASSED`。

## 1. 核心结论

绕过 40 维曲线摘要，直接读冻结 C1 的 192 维内部隐状态，**没有攻破 C1 表示瓶颈**；相反，族信息读数比 0762 的曲线 Parzen 更差。

这意味着：当前 C1 的瓶颈不只是输出读出器，**记录编码与内部表示本身也没有保存足够的机制族信息**。

## 2. 装置

- 权重：`0614_causal_internalize_final_weights_run1.json`，SHA256 与 0753 冻结一致；
- 复用 0753 的 `make_task/initial_records/fixed_choice/query_environment`，同种子 88001–88003、同固定轨迹；
- 按 0756 排除 4 个平坦任务，保留 **116 任务 / 232 变量**；
- 主表示：`pooled + a_hidden + mean(e) + std(e)` = **192 维**；
- 读出器：Parzen h=0.75；折：leave-one-seed-out；
- 不使用测试折标签训练，不调整阈值/带宽/表示容量。

## 3. 主读数（192 维 hidden bundle）

| 指标 | 实测 | 门槛 | 结果 |
|---|---:|---:|---|
| 每变量 acc | **0.3319** | ≥0.65 | FAIL |
| 联合 acc | **0.0862** | [0.35,0.95) | FAIL |
| Brier mean | **1.2780** | ≤0.70 | FAIL |
| 平均熵 | **0.1059** | [0.20,1.50] | FAIL（近 one-hot） |
| 最低族召回 | **0.3000**（bump） | ≥0.35 | FAIL |
| 最大非对角错分 | 0.4000 | ≤0.80 | PASS |
| 标签置换负对照 | **0.1988** | ≤0.30 | PASS |

五族召回：constant 0.4211、linear 0.3111、tanh 0.3137、cubic 0.3276、bump 0.3000。没有一族达到 0.35。

### 辅助表示（只用于定位，不用于事后选最佳）

| 表示 | 每变量 acc | 联合 acc | Brier | 熵 |
|---|---:|---:|---:|---:|
| pooled 48 维 | 0.3793 | 0.1466 | 0.7788 | 1.0013 |
| a_hidden 48 维 | 0.3879 | 0.1466 | 0.8327 | 0.8372 |
| e_summary 96 维 | 0.3362 | 0.1121 | 1.1939 | 0.2171 |
| **hidden bundle 192 维** | **0.3319** | **0.0862** | **1.2780** | **0.1059** |

辅助表示也都低于 0.40，不支持“隐状态某一处已经藏有 0.65 级族信息”。

## 4. 复现与变异

- run1/run2 逐字节一致，SHA256：
  `67E0601D18EDC55CE54FAEDD5DD592AB63223EF9D29C9464DA8F43BE7E8E03E8`。
- 独立重算不 import 驱动，232 样本/116 任务、混淆矩阵、acc/joint/Brier/熵/召回全部一致，`status=PASS`。
- 训练标签置换 200 次：mean 0.1988、q95 0.2457、max 0.2716，符合机会水平。
- 隐状态全零对照：每变量 acc 0.1638、联合 0、均匀熵约 1.609，符合无信息预期。

## 5. 解释与边界

1. 本单元否定的是：**冻结 C1 当前记录编码与内部状态，在 0753 的装置上不足以提供 0.65 级族信息**。
2. 不是证明所有神经表示都不可能；也不是 C2 总门失败的新全称证明。
3. 0759/0762/0796 的曲线读出结果不回填；本结果加强“当前 C1 表示路线已到顶”的判断。
4. 不启动 C2 主动阶段，不登记主动策略增益；C2 总门仍 `GATE_NOT_PASSED`。
5. 若继续 C1，应另立**重训 C1 的直接机制分布头/原始记录编码器**预注册，而不是继续在这批隐状态上调分类器。

## 6. 产物与测试

- 预注册：`docs/0831`。
- 驱动：`logs/automation/m8_c1_hidden_probe.py`；独立重算：`logs/automation/m8_0831_independent_recompute.py`。
- 结果：`results/0831_c1_hidden_probe_run{1,2}.json`、`results/0831_c1_hidden_probe_mutations.json`、`results/0831_c1_hidden_probe_adjudication.json`。
- 契约：`tests/realdata/test_m8_c1_hidden_probe.py`，**3 passed**。
- 全量回归（PC 主执行节点，2026-12-04）：**1100 passed / 2 skipped / 0 failed in 621.56s**；较 1097 基线恰 +3，新增隐状态探针契约全绿。唯一 warning 为既有 `RankWarning` fallback 测试。
- 日志：`logs/automation/m8_c1_hidden_probe_run1.log`、`run2.log`、`m8_c1_hidden_probe_full_regression.log`。

## 7. 下一最小动作

1. **停止当前 C1 曲线/隐状态读出路线**，不再调 Parzen/MLP/带宽。
2. 若继续 C1/C2：另立“原始干预记录序列编码器＋直接机制分布头”的重训预注册，并先通过独立种子判别力。
3. 若不重训 C1，维持 0673 的 C2 降级，保留解析主动实验与 RSI 真实闭环证据。
