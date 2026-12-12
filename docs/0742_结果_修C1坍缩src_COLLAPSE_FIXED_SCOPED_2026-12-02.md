# 0742 — 结果：修 C1 曲线坍缩 src（`C1_CURVE_COLLAPSE_FIXED_SCOPED`）

> 纲领坐标：A1 / C2 门（端到端神经整合）。承 0740/0741（含干预结构留出 SCOPED，无干预坍缩）、0687（坍缩缺陷）。
> 授权：owner「改 C1 模型 src 修坍缩」。
> 性质：**改 src**（`src/causal_rsi/drive/causal_internalize.py`，非信任根）；不改 C2 门总判词。

## 1. 判词

**`C1_CURVE_COLLAPSE_FIXED_SCOPED`**——C1 曲线坍缩（0687 缺陷）已修复：无干预时预测不再坍缩为 0，含干预行为不变。

## 2. src 改动（最小）

`src/causal_rsi/drive/causal_internalize.py` `_local_prediction` 删除一行硬编码：

```python
prediction = coefficients[:, 0]
- prediction[has < 0.5] = 0.0      # 删除：无干预记录时强制预测=0（坍缩根因）
return prediction
```

- **只影响无干预记录（has<0.5）时的预测**：原来强制 0，现用观测局部拟合；**含干预（has>0.5）行为完全不变**——故 C1a-2/C1b/C1c（0614–0619）历史判词（含干预/反事实/counterfactual 用 can_answer 独立控制）**不受影响**。
- 非信任根（信任根为 loop/replay/validate/eventlog/interface），改此文件不触发信任根。

## 3. 结果（双跑逐字节一致）

| 组 | B0（无干预）改前→改后 | B8（含干预） |
|---|---|---|
| 训练族 {linear,cubic} | 1.023 → **0.192** | 0.0007（不变） |
| 结构留出族 {tanh} | 1.003 → **0.471** | 0.027（不变） |

- **坍缩修复**：无干预 B0 从 ~1.0（预测=0）大幅下降到 0.19/0.47。
- **结构留出保持**：含干预 B8 不变（0.027<0.10）。
- `collapse_fixed(heldout_B0<0.8)=true`、`holdout_ok(heldout_B8<0.10)=true`。

## 4. 测试与回归

- **C1 相关测试**：`tests/drive/test_causal_internalize.py` + `test_neural_active.py` **21 passed**。
- **全量回归**：**978 passed / 2 skipped / 0 failed**（改 src 后基线不变，零破坏）。
- **双跑**：`0742_c1_collapse_fix_run{1,2}.json` 逐字节一致。

## 5. 意义

- C1 曲线坍缩（0687「C1_CURVE_COLLAPSE_CONFIRMED」，无干预 acc≈0）的根因（硬编码 prediction[has<0.5]=0）**已修复**。
- **端到端全预算**（低预算无干预期）不再坍缩——C1 可用纯观测预测（train 0.192），有干预时更准（0.0007）。
- 诚实边界：结构留出族 tanh **无干预**预测仍偏难（B0 0.471），有干预才达 0.027；这是结构留出纯观测的固有难度，非坍缩。

## 6. 对 C2 门

- 识别层 3/4（N5 拦）+ 结构留出（含干预）达标 + **端到端坍缩已修复**。
- 仍缺：N5 校准、真实数据/多变量、端到端完整重评估。
- **C2 门维持 `GATE_NOT_PASSED`**（坍缩修复是端到端的前提条件，不等于门通过）。

## 7. 产物

`logs/automation/m8_c1_collapse_fix.py`（双跑验证，复用 m8_c1_e2e_structure）；`results/0742_c1_collapse_fix_run{1,2}.json`；本 doc。src 改动：`causal_internalize.py` 1 行删除。全量回归 978/2skip/0fail。
