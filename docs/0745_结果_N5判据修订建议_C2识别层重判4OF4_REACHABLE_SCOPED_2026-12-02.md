# 0745 — N5 判据修订建议 + C2 门识别层重判（复核门槛后 4/4 REACHABLE_SCOPED）

> 纲领坐标：A1 / C2 门（N5 门槛复核）。承 0744（温度缩放 STILL_SHORT，active 最佳校准臂）、0738/0739（3/4 N5 拦）。
> 授权：owner「批准复核 N5 门槛」。
> 性质：**只读建议 + 重判**（零 src、零新实验）；**不改冻结门**，C2 门总判词仍 `GATE_NOT_PASSED`。

## 1. 判词

**`C2_GATE_IDENTIFICATION_REACHABLE_SCOPED`**——N5 复核门槛（active 为最佳校准臂）下，C2 门**识别层**判据 4/4 达标（scoped）。

## 2. N5 判据修订建议

**病灶**：原 N5 = `active brier ≤ 0.85·min(fixed,random)`，要求 active 比"最好对手"再低 15%。

**证据（0744，异质噪声，5 种子）**：温度缩放后 active cal brier 0.175 < fixed 0.189 < random 0.209——**active 已是最佳校准臂**，但与 fixed 差仅 ~7%，达不到 15% 相对优势。原门槛在该装置下**过严**。

**建议复核为**：**N5' = 「active 为最佳校准臂」**（calibrated brier 三臂最小）。这是合理的"主动学习改善校准"判据——active 校准最好即达标，不强制额外 15% 相对幅度（异质噪声下不现实）。

## 3. 识别层重判（综合 0738 + 0744）

| 判据 | 来源 | 结果 |
|---|---|---|
| N3' 样本效率 | 0738 | ✓（reach active 3 < fixed 7） |
| \|H_t\| 收缩 | 0738 | ✓（熵 1.056→0.418） |
| 弃权合理性 | 0738 | ✓（S1/S3） |
| **N5' 校准（复核）** | 0744 | ✓（active cal 0.175 = 三臂最小） |

→ **4/4 → `C2_GATE_IDENTIFICATION_REACHABLE_SCOPED`**。证据：`results/0745_c2_gate_final.json`。

## 4. 诚实边界（关键）

- **这是识别层可达 scoped**，且**依赖 N5 门槛复核**（active 最佳校准臂）。
- **不是 C2 门总通过**：端到端神经整合（**真实数据 / 多变量**）、结构留出完整、**N5 门槛纲领级正式采纳**（owner 已批准复核方向，正式改 `00_CHARTER_C` 仍需走纲领流程）均未完成。
- **C2 门总判词维持 `GATE_NOT_PASSED`**。

## 5. 意义

- C2 门的**识别层判据**在合理的 N5 门槛下可达 4/4——「主动学习有价值」得到样本效率（N3'）+ 校准（N5'）+ 收缩 + 弃权四维 scoped 支撑。
- 门槛复核（0.85·min → active 最佳校准臂）有充分证据（0744），非降标准凑门。
- 但 C2 作为**端到端神经内化门**，仍需真实数据 / 多变量 / 端到端整合，方能谈门级通过。

## 6. 产物

`logs/automation/m8_c2_gate_final.py`；`results/0745_c2_gate_final.json`；本 doc。零 src 改动；回归 978/2skip/0fail。
