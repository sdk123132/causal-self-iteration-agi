# 13 — 因果推理 RSI

> 最高纲领：`00_CHARTER.md`；转向决定：`docs/0335`；接手先读 `AGENTS.md`。

**一句话**：构建能够通过干预识别因果结构、通过经验改善自身修改机制，并在留出任务上证明修改能力增长的**因果推理 RSI**。

项目不以函数拟合冒充因果识别，不以规则被执行修改冒充有效 RSI，也不以 LLM 输出冒充因果证据。LLM 只能作为可插拔候选生成器，核心裁决必须经过因果证据、四关、受信 apply/rollback 与 replay。

## 目录

| 路径 | 内容 |
|---|---|
| `00_CHARTER.md` | v2 最高纲领与完整达成判据 |
| `01_ARCHITECTURE.md` | CausalIR、受限 AST、自我修改闭环与信任根 |
| `02_ROADMAP.md` | G0–G5 门序、M7 队列、停止与降级规则 |
| `PROGRESS.md` | 唯一进度索引：当前判词、负结果、检查点与下一断点 |
| `AGENTS.md` | 接手入口、当前主攻与硬证据规则 |
| `docs/` | 预注册、结果、审计和转向决定 |
| `src/` | 因果执行与安全自修改底座 |
| `tests/` | 契约测试 |

## 当前状态

**统一进度索引：`PROGRESS.md`**（当前门序、判词、负结果、检查点和下一断点）；机器断点为 `auto-state.json`。

- **已有底座**：CausalIR、do/intervene、受限反事实、四关、信任根、apply/rollback、确定性 replay。
- **限定正证据（历史）**：M7-2 候选识别/弃权；M7-3 主动干预；0366/0368 不可识别弃权；0379 双族 G2 留出复核；0384 当前树 L3 安全复验。
- **负结果仍然有效**：0349 `NO_PRODUCT_GAIN`、0364 `MODIFIER_GAIN_NEGATIVE_OR_MIXED`、0394 `CAPABILITY_CHAIN_FAIL`、0444 `COMPOUND_INTEGRATION_INSUFFICIENT`、0445 `COMPOUNDING_ROUTE_STOP_REQUIRED`；不得用后续局部通过救正。
- **当前进展（2026-12-02，进度到 0683）**：`00_CHARTER_C` 的 **C2 门 = `GATE_NOT_PASSED`**（神经主动发现降级，保留离线因果世界模型，见 `docs/0673`）；**D-0 并行路线**已收口为 `D0_AGGREGATE_SCOPED_PASS`（`docs/0682`），并经 `D0_THREE_PROPERTIES_JOINT_PASS_SCOPED`（`docs/0734`）**联合关闭 E5**——性质1 干预迁移 / 性质2 选择性预测弃权 / 性质3 上下文条件化设计在同一组机制实例上**同时成立**（scoped）；**I4 回归基线已清**（`docs/0681`，`970 passed / 2 skipped / 0 failed`）。全项目瓶颈分层诊断见 `docs/0683`。
- **能力边界**：有效 RSI / G5 仍未成立（真实候选池 compounding 不可复现）；D-0 仅二变量加性、岭回归基；**唯一阻断式瓶颈 = P0-b：C2 神经门在当前 C1 表示下不可识别**（需 C1' 可分辨重训才可恢复 C 线主张，否则维持降级）。

## 无人值守自动研究

- 工作流：`AUTOMATION.md`；研究队列：`AUTOWORK.md`；机器断点：`auto-state.json`。
- 锁与编号统一经 `scripts/auto_research.ps1`；未持锁不写文件、不跑测试、不提交。
- 停止方法：在本目录创建空文件 `STOP`。不要删除或改写该停止开关。
- 编排与实验 Python：`C:\Users\MR\anaconda3\python.exe`；**owner 2026-12-01 直接指示：后续实验直接在 PC 执行**（取代 2026-11-29 的 S100-only 规则）。S100 为可选节点，入口 `python scripts/s100_exec.py doctor|sync|run|pull`，使用时仍遵守温控/资源门。
- S100 温控：每次运行风扇 PWM 255（约 9600 RPM）；Warn ≥44°C，Abort ≥46°C 或风扇 <1000 RPM；超温终止进程组并保存 trace。资源门由 owner 2026-11-29 统一为 **6 GiB**（可用内存下限与新增内存上限，见 `docs/0481`）；符号实验优先 CPU，不要求训练模型基座。

## 怎么推进

按 `02_ROADMAP.md` v2.1 的 **G1→G2→G3→G3.5→G4→G5** 门序推进。每轮标注 Qx/Ly、目标门、可失败判据与停止条件。

有效 RSI 必须证明：**新修改器在相同初始状态、相同信息与预算下，产生比旧修改器更好的留出后代。** 除此之外，结构递归、产品变准、replay 通过和工程测试增加均不得替代该证据。

## 当前证据链（2026-11-28，Route B 主动判别路线）

| 判词 | 来源 | 意义 |
|---|---|---|
| `CAUSAL_STAGEWISE_IDENTIFICATION_PASS_SCOPED` | 0338/0339 | 候选收缩、非单例弃权、信息分歧选点 |
| `ACTIVE_INTERVENTION_PASS_SCOPED` | 0340–0343 | 自适应平均真实成本 1.0，优于固定/随机 |
| `L3_RECHECK_PASS` | 0345 | L3 安全复核（旧基线） |
| `L3_REVALIDATION_PASS_SCOPED` | 0398 | L3 全契约复核：E1–E6 全过 |
| `TRANSFER_NEGATIVE_OR_MIXED` | 0400 | G3.5 经验迁移负/混——统计经验路线停止 |
| `ACTIVE_DISCRIMINATION_MODIFIER_PASS_SCOPED` | 0403 | 主动判别六族同起点对照全正 |
| `ACTIVE_DISCRIMINATION_MODIFIER_HOLDOUT_PASS_SCOPED` | 0407 | 第二电池 C 族跨族域重复 |
| `ACTIVE_DISCRIMINATION_CROSSGEN_HOLDOUT_PASS_SCOPED` | 0412 | 跨代 M2>M1 四族全正 |
| 跨代重复成立（缺口 1 闭合） | 0415 | D9–D12 第二电池同构重复 |
| `BOUNDARY_THEOREM_VERIFIED_GRID110` | 0421 | M1/M2 边界定理 110 对全网格验证 |
| `NONAFFINE_MULTIVAR_DESIGN_PROOF_TRUE` | 0426 | 非 affine 多变量判别可行（G5 域前置） |
| `COMPOUND_INTEGRATION_INSUFFICIENT` | 0438 | 原始双臂 null 摘要未保存 trace，不能精确归因；预算偏差已披露；严格重跑见 0444 |
| `SRC_INTEGRATION_REGISTERED_V3` | 0442 | V12 单输入 reduced-quintic 四关/apply/replay 工程集成；47 src / 80 tests；完整回归 742 passed |
| `PREREGISTERED_NOT_EXECUTED` | 0443 | 真实 V12＋0438 原 fixture 的 M2/M3 严格重跑协议；trace/ledger/replay/双跑判据已冻结，执行结果见 0444 |
| `COMPOUND_INTEGRATION_INSUFFICIENT` | 0444 | 真实 V12＋0438 原 fixture：M2/M3 首点零一致回退，同选错误 quintic 拟合图，applied_is_truth=false、delta=0；四臂完整性检查全过，双跑与八个 trace/replay 逐字节一致 |
| `COMPOUNDING_ROUTE_STOP_REQUIRED` | 0445 | 0432/0434 降层为手工 S/Q5 算术检查；停止当前 0438/0444 装置救正，不否定 owner 授权的全新 fixture 预注册 |
| `PREREGISTERED_NOT_EXECUTED` | 0446 | owner 选 B：自主委员会对手＋一次最大分歧查询；N1–N4 全整数系数，固定锚点对照可判红 |
| `APPARATUS_FAIL` | 0451 | 正式 run1 的 8 臂均完成自修改，但 ledger 把基础 3 候选与追加后 4 候选错误要求同 multiset；无正式正证据 |
| `PREREGISTERED_NOT_EXECUTED` | 0452 | 冻结完整四候选 pool/ranked、独立重算、严格 calls/schema、R1–R6 与变异矩阵 |
| `LEDGER_WIRING_CORRECTED_STATIC_PASS` | 0453 | 11 项契约通过、预检 57/57 全绿、独立复审 0/0；正式调用与 run 均为 0，待 0454 预注册 |
| `PREREGISTERED_NOT_EXECUTED` | 0454 | 正式双跑/裁决协议已冻结：65 项 stage-aware preflight、canonical run、review 门、80/160 预算；最终复审 0/0，正式调用仍为 0 |

**与负结果链的关系**：0349/0364/0394/0400（统计经验路线）停止令不变；主动判别路线（结构化主动实验）与统计经验路线由 0401 归因＋0419 边界刻画双向支撑——两路线分开。

**G4 状态**：0431 复审确认六判据全项满足；缺口 1（跨代重复）由 0415 闭合，缺口 2（独立实现复现）由 0430 闭合。**G5 正式启动尚未发生**；0442 只是 V12 单输入 proposer 的工程集成，0444 已证明真实 V12 三候选池不能在 0438 原 fixture 上复现 compounding 对照，0445 进一步停止当前装置救正。owner 选 B 后，0453 已完成新 fixture 的 ledger 接线更正与全绿静态门，0454 已完成正式双跑与裁决协议预注册并冻结 65 项 stage-aware preflight、canonical run、review 门与 80/160 预算；正式驱动、双跑和裁决已于后续推进至 0683 断点（详见 `PROGRESS.md`）。

## 2026-12-02 增补证据（D-0 / C2 降级 / 基线清理 / 瓶颈表）

| 判词 | 来源 | 意义 |
|---|---|---|
| `GATE_NOT_PASSED`（C2 门） | 0673（汇总 0635–0639） | 神经主动发现降级：保留离线因果世界模型，暂停主动发现主张 |
| `D0A_INTERVENTION_TRANSFER_PASS_SCOPED` | 0647/0674 | 干预迁移：相对纯观测成立；相对同覆盖随机增益≈端点覆盖（4/5，≈0.946） |
| `D0B_SELECTIVE_RISK_PASS_SCOPED` | 0669/0675 | 选择性预测弃权：risk_kept@80% 0.793、AURC 0.474<随机 1.91（三性质最稳健） |
| `D0C_CONTEXT_POLICY_PASS_SCOPED` | 0680 | 上下文条件化设计：policy/old 0.908、5/5 种子、r0=0.65；增益集中 R=0.5 桶 |
| `D0_AGGREGATE_SCOPED_PASS` | 0682 | D-0 三性质**分别** scoped PASS；R1 关闭、E5 登记 OPEN（禁止叠加宣称） |
| `D0_THREE_PROPERTIES_JOINT_PASS_SCOPED` | 0734 | D-0 三性质在**同一组机制实例**上**同时成立**；E5 由 OPEN → CLOSED（scoped） |
| `I4_BASELINE_CLEANED` | 0681 | 全量回归 30 failed → 0（2 平台 skip）；收集 1445→972 |
| 全项目问题清单 / 瓶颈问题表 | 0672 / 0683 | 问题、表观与原因的分层诊断 |

**当前断点（2026-12-02）**：进度到 **0683**；下一单元候选 = L2-1 装置扩展（三变量/非加性）或维持 C 线降级；若要恢复 C 线主张须先做 C1' 可分辨重训并过判别力。
