# 0842 — 预注册：多解合法候选的生产 no-apply、事件承诺与受信 replay

> 日期：2026-12-04｜执行节点：PC｜状态：**实现前冻结，待双轴复审**
> 预留结果：0843；独立复审/更正：0844。
> 纲领坐标：**Q1/L1 可验证修改与审计信任根**，服务 G3 前置安全；不是 G2 主动选点、G3.5/G4 增益、有效 RSI 或 G5。

## 1. 问题与已有证据

0837 的策略层 `UNIQUE_ONLY` 在 84/84 个两点证据任务上检出至少两个通过候选并弃权，但该逻辑只存在于实验驱动，没有进入生产修改 loop。真实 `self_modify_once` 当前按候选顺序选择首个通过报告并调用 `apply_candidate`；即使随后 rollback，也已产生实际 apply 事件。

执行前内存核查（非正式质量结果）：

- `affine_q2:001`、`affine_q3:001`、`quadratic_a6:001` 在真实 loop 中均有 **2 个通过报告**，当前状态为 `rolled_back`、`applied_graph != None`，事件含 apply/rollback。
- M1 正例夹具恰有 **1 个通过报告**，当前 `rolled_back`。
- M1 夹具在 `ValidationConfig(max_total_ast_nodes=9)` 下为 **0 个通过报告**，状态 `no_valid_candidate`。

因此本装置能区分“多解需弃权”“唯一解可修改”“无合法候选”三种情况。

## 2. 最小改动与默认兼容

仅修改：

- `src/causal_rsi/modify/loop.py`
- `src/causal_rsi/modify/replay.py`
- 新增定向测试 `tests/recursive/test_multiple_valid_abstention.py`

不修改 propose、validate、apply、rollback、候选排序、四关阈值、信任根、学习规则或任何历史结果。

新增显式参数：

```text
abstain_on_multiple_valid: bool = False
```

同时加入 `self_modify_once` 与 `replay_modification`。默认 False 时：

- 候选顺序、选择规则、事件序列、状态、trace schema 和 JSON 必须逐位保持既有行为；
- 旧 v1/v2 trace 的反序列化与 replay 不变；
- 不读取新的全局旗标，不改变默认 proposer。

## 3. 新终态与 trace 契约

当且仅当 `abstain_on_multiple_valid=True` 且通过报告数 **≥2** 时，在正常首个通过选择之前返回：

```text
status = "abstained_multiple_valid"
```

必须满足：

1. `applied_graph is None`；`final_graph == original_graph`；原图对象与内容不变。
2. 不调用 `apply_candidate`，事件中不存在 `apply` 或 `rollback`。
3. 事件序列为 `detect, propose, validate×N, abstain_multiple_valid`，终态事件位于末尾。
4. 终态 payload 至少含 `original_hash`、`candidate_ids`（全部候选，稳定顺序）、`passed_candidate_ids`（通过报告对应 ID，稳定顺序）、`passed_count`。
5. `gaps/candidates/validations` 完整保留，供审计和独立重算；不得只保存一个“弃权”布尔。
6. `rollback_after_apply` 可保持调用者传入值；该终态不执行 rollback，不得伪造 applied/rolled_back。
7. `allow_rule_modification=True` 的递归路径若产生 ≥2 个普通通过报告，也必须在任何 rule apply 之前弃权；若 rule 候选本身被接受，不得借此绕过多解检查。本单元不改变 rule 修改的其他既有契约。

### 3.1 schema

新增 **v3 trace**，在 v2 字段基础上显式保存：

```text
abstain_on_multiple_valid: true
```

仅当 `allow_rule_modification=True` 且使用新旗标时仍使用 v3；`allow_rule_modification=False` 但新旗标非默认时也使用 v3。新参数为 False 时继续输出原 v1/v2，不得因字段存在而改变旧 JSON。

v3 反序列化必须要求该字段为 bool，并核对 `status` 与旗标：

- `abstained_multiple_valid` 只允许在旗标 True 时出现；
- 旗标 True 时其他状态仍可出现（例如唯一候选 applied、0 候选 no_valid、disabled），不得强制所有轨迹都是弃权；
- 旧 v1/v2 缺少该字段时解释为 False，但不得接受旧 schema 中伪造的新终态。

`ModificationTrace` 增加只读属性 `abstain_on_multiple_valid`。构造参数使用默认 False，避免破坏既有直接构造调用。

## 4. 独立受信 replay

`replay_modification` 增加可选 `abstain_on_multiple_valid: bool | None = None`：

- None：从 trace 恢复；
- 显式 True/False：必须与 trace 记录一致，否则拒绝；
- 与 enabled/rollback/config 一样，不能只信任内嵌图或事件。

普通 replay 使用独立传入的 graph/evidence/probes 重新执行并逐字节比较 `to_json()`；递归 `allow_rule_modification=True` 路径同步实现相同的多解检查和 v3 旗标传递，并继续要求独立 `expected_head_hash`。

至少验证：

- 保存的弃权 trace 可从 JSON 重建，event hash chain 有效；
- 独立受信输入 replay 后 JSON 完全一致；
- 错误 `expected_head_hash` 拒绝；
- 篡改 trusted probes/evidence 导致漂移或拒绝；
- 显式翻转弃权旗标会被拒绝，而不是按新旗标重放后产生另一个“合法”结果；
- 对 trace 状态、`applied_graph`、事件 payload 或 passed IDs 的篡改不能仅靠改状态蒙混；结构不变量与独立 replay 至少各覆盖一类。

## 5. 判别力与测试矩阵

新增测试必须先在实现前因缺少参数/状态而失败（收集或调用 TypeError 可作为红态），实现后全部通过，并保存真实日志。

### A. 默认兼容

1. 默认 `abstain_on_multiple_valid=False` 的 M1 正例与 0819 多解样本，状态/图/事件与基线一致；旧 v1/v2 fixture JSON 可读取。
2. 同一输入显式传 False 与不传参数的 `to_json()` 完全相同。

### B. 多解弃权（至少 q2/q3/a6 各 2 个任务，共≥6）

从 0819 冻结 84 网格中按文档顺序选取每族前 2 个 D2 eligible 任务；若不足 6 个则装置失败，不得临时换族。每个任务：

- 初始 H/C1；
- 真实 propose 生成三候选；
- 真实四关报告中 quadratic/affine 均 passed，且 body 不同；
- 新旗标 True 时状态恰为 `abstained_multiple_valid`；
- passed_count≥2、无 apply/rollback、applied=None、final=original；
- 原图哈希与输入 Evidence 不变；
- JSON 重建＋独立 replay 逐字节一致，事件链与 head 校验通过。

这 6 个是**真实 loop 契约样本**，不是 84 任务质量双跑，也不用于估计弃权率；0837 已有 84/84 策略层结果。

### C. 非多解控制

1. M1 正例恰 1 passed：新旗标 True 时仍按原逻辑 `rolled_back`（若 rollback_after_apply=True），有且仅有一个 apply；不得误弃权。
2. AST=9 时 0 passed：新旗标 True 时仍为 `no_valid_candidate`，无 apply。
3. `enabled=False`：新旗标 True 时仍为 `disabled`，只有 disabled 事件。
4. 如实现触及 rule 分支，另加 `allow_rule_modification=True` 的多解测试；若该夹具不可构造，必须明确未覆盖，不得声称递归 rule 路径已验证。

### D. 负对照/变异

至少两类先红后绿：

1. 删掉/绕过 `passed_count>=2` 检查会导致多解样本出现 apply，测试必须失败；
2. 篡改终态 passed IDs、passed_count 或 event payload 中至少一项，状态不变量或 head/replay 必须拒绝。

变异可通过内存 monkeypatch/构造篡改实现，不修改冻结基线文件；保存变异名称、预期拒绝异常和结果。

## 6. 可失败判据与正式验收

以下任一成立，判 `MULTIPLE_VALID_ABSTENTION_NOT_CONFIRMED`，不得用“测试大多通过”替代：

- 多解样本仍发生 apply，或 applied/final 状态与原图不符；
- 唯一候选被误弃权，或 0 候选/ disabled 行为改变；
- 默认路径或旧 v1/v2 序列化不兼容；
- v3 旗标未绑定进 trace，replay 可显式翻转；
- 独立受信 replay 不逐字节一致，或错误 head/probe/flag 未拒绝；
- 事件序列、passed IDs/count 与真实报告不一致；
- 完整回归出现新增失败。

全部满足则判：

```text
MULTIPLE_VALID_NO_APPLY_REPLAY_PASS_SCOPED
```

该判词仅覆盖上述单变量、精确四关、显式开关和选定夹具；不表示系统已学会识别多解、不表示所有多 gap/多变量/rule 修改均安全，也不表示避免负迁移后获得了能力增益。

## 7. 执行顺序与资源

1. 0842 落盘后进行 A（契约/因果边界）与 B（实现/replay/复现）双轴只读复审；两轴均 **0 BLOCKER** 才能改实现。
2. 保存实现前红态；实现最小补丁；运行定向测试并保存日志。
3. 对最终 diff 再做双轴复审；若改变 schema、终态或 replay 语义，必须重新审查。
4. 运行相关既有 replay/loop 测试与完整 pytest，保存真实总数和耗时。
5. 结果写 0843，独立复审写 0844；更新 PROGRESS/AUTOWORK/auto-state、登记 iteration、释放锁。
6. 不跑 84 任务正式双跑，不训练，不访问 final 测试域，不安装依赖，不提交 git。
