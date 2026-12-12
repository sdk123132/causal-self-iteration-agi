# 0852 — 结果：多解普通候选的生产 no-apply 与受信 replay（限定通过）

> 日期：2026-12-04｜执行节点：Windows PC
> 判词：**`MULTIPLE_VALID_NO_APPLY_REPLAY_PASS_SCOPED`**
> 纲领坐标：Q1/L1 可验证修改、事件承诺与受信 replay；服务 G3 前置安全。
> 这不是 G2 主动选点、G3.5/G4 增益、有效 RSI、G5、开放域能力或 C1/C2 恢复。

## 1. 预注册与执行链

- 0842 原预注册经 A 轴 `0/0`、B 轴 `0 BLOCKER / 1 NONBLOCKER` 批准；非阻断的 rule 普通候选计数建议由 0848 纳入。审批记录为 0844。
- 0843：固定 0819 proposer 绑定、q2 基线与 rule 前置检查。
- 0848：N 个普通候选＋至多 1 个 rule 的形状不变量；更正历史 v2 数量。
- 0851：最终实现复审发现结构审计、三个现行信任根和 B3B 行计数台账的额外范围，公开授权最小重锚/重登记。
- 0854：明确受信 head 与无外部锚点时全量重写/schema 降级的边界。
- 多轮实现审查发现的非弃权 v3 审计空洞、报告—候选位置绑定、rule flag 冲突及 schema 降级检查均在正式结果前修复，并增加对抗测试。最终 A 轴在 0854 威胁模型下 `0 BLOCKER / 1 NONBLOCKER / APPROVED=true`；B 轴要求的组合降级永久测试已补齐。

## 2. 八样本真实 no-apply

固定 0819 网格中每族前两个任务，共 8 个：`quadratic_a6:001/002`、`quadratic_a7:001/002`、`affine_q2:001/002`、`affine_q3:001/002`。

每个样本均由真实 `affine_first_proposer()` 在 `bound_proposer` 中生成三个不同 body 的候选，真实四关报告中 `affine_fit` 与 `quadratic_fit` 均 passed。显式 `abstain_on_multiple_valid=True` 后：

- 状态恰为 `abstained_multiple_valid`，schema 为 v3；
- 事件为 `detect, propose, validate×3, abstain_multiple_valid`；
- 无 `propose_rule`、`apply`、`rollback`；
- `applied_graph=None`，`final_graph == original_graph`；
- 输入 graph、evidence、probes 快照不变；
- JSON 重建、原 head 校验及同 proposer 绑定的独立 replay 逐字节一致。

这 8 个是生产 loop 契约样本，不是 84 任务质量双跑，也不用于估计普遍弃权率。

## 3. 非多解与默认兼容

- M1 恰 1 个普通 passed：未误弃权，仍按原逻辑 apply/rollback，恰 1 个 apply。
- AST=9：0 passed，仍 `no_valid_candidate`，无 apply。准确说法是“有候选但 0 通过”，不是空候选池。
- `disabled`、`no_gap`、`propose_failed`、`applied`、唯一普通通过＋rule 均有控制；空候选池的既有不变量不支持，本单元明确不覆盖。
- q2:001 在 `allow_rule_modification=True` 且新旗标 True 时，在 `propose_rule` 前弃权；False 时保留 3 普通候选＋1 rule 的 apply/rollback，并受信 replay 一致。
- G3 恰 1 普通 passed＋1 rule passed：未误弃权，rule 候选被应用，事件顺序和 replay 正确。

默认 False 的逐字节基线保持：

| 轨迹 | bytes | SHA256 |
|---|---:|---|
| M1 正例 | 10269 | `742df5463ec48320dbfdcc29e48ce4f66adaf802082865cf30c25da0ccb381b1` |
| a6:001 | 12535 | `63b4122ee8ca30405bb441a80e92940133914b3e8e96ca9631641366b25b560d` |
| q2:001 | 12513 | `0309f0cbb297072a6f36eb1d33d3eb27f30d9c2d381be6dec002bf4af889080a` |
| G3 v2 rule | 13897 | `5d564b5b95f1deef00c3ca3757147e25053f5508036dce1a67c07208ef5ecaf4` |

历史 v1 首条 canonical 12527 B / `631c397d…616e4`，已往返并受信 replay。六个 v2 JSONL 共 268 行，其中 **240 条 v2 trace、28 条 `trace=null`**；240/240 仅做 canonical 往返，**未全部受信 replay**。

## 4. 负对照、结构对抗与变异

定向测试最终 **22 passed in 2.42s**，日志 `logs/automation/0851_targeted_final_22.log`（104 B，SHA `fb5f476d…a459b`）。覆盖：

- 错误 head、trusted probes/evidence 篡改、replay flag 显式翻转；
- v1/v2 伪造弃权终态、v3 缺字段/错类型/错 flag；
- passed_count/payload 篡改，未重哈希由事件链拒绝，重哈希后由顶层承诺拒绝；
- 删除 validate/apply、插入无候选对应的 propose_rule、交换普通/rule 报告等重哈希伪造；
- `allow_rule_modification=False` 携带 rule 事件、schema 降级与删除首事件策略标记；持有原 head 时拒绝。

变异证据分两层，均如实保留：

1. 临时源码副本把真实早退条件改为 `if False and ordinary_passed_ids:`，未修改测试。`-k eight_fixed` 结果 **8 failed, 14 deselected**，8 个样本均因 `ValueError: 普通候选多解时必须弃权` 失败，退出码 1。日志 `0851_true_bypass_mutation_eight_red.log`，SHA `ebd9cba4…60e7`。
   - 首次 PYTHONPATH 隔离被 tests/conftest.py 覆盖，变异未生效，仍 22 passed；该次无效运行未作为证据。
   - 另一次完整文件变异因一个历史 JSONL 未复制全，出现 1 个无关 FileNotFoundError；随后用 `-k eight_fixed` 取得上述干净目标红态。两次过程均未修改工作区源码。
2. 永久测试在内存中绕过计数函数并包装 apply/validate。rule=False/True 均实测 `apply_calls=1`，rule validate 分别 0/1，事件分别到达：
   - `detect, propose, validate×3, apply, rollback`
   - `detect, propose, validate×3, propose_rule, validate, apply, rollback`
   随后由下游“普通候选多解必须弃权”不变量拒绝。日志 `0851_bypass_reached_apply.log`，SHA `bbb5aba1…658e`。

因此，早退检查本身可被变异测试检出；下游不变量是第二道防线，不把“捕获预期异常”误称为早期 no-apply 已生效。

## 5. 信任根与 B3B 台账

最终生产源码：

| 文件 | bytes | SHA256 |
|---|---:|---|
| `src/causal_rsi/modify/loop.py` | 33082 | `22d56f228ceee4f2a3eedd5008a0a3998a6b390b2f68f1e5746d2842bfd46a3c` |
| `src/causal_rsi/modify/replay.py` | 11011 | `37e1ba152aa2e4deb856e36f3f66eb48082956e1429e0038212a3fb3a2850957` |

仅更新三个现行测试中的 loop/replay 两个信任根：`test_g3_l3_acceptance.py`、`test_g3_experience_reorder.py`、`test_g3_experience_v11_bridge.py`。validate/eventlog/interface 三个锚点及历史 manifest、旧驱动均未批量替换。重锚表示公开审查后的现行源码变更，不表示新代码无漏洞或历史科学结果由新代码重算。

B3B 的 `EXPECTED_COSTS` 按最终源码重测后更新。它只是 Python 行追踪成本台账，不是耗时、内存、质量、因果收益或 RSI 增益。最终登记值：

| 族 | 臂 | propose | predict | validate | apply | loop_overhead | replay | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D | direct | 21025 | 6446 | 2082 | 16 | 288079 | 576977 | 894625 |
| D | recursive | 24933 | 26339 | 9265 | 32 | 998335 | 1650933 | 2709837 |
| H61/H67 | direct | 43981 | 13264 | 4245 | 32 | 586372 | 1165489 | 1813383 |
| H61/H67 | recursive | 47974 | 33157 | 11445 | 48 | 1322907 | 2291854 | 3707385 |

delta：D `1815212`；H61/H67 `1894002`。这些值由 `0852_b3b_cost_candidates_final.log` 采集，并由正式测试及 H61/H67 各自重复运行确认。不得与 0851 的中途候选值混用，也不据此重判 B3B 历史结论。

## 6. 回归与文件哈希

- 重锚/成本后的定向相关回归：**61 passed in 20.72s**，包含三个 G3 全套、B3B 四项、M1、base replay、learned order 与二次闭环。日志 `0852_targeted_after_reanchor.log`，SHA `0a3121b5…3b24d`。
- 完整 PC pytest：**1261 passed, 2 skipped, 0 failed, 1 warning in 677.97s**，退出码 0。唯一 warning 是既有 estimated fallback 的 `RankWarning`。日志 2001 B，SHA `a30ea948…a97f`。
- 较 0857 记录的 1236 passed/6 failed，当前为 1261 passed/0 failed：其中 22 个新增契约测试，其余增加来自此前失败/中止后完整收集与执行差异；本单元没有修改 C1 测试或科学判词。

本单元测试文件：

| 文件 | bytes | SHA256 |
|---|---:|---|
| `test_multiple_valid_abstention.py` | 23146 | `716a706442d63838a6ee47bd53a6ebfb0cb438b5896d61dcb04c8e05a3724dc6` |
| `test_g3_l3_acceptance.py` | 11158 | `b22a693ea5f744fae8aefdf87a9dbebf20aadcd5bfaa982ca4c07c2a073bf593` |
| `test_g3_experience_reorder.py` | 10391 | `bf9d36df2de0f850a9b0384bcb03b91696a6a3903889d83b1a756822655076c4` |
| `test_g3_experience_v11_bridge.py` | 16808 | `730d0c3dc1fb2b87ac30322b2dbc713c35d35c83b88d993a854f7a6a4d45c4f0` |
| `test_b3b_net_value.py` | 17529 | `3f06b3c1d1a2b217fc58a6e1652b27359a625dfa06b9812bfa1c5b874122c792` |

## 7. 已知限制

1. **不是系统范围默认开启**：`abstain_on_multiple_valid` 默认 False，未接入或验证 `orchestrate_query` 等包装入口。
2. **不是所有形状**：只覆盖选定单变量任务、显式 proposer、普通候选 N=1/2/3 的相关路径与至多一个 rule；空候选池、多 gap、多变量和其他 rule 生成情形未穷尽。
3. **结构不变量不是全量重写认证**：无原 head/外部锚点时，攻击者可一致重写事件与顶层 schema，使其表现为另一份旧策略轨迹；这不等于原哈希链被无锚点攻破。独立 replay 能发现受信输入/配置/proposer 下的漂移，但不能识别一份自洽替代历史的来源。
4. 240 条历史 v2 只做序列化往返，未全部受信 replay。
5. 本单元不证明系统学会识别多解、主动选择信息点、避免负迁移、获得修改器能力增益、实现有效 RSI，或通过 G2/G3.5/G4/G5。

下一硬门若继续沿 Q1/L1，应另立预注册把该策略显式接入目标编排入口并验证兼容性/覆盖成本；若沿研究主攻，则回到等预算主动第三查询或 C1 新证据，不得把本安全单元当作能力门突破。
