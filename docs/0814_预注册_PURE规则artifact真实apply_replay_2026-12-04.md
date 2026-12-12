# 0814 — 预注册：PURE 排序规则 artifact 的真实 apply、回滚与独立 replay

> 纲领坐标：Q3/L3 可验证修改闭环 + G3.5 经验迁移的工程必要条件；承接 0810/0811。
> 状态：**FROZEN_V1_PENDING_DUAL_REVIEW**。文档 0814/0815/0816 已声明。
> 执行节点：PC-Windows；不改默认 proposer、不修改四关/信任根/评分器。

## 1. 本轮只解决什么

0811 证明 PURE 在 80 任务上可改善首个合法候选的留出 SSE，但其 OLD/MAX/PURE 是实验驱动中的直接排序，未经过 `self_modify_once → apply_candidate → 事件哈希链 → rollback → replay_modification`。

本单元把 `q>=2` 的 PURE 规则冻结为**不可变 JSON artifact**，通过显式、默认关闭的 proposer 绑定接入真实单次修改闭环，检验：

1. OLD/NEW 是否使用同一候选池、同一证据、同一配置和相同候选上限；
2. NEW 是否只改变候选顺序，并真实通过四关、apply、产生哈希链事件；
3. apply 后能否回滚到原图；
4. 独立受信输入 replay 是否逐字节重建完整轨迹；
5. 0811 的 48 胜/0 负/32 平能否在真实闭环中保持。

**不做**：修改 `propose.py` 或规则解释器自身的源码、规则自动生成、多代递归、跨代复合、G5、开放域。图候选 apply 与“修改器源码 apply”严格分账；本单元即使全过也不称有效 RSI。

## 2. 规则 artifact 与信任边界

新增默认关闭模块：

```text
src/causal_rsi/modify/learned_order.py
```

其唯一规则数据为：

```json
{
  "schema": "causal-rsi-learned-order-v1",
  "rule_id": "pure_q2_quadratic_first",
  "q_a_exact": "2",
  "source_result_sha256": "24cfc3f4d71c1337780425337b3977358a8d726cb55b6808fc540e97bec76ccc",
  "history_result_sha256": "9e565f94cad035a64eb7cf283384d0f7f65bcb0c34ed8fc643d197359f831a94",
  "scope": "single-input quadratic_fit versus affine_fit ordering; no truth/holdout access"
}
```

规则构造时验证 schema、q 为正有理数、两个 SHA256 格式；不接受任意代码、AST、文件路径、回调或测试标签。q 由当前 history 与 gap 绑定的 counterexample 计算，公式同 0810。只读取 graph/gaps/evidence 的公开受信字段。

`learned_order_proposer(rule, candidate_source)`：

- 调用一次冻结的 `_quadratic_dispatch` 生成候选；
- 校验返回 tuple、CandidatePatch、唯一 ID、数量 `1..3`；
- 若 q>=2 且同时存在 `quadratic_fit` 与 `affine_fit`，将 quadratic 提前，其余保持原相对顺序；否则原样返回；
- 不新增/删除/修改候选 body，不读取 kind、真参数、留出 x/y、SSE 或历史成绩；
- q 分母为 0、证据缺失/重复或候选 ID 非法时显式失败，不静默回退。

`bind_learned_order(rule)` 只设置 `loop._propose_fn` 与 `replay._propose_fn`，并返回/提供上下文管理器恢复原绑定。**默认导入和默认 `propose` 路径不变**；测试结束必须恢复，避免污染其他测试。

轨迹 schema 不新增 proposer 字段，以免改变信任根和历史 replay。规则 artifact SHA256、模块 SHA256、绑定名称与每次运行结果一起保存在外部运行清单/结果中；replay 时必须使用同一显式绑定。该外部绑定是本单元的信任边界，**不声称事件日志已自动提交 proposer 哈希**。

## 3. 任务与两臂

复用 0810 的 80 个任务、初始图、真实 detect、history/counterexample、probes、`ValidationConfig(13,7,4)` 和留出 `{0,4,6}`。任务顺序与 ID 完全一致；不得按结果增删。

- **OLD**：`_quadratic_dispatch` 原顺序 `(quadratic, counterexample_offset, affine)`。注意这与 0811 的 `OLD_ORDER=(offset,affine,quad)` **不同**。为避免混淆，另设 **AFFINE_FIRST** 参照臂，顺序为 `(offset,affine,quad)`，用于复现 0811 的质量比较。
- **NEW**：同一 `_quadratic_dispatch` 候选池；q>=2 时 `(quad,offset,affine)`，q<2 时 `(offset,affine,quad)`。因此 NEW 在 q>=2 时与 OLD 相同，在 q<2 时与 AFFINE_FIRST 相同。
- 主质量比较必须是 **NEW vs AFFINE_FIRST**，才能检验 0811 PURE 迁移；**NEW vs OLD** 只报告真实 V11 默认顺序的成本/质量差，不混入 P1–P5 的零伤害判据。
- 三臂都通过同一 `self_modify_once(..., enabled=True, rollback_after_apply=True)`；每任务候选上限 3，配置相同。若生产函数因首个合法候选后停止验证，则实际验证次数可以不同；必须记录，不能要求三臂调用数相等。`validation_predict_calls` 单独报告，质量与效率分账。

0811 的“同任务三策略全部验证三候选”是实验池报告；本单元真实闭环按生产 loop 的首合法选择与短路规则运行，候选池上限相同但验证次数可不同。不得为了强制相同调用数修改 loop。

## 4. 执行与 replay 协议

每个任务、每个策略：

1. 从规范 fixture 构造全新原图和 evidence；记录初始图哈希。
2. 重置生产 predict 计数器，运行 `self_modify_once`；记录 trace、候选顺序、验证数、predict calls、状态、applied/final 图哈希、事件 head。
3. 要求 `status=="rolled_back"`、存在唯一 `apply` 与 `rollback` 事件、`applied_graph` 非空、`final_graph==original_graph`、事件链 `event_log.verify()` 通过。
4. 从保存的**独立受信原图 JSON、evidence JSON、probes、config**重建输入，在相同策略绑定下调用 `replay_modification`，传入 `rollback_after_apply=True`、`expected_head_hash=trace.event_log.head_hash`，并要求 `replayed.to_json()==trace.to_json()`。
5. 篡改一个受信 probe 或预期 head 时，replay 必须拒绝（至少每策略一个代表性负例；不必 240 次全做篡改）。
6. 从 `applied_graph` 与选中 body 独立计算留出预测；生产 `predict` 与独立 Python AST 求值必须一致。SSE/MAE 使用与 0810/0811 相同的 binary64→Fraction 精确口径。

任一步骤失败记 `APPARATUS_FAIL`，保留异常和任务/策略，不得跳过或改用直接排序代替。

## 5. 预注册判据

### 5.1 工程门 E1–E6

```text
E1 默认关闭：未调用 bind 时 loop/replay 的 _propose_fn 与原函数一致；
   上下文退出后恢复；规则不含可执行代码/任意路径。
E2 候选守恒：每任务 NEW 与 OLD/AFFINE_FIRST 的候选 ID 集合、同 ID body 完全一致，
   候选数≤3；q 计算与 0810 preflight 一致；无 truth/holdout 读取接口。
E3 真实落地：全部 80×3 任务 status=rolled_back、唯一 apply/rollback、
   applied/final 哈希符合预期、事件链验证通过；选中候选均有 passed 报告。
E4 全量 replay：240/240 轨迹 replay 逐字节一致，head 匹配；篡改负例被拒。
E5 评价一致：全部 selected body 的生产 predict 与独立 AST 一致，
   AE/SE/SSE/MAE 重算 0 不一致；初始图/证据未被修改。
E6 双跑一致：正式 run1/run2 逐字节一致；驱动、规则 artifact、0810 结果哈希匹配。
```

### 5.2 质量门 Q1–Q5（NEW vs AFFINE_FIRST）

沿用 0811 的 80 任务和 both-valid 定义；由于真实闭环只应用首个合法候选，若某臂无合法候选，则不进入 both-valid 主质量子集，同时报告全 80 的合格/落地覆盖。

```text
Q1 both-valid N≥40，四族各≥8；
Q2 NEW 的 SSE 胜任务/N ≥0.60；
Q3 SSE 负任务=0；
Q4 四族平均 ΔSSE 均≥0，且 quadratic_a4/a5 平均>0；
Q5 NEW 相对 AFFINE_FIRST 不增加候选上限、不使用额外证据/真值；
   验证次数和 predict calls 分账报告，不要求相等。
```

预期若实现与 0811 完全等价，应为 48 胜/0 负/32 平、N=80；但这是待检验预测，不是允许删改的目标。真实 loop 短路不改变首个合法选择，因此理论上应复现；若不同，必须查候选生成、证据或选择语义，不得直接套用旧结果。

### 5.3 判词树

1. E1–E6 任一失败 → `LEARNED_ORDER_REPLAY_APPARATUS_FAIL`。
2. E1–E6 全过但 Q1 不足 → `LEARNED_ORDER_QUALITY_NOT_IDENTIFIABLE`。
3. E1–E6 + Q1–Q5 全过 → **`LEARNED_ORDER_REAL_LOOP_REPLAY_PASS_SCOPED`**。
   可声称 PURE artifact 在本 80 任务真实单次图修改闭环中可执行、可回滚、可独立 replay，并保持限定零伤害质量增益。
4. 工程门全过但 Q2–Q5 任一失败 → `LEARNED_ORDER_REAL_LOOP_NO_QUALITY_GAIN`，逐项报告。
5. NEW vs OLD 的结果另列，不改变上述判词；若 NEW 比 OLD 差，必须作为 V11 默认顺序的效率/质量代价披露。

## 6. 产物与复现

- 规则：`src/causal_rsi/modify/learned_order.py`；
- 契约：`tests/recursive/test_learned_order_real_loop.py`；
- 驱动：`logs/automation/m8_learned_order_real_loop.py`；
- 结果：`results/0814_real_loop_run{1,2}.json`；
- 独立裁决：`results/0814_real_loop_adjudication.json`；
- 运行清单：`results/0814_real_loop_run_manifest.json`（时间戳只放清单，不放进确定性结果）；
- 结果文档：`docs/0815_结果_PURE规则真实闭环_2026-12-04.md`；0816 仅用于更正/独立复核。

结果保存每任务三臂的完整 `trace.to_dict()`（含图、证据、报告和事件日志）、规则 q/顺序、predict calls、SSE/MAE 和 replay head。JSON 使用规范排序与 UTF-8，保证双跑可比。

完成后跑定向测试与完整回归，同步 PROGRESS/AUTOWORK/auto-state 并释放锁。若需要修改本预注册，必须在接触正式结果前另写 0816 或新编号更正，保留原文与已生成 preflight。
