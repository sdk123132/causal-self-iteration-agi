# 0252 结果：外层编排接线——CARRIER_BLOCKED（M5-151）

> 类型：结果。上游：`0251`（预注册）、`0250`（三问分析）、`0227`（历史同墙）
> 纲领坐标：**Q2／L2**　判词：**`CARRIER_BLOCKED`**
> 日期：2026-11-24（跨夜完成，2026-11-25 登记）

## §1 做了什么

按 `0251` 的唯一改动落地：

```python
from ..concepts.decompose_nested import decompose_nested
...
candidates = decompose(origin, items) + decompose_nested(origin, items)   # L1 前、L2 后
```

未动 `should_decompose`、未动选择规则、未动默认开关、未动 `EXPECTED_COSTS`。

## §2 判据读数

| 判据 | 读数 | 结果 |
|---|---|---|
| **H1** 锚点精确 | `test_b3b_net_value.py` **4 passed in 20.72s**，D／H61／H67 逐项命中 | PASS |
| **H2** 默认关闭 + 同一对象 | `_OUTER_DECOMPOSITION is False`；把 `self_modify_once` 换成哨兵后返回值 `is` 哨兵 | PASS |
| **H3** 变异 ALL_RED | **不可执行**：候选取行在 `_carry` 内，而触发不成立时根本不进 `_carry`（见 §3），改回仅 L1 不会有任何测试变色 ⇒ 该行当前是死代码 | N/A（结构性子句） |
| **H4** 双跑逐字节 | 关闭态 3 世界，两个独立子进程输出各 **28,230 字节**，`identical=True`，sha256 前缀 `BA7432CBC2DBD8D7` | PASS |
| **H5** 回归只增不减 | **568 passed, 6 xfailed in 564.14s**（566 基线 + 2 新通过；6 条 strict xfail 即本判词） | PASS |
| **C1** 3/3 接管 | **0/3**：三个世界全部返回 `ModificationTrace`（`decomposed_*` 一个都没出现） | **FAIL** |
| **C2** 选 `l2_*`、误差 0 | 不成立（未接管） | **FAIL** |
| **C3** 回放一致 | 不成立（无 `ComposedTrace`） | **FAIL** |

## §3 阻塞点（直接读数，不是推断）

直探内环（3 个种子逐一）：

```
inner.status = no_valid_candidate          # 状态够了
failed gate  = history_coverage_regressed  # 但门原因是这个
should_decompose(...) = False              # 它只认 counterexample_not_explained
candidate_splits(evidence) = 3             # 切分点不缺
```

即：`should_decompose` 的第一道门（`failure_reason != "counterexample_not_explained" → False`）在候选池之前就把路封死。**多 gap 世界的失败形态是"覆盖退化"，不是"解释力失败"**，这正是 `0227` 撞过的同一堵墙，`0250` §1 的假设在此被证实。

## §4 按纪律停手

- 未修改 `should_decompose`、未放宽任何判据、未改 `EXPECTED_COSTS`、未改用 B／C 方案；
- 已落地的候选合并行**保留在树中**：它已证惰性（H1／H4／H5 全过，关闭态逐字节不变），且是任何后续触发方案的必要前置；
- 6 条失败契约改为 `xfail(strict=True)`，理由写明本判词；**将来触发一旦放开，strict 会让它们立刻变红**，不会静默通过。

## §5 需要 owner 决策的岔路（`0228` 三条路的实证版）

1. **放宽门槛**：让 `should_decompose` 接受 `history_coverage_regressed`——改的是判据本身，须 owner 批准；
2. **另设触发**：在 `orchestrate` 内加一条只读既有轨迹的触发判据（例如"存在 ≥2 条反例且切分点 ≥1 且状态为 `no_valid_candidate`"），不动 `should_decompose`；这仍是方案 A 内的实现选择，但属于"新增判据"，须预注册；
3. **转向**：L2 保持实验相能力，不再追生产接线。

## §6 未证边界

- C1 只在三段常数世界 3 种子证伪；其他族是否也落在 `history_coverage_regressed` 未测。
- H3 未做变异：不是"变异全红"，而是"没有可红的对象"（死代码）。这一区别已如实登记，不作为通过。
- 回归 568 passed 中含本单元 2 条新契约（默认关闭 + 同一对象），6 条 xfail 不计入通过。
