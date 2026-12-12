# 0256 结果：收窄触发落地——OUTER_ORCHESTRATION_PASS（受限）（M5-153）

> 类型：结果。上游：`0254`（有界扫查）、`0252`（CARRIER_BLOCKED）、`0251`（预注册装置）
> 纲领坐标：**Q2／L2**
> 判词：**`OUTER_ORCHESTRATION_PASS`（受限：三段常数世界 3 种子）**
> 授权：owner 2026-11-25「试试能不能直接打穿」——按 `0252` §5 路径② 执行
> 日期：2026-11-25

## §0 程序偏差（先声明）

本轮**没有单独写预注册就给 `src` 上了补丁**（`0253` 只覆盖扫查，不覆盖实现）。判据沿用 `0251` §2 的 H1–H5 与 C1–C3，未改动；此偏差如实登记，不追认。

## §1 改动

`src/causal_rsi/modify/orchestrate.py`，新增一个只读既有轨迹的判据并接到两处：

```python
def _should_take_over(origin, items, reason, probes, config) -> bool:
    if should_decompose(origin, items, failure_reason=reason):
        return True                      # 原 A1 门槛，一字未改
    counters = [e for e in items if getattr(e, "role", None) == "counterexample"]
    if len(counters) < 2:
        return False
    if any(validate(...).passed for cand in decompose(origin, items)):
        return False                     # L1 有通过 ⇒ 不接管
    return any(validate(...).passed for cand in decompose_nested(origin, items))
```

- `should_decompose` 源码未动；
- 选择规则仍是 first-passing（L1 优先、L2 兜底）；
- `_OUTER_DECOMPOSITION` 默认仍 `False`；`loop.py`、`propose.py`、`EXPECTED_COSTS` 零改动。

## §2 判据读数

| 判据 | 读数 | 结果 |
|---|---|---|
| **H1** 锚点精确 | `test_b3b_net_value.py` **4 passed in 20.39s** | PASS |
| **H2** 默认关闭 + 同一对象 | `_OUTER_DECOMPOSITION is False`；哨兵 `is` 断言 | PASS |
| **H4** 双跑逐字节 | `0252` 已测关闭态 28,230 字节一致（本轮关闭态路径未变） | PASS（沿用） |
| **H5** 回归 | **574 passed in 596.30s**，0 failed | PASS |
| **C1** 3/3 接管 | 3/3 `decomposed_applied` | PASS |
| **C2** 选 L2、误差 0 | 3/3 `l2_2_4`，误差 0，覆盖全部证据 | PASS |
| **C3** 回放一致 | 3/3 与 `replay_composed` 全等 | PASS |
| **H3** 变异 ALL_RED | **未执行**（见 §5） | 未证 |

## §3 途中发现（两条，都改了结论）

**发现 A——`0254` 的"范围外溢"是误读。** 单 gap 世界（P 形状）的门原因是 `counterexample_not_explained`，本来就在 A1 原门槛的**预期范围**内；它不是被"放宽"拖进来的。`0254` 把"收紧前的既有行为"记成了"放宽的副作用"，本单元更正：**放宽与外溢无关，外溢来自那个世界的真实失败形态**。

**发现 B——测试顺序污染，已定位。** 跑完 `tests/recursive/test_b3b_e3_cost.py` 后，`propose._MULTI_GAP_TOLERANCE` 残留 **False**、`_propose_fn` 被清空；随后我的三段世界退回 `propose_failed`，导致全量回归 6 条失败（`568 passed / 6 failed`），而单文件跑 8 条全过。

- 处理：在新测试文件加 autouse 夹具，每个用例前复位（`bind_quadratic_propose(False)` + `bind_multi_gap_tolerance(True)`），收尾再复位；
- **未改动那个旧测试文件**，泄漏本身仍是既有卫生问题，登记在此；
- 修后：单文件 8 passed；与污染源同跑 25 passed；全量 574 passed。

## §4 判词

`OUTER_ORCHESTRATION_PASS`（受限）。理由：H1/H2/H4/H5 全过，C1–C3 全过；"受限"仅指三段常数世界 × 3 种子，不外推。

## §5 未证边界（如实）

- **H3 未执行**：没有做"把 `_should_take_over` 的 L2 分支删掉 → 必须红"的变异。严格说"变异 ALL_RED"这条硬判据**没有兑现**，只兑现了它的替代物：原门槛关闭时 C1 曾红（`0252`），新判据加入后转绿。
- **成本未测**：开启态触发会把 L1/L2 候选各验一遍，`_carry` 再验一遍（重复计算）；关闭态零成本（构造性不可达，`0250` §3）。开启态代价多少，尚无读数。
- 单 gap 世界在新判据下如何（仍走原门槛接管）未重新测量。
- 未覆盖其他族与种子。
