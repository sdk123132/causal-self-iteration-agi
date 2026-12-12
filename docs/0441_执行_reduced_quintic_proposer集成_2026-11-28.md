# 0441 — reduced-quintic proposer 集成执行记录（补登记）

> 单元：M7-4i.61（pipeline 班次 38）。纲领坐标：**Q1/Q2/L4→L5 前置**。
> 预注册：`docs/0439`。类型：src 执行记录补登记；原始 claim 时间 2026-11-28 10:26:30。

---

## 1. 判词

**`V12_PROPOSE_INTEGRATION_PROGRESS`**

## 2. 实现内容

`src/causal_rsi/modify/propose.py`：

- 新增 `_propose_reduced_quintic`，使用 `Fraction` 从 shared-history 点与 counterexample 点反解 `a*x^5+b`；
- 同输入五次方导致分母为零、多输入、缺字段时显式失败；
- 候选顺序固定为 `quintic_fit, counterexample_offset, affine_fit`；
- `_quadratic_dispatch` 在精确 V12 且启用 quintic 时优先进入 reduced-quintic 分支；
- `bind_quadratic_propose(True)` 将 loop/replay 同时绑定到扩展 dispatch，默认仍绑定原 proposer。

## 3. 0441 已观察的边界

单输入目标可生成候选；多输入目标显式拒绝“仅支持单输入”。这是与 reduced-quadratic 相同的设计边界，不是多变量能力证明。

## 4. 未完成项

0441 未完成：

- 0442 fixture 的可失败契约；
- V12 二次旗标落实；
- 最终清单 v3；
- 完整回归与 `SRC_INTEGRATION_REGISTERED_V3` 判词。

因此 0441 只能记 `PROGRESS`，不能记集成通过。
