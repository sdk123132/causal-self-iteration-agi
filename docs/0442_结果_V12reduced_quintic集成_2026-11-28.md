# 0442 — V12 reduced-quintic 集成验证与清单 v3 登记

> 单元：M7-4i.62（pipeline 班次 39）。纲领坐标：**Q1/Q2/L4→L5 前置**。
> 预注册：`docs/0439`。执行链：`docs/0440`、`docs/0441`。类型：src/tests 工程集成结果。

---

## 1. 判词

**`SRC_INTEGRATION_REGISTERED_V3`**

本判词只确认 V12 reduced-quintic proposer 的单输入工程集成、四关闭环、确定性 replay、清单 v3 与完整回归。它不确认因果识别、有效 RSI、开放域能力或 G5 正式启动。

## 2. 冻结装置

| 项 | 冻结值 |
|---|---|
| 初始图 | `x=0`、`y=x+2`、`z=2y` |
| 历史证据 | `x=0, y=2, z=4` |
| 反例 | `x=-2, y=-30, z=-60` |
| 留出探针 | `x=3` |
| reduced-quintic 真律 | `y=x^5+2` |
| 候选顺序 | `quintic_fit, counterexample_offset, affine_fit` |
| 默认预算 | `ValidationConfig(11,5,3)` |
| 高预算 | `ValidationConfig(40,30,20)`，device-level 配置，不放宽四关 |
| 绑定 | `bind_quadratic_propose(True)`；默认关闭 |

## 3. 正式读数

- 未绑定时不生成 `quintic_fit`，旧 proposer 行为保持。
- 默认预算下三候选四关读数为 `[False, False, True]`，采用错误 affine `16x+2`；quintic 因资源预算被拒绝。
- 高预算下读数为 `[True, False, True]`，采用 `x^5+2`，`applied == truth`。
- 正式 trace SHA-256：`2af0e9c2176422abb5c88c8573b2d98ff5b1e4476dd5550004dbec9243d750bf`。
- 事件日志头哈希：`1004a792f7e4f92c74e234f404b35268b73387e7a0acb0b063dfd4f02603b00a`。
- 序列化恢复后 replay 与正式 trace 逐字节一致，零漂移。
- 两个独立正式进程产物逐字节一致，SHA-256 均为 `ffb013cd7cba248f3af715ce04ca53f32b11f902fcca85a3f3d5e1d78e331690`。

## 4. 契约与红绿记录

- 新增 `tests/recursive/test_reduced_quintic.py`，最终 **14 passed in 0.20s**。
- V12 同时声明二次与五次旗标；新增契约真实发现 `_quadratic_target_enabled` 原先只接受 V11，修复为仅接受精确 V11/V12。
- Fraction 系数 fixture 的首版历史点不被旧图解释，且首版探针不能产生新预测；分别修正历史点与探针后，候选系数、四关与闭环契约通过。
- 独立审查发现 Python 字典相等会把 `12.0` 视同 `12`、把 `1` 视同 `True`，破坏“精确 V12 meta”边界。
- 两条反例先真实判红：**2 failed, 1 passed**；新增类型严格 `_meta_exact` 后，相关 **29 passed**，最终定向 **14 passed**，受影响契约 **100 passed in 6.39s**。

## 5. 完整回归与 B3b 成本重登记

首轮完整回归在审查阻断发现后主动取消，部分日志保留为 `logs/automation/m7_4i_59_full_regression_pre_review_partial.log`。

strict-meta 修复后的第一次完整回归为 **3 failed, 739 passed in 595.81s，exit 1**。失败仅来自 `tests/recursive/test_b3b_net_value.py` 的 D/H61/H67 成本登记；`propose` 与 `replay` 的 Python 行计数变化，其余阶段不变。候选、状态、预测、replay 和确定性断言均通过。

独立复测当前树得到：

| 族 | direct total | recursive total | delta |
|---|---:|---:|---:|
| D | 852134 | 2571933 | 1719799 |
| H61 | 1728401 | 3505908 | 1777507 |
| H67 | 1728401 | 3505908 | 1777507 |

V12 dispatch 与 strict-meta 检查共同造成旧成本锚点漂移；递归臂执行更多接口检查，因此增量不同。探索性 monkeypatch 未精确复原旧锚点，未作为归因证据。最终按当前树独立复测重登记 D/H61/H67 六阶段成本，保留全部语义与确定性断言；B3b＋quintic 联合定向 **18 passed in 22.15s**。

重登记后的最终完整回归：**742 passed in 676.22s，exit 0，failed 0**。失败日志保留为 `logs/automation/m7_4i_62_full_regression_failed_cost_drift.log`，正式通过日志为 `logs/automation/m7_4i_59_full_regression.log`。

## 6. 清单 v3 与信任根

- src：**47**；tests：**80**。
- src aggregate：`5df39684e449275d8169baa25f1c6c83db0215b8ff99a9e5dd347dcf16112bed`。
- tests aggregate：`05d023a263a7e176cbde6623d20181b1800e8a009d3ebeb8b45835fd79efb4ae`。
- 相对 v2，src 仅 `propose.py`、`rule.py` 变更；tests 新增 `test_reduced_quintic.py`，变更 `test_b3b_net_value.py`；无缺失。
- 九个信任根全部重算，preflight 通过。
- manifest SHA-256：`8a3321bf87e91885a3e1f493c395f5bbe719cf4197f62eee0b7bd2319176a873`。
- preflight SHA-256：`e3abb859eaa2611a83c0a48390658eb55887aeb6d1921d2db625fd64d0c3ce51`。
- 重登记前工件保留为 `m7_4i_59_integration_manifest_v3_pre_b3b_rereg.json` 与 `m7_4i_59_preflight_v3_pre_b3b_rereg.py`。

## 7. 预注册偏差

- `docs/0439` 标题写“V11 词汇表扩展”，实际新增的是 **V12** 精确接口。
- `docs/0439`“既有函数/meta 零改动”未完全成立：0442 将 quadratic 旗标扩至 V12，并加固所有可执行接口的类型严格 meta 比较。
- `docs/0439`预计 tests 文件数仍为 79；实际新增契约文件后为 **80**。
- 上述偏差均在本执行链披露，不改写预注册原文。

## 8. 边界与下一断点

- 仅支持单输入 reduced-quintic；多输入目标显式拒绝。
- 默认资源预算拒绝 quintic 并回退 affine；高预算不是四关放宽。
- 未安装公共 V12 installer，默认绑定仍关闭。
- 不宣称因果识别、有效 RSI、G5 正式启动或开放域能力。
- 下一最小动作：**另领 0443，预注册 V12 下 0438 compounding 集成重跑并保存 trace；不启动正式 G5。**

## 9. 证据索引

- 最终判词：`results/0442_quintic_adjudication.json`。
- 正式双跑：`results/0442_quintic_run1.json`、`results/0442_quintic_run2.json`。
- 定向日志：`logs/automation/m7_4i_62_targeted.log`、`logs/automation/m7_4i_62_b3b_quintic_targeted.log`。
- 成本复测：`logs/automation/m7_4i_62_b3b_cost_recheck.json`。
- 最终回归日志 SHA-256：`2478bb1dfc3263600c0782e56f964b9b65a2fad9f2e17ac154df9cf8ee899dcf`。
- 零暂存、零提交、零推送。
