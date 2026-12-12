# 0493 — 结果：正式 review 与执行 preflight（驱动绑定更正后，M7-4i.111）

> 单元：M7-4i.111（pipeline 班次 87）。纲领坐标：**Q1/Q2/Q6/L4→L5 前置**。
> 判词：**`FORMAL_PRE_RUN_GATE_PASS`**（重做；零科学动态）。

## 1. 实测产物

| 工件 | 字节 | SHA256 |
|---|---|---|
| 正式 review（28 字段） | 1956 | `d8cd0447…c9fd` |
| 执行 preflight（65 项） | 10979 | `91aaab58…f806` |
| 门 check 结果 | 26817 | `aba367fe…e64c` |

正式 review 关键绑定：`driver_sha256=4670096c…2b4b`（派生驱动自身）、`gate_sha256=0a8e9d65…e3e1`、`gate_contract_sha256=abd6e696…ddc2`、`gate_static_review_sha256=22e43c48…abca`、`gate_implementation_manifest_sha256=1f97c656…a13f`；`correction_prereg_*` 仍指向 0488 三件套。**门 `validate_formal_review` 与驱动 `run_command` 的 `expected_review` 同时通过**（0491 阻断闭合）。

## 2. preflight 与门执行

- 门 `check --stage pre_run1`：`exit 0`、1.75 s、`sealed_exit_code=0`、`verdict=FORMAL_PRE_RUN_GATE_PASS`、`gate_entrypoint_calls=1`、`dynamic_formal_calls=1`、`count_status=UNAVAILABLE_AFTER_DYNAMIC_START`、`formal_runs=0`；资源 15.3 GB 级、JOBS 空。
- preflight：65 个布尔检查全 true、四计数精确 0、`g5_started=false`、`driver_sha256=4670096c…2b4b`。
- 见证：`a_line_0493` seed seq1→检测 `last_seq=1`→bump seq2；状态终值 `last_seq=2`。

## 3. 披露

1. 旧 0490 正式 review（`b407edab…`）与旧 preflight（同字节 `91aaab58…`）已归档到 `results/a_0491_superseded/`；固定路径先归档后重写，属 0491 预注册的显式原位取代。
2. preflight 内容未随 review 绑定变化，SHA 与旧件相同（`91aaab58…`），不是复用旧文件，而是重跑 check 后逐字节相同。
3. 正式 review 由门 `expected_review` 机械生成，是执行授权工件，不是独立科学评审。
4. 零 run1/run2/adjudicate；未改 src/tests/驱动/算法/信任根；未 git。
