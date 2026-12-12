# 0490 — 结果：正式 review 与执行 preflight（M7-4i.108）

> 单元：M7-4i.108（pipeline 班次 84）。纲领坐标：**Q1/Q2/Q6/L4→L5 前置**。
> 判词：**`FORMAL_PRE_RUN_GATE_PASS`**（门 `check --stage pre_run1` 成功；尚未执行 run1/run2/adjudicate）。
> 授权链：0488 冻结正式 review 28 字段绑定与 preflight 协议 → 0489 实现清单 `a5ac2363…cbe0` → 本号只生成正式 review 与执行 preflight；**零科学动态调用、G5 未启动**。

## 1. 产物（全部实测）

| 角色 | 路径 | 字节 | SHA256 |
|---|---|---|---|
| 正式 review（28 字段） | `results/0474_adaptive_unversioned_review.json` | 1956 | `b407edab…075a` |
| 执行 preflight（65 项） | `results/0474_adaptive_unversioned_preflight_execution.json` | 10979 | `91aaab58…f806` |
| 门 check 结果（两行 JSON：驱动摘要＋门结果） | `logs/automation/m7_4i_107_check_result.json` | 26817 | `48a22282…e747` |
| 正式 review 构建器 | `logs/automation/m7_4i_107_build_formal_review.py` | 1612 | `a81cd583…0a65` |
| check 执行编排器 | `logs/automation/m7_4i_107_run_check_0490.py` | 3207 | `1ed3056f…228b` |

正式 review 的七项重绑均指向 0489/0488 实测件：`gate_sha256=611b1242…412e`、`gate_contract_sha256=abd6e696…ddc2`、`gate_static_review_sha256=3f17c1c6…9fb9`、`gate_implementation_manifest_sha256=a5ac2363…cbe0`、`correction_prereg_doc_sha256=31199c42…1afd`、`correction_prereg_manifest_sha256=bc87320a…940e`、`correction_prereg_review_sha256=5e801bf9…0ddd`。其余 21 项保持 0474 规格字面量，`validate_formal_review` 通过。

## 2. preflight 真实读数

- 门 `check --stage pre_run1`：`ok=true`、`gate_ok=true`、`verdict=FORMAL_PRE_RUN_GATE_PASS`、`terminal_kind=EXECUTION_PREFLIGHT_CREATED`、`sealed_exit_code=0`；`gate_entrypoint_calls=1`、`dynamic_formal_calls=1`；`count_status=UNAVAILABLE_AFTER_DYNAMIC_START`，`self_modify_once_calls/external_modify_calls_recorded/internal_replay_forwards_recorded/environment_calls` 为 `null`（动态已开始后的诚实语义），`formal_runs=0`。
- preflight 文件：65 个布尔检查**全 true**（`checks.all=true`），`dynamic_formal_calls/self_modify_once_calls/environment_calls/formal_runs` 均为精确整数 0，`g5_started=false`；`driver_sha256=4670096c4283a741fc2cc01e36343030809234c26172eba31e733fb07d582b4b`。
- 资源：15388205056 → 15380217856 B；JOBS 全程空；门耗时 1.66 s；`created_execution_preflight_sha256` 与磁盘 preflight SHA `91aaab58…f806` 一致。
- 驱动摘要行：`self_modify_once_calls=0`、`environment_calls=0`、`formal_runs=0`、`g5_started=false`、`driver_sha256=4670096c…2b4b`。

## 3. 见证编排与首次失败（如实披露）

1. **首次尝试失败（不构成证据）**：以 `--loop --interval 1` 启动写入者，首次 `os.replace` 与门的见证读取并发冲突，写入者 `PermissionError: [WinError 5]` 退出；门在驱动 `require_lock` 处因 `WITNESS_SEQ_REGRESSION` 返回 `exit 1`（`state.last_seq=1`），**未创建 preflight**。该次 stdout 写在同一路径后被成功运行覆盖，仅保留控制面痕迹 `logs/automation/pc_witness/a_line_0490.json`（299 B / `f7884926…f10e`，seq 1）与 `a_line_0490.state.json`（154 B / `4f903631…309c`，last_seq 1）。
2. **成功编排**：`m7_4i_107_run_check_0490.py` 先单次写入 seq 1，启动门后轮询状态侧档，检测到 `last_seq=1` 时补写 seq 2；门的第一次 `require_lock` 与驱动内部第二次 `require_lock` 各获得严格递增 seq。成功痕迹 `a_line_0490b.json`（300 B / `c870b520…1c86`，seq 2）与 `a_line_0490b.state.json`（155 B / `35dba2a0…dd47`，last_seq 2）。
3. **偏离与边界**：0488 §5 的「刷新 10 秒」在本号改为「按需两次写入」（seed＋bump），原因是单次门执行内存在两次 `require_lock`，10 秒循环无法保证其间 seq 严格递增；未修改任何冻结门/契约/驱动/写入者，见证年龄 -5..45 秒、锁龄 ≤660 秒、十字段 schema 与 seq/terminal 状态机不变。见证仍非研究证据；该编排偏离已披露，交后续复审判定。

## 4. 边界

- 本号只创建正式 review 与执行 preflight；**未执行 run1/run2/adjudicate**，无科学判词、无 `scientific_positive`、无 G5。
- 正式 review 由 `expected_review` 机械生成并门自校验，是绑定工件，不是独立科学评审；28 字段中七项 SHA 指向 0489/0488，其余 21 项为 0474 冻结字面量。
- 门结果的 `dynamic_formal_calls=1` 指 check 入口本身；preflight 内四计数为执行前状态 0，二者不矛盾，也不得用后者否认 check 已发生。
- 下一单元 **0491**：`run1 → (正才 run2 → adjudicate) → 后复审 → G5 判定`；任一阻断 fail-closed，不降判据。
