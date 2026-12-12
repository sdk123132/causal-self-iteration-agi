# 0452 — 预注册：ledger 候选池语义与 execute_arm 接线更正

> 单元：M7-4i.71（pipeline 班次 48）。纲领坐标：**Q1/Q2/Q6/L4→L5 前置**。
> 上级：`docs/0446`、`docs/0448`、`docs/0449`、`docs/0451`。
> 本号判词：**`PREREGISTERED_NOT_EXECUTED`**。0453 预留为实现与静态验证结果号。
> 本单元只冻结更正协议；不实现、不运行契约、不调用 `self_modify_once`、不重跑、不启动 G5。

## 1. 可失败问题与根因

0451 的正式 run1 在 8 个主执行臂全部完成 `self_modify_once` 后，于 ledger 重建阶段报 `ValueError: wrapper 改变候选 multiset`，判 `APPARATUS_FAIL`。该失败不是 N1–N4 算法负结果，但也不能据中间摘要宣称 compounding 正证据。

冻结根因有两项，必须同时修正：

1. **对象语义错配**：`execute_arm` 的 `holder["base"]` 保存真实 V12 基础三候选；`trace.candidates` 是委员会追加 rival 后的四候选。`reconstruct_ledger` 错误要求这两个不同对象为同一 multiset。
2. **台账候选域错误**：`reconstruct_ledger` 的预测、一致集和最终排序推导只使用传入的 `base_candidates`。即使只把三候选与四候选的 equality 检查放开，M3 的 rival 仍不会进入干预台账，正确修复不能仅删除该检查。

本预注册检验：**将 ledger 的基线对象明确定义为“干预前完整四候选池”，将另一对象定义为“干预后最终四候选排序”，能否在保持算法、候选 body、预算、评分与判词不变的前提下，使主执行与 replay 的 ledger 独立重算闭合，同时让删候选、换候选、篡改 rival、漏算 rival 和伪造排序全部 fail-closed？**

## 2. 冻结输入与失败证据

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `docs/0446_预注册_自主自适应委员会扫描compounding_2026-11-28.md` | 11384 | `2e000fd50460c3bf73ff17edc2a54170cb9af208dd00744ef02fc22f387fe651` |
| `docs/0448_更正预注册_0446四族评分算术漂移_2026-11-28.md` | 4207 | `32d364ffc1a083d61f6b435908b570a89d6c3cc8f7d456ff2c3b46cdf6680bea` |
| `docs/0449_预注册_绑定0448评分更正与全绿静态门_2026-11-28.md` | 4932 | `1e4e856c2f055ffae50982b938feb079fca1c156602c3385bd446514e112bcd6` |
| `docs/0450_结果_0448评分更正绑定与全绿静态门_2026-11-28.md` | 4109 | `51943b4e31ac0baaa40912fc07ef819c8fb88a0e35aab88dc1f9148b5009b329` |
| `docs/0451_结果_自适应委员会正式首进程ledger装置失败_2026-11-28.md` | 4333 | `26104e6d6cd6863740f491e9fa7fd53a504e33d0b97fc79eae0aa9d32acf43ff` |
| `logs/automation/m7_4i_69_adaptive_committee.py` | 44366 | `9335dbf3585fcad9913498e42f64ac94c171910be410165ff528a6dac6acba41` |
| `logs/automation/test_m7_4i_69_adaptive_committee.py` | 8972 | `886a0cd5772af2771e5c37222787670a0ec9b5b6c561aa95496ba87a6f740086` |
| `results/0448_expected_score_ledger.json` | 5502 | `557d3925c49f832c3d2d746ad49f4c76cf359ba81fb0458aefdef8fa75b5a1d3` |
| `results/0449_adaptive_preflight_0451.json` | 5698 | `265fa411eca29bad8f362f16f02610b4217599238402d29653c0165e042c57f5` |
| `results/0450_adaptive_run1.json` | 118384 | `18f095cb6a60017fc0822a91055b9be7838fd7578cf215179d53c25afeac3ac1` |

失败工件清单固定为以下 18 个文件：`results/0450_adaptive_run1.json`、`results/0449_adaptive_preflight_0451.json`、8 个 `results/0450_adaptive_run1_N{1..4}_m{2,3}_trace.json`、8 个 `results/0450_adaptive_partial_run1_N{1..4}_m{2,3}.json`。`rows` 为按 `path` 字典序排列的 18 个 `{path,bytes,sha256}` 对象；聚合公式固定为 `SHA256(json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))`，不是各行编码的拼接。

机械冻结读数：文件数 **18**、总字节 **285990**、清单聚合 SHA-256 **`acec47e256c8e4b6f33dc88c80744eedaa55d33fdb16dbd056558e40f1efae26`**；run1 八臂 `ok=false`，trace 8 份、partial 8 份、ledger 0 份、replay 0 份。旧 run1 保持失败，不重判、不补写、不覆盖。

## 3. 允许变更与严格不变项

### 3.1 允许变更（仅 0453 的 logs/automation 派生驱动与契约）

1. 新增 `logs/automation/m7_4i_72_adaptive_committee.py`，派生自冻结 0449 驱动；0449 驱动、契约、src/tests 与全部历史工件不改。
2. 新增 `logs/automation/test_m7_4i_72_adaptive_committee.py`，承载先红后绿、接线和变异契约。
3. 只允许修改 ledger 对象语义、`execute_arm` 的候选池捕获与传参、`verify_run` 的独立候选池重建、相应证据常量、锁变量和输出命名空间。
4. 新锁变量为 `M752_LOCK_TOKEN`，仍调用同一 `auto_research.py status --token`；`round.guard` 不触碰。
5. 0453 静态产物只允许 `results/0453_adaptive_preflight_*.json`；不得写任何 `results/0450_adaptive_*`，不得生成正式 run/trace/ledger/replay/adjudication。

### 3.2 严格不变

- N1–N4 参数、真/误图、证据、候选 ID 与顺序、候选 body、rival 四点锚定与整数系数、`QUERY_GRID`、前缀 `(5,4)`、最多一次自适应查询、`ValidationConfig(40,30,20)`、评分点 `-4` 全部不变。
- M2 分数固定为 `217857600/871430400/3485721600/217857600`，M3 预期分数为 0；`classify_results` 与所有能力判据不变。
- 四关、first-passed 采用、回滚、受信评价器、私有隔离、replay 信任根与默认绑定保护不变。
- AST 采用默认拒绝：除明确允许更正接线的 `reconstruct_ledger`、`execute_arm`、`verify_run`，以及只允许证据常量、锁变量、输出命名空间、pool 绑定和检查接线变化的 `preflight`、`run_command`、`adjudicate`、`main`、`require_lock` 外，其余顶层函数与 `Recorder` 类 AST 必须与 0449 完全一致。特别包括 `candidate_multiset_hash`、`candidate_body_hash`、`sha256_text`、`sha256_file`、`write_json_new`、`lit/var/op/node`、`binding_snapshot`、fixture、精确求值、插值、候选生成/验证、查询选择、wrapper、评分、trace 摘要与 `classify_results`。`reconstruct_ledger`、`execute_arm`、`verify_run` 是本次明确允许更正的接线函数，不属于 AST 不变集合。
- 若实现需要修改上述任何不变项、src/tests、预算、候选生成或评分，立即停止；不得现场扩张本预注册。

## 4. ledger 语义修正（唯一允许的正确形态）

### 4.1 候选池捕获

`execute_arm` 必须在 `adaptive_proposer` 扫描之前，从真实 `committee_rival_source(base)` 捕获**完整四候选池**，并通过既有 `validate_candidate_pool` 验证精确 ID 与初始顺序：

```text
pool = validate_candidate_pool(committee_rival_source(base)(graph, gaps, evidence))
holder["pool"] = pool
ranked = adaptive_proposer(返回 holder["pool"] 的 source, recorder, ...)
```

主执行与 replay 各自持有独立 `holder["pool"]`，不得共享可变候选对象，不得从最终 `trace.candidates[:3]` 反推基线，也不得仅用最终排序同时充当 pool 和 ranked。

### 4.2 reconstruct_ledger

函数语义固定为 `reconstruct_ledger(graph, pool_candidates, ranked_candidates, recorder, arm)`：

1. pool 必须精确为冻结四候选初始顺序；ranked 必须具有相同四候选 multiset。两者相等的是**完整候选内容 multiset**，不是三候选基础池。
2. 每次干预的预测与 `consistent_ids` 必须覆盖完整 pool 四候选；M3 的自适应点必须由完整 pool 重算并等于冻结最大分歧选择。
3. 最终排序只能由完整 pool 初始顺序与终止动作推导：唯一一致时将该候选置首，其余保持原序；非 promote 时保持完整 pool 原序。
4. ledger 显式记录 `pool_candidate_ids`、`pool_multiset_sha256`、`ranked_multiset_sha256`、`ranked_candidate_ids`；schema 升为 `causal-rsi-adaptive-scan-ledger-v2`。旧字段 `base_multiset_sha256` 唯一允许的迁移是改名为 `pool_multiset_sha256`，其值必须为完整四候选 pool 的哈希，不得保留为三候选 base 哈希；其余原有调用、动作、缓存、预测或哈希字段不得删除。
5. 空干预、零一致、部分一致、promote、网格耗尽、终止后调用、重复点、坏 cache_hit 或坏 seq 均不得被静默接受。对本冻结正式装置，合法 calls 的 `seq` 必须为 `type(seq) is int` 且从 1 连续递增（拒绝 bool），`point` 恰为 `{"r": int}`（拒绝 bool），`cache_hit is False`，且 M2 序列恰为 `(5,4)`、M3 恰为 `(5,4,-6)`；重复点必须在缓存语义之前拒绝。

### 4.3 verify_run 独立重算

`verify_run` 不得信任 run 自述的 pool：

1. 从冻结 fixture 的 graph/gaps/evidence 独立执行基础三候选生成与委员会 rival source，重建预期完整 pool；该过程不读取 truth 评分点，也不调用环境。
2. run 必须内嵌完整 pool 的规范候选序列（ID、target、body），逐候选与独立重建结果及 rival 锚定值相等。
3. 从原始 trace 独立解析最终排序，以独立 pool 和 ledger 原始 calls 重算主 ledger；replay 同理。
4. 主/replay ledger 文件哈希、run 内嵌值、重算值和 `ledger_sha256` 必须分别与对应字段匹配；其中 `ledger_sha256` 是规范 `calls/rows` 的内容哈希，不是 ledger 文件字节哈希，两者不要求相等。replay 重算值的 `ledger_sha256` 必须另与 `arm["replay"]["scan_ledger_sha256"]` 匹配；双跑仍须原始字节一致。

## 5. 先红后绿与变异矩阵（0453 执行）

先写指向不存在新驱动的契约，保留红态；复制旧驱动后，未修正 ledger 的中间态必须使新增语义测试继续变红；修正后才允许转绿。禁止只以“文件现在存在”作为红态。

至少覆盖：

- **R1 接线**：源码 AST 锁定 pool 在扫描前捕获，且主/replay ledger 调用使用 `holder["pool"]`；出现 `holder["base"]`、`trace.candidates[:3]` 或把最终排序当 pool 必须失败。
- **R2 完整池台账**：N1–N4 的合成主/replay calls 经完整四候选重算，M2 查询序列为 `(5,4)`，M3 为 `(5,4,-6)`，M3 在 `-6` 的 `consistent_ids` 恰为 `["affine_fit"]`，rival 必须出现在每次 `candidate_predictions`。
- **R3 独立重算**：原始 run 嵌入 pool 与独立 source 重建、trace 最终排序、ledger 三方绑定；任一不一致必拒。
- **R4 历史不变**：18 工件清单聚合哈希、0449 驱动/契约、0448 doc/ledger 与五源码锚全部匹配；0451 仍为 `APPARATUS_FAIL`。
- **R5 静态零执行**：预检全部布尔为 true，真实 `self_modify_once=0`、正式 run=0、环境调用=0、G5 未启动。
- **R6 运行时接线**：以 stub 替换 `self_modify_once`、`replay_modification` 和产物路径，并注入按 M2 `(5,4)` / M3 `(5,4,-6)` 冻结的合法合成 calls（或把 ledger 调用 spy 为在空 calls 校验前截获）；只执行 `execute_arm` 的候选捕获与传参路径，断言主/replay 各自捕获完整四候选池、两个 holder 不共享、传给 ledger 的 pool 不是最终排序切片。stub 不计入真实调用，不写正式工件，真实 `self_modify_once` 与环境调用仍为 0。

| 变异 | 必须结果 |
|---|---|
| 从 pool 删除任一基础候选或 rival | 拒绝 |
| 向 pool 插入重复候选或第五候选 | 拒绝 |
| 替换基础候选 body 或 target | 拒绝 |
| 篡改 rival 系数、AST、目标或锚点 | 拒绝 |
| 将三候选池传给新 ledger | 拒绝 |
| 仅删除 multiset equality、仍用三候选算一致集 | R2/R3 变红 |
| 最终排序删候选、换候选或不符合终止动作 | 拒绝 |
| M3 查询不是完整 pool 的最大分歧点 | 拒绝 |
| 干预 calls 在终止后追加、重复点或坏 seq/cache_hit | 拒绝 |
| 篡改 run 内嵌 pool、ledger 文件或 ledger 哈希 | 拒绝 |
| 修改冻结 fixture/预算/评分/判词/算法 AST | 预检变红 |
| 旧锁 token、STOP 出现或默认绑定不符 | fail-closed |

变异只在内存或测试常量上进行，不改真实历史工件。每个变异须先见红、恢复后再见绿；最终全绿读数与红态日志保留。

## 6. 判词树与停止条件

0453 实现单元判词：

1. `LEDGER_WIRING_CORRECTED_STATIC_PASS`：R1–R6 全真，全部变异先红后绿，预检全绿且排他落盘，独立只读复审 0 阻断/0 非阻断。
2. `LEDGER_CORRECTION_BLOCKED`：任一哈希、AST、pool 语义、接线、变异、锁或预检失败；保留证据，不正式重跑。
3. 若两次实现尝试出现同一失败，第三次必须缩小接线测试或登记负结果，不得原样重撞。

正式重跑不是 0453 的一部分。未来正式执行必须另立预注册，绑定 0452/0453 文档、最终驱动/契约/预检完整哈希与全新排他产物前缀；完成独立复审后，才可按 0446/0449 原预算执行 run1/run2/adjudicate。任何预检、哈希或复审未全绿都不得启动正式执行。

## 7. 资源与证据边界

- 单进程 CPU、标准库；新增物理内存不超过 10 GiB；不安装依赖、不联网、不读凭据、不修改他方进程。
- 0453 只运行新 logs/automation 契约、`py_compile` 与静态 check；零 src/tests 修改，因此不运行完整 pytest。
- 不发布、不外传、不 push、不暂存、不提交；脏工作区原样保留。
- 不救正 0438/0444 旧装置；0445 `COMPOUNDING_ROUTE_STOP_REQUIRED` 继续有效。
- ledger/replay 闭合只证明证据接线与审计完整，不证明因果识别、有效 RSI、compounding 或 G5；N1–N4 新 fixture 的正式能力判词仍待完整双跑与裁决。
