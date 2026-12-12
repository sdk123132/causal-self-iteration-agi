# 瓶颈总账与决定性攻关 - Implementation Plan

## Task 1: 重新取锁、核对并发工作流并建立瓶颈总账

- **Status**: `completed`
- **Completion Evidence**:
  - 重新取得有效 token，核对 0759–0764 并发产物，未覆盖另一工作流；0771 建立七类、30 余项瓶颈总账，含证据、性质、最小实验和停止线。
  - 0772 补充 D-0 统计粒度边界；0779 补充跨代单分裂 oracle 与未决研究项。
- **Priority**: high
- **Depends On**: None
- **Description**:
  - 重新运行 `status` 获取当前有效 token；若另一工作流持锁，则只读核对 0759–0764 及后续产物，不抢锁、不并发写。
  - 机械比对最大文档号、`docs_cursor`、`last_doc_claim`、`NEXT_DOC`、`auto-state.next_doc`、PROGRESS/AUTOWORK 顶部与真实结果。
  - 建立覆盖 C1/C2、解析主动实验、Sachs、D-0、RSI/G5、治理的总账，逐项记录证据、严重度、可突破类型、最小实验与停止线。
  - 对 0757 未先领号、0758 预占无正文、历史 skip/28 项隔离等只作披露，不删除历史。
- **Acceptance Criteria Addressed**: AC-1, AC-8
- **Test Requirements**:
  - `rule` TR-1.1: 输出可机读或表格总账，至少包含审计发现的全部主类及具体子项，每项有现有文档/代码路径与关闭条件。
  - `rule` TR-1.2: 状态核对命令和当前 token/锁状态有记录；若不能取锁，本项 blocked，并写明 Unblock Condition。
  - `rubric` TR-1.3: 优先级判断；scale 1-5；1=按文档数量排序，3=按容易程度排序，5=按对 C2/RSI 的阻断程度、信息污染风险和可判别性排序；阈值≥4。
- **Notes**: 总账可使用已预占的 0758 或后续新领编号；不把计划文档当科学结果。

## Task 2: 解析主动装置的噪声信息三版配对消融

- **Status**: `completed`
- **Completion Evidence**:
  - 0765 扩展为五版并冻结；0770 正式结果：known_both 0.7300、known_fit_unknown_query 0.7267 均 ROBUST，unknown_fit_known_query/unknown_both 0.3467、estimated 0.3900 均 NO_GAIN。
  - 双跑 SHA `55df5fe207d2d2833d360d51383e41f37b056587b3b2f1dfd1d52d7680ad39f3`；独立重算 PASS；5 项定向测试通过。
  - 组合结论为噪声信息依赖；unknown 对 random 配对 +10.7pp、反向变异 −18.3pp，未夸大为主动完全无效。
- **Priority**: high
- **Depends On**: Task 1
- **Description**:
  - 复制 0751/0764 驱动为独立实验模块，不改历史结果。
  - 冻结同一批任务、噪声场、初始记录、预算与种子，比较：A 已知 `c_i` 的 WLS/BALD；B 只能由可见记录估计噪声中心/尺度；C 同方差或无加权且不使用 `c_i`。
  - 增加“只改拟合信息、不改选点信号”和“只改选点信号、不改拟合信息”的因子拆分，区分 WLS 与 BALD 对 `c` 的依赖。
  - 报告 active/fixed/random 及必要的端点覆盖随机基线，保存逐任务概率、查询和结果。
- **Acceptance Criteria Addressed**: AC-2, AC-4
- **Test Requirements**:
  - `rule` TR-2.1: 静态接口与测试证明 B/C 的拟合和选点函数无法读取 `c_i`、真族或真参数；A 明确标为已知信息消融。
  - `rule` TR-2.2: 三版使用相同 task index 与噪声键，配对样本数一致；双跑逐字节一致，独立重算 accuracy/Brier/判词。
  - `rubric` TR-2.3: 归因完整性；scale 1-5；1=只比较总均值，3=有三版但无因子拆分，5=拟合/选点分账、配对差、强覆盖基线和机制变异齐全；阈值≥4。
- **Notes**: 若估计噪声导致数值失败，按 `APPARATUS_FAIL` 报告，不回退使用隐藏 `c` 后宣称主结果。

## Task 3: 任务级统计、强基线与成本分账

- **Status**: `in_progress`
- **Completion Evidence**:
  - 0793/0794 已对 0765 的 5 seeds×60 tasks 补齐 b=6 的配对差、seed 分层任务 bootstrap、5-seed cluster/精确符号检验；3 项契约通过。
  - known_both−fixed joint +7.33pp（分层任务 CI [+1.67,+13.00]pp），但 5-seed 精确符号 p=0.0625；明确为事后敏感性，不是跨 seed 确认。
  - 0674/0680/0733 仍缺逐任务明细，强基线/成本分账未全部完成，故不标 completed。
- **Priority**: high
- **Depends On**: Task 2
- **Description**:
  - 从 0751/0764/Task 2 的逐任务结果计算按任务配对的 active−fixed/random 效应、任务聚类 bootstrap 或配对符号置换，避免把 60 个任务当独立种子或把双跑当复现。
  - 核对 5/5 种子胜、平票和实际每变量查询分布；补等端点/等覆盖、固定最优点和 oracle/盲用对照中最有判别力的一项。
  - 记录 C1/拟合调用、B=12/50 bootstrap、候选点评分和墙钟；正式确定性 JSON 不含墙钟。
  - 对 0745 的 N5 修订只作敏感性，不追认为原门槛的独立确认。
- **Acceptance Criteria Addressed**: AC-4, AC-7
- **Test Requirements**:
  - `rule` TR-3.1: 每个主比较有 paired effect、区间或预注册置换 p、有效任务/种子数；独立脚本可从明细重算。
  - `rule` TR-3.2: 成本字段区分干预/观测、C1 前向、族拟合与 bootstrap；质量和计算成本分开。
  - `rubric` TR-3.3: 基线强度；scale 1-5；1=只对比病态随机，3=有 fixed/random，5=有等覆盖强基线及必要 oracle/盲用对照；阈值≥4。

## Task 4: C1 信息损失分解、观测 mask 与不可识别弃权探针

- **Status**: `completed`
- **Completion Evidence**:
  - 0766/0767：dev 400 歧义任务在 999 个可行阈值上最大召回 0，判 `ABSTENTION_HEAD_FAIL`；test 未开启。
  - 保留观测 k=4 使歧义组预测平均变化 1.512、p 仅变化 2.14e-6，0/400 弃权翻转；7 项定向测试通过、dev 双跑及独立重算通过。
  - 0777/0778：显式 survive+分歧读出在 800 歧义/800 可识别/800 纯观测测试上达到 100%/0%/100%，双跑 SHA `5f7908f3…b80c6`；明确不是神经内化修复。
- **Priority**: high
- **Depends On**: Task 1
- **Description**:
  - 在同一批 0753/0761 任务上并列比较原始记录、C1 曲线、真值曲线和成对族可分性，定位损失发生在记录噪声、C1 读出还是候选模型选择。
  - 用同一冻结权重比较“有干预后丢弃 flag=0”与“保留 4 条观测”的曲线；若改 `src`，必须默认兼容/单独开关、先红后绿、保留含干预历史行为对照。
  - 构造“已有干预但两个候选仍观测等价/不可区分”的任务，测试弃权概率是否随证据不足变化；若弃权只由有无干预决定，登记 `ABSTENTION_NOT_EVIDENCE_BASED`。
  - 检查 12 槽容量、记录顺序和空槽填充，不静默截断。
- **Acceptance Criteria Addressed**: AC-2, AC-3
- **Test Requirements**:
  - `rule` TR-4.1: 观测 mask 对照有逐任务曲线差和汇总；权重不变，差异只能来自冻结的记录使用方式。
  - `rule` TR-4.2: 弃权探针同时包含“无干预”“有干预且已可区分”“有干预但仍不可区分”三类；报告误弃/漏弃，不把高弃权率本身当通过。
  - `rule` TR-4.3: 第 9 条干预与非法 flag 必须抛错；相关契约通过。
  - `rubric` TR-4.4: 信息损失归因；scale 1-5；1=只报总准确率，3=有原始/C1/真值对照，5=还有成对族混淆和 mask/弃权机制证据；阈值≥4。

## Task 5: 至多一次直接机制分布/族条件表示攻关

- **Status**: `completed`
- **Completion Evidence**:
  - 0795/0796 完成唯一一次 40→32 tanh→5 softmax MLP；三折 leave-one-seed-out、300 epochs、200 次标签置换。
  - per-var acc 0.637931<0.65，joint 0.422414，最低召回 0.45，Brier 0.597393，熵 0.230185；正对照 0.995690、置换 0.20375。
  - 判 `C1_FAMILY_REPRESENTATION_STOP_SCOPED`；双跑 SHA `2782e79f…9cba`，独立重算 0 误差、5 项测试通过。停止在原 40 维特征上继续调容量/核。
- **Priority**: high
- **Depends On**: Task 4
- **Description**:
  - 先检查另一工作流是否已实现 0762 后的直接族条件输出头；若有且证据完整，只做独立复核，不重复训练。
  - 若无，则基于 Task 4 结果选择一个最小新表示：直接族分布头、族条件专家或保留观测的曲线编码器，三者只选一个；冻结训练/开发/最终种子、容量、预算和正对照。
  - 最终在独立种子上评价，阈值沿用或另立预注册，不得看过最终结果后修改；通过才允许 active/fixed/random。
  - 若仍未达门，登记 `REPRESENTATION_STOP_SCOPED`，停止当前 C1 曲线/头路线。
- **Acceptance Criteria Addressed**: AC-3
- **Test Requirements**:
  - `rule` TR-5.1: 预注册先于训练/最终评价，含真值曲线或可分正对照、标签置换负对照、五族召回、Brier/熵和独立种子。
  - `rule` TR-5.2: 最终结果由独立重算核对；训练/开发/测试任务不重叠，无双跑冒充统计复现。
  - `rule` TR-5.3: 必须明确给出 PASS 或 STOP；不允许以“略有提升”无限追加同类头。
  - `rubric` TR-5.4: 机制解释力；scale 1-5；1=只报 acc，3=有混淆和校准，5=能指出剩余信息损失并由消融支持；阈值≥4。

## Task 6: RSI 可达后代审计与 OLD/NEW 同起点交换

- **Status**: `completed`
- **Completion Evidence**:
  - 0768/0769：104/104 OLD/NEW 均合法，排除 OLD 无后代混淆；NEW 72 胜/28 负/4 平，判 `NO_GAIN`，双跑 SHA `9e565f94…1a94`，独立 Fraction 重算 0 mismatch。
  - 0773/0774：第三点在 104/104 区分候选，NEW3 全部选对且 SSE=0；判 `THIRD_POINT_SELECTION_PASS_SCOPED`，但二次 both-valid=0，不冒充纯策略 RSI 增益。
  - 0775/0776：自主 disagreement/coverage/fixed/random 均 100% shape correct，判 `AUTONOMOUS_QUERY_NO_GAIN`，识别出装置饱和。
  - 0781/0782＋0789/0790：近似门 69 both-valid、NEW 69/69 更优；精确门初跑异常已更正，144 份真实报告 0 通过、0 异常，且 exact h1 与 approx 不同证据集。
  - 0787/0788/0791/0792：混合族 SELECT 二次 66/66 更优、仿射 32/32 回退且 0 伤害、覆盖 98→104；精确分账仍 0/208 通过。判 `MIXED_SELECTION_QUALITY_PASS_SCOPED`，不是学习型修改器或有效 RSI。
  - 0797/0798：非饱和噪声查询 known-σ reliability 99.7596%、20/20 episode 对 random 正增益，但 fixed4 完全同分，自适应主动优势未证。
- **Priority**: high
- **Depends On**: Task 1
- **Description**:
  - 审查 0698、0700–0710 的 OLD/NEW 失败原因，区分“接口不支持/四关拒绝/候选不存在/评价差/策略差”。
  - 在有界候选空间枚举或构造 OLD/NEW 均能产生合法后代的任务，保留相同初始图、证据、信息、预算与评价器。
  - 执行 old/new 交换，报告合格后代数、留出质量、实际干预/候选/计算成本和逐族结果；设置打乱经验、固定点和必要回退消融。
  - 若找不到双方合格任务，判 `MODIFIER_NOT_IDENTIFIABLE`，停止把 OLD 无后代当 NEW 策略胜利。
- **Acceptance Criteria Addressed**: AC-5
- **Test Requirements**:
  - `rule` TR-6.1: 可达性表覆盖每个任务/修改器的候选生成、四关、apply 与留出结果；至少一个任务满足双方合法且质量不同，否则正式登记不可判别。
  - `rule` TR-6.2: 同起点/同信息/同预算/同评价器由契约与哈希核验；实际干预和成本逐臂记录。
  - `rule` TR-6.3: 正式双跑一致，独立重算逐族增益和归因；不得用最终图变好替代修改器增益。
  - `rubric` TR-6.4: 归因质量；scale 1-5；1=只比最终分数，3=有同起点交换，5=信息/策略/成本分账与机制消融完整；阈值≥4。

## Task 7: 跨代复合的有界 oracle 与新类依赖分离

- **Status**: `completed`
- **Completion Evidence**:
  - 0779：对 0559/O1 G2 的全部叶、50 维及相邻阈值扫描，`next info=None`，确认单分裂 SSE 无正增益；不是贪心漏选。
  - 结论限定单步 oracle；多步前瞻、其他族/表示与新类依赖仍为研究级开放，未把 G3=G2 外推为所有跨代复合不可能。
- **Priority**: medium
- **Depends On**: Task 6
- **Description**:
  - 对 G2/G3 树状态枚举有界分裂/候选后继，判断是否存在贪心漏掉的更优后代；区分“搜索漏掉”“叶标签目标吞类”“候选无增益”“评价器饱和”。
  - 在不向训练集引入新类、不人工追加模板/旗标的条件下，测连续两代修改器策略更新；新类引入实验单独标记为分布扩张。
  - 若 oracle 证明有可达更优后继，才做一次全局/前瞻搜索改造；若无，停止同型树装置。
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-7.1: oracle 枚举覆盖冻结候选与合法分裂，独立实现复核至少关键反例；保存“存在/不存在可达增益”的可检查证据。
  - `rule` TR-7.2: 训练类集合、模板数、旗标数和修改器哈希跨代可追踪；新类/模板增加不得记作纯策略复合。
  - `rule` TR-7.3: 结论按预注册判为搜索缺陷、表示/评价饱和或新类依赖；不把 G3=G2 全部归因于单一机制。

## Task 8: 结构无关表示与真开放域最小探针

- **Status**: `pending`
- **Priority**: medium
- **Depends On**: Task 7
- **Description**:
  - 若 Task 7 表明当前树/候选表示无可达增益，另选一个结构无关的最小表示（如局部残差/通用组合表达式/干预轨迹编码），先证候选包含真解且训练/测试结构分离。
  - 在未见结构、噪声和越界条件下做一次小规模确认；同步记录描述长度/模板增长，区分参数迁移与结构迁移。
  - 若仍不迁移，登记 `OPEN_DOMAIN_NO_TRANSFER`，停止 O3/O4 同构复制。
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-8.1: 预注册冻结结构划分、候选覆盖正对照、等预算基线和失败条件；不得按测试族现场加模板。
  - `rule` TR-8.2: 报告未见结构而非仅新参数的结果，并用独立重算核对。
  - `rubric` TR-8.3: 表示通用性；scale 1-5；1=逐族硬编码，3=参数级跨族，5=结构级留出且描述长度不随族数线性失控；阈值≥4 才可继续扩张。

## Task 9: Sachs 条件留出与真值/靶点敏感性

- **Status**: `pending`
- **Priority**: medium
- **Depends On**: Task 1
- **Description**:
  - 冻结 20 边主口径，另做 17 边/无向敏感性，不事后换主真值；核对条件靶点注释、刺激/抑制复合干预限制。
  - 按靶点类别平衡或留一靶点设计多折，报告条件宏平均、每折/每类样本量、110 对非独立性的聚类 bootstrap/配对置换。
  - 区分细胞重采样与条件级复现；补 AUPRC、校准和条件内指标，检查 p_edge 近 1 对 Brier/F1 的影响。
- **Acceptance Criteria Addressed**: AC-7
- **Test Requirements**:
  - `rule` TR-9.1: 新切分在拟合、归一化和选择前隔离测试条件；泄漏变异必须变红。
  - `rule` TR-9.2: 主指标与敏感性指标分表，20 边主结果不被 17 边敏感性替换；置信区间按条件/任务聚类。
  - `rubric` TR-9.3: 生物语义边界；scale 1-5；1=把条件当精确 do(x)，3=披露粗靶点，5=逐条核对并明确复合干预/真值非唯一；阈值≥4。

## Task 10: D-0 选择性风险、上下文阈值与联合成本复核

- **Status**: `pending`
- **Priority**: medium
- **Depends On**: Task 3
- **Description**:
  - 按任务聚类重算 0674/0675/0680/0734 的配对区间，核对 active vs endpoint、policy vs old 和 r0 等效区间。
  - 为选择性预测补任务级风险区间、ECE/AURC；若要声称风险保证，另立独立任务上的 conformal 预注册，不把 bootstrap 当保证。
  - 将 0734 的“同实例、各性质原生口径”与真正同轨迹联合流程区分；补计算成本，不把联合 PASS 当作主动策略强基线缺口已闭合。
- **Acceptance Criteria Addressed**: AC-7, AC-4
- **Test Requirements**:
  - `rule` TR-10.1: 重算结果可由现有逐任务 JSON 独立复现，明确哪些是事后敏感性而非新确认。
  - `rule` TR-10.2: r0 报告训练网格上的等效区间和留出上下文逐桶结果，不把 0.65 写成普适最优。
  - `rubric` TR-10.3: 统计与成本透明度；scale 1-5；1=只报均值，3=有种子区间，5=任务聚类、等效区间、校准和计算成本齐全；阈值≥4。

## Task 11: 最终编号、状态、完整回归与独立 Review

- **Status**: `pending`
- **Priority**: high
- **Depends On**: Task 2, Task 3, Task 4, Task 5, Task 6, Task 7, Task 8, Task 9, Task 10
- **Description**:
  - 对账所有新文档、结果哈希、`docs_cursor/last_doc_claim/next_doc`、PROGRESS/AUTOWORK/auto-state；旧“无真实数据”等过期边界标为 superseded，不删除。
  - 在最后代码编辑后运行完整回归并保存日志与测试 nodeids；若有历史 skip/失败，逐项列出来源，不得通过新 skip 救绿。
  - 汇总每个瓶颈的最终状态：已修复、已复现、已证伪、停止、研究级阻塞；更新下一最小动作。
  - 队列排空后进入独立 Review，将 actionable findings 物化为 remediation issue。
- **Acceptance Criteria Addressed**: AC-1, AC-8
- **Test Requirements**:
  - `rule` TR-11.1: 最大文档号、claim、cursor 和 next 一致，无未登记正文或重复编号；锁由有效持有者按协议释放/保留。
  - `rule` TR-11.2: 最终完整回归在最后编辑之后执行，总数、通过、失败、skip 与 nodeids 可核查；新增测试全部包含在最终运行中。
  - `rule` TR-11.3: 每个 AC 有证据路径，每个未解决研究瓶颈有 `Blocked By` 与 `Unblock Condition`，不得只写“继续研究”。
  - `rubric` TR-11.4: 总账诚实性；scale 1-5；1=只报正结果，3=正负均列但边界模糊，5=结论、统计、失败、修订和不可外推项均可外部核查；阈值≥4。
