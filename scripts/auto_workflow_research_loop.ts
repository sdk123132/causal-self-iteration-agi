// 13_因果自迭代AGI · 自主研究工作流循环（AutoClaw 工作流）· v2
// 拓扑（每单元 3 个研究员 ask + 1 个审阅者 ask，拆开是为了控制单个 ask 的上下文体积）：
//   A 取锁＋预注册（含运行清单 pre） → B 按预注册执行（测试/实现/产物/结果文档） → C 登记与提交
//   → 审阅者只读独立审计 → 审计判 correct 时再 1 个研究员更正 ask。
//   同一研究员共享上下文（只看到历次问答，不含工具轨迹）；审阅者始终只读、不持锁。
// 终止：达到 max_units｜锁被他人持有连续 3 次｜stopped｜blocked｜连续两次审计 fail
//       ｜本次运行 token 上限（停止后由主对话在收到回执时 resume）。

interface StepResult {
  /** 本步骤对应的单元编号，如 M5-70；未开始则为 "none" */
  unit: string;
  /** done=本步骤完成；lock_busy=锁被其他主对话持有、本次零写入；stopped=项目要求停止；blocked=本步骤内无法解决的阻塞 */
  status: "done" | "lock_busy" | "stopped" | "blocked";
  /** 当前持有的锁 TOKEN；未取得或已丢失则为空字符串 */
  token: string;
  /** 本步骤写入的文档/产物/清单（工作区相对路径），没有则空数组 */
  docs: string[];
  /** 给下一步的交接：预注册路径、领到的文档号、冻结要点所在小节、清单路径、结果文档路径、判词、回归读数等；不超过 700 字 */
  handoff: string;
}

interface UnitResult {
  /** 本单元编号，如 M5-70 */
  unit: string;
  /** done=完成并已登记 iteration；blocked=无法解决的阻塞；lock_busy=锁被他人持有；stopped=项目要求停止 */
  status: "done" | "blocked" | "lock_busy" | "stopped";
  /** 当前持有的锁 TOKEN；无则空字符串 */
  token: string;
  /** 判词或结论一句话，必须含关键读数 */
  verdict: string;
  /** 本单元写入的全部文档（工作区相对路径） */
  docs: string[];
  /** 完整回归真实读数，如 "498 passed in 352.1s"；未运行则写 "not run: 原因" */
  regression: string;
  /** 已写入 auto-state.json 的下一最小动作原文 */
  nextUnit: string;
  /** 需要如实披露的过程问题；没有则空数组 */
  disclosures: string[];
}

interface AuditFinding {
  /** 问题描述 */
  problem: string;
  /** 证据：文件路径与位置/原文；无法核验则写「未核验」 */
  evidence: string;
  /** 是否阻断：判词与读数不符、预注册晚于执行、放宽冻结判据、恒真判据为 true */
  blocking: boolean;
}

interface AuditResult {
  /** pass=无阻断缺陷；correct=有需另写更正文档的缺陷；fail=判词与读数不符或纪律违反 */
  verdict: "pass" | "correct" | "fail";
  /** 逐条发现，每条带文件与位置证据 */
  findings: AuditFinding[];
  /** 一句话结论 */
  summary: string;
}

const LABEL = "13 研究循环（AutoClaw 工作流）";
const nArg = Number(args.max_units);
const MAX_UNITS = Number.isFinite(nArg) && nArg >= 1 ? Math.min(50, Math.floor(nArg)) : 12;
const PRE_AUDIT = typeof args.pre_audit_unit === "string" ? args.pre_audit_unit : "";

const ECONOMY = [
  "省 token 铁律：严禁整读大文件（AUTOWORK.md 约 157KB、logs/automation/iterations.jsonl 约 161KB、auto-state.json 约 25KB）。iterations 只看末 3 行（Get-Content -Tail 3）；auto-state 只取 current_unit/next_unit/last_run 字段（ConvertFrom-Json）；AUTOWORK 只看末 10 行；读文档用 read 的 offset/limit 或 Select-String 定位小节；命令输出保持简短（pytest 用 -q 且只看末 15 行；git 用 --stat；长日志写入文件不回显）；回答与提交字段不粘贴长文本。",
].join("\n");

const RESEARCHER_RULES = [
  "你是项目「13_因果自迭代AGI」的研究主会话（按步骤执行），工作目录即仓库根目录。全部输出用中文。完整纪律见 AUTOMATION.md §10。",
  "铁律 1（锁）：每个步骤开始先取锁或心跳：powershell -NoProfile -ExecutionPolicy Bypass -File scripts/auto_research.ps1 status --token <TOKEN>（有 TOKEN 时）。退出码 0 继续；退出码 2 → 改用不带 --token 的 status 再试一次，仍为 2 则本次零写入并返回 status=\"lock_busy\"、token 为空串；退出码 3（STOP_FIRE）→ 零写入并返回 status=\"stopped\"。",
  "铁律 2：未持锁绝不写文件、不跑测试、不提交 git。长步骤期间至少每 5 分钟心跳一次。",
  "铁律 3：动手前必读 AGENTS.md、AUTOMATION.md §0/§5/§6/§7/§10、auto-state.json 的 next_unit、iterations.jsonl 末 3 行、最新结果文档末尾的「下一断点」。文件状态优先于任何记忆。",
  "铁律 4（一个最小单元）：严格预注册先于执行——先 claim-doc 领号并落盘预注册（纲领坐标 Qx/Ly、假设、装置、对照、可失败判据、判词树、可行性三件套：效应量/地板/先验距离），再执行；装置判别力先行；恒真判据必须做变异且 ALL_RED；新机制默认关闭；不改基线、不放宽冻结判据（θ 及 docs/0129 所列约束）；负结果如实；撤回/更正不改原文、另写文档或末尾追加更正条目；日期真实，禁未来时间；运行前先写运行清单 logs/automation/run_manifest_<单元>.json（tree、commit、时间戳、命令），运行后补结果与退出码。",
  "铁律 5（测试）：有源码或测试改动时，先写会变红的契约测试并记录实现前读数，再最小实现；完整回归只在 S100 执行：python scripts/s100_exec.py doctor，然后 python scripts/s100_exec.py run -- python3 -m pytest -p no:cacheprovider -q（exec timeoutMs 至少 480000，输出只看末 15 行），最后 python scripts/s100_exec.py pull。禁止在 Windows PC 跑 pytest/实验；S100 不可用或过温登记 BLOCKED，不得回退 PC。零源码改动的只读单元不重跑完整回归，但必须如实写明。回归数只增不减，基线以最新结果文档为准。",
  "铁律 6（收尾登记）：用 iteration 命令登记（--outcome DONE|PROGRESS|BLOCKED|NEGATIVE；--note 写真实读数与证据路径；--next-unit 写下一最小动作；--doc 结果文档号）；git add 仅限本单元文件（不要 add logs/automation/round.lock，不要 git add -A），提交信息以单元号开头；向 AUTOWORK.md 班次日志表末尾追加一行。登记后不要释放锁。",
  "铁律 7（禁区）：不安装依赖、不联网下载、不动其他进程、不读取或输出凭据、不删除或改写 STOP、不创建 STOP（除非 AGENTS.md 硬规则被违反且单元内无法修复：此时登记 BLOCKED 并返回 status=\"blocked\"）。",
  "铁律 8（收割优先）：若工作区有非本会话的未提交改动，或 iterations.jsonl 缺少已完成单元的登记，或存在上一运行留下的已领号预注册而无结果文档，不要重复领号：先核验其产物、清单、提交，补记登记（写明「补记，登记时间非执行时间」）或按既有预注册续作，并如实披露。",
  "铁律 9（诚实）：判词必须与读数一致；不确定就写不确定；不把工程测试数、文档数当作能力证据。",
  ECONOMY,
].join("\n");

const AUDITOR_RULES = [
  "你是项目「13_因果自迭代AGI」的独立只读审计员。全部输出用中文。",
  "只读：不得写入、修改、删除任何文件；不得运行测试；不得执行任何 git 写操作；不得调用 scripts/auto_research.*；不联网。只允许读取、搜索、git log/show、计算文件哈希。",
  "审计清单（逐项核对，每条发现必须附文件路径与位置证据）：(1) 预注册是否先于执行（预注册 mtime 早于结果文档、产物与运行清单）；(2) 结果文档判词是否与其登记读数、预注册判词树一致，是否放宽冻结判据或出现恒真判据；(3) 运行清单先记后跑、pre/post 齐全、时间戳真实（不晚于当前时间，pre 早于 post）、tree/commit 能在 git 中找到；(4) 变异是否 ALL_RED；完整回归读数是否登记且与上一基线自洽（只增不减）；(5) 是否改写了既有文档原文（只允许末尾追加更正条目）；(6) 结果文档声明的产物是否存在、SHA256 是否一致；(7) iterations.jsonl 是否有本单元登记、AUTOWORK.md 是否有班次行、提交是否包含本单元文件。",
  "verdict：pass=无阻断缺陷；correct=存在需另写更正文档的缺陷（时间戳错误、表述越界、引用过期等）；fail=判词与读数不符、预注册晚于执行、放宽冻结判据或恒真判据。只报告能用只读命令核验的事实，无法核验的写明「未核验」。",
  ECONOMY,
].join("\n");

const researcher = agent("研究员-主会话", RESEARCHER_RULES);
const auditor = agent("审阅者-独立审计", AUDITOR_RULES);

function lockLine(token: string): string {
  return token
    ? "先运行 powershell -NoProfile -ExecutionPolicy Bypass -File scripts/auto_research.ps1 status --token " + token + "（退出码 0 继续；2 → 不带 --token 再试，仍 2 则零写入返回 lock_busy、token 空串；3 → 零写入返回 stopped）"
    : "先运行 powershell -NoProfile -ExecutionPolicy Bypass -File scripts/auto_research.ps1 status 取锁（输出 TOKEN 则继续；SKIP_FIRE 退出码 2 则零写入返回 lock_busy、token 空串；STOP_FIRE 退出码 3 则零写入返回 stopped）";
}

function preregPrompt(i: number, token: string, feedback: string): string {
  return [
    "【第 " + i + " 单元·步骤 A｜取锁＋预注册｜" + LABEL + "】",
    "1. " + lockLine(token) + "。",
    "2. 按铁律 3 读状态（遵守省 token 铁律）。若 next_unit 所指单元已被其他会话完成并登记，或存在上一运行留下的已领号预注册而无结果文档，按铁律 8 处理并如实披露。",
    "3. 本步骤只做：按 next_unit 落盘预注册——claim-doc 领号（预注册＋结果两个号，或只读决策文档一个号）；内容含纲领坐标 Qx/Ly、假设、装置、对照、可失败判据、判词树、可行性三件套、产物与运行协议、非主张；若有运行，写运行清单 pre（logs/automation/run_manifest_<单元>.json：tree、commit、时间戳、命令）。不开测、不实现、不执行测量。" + (feedback ? "" : " 纯只读分析/决策类单元以决策文档代替预注册。"),
    feedback ? "4. 上一单元审计反馈（必须先处理，铁律 8/9）：" + feedback : "",
    "按 StepResult 提交：unit、token、docs；handoff 写清：预注册文档路径、领到的文档号（预注册号与结果号）、冻结要点所在小节、运行清单路径、单元类型（实现/只读/测量）。",
  ].join("\n");
}

function execPrompt(i: number, a: StepResult): string {
  return [
    "【第 " + i + " 单元·步骤 B｜按预注册执行｜" + LABEL + "】单元：" + a.unit,
    "1. " + lockLine(a.token) + "。",
    "2. 步骤 A 交接：" + a.handoff,
    "3. 本步骤只做执行，严格按预注册冻结内容：有源码/测试改动则先写会变红的契约测试并记录实现前读数，再最小实现（铁律 5）；跑相关测试与完整回归；生成产物（双跑、SHA256）；按清单规则补 post 结果与退出码；写结果文档（用领到的结果文档号；判词必须落在预注册判词树内；读数如实；禁未来时间）。执行前若发现预注册缺陷：先写预注册更正（不改原文）再执行，并在披露中写明。",
    "4. 不做 iteration 登记、不提交 git（留给步骤 C）。保持锁不释放。",
    "按 StepResult 提交：unit、token、docs；handoff 写清：结果文档路径、判词、回归读数（或 not run: 原因）、披露事项、建议写入 next_unit 的原文（不超过 400 字）。",
  ].join("\n");
}

function registerPrompt(a: StepResult, b: StepResult): string {
  return [
    "【单元 " + a.unit + "·步骤 C｜登记与提交｜" + LABEL + "】",
    "1. " + lockLine(b.token) + "。",
    "2. 执行交接：" + b.handoff,
    "3. 本步骤只做：iteration 登记（--outcome 按结果；--note 真实读数与证据路径；--next-unit 用交接里的原文；--doc 结果文档号）；git add 仅本单元文件（不加 round.lock，不 -A）并提交（信息以单元号开头）；AUTOWORK.md 末尾追加一行。不要释放锁。",
    "按 UnitResult 提交（docs 合并本单元全部文档；verdict 一句话含关键读数；regression 真实读数或 not run: 原因；nextUnit 写入的原文；disclosures 如实）。",
  ].join("\n");
}

function auditPrompt(i: number, unit: UnitResult): string {
  return [
    "【独立审计｜第 " + i + " 单元｜" + LABEL + "】",
    "执行者报告：单元=" + unit.unit + "；判词=" + unit.verdict + "；回归=" + unit.regression + "；文档=" + (unit.docs.join("、") || "无") + "；披露=" + (unit.disclosures.join("；") || "无"),
    "请只用只读命令核验（文件 mtime、git log/show --stat、SHA256、逐字 grep），不得写任何文件、不得跑测试、不得调用 scripts/auto_research.*。按审计清单逐项核对；每条发现附文件与位置证据；无法核验的写明「未核验」。按 AuditResult 提交。",
  ].join("\n");
}

function preAuditPrompt(unit: string): string {
  return [
    "【补审｜上一运行未审计的单元 " + unit + "】",
    "请在 iterations.jsonl 末 5 行找到该单元的登记（doc 号与证据路径），定位其结果文档（及预注册文档）、运行清单、提交，按审计清单核验；只读命令；按 AuditResult 提交。",
  ].join("\n");
}

function fixPrompt(unit: UnitResult, audit: AuditResult): string {
  return [
    "【更正任务｜针对单元 " + unit.unit + "】",
    "独立审计判 correct：" + audit.summary,
    "发现：" + audit.findings.map((f) => "- " + f.problem + "（证据：" + f.evidence + "）").join("\n"),
    "请按铁律 1 取锁/心跳后：领新文档号，另写更正文档（不改任何原文；可在原文末尾追加「更正条目」指针），用 iteration 登记（outcome 视性质用 DONE 或 NEGATIVE，note 写明更正内容），锚定提交，AUTOWORK 追加行。不要开新单元，不要释放锁。按 UnitResult 返回（unit 填「" + unit.unit + " 更正」）。",
  ].join("\n");
}

function closingPrompt(token: string, done: number, reason: string, units: string): string {
  return [
    "【收尾交接｜" + LABEL + "】",
    "工作流将结束。原因：" + reason + "；已完成单元数：" + done + "。",
    "1. 若你持有 TOKEN " + (token || "（无）") + "：运行 powershell -NoProfile -ExecutionPolicy Bypass -File scripts/auto_research.ps1 lock-release --token <TOKEN>（TOKEN 已失效则跳过并如实说明）。",
    "2. 向 logs/automation/workflow_runs.jsonl 追加一行（UTF-8 无 BOM，不存在则创建）：{\"ts\": 当前本地时间 ISO 带时区, \"workflow\": \"" + LABEL + "\", \"units_done\": " + done + ", \"units\": " + units + ", \"end_reason\": \"" + reason + "\"}。",
    "3. 不要开新单元。按 UnitResult 返回：unit=收尾，status=done，token 为空串。",
  ].join("\n");
}

let startNext = "（未读到 auto-state.json）";
try {
  const state = JSON.parse(await files.read("auto-state.json")) as { next_unit?: string };
  startNext = String(state.next_unit ?? startNext).slice(0, 300);
} catch {
  // 读不到起点不阻断：研究员会在单元内读文件
}
log("起点 next_unit：" + startNext);

let token = "";
let done = 0;
let endReason = "达到单元上限";
let lastAudit = "";
let lastNext = startNext;
let consecutiveFail = 0;
const summary: { unit: string; status: string; verdict: string; audit: string }[] = [];

if (PRE_AUDIT) {
  phase("补审上一运行未审计单元");
  const pre = await auditor.ask<AuditResult>(preAuditPrompt(PRE_AUDIT));
  log("补审 " + PRE_AUDIT + "：" + pre.verdict + "｜" + pre.summary);
  summary.push({ unit: PRE_AUDIT + "（补审）", status: "audited", verdict: "", audit: pre.verdict + ": " + pre.summary });
  if (pre.verdict === "correct") {
    lastAudit = "上一运行单元 " + PRE_AUDIT + " 补审判 correct：" + pre.summary + "；本单元第一步须另写更正文档";
  } else if (pre.verdict === "fail") {
    lastAudit = "上一运行单元 " + PRE_AUDIT + " 补审判 FAIL：" + pre.summary + "；本单元第一步须返工或更正";
  }
}

phase("研究单元循环");
for (let i = 1; i <= MAX_UNITS; i++) {
  let a: StepResult | null = null;
  for (let attempt = 1; attempt <= 3; attempt++) {
    a = await researcher.ask<StepResult>(preregPrompt(i, token, lastAudit));
    if (a.status !== "lock_busy") break;
    log("第 " + i + " 单元：锁被其他主对话持有，等待 10 分钟后重试（" + attempt + "/3）");
    if (attempt < 3) {
      await world.run("powershell", ["-NoProfile", "-Command", "Start-Sleep", "-Seconds", "600"], { timeoutMs: 660000 });
    }
  }
  if (!a) {
    endReason = "研究员未返回结果";
    break;
  }
  if (a.token) token = a.token;
  if (a.status !== "done") {
    summary.push({ unit: a.unit, status: a.status, verdict: a.handoff, audit: "未审计" });
    endReason = "第 " + i + " 单元步骤 A 返回 " + a.status;
    break;
  }
  const b = await researcher.ask<StepResult>(execPrompt(i, a));
  if (b.token) token = b.token;
  if (b.status !== "done") {
    summary.push({ unit: a.unit, status: b.status, verdict: b.handoff, audit: "未审计" });
    endReason = "单元 " + a.unit + " 执行步骤返回 " + b.status;
    break;
  }
  const c = await researcher.ask<UnitResult>(registerPrompt(a, b));
  if (c.token) token = c.token;
  done++;
  if (c.nextUnit) lastNext = c.nextUnit;
  log("第 " + i + " 单元 " + c.unit + "：" + c.status + "｜" + c.verdict);
  const audit = await auditor.ask<AuditResult>(auditPrompt(i, c));
  log("独立审计：" + audit.verdict + "｜" + audit.summary);
  summary.push({ unit: c.unit, status: c.status, verdict: c.verdict, audit: audit.verdict + ": " + audit.summary });
  if (audit.verdict === "correct") {
    const fix = await researcher.ask<UnitResult>(fixPrompt(c, audit));
    if (fix.token) token = fix.token;
    log("更正：" + fix.unit + "｜" + fix.verdict);
    summary.push({ unit: fix.unit, status: fix.status, verdict: fix.verdict, audit: "更正后未复审" });
    lastAudit = "上一单元审计 correct，已要求更正：" + audit.summary + "；更正回报：" + fix.verdict;
    consecutiveFail = 0;
  } else if (audit.verdict === "fail") {
    consecutiveFail++;
    lastAudit = "上一单元审计 FAIL：" + audit.summary + "；发现：" + audit.findings.map((f) => f.problem).join("；");
    if (consecutiveFail >= 2) {
      endReason = "连续两个单元独立审计 FAIL";
      break;
    }
  } else {
    consecutiveFail = 0;
    lastAudit = "上一单元审计 pass：" + audit.summary;
  }
}

phase("收尾交接");
const closing = await researcher.ask<UnitResult>(closingPrompt(token, done, endReason, JSON.stringify(summary)));
log("收尾：" + closing.verdict);

return { workflow: LABEL, unitsDone: done, endReason, lastNextUnit: lastNext, units: summary, closing: closing.verdict };
