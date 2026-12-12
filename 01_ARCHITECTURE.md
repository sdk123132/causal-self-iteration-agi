# 01 — 因果自迭代底座架构（CausalIR + 推理 + 可验证自我修改）

> 上级：`00_CHARTER.md`（最高纲领）。本文件只规定因果执行与安全自修改底座。
> **v2 定位（0335）**：本文件不等于完整因果推理 RSI。自动弃权、主动干预与修改器留出增益以 `00_CHARTER.md`、`02_ROADMAP.md` 为准；下文“v2 递归接口”是历史实现命名，不构成 effective RSI 证据。

---

## 1 核心抽象：统一节点 + 受限 AST

整个底座的根基只有一个决定：**SCM 变量与推理/学习规则用同一种节点表示；函数体用受限结构化 AST，不用自由 Python。**

必须用 AST 而非 Python 字符串的原因：自我修改要能**精确替换子树**，验证器要能**机器检查**（矛盾/可证伪/引用存在），版本要能**哈希、diff、replay**。自由 Python 做不到这三件事。

```python
# src/causal_rsi/ir/expr.py
from dataclasses import dataclass
from typing import Union

@dataclass(frozen=True)
class Lit:  value: object
@dataclass(frozen=True)
class Var:  name: str
@dataclass(frozen=True)
class Op:   op: str; args: tuple["Expr", ...]
@dataclass(frozen=True)
class If:   cond: "Expr"; then: "Expr"; otherwise: "Expr"

Expr = Union[Lit, Var, Op, If]   # 白名单之外的结构不存在 ⇒ 可验证、可修改、可版本化
```

```python
# src/causal_rsi/ir/node.py
from dataclasses import dataclass, field

@dataclass
class Node:
    nid: str
    kind: str                    # 'variable'(SCM) | 'rule'(推理/学习规则)
    inputs: tuple[str, ...]      # 依赖的节点 id / 外生噪声
    body: Expr                   # 结构方程 or 规则体，同一套 AST
    meta: dict = field(default_factory=dict)   # 置信/有效期/来源/证据指针
```

---

## 2 CausalIR（表示层 `ir/graph.py`）

- 持有 `nodes`、依赖、拓扑序、`version`、内容哈希；
- 支持 `serialize / deserialize / hash / diff / history`；
- **它是自我修改的唯一对象**（改底座＝改 CausalIR，不改引擎代码）。

---

## 3 推理层（`reason/`）——因果三阶梯，纯符号零训练

- `predict`：观测条件下推结果；
- `intervene`：`do(X)` 后推结果（切断入边）；
- `counterfactual`：abduction→action→prediction 三步（自我改进的本质就是反事实："改成那样会怎样"）。
- 每步产出**推理轨迹**，进事件日志、可 replay。

---

## 4 信念账本（`ledger/`）

- 每条因果知识的：来源、证据指针、置信、有效期、反例集合；
- 支持**可作废**与**局部重估优于全清**（11 docs/Stage32 教训：支持过期≠知识失效，全清比不处置更差）。

---

## 5 自我修改闭环（`modify/`）——v1 单层

```python
MODIFIABLE = {"variable"}          # v1；v2 改为 {"variable","rule"} 即递归

def self_modify_once(ir, evidence, ledger, invariants):
    gaps = detect(ir, evidence)                       # 反例/不完备/矛盾
    if not gaps: return ir, "no_gap"
    for cand in propose(ir, gaps, within=MODIFIABLE): # 因果引导，非穷举；只提出能解释 gap 的候选
        ok, why = validate(ir, cand, evidence, invariants)   # 验证四关
        if ok:
            new_ir = apply(ir, cand)                  # 默认关 flag + 契约测试 + 可回滚
            audit_log(cand, why)
            return new_ir, "applied"
    return ir, "no_valid_candidate"
```

---

## 6 验证四关 + "改进"的形式判据

| 关 | 判据 | 机器可验方式 |
|---|---|---|
| 不矛盾 | 无逻辑冲突、无非法环、引用全可解析、类型一致 | 静态检查 AST + 图 |
| 解释力 | 能解释触发它的反例，且不破坏已有证据覆盖 | 重放历史证据集对比 |
| 可证伪 | 修改后至少产生一个新的可证伪预测，不得恒真 | 变异测试（11 D5 v2 恒真教训） |
| 不变量 | 一致性/可证伪性/可回放/安全约束全过 | `invariants/checks.py` |

**"改进"的形式定义**（无训练、无 loss）：覆盖的证据增多（尤其反例被解释）∧ 结构复杂度受控（MDL，防堆复杂度过拟合）∧ 可证伪预测不减少 ∧ 推理成本不显著升高。

---

## 7 不变量与安全层（`invariants/`）

机器可验的元规则，自我修改**不得破坏**：一致性、可证伪性、可回放性、安全约束。这是 Q2（自我指涉健全性）的工程抓手——**哪些规则是不可自改的信任根**，在此显式标注。

---

## 8 递归接口（`recursive/`）——v2 预留

- v1：`propose`/`validate` 作为 `kind='rule'` 节点**只读存在**于 IR；
- v2：把 `MODIFIABLE` 放开到 `{"variable","rule"}`，修改器进入修改范围 ⇒ 真递归。
- **因为表示统一，v2 = 放开白名单，不是重构；v1 工作零浪费。**

---

## 9 模块树

```
src/causal_rsi/
  ir/        expr.py  node.py  graph.py
  reason/    predict.py  intervene.py  counterfactual.py
  ledger/    belief.py  evidence.py  revoke.py
  modify/    detect.py  propose.py  validate.py  apply.py  loop.py
  invariants/ checks.py
  audit/     eventlog.py  replay.py
  recursive/ interface.py
tests/       契约测试（与实现同层一一对应）
```

---

## 10 MVP 验收（底座立起来的判据）

1. 小 SCM 上跑通预测／干预／反事实；
2. 注入反例 → detect → propose → validate 四关 → apply 落地或回滚；
3. 全程事件日志哈希链可 replay、不变量零违例；
4. `propose`/`validate` 已以只读 `rule` 节点存在于 IR（递归接口就位）。

---

## 11 不继承的旧惯性（硬禁忌）

- 不在闭基玩具世界刷存活当能力；
- 不把"从已有图里选 K"叫概念发明；
- 不把共用参考量的自指包装成自主；
- 不把链旁路/裁决层当因果；
- 不用修订代替结论收敛。