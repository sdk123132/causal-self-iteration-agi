# 0700 — 结果：生产 src self-modify RSI 交换（piecewise，scoped 正证据）

> 对应预注册：`docs/0699`。驱动：`logs/automation/m8_src_piecewise_exchange.py`；结果 `results/0699_src_piecewise_exchange_run{1,2}.json`。
> 判词：**`SRC_MODIFIER_EXCHANGE_PIECEWISE_SCOPED`**（生产 src self-modify 闭环下的 RSI 判据装置层正证据；C2 门/G5 总判词不据此翻正）。
> 双跑逐字节一致：SHA `624b784acd79a149…`。

## 1. 装置（整数分段 fixture，真实闭环）

- 初始图：`y = x`（`x+0` 形，满足 `propose` add_intercept）；真值：`x<2→x`，`x≥2→3x−4`（整数系数、折点整数、连续）。
- Evidence：1 条 history（x=1,y=1）+ 4 条 counterexample（x=3,4,5,6 → y=5,8,11,14）；probes {4,5}。
- `ValidationConfig(max_total_ast_nodes=30, max_node_ast_nodes=16, max_total_ops=8)`（分段 If 所需）。
- **真实 `self_modify_once(enabled=True)` 闭环**：detect → `_propose_fn` → 四关 `validate` → `apply_candidate`。
- M_old = 现有 `propose`（仿射）；M_new = `piecewise_fn`（精确 Fraction 两点拟合段2 → 整数系数 `If(lt(x,2), x, 3x−4)`）。

## 2. 结果

| 修改器 | status | 四关 | 后代留出 |
|---|---|---|---|
| **M_old(propose/仿射)** | `no_valid_candidate` | `counterexample_offset`/`affine_fit` 均 `explanatory_power` 失败（`counterexample_not_explained`） | **无合格后代** |
| **M_new(piecewise)** | **`applied`** | **四关全过**（consistency/explanatory_power/falsifiability/invariants = ok） | **covered 3/3，MAE 0.0** |
| 变异（关 piecewise→单仿射） | `no_valid_candidate` | `explanatory_power` 失败（`history_coverage_regressed`） | RED（无后代） |

## 3. 判据核对

| 判据 | 实测 | 结果 |
|---|---|---|
| P1 后代解释力（M_new − M_old ≥ +2） | M_new covered 3/3 vs M_old 无合格后代(0) → **+3** | ✓ |
| P2 同起点同预算 | 同初始图/同 evidence/同一次 self_modify | ✓ |
| P3 双跑逐字节一致 | SHA 一致 | ✓ |
| P4 全量回归无新失败 | **975 passed / 2 skipped / 0 failed** | ✓ |

→ **`SRC_MODIFIER_EXCHANGE_PIECEWISE_SCOPED`**。

## 4. 关键发现与诚实边界

- **首次在生产 src self-modify 闭环（真实 `self_modify_once` + 四关 + apply）下**，证明「新修改器(piecewise) 产生旧修改器(仿射) **无法产生的合格且更优留出后代**」——RSI 判据的装置层正证据。
- **四关 exact 覆盖约束**：`explanatory_power` 用精确相等，浮点拟合不精确覆盖反例会被拒；故必须**整数系数 fixture**（用 Fraction→int 精确构造）。这是生产 src RSI 的关键工程约束（0699 S2 暴露）。
- **证据形态**：M_old 是「被四关拒绝、产不出合格后代」，不是「后代更差」；即证据为「新能产且更优、旧产不出」。
- **scoped**：整数、单变量、单步、分段；**不判**多变量 / 非整数 / 真实数据 / 开放域 / 端到端 C2 门 / G5 有效 RSI 总判词。C2 门仍 `GATE_NOT_PASSED`。

## 5. 产物

`docs/0699`（预注册）、本 doc；`src/causal_rsi/drive/piecewise_propose.py`；`tests/drive/test_piecewise_propose.py`（5 passed）；`logs/automation/m8_src_piecewise_exchange.py`；`results/0699_src_piecewise_exchange_run{1,2}.json`。
