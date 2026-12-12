# src — 因果推理 RSI 源码

源码已不是 M0 空骨架。当前主要模块：

```
src/causal_rsi/
  ir/         CausalIR、表达式、节点、图与历史
  reason/     predict、intervene、counterfactual、discovery、active
  modify/     detect/propose/validate/apply、replay、outer-L2 与经验适配
  concepts/   概念分解、嵌套分解与选择
  grounding/  接地候选生成
  generality/ 通用性与任务族度量
  audit/      事件日志与审计
  recursive/  递归修改接口
```

关键边界：

- `reason/discovery.py` 与 `reason/active.py` 只提供受限候选识别、弃权和主动干预执行，不等于一般因果发现。
- `modify/` 的真实修改必须经过四关、受信 apply/rollback 与 replay；候选重排不等于留出质量增益。
- 评价器、留出真值、信任根和采用策略不得由被测修改器改写。
- 新机制默认关闭，先预注册和契约测试，再进入实验驱动。

进度统一读根目录 `PROGRESS.md`；源码变更的验证基线见 `logs/automation/checkpoint_post_m7_4f_manifest.json`（定向 57 passed、完整回归 712 passed）。
