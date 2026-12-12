# tests — 契约测试

测试已不是 M0 空骨架，覆盖 `ir/`、`reason/`、`modify/`、`concepts/`、`grounding/`、`generality/`、`recursive/` 与自动化驱动器。

硬规则：

- 与 `src/` 机制对应；新机制默认关闭，默认分支逐位，判据必须可失败。
- 自我修改相关必须覆盖四关可失败契约、回滚与 replay；不得只测成功路径。
- 观测等价不得任意唯一化；候选重排不得当作留出质量增益。
- 运行日志中的通过数只作回归证据，不冒充能力进展。

当前代表性契约：

- `tests/reason/test_active.py`、`test_active_apparatus.py`：受限候选弃权、固定/随机/自适应干预与装置检查。
- `tests/modify/test_evidence_numeric_equality.py`：证据数值相等语义。
- `tests/recursive/test_g3_l3_acceptance.py`：L3 安全复核。
- `tests/test_auto_research.py`：自动研究锁的并发接管、心跳与释放竞争。

运行：

```powershell
& "C:\Users\MR\anaconda3\python.exe" -m pytest -p no:cacheprovider -q
```

M7-4f 后检查点：定向 **57 passed**，完整回归 **712 passed**。当前研究断点见根目录 `PROGRESS.md`。
