"""0115/0116：语义保持成本压缩的默认关闭旗标。纲领坐标：Q1＋Q7/L2。

仅控制调用作用域内可证冗余的图哈希提升（0116 §0.2 R2）。

实现：旗标切换时替换 loop/replay 的 `_hash` 与 apply 的 `_candidate_hash`
模块级绑定。关闭态绑定即 CausalIR.content_hash 未绑定方法本身——调用点
`_hash(original)` 与基线 `original.content_hash()` 执行完全相同的函数与行，
被测热路径零新增执行行、零旗标读取，旧成本锚点不漂移。

开启态绑定为身份记忆化函数，作用域限定单次顶层调用：
- 每个顶层调用（self_modify_once / _replay_recursive）的首个哈希对象必为
  该调用新建的内部 original 快照（detect/disabled 事件先于 apply），且
  original 恒先于 applied 被哈希（源码调用序不变量）。
- 记忆化保留当前作用域的 original 与 applied 两个内部对象；遇到不属于
  当前作用域的新对象时，按调用序不变量判定为新顶层调用的 original，
  立即丢弃旧作用域并重建。因此有效缓存作用域＝单次顶层调用。
- 只缓存调用内部新建对象（original 深快照、apply 返回的 applied、
  materialize 新建的 candidate_graph）；外部传入图从不进入缓存，
  调用间私有篡改外部图后下次调用如实重算（T5 见证）。
- 缓存持强引用防止 id 复用；旧作用域对象在新调用首个哈希时被丢弃。

不改变任何公共 API 输出、信任根语义或事件链承诺。
"""
from __future__ import annotations

_COMPRESSION_ENABLED = False


def compression_enabled() -> bool:
    return _COMPRESSION_ENABLED


def _scope_hash_factory():
    scope = {"original": None, "original_hash": None,
             "applied": None, "applied_hash": None}

    def _hash(graph):
        if graph is scope["original"]:
            return scope["original_hash"]
        if graph is scope["applied"]:
            if scope["applied_hash"] is None:
                scope["applied_hash"] = graph.content_hash()
            return scope["applied_hash"]
        if scope["original"] is None or scope["applied"] is not None:
            scope["original"] = graph
            scope["original_hash"] = graph.content_hash()
            scope["applied"] = None
            scope["applied_hash"] = None
            return scope["original_hash"]
        scope["applied"] = graph
        scope["applied_hash"] = graph.content_hash()
        return scope["applied_hash"]

    return _hash


def _candidate_hash_factory():
    cache = {"obj": None, "hash": None}

    def _candidate_hash(graph):
        if graph is cache["obj"]:
            return cache["hash"]
        cache["obj"] = graph
        cache["hash"] = graph.content_hash()
        return cache["hash"]

    return _candidate_hash


def _apply_bindings(enabled: bool) -> None:
    from ..ir.graph import CausalIR
    from . import apply as _apply_mod
    from . import loop as _loop_mod
    from . import replay as _replay_mod
    if enabled:
        _loop_mod._hash = _scope_hash_factory()
        _replay_mod._hash = _scope_hash_factory()
        _apply_mod._candidate_hash = _candidate_hash_factory()
    else:
        _loop_mod._hash = CausalIR.content_hash
        _replay_mod._hash = CausalIR.content_hash
        _apply_mod._candidate_hash = CausalIR.content_hash


def set_compression_enabled(value: bool) -> None:
    global _COMPRESSION_ENABLED
    if type(value) is not bool:
        raise TypeError("compression_enabled 必须是 bool")
    _COMPRESSION_ENABLED = value
    _apply_bindings(value)


__all__ = ["compression_enabled", "set_compression_enabled"]
