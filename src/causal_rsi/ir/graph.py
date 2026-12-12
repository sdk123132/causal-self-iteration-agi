"""M0-2：CausalIR 节点索引、依赖校验与确定性拓扑序。纲领坐标：Q1/L0。"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import heapq
from types import MappingProxyType

from .expr import Expr, If, Op, Var, _canonical_json, _loads_json_object
from .node import Node


def _ast_variable_names(expr: Expr) -> set[str]:
    if type(expr) is Var:
        return {expr.name}
    if type(expr) is Op:
        return set().union(*(_ast_variable_names(arg) for arg in expr.args))
    if type(expr) is If:
        return (
            _ast_variable_names(expr.cond)
            | _ast_variable_names(expr.then)
            | _ast_variable_names(expr.otherwise)
        )
    return set()


def _snapshot(node: Node) -> Node:
    """经现有 Node 契约深拷贝，隔离调用方对可变节点的后续修改。"""
    return Node.from_dict(node.to_dict())


class CausalIR:
    """保存经过验证的节点快照；同输入集合的拓扑序与节点遍历顺序稳定。"""

    __slots__ = ("_index", "_topological_order")

    def __init__(self, nodes: Iterable[Node]) -> None:
        try:
            candidates = iter(nodes)
        except TypeError as exc:
            raise TypeError("CausalIR.nodes 必须是 Node 可迭代对象") from exc

        snapshots: dict[str, Node] = {}
        for node in candidates:
            if type(node) is not Node:
                raise TypeError(f"CausalIR 仅接受 Node，实际为 {type(node).__name__}")
            snapshot = _snapshot(node)
            undeclared = sorted(_ast_variable_names(snapshot.body).difference(snapshot.inputs))
            if undeclared:
                raise ValueError(
                    f"节点 {snapshot.nid!r} 的 AST 含未在 inputs 声明的引用: {undeclared}"
                )
            if snapshot.nid in snapshots:
                raise ValueError(f"CausalIR 含重复节点 id: {snapshot.nid!r}")
            snapshots[snapshot.nid] = snapshot

        ordered = {nid: snapshots[nid] for nid in sorted(snapshots)}
        missing = sorted({
            (node.nid, input_id)
            for node in ordered.values()
            for input_id in node.inputs
            if input_id not in ordered
        })
        if missing:
            edges = ", ".join(f"{nid!r} -> {input_id!r}" for nid, input_id in missing)
            raise ValueError(f"CausalIR 含悬空引用: {edges}")

        dependents: dict[str, list[str]] = {nid: [] for nid in ordered}
        indegree = {nid: len(set(node.inputs)) for nid, node in ordered.items()}
        for node in ordered.values():
            for input_id in set(node.inputs):
                dependents[input_id].append(node.nid)
        for children in dependents.values():
            children.sort()

        ready = [nid for nid, degree in indegree.items() if degree == 0]
        heapq.heapify(ready)
        topological_order: list[str] = []
        while ready:
            nid = heapq.heappop(ready)
            topological_order.append(nid)
            for child in dependents[nid]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    heapq.heappush(ready, child)

        if len(topological_order) != len(ordered):
            remaining = sorted(nid for nid, degree in indegree.items() if degree > 0)
            raise ValueError(f"CausalIR 含非法环；无法排序节点: {remaining}")

        self._index = MappingProxyType(ordered)
        self._topological_order = tuple(topological_order)

    def _get(self, nid: str) -> Node:
        if type(nid) is not str:
            raise TypeError("节点 id 必须是字符串")
        try:
            return self._index[nid]
        except KeyError:
            raise KeyError(f"未知节点 id: {nid!r}") from None

    @property
    def index(self) -> Mapping[str, Node]:
        """返回只读索引及节点副本，避免外部修改绕过图不变量。"""
        return MappingProxyType({nid: _snapshot(node) for nid, node in self._index.items()})

    @property
    def nodes(self) -> tuple[Node, ...]:
        """按节点 id 字典序返回防御性副本。"""
        return tuple(self.index.values())

    @property
    def topological_order(self) -> tuple[str, ...]:
        """返回依赖先于使用者的确定性节点 id 序列。"""
        return self._topological_order

    def node(self, nid: str) -> Node:
        return _snapshot(self._get(nid))

    def dependencies(self, nid: str) -> tuple[str, ...]:
        return self._get(nid).inputs

    def to_dict(self) -> dict[str, object]:
        """按拓扑序导出全新 JSON 数据；输入节点排列不影响结果。"""
        return {
            "nodes": [self._index[nid].to_dict() for nid in self._topological_order]
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> CausalIR:
        if type(value) is not dict:
            raise TypeError("序列化 CausalIR 必须是 dict")
        actual = set(value)
        if actual != {"nodes"}:
            missing = sorted({"nodes"} - actual)
            extra = sorted(actual - {"nodes"})
            raise ValueError(f"CausalIR 字段不符；缺少={missing}，额外={extra}")
        nodes = value["nodes"]
        if type(nodes) is not list:
            raise TypeError("序列化 CausalIR.nodes 必须是 list")
        return cls(Node.from_dict(item) for item in nodes)

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> CausalIR:
        return cls.from_dict(_loads_json_object(text))

    def content_hash(self) -> str:
        """返回规范 JSON 内容的 SHA256；与构造时的节点/meta 键顺序无关。"""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def diff(self, other: CausalIR) -> dict[str, object]:
        """生成 self → other 的确定性结构化差异，changed 同时含前后节点。"""
        if type(other) is not type(self):
            raise TypeError("CausalIR.diff 仅接受另一个 CausalIR")
        added = sorted(set(other._index) - set(self._index))
        removed = sorted(set(self._index) - set(other._index))
        changed = sorted(
            nid for nid in set(self._index) & set(other._index)
            if self._index[nid] != other._index[nid]
        )
        return {
            "added": [other._index[nid].to_dict() for nid in added],
            "removed": [self._index[nid].to_dict() for nid in removed],
            "changed": [
                {
                    "nid": nid,
                    "before": self._index[nid].to_dict(),
                    "after": other._index[nid].to_dict(),
                }
                for nid in changed
            ],
        }

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        # Node.__eq__ 对 JSON 标量类型和浮点零符号敏感，不能用 dict ==。
        return self.nodes == other.nodes

    def __contains__(self, nid: object) -> bool:
        return type(nid) is str and nid in self._index

    def __len__(self) -> int:
        return len(self._index)


__all__ = ["CausalIR"]
