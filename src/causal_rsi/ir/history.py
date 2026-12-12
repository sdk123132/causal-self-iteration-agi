"""M0-2：内容寻址、只追加的 CausalIR 版本链。纲领坐标：Q1/L0。"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re

from .expr import _canonical_json, _loads_json_object
from .graph import CausalIR


_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")


def _snapshot(graph: CausalIR) -> CausalIR:
    """通过既有严格序列化契约隔离所有可变节点与 meta。"""
    return CausalIR.from_dict(graph.to_dict())


def _require_hash(value: object, field_name: str) -> str:
    if type(value) is not str or _HASH_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field_name} 必须是 64 位小写 SHA256 十六进制字符串")
    return value


def _advance_chain_hash(parent_chain_hash: str | None, content_hash: str) -> str:
    """把完整历史前缀承诺到当前版本；它不是版本 ID。"""
    commitment = {
        "schema": "causal-ir-history-v1",
        "parent_chain_hash": parent_chain_hash,
        "content_hash": content_hash,
    }
    return hashlib.sha256(_canonical_json(commitment).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CausalIRVersion:
    """单个不可变版本记录；graph 访问始终返回防御性快照。"""

    content_hash: str
    parent_hash: str | None
    _graph: CausalIR = field(repr=False)

    def __post_init__(self) -> None:
        if type(self._graph) is not CausalIR:
            raise TypeError("CausalIRVersion._graph 必须是 CausalIR")
        _require_hash(self.content_hash, "版本 content_hash")
        if self.parent_hash is not None:
            _require_hash(self.parent_hash, "版本 parent_hash")
        snapshot = _snapshot(self._graph)
        actual_hash = snapshot.content_hash()
        if actual_hash != self.content_hash:
            raise ValueError(
                f"版本内容哈希不符: 声明={self.content_hash!r}，实际={actual_hash!r}"
            )
        object.__setattr__(self, "_graph", snapshot)

    @property
    def graph(self) -> CausalIR:
        return _snapshot(self._graph)

    def to_dict(self) -> dict[str, object]:
        return {
            "content_hash": self.content_hash,
            "parent_hash": self.parent_hash,
            "graph": self._graph.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> CausalIRVersion:
        if type(value) is not dict:
            raise TypeError("序列化版本记录必须是 dict")
        required = {"content_hash", "parent_hash", "graph"}
        actual = set(value)
        if actual != required:
            missing = sorted(required - actual)
            extra = sorted(actual - required)
            raise ValueError(f"版本记录字段不符；缺少={missing}，额外={extra}")
        return cls(
            content_hash=value["content_hash"],
            parent_hash=value["parent_hash"],
            _graph=CausalIR.from_dict(value["graph"]),
        )


class CausalIRHistory:
    """线性只追加版本链；内容 SHA256 唯一标识版本并链接直接父版本。

    重复追加当前头部是幂等操作；追加任何较旧的重复内容会被拒绝，
    以免同一内容哈希对应多个父链位置。损坏的链不会被静默修复。
    """

    __slots__ = ("_records",)

    def __init__(self, initial: CausalIR | None = None) -> None:
        self._records: tuple[CausalIRVersion, ...] = ()
        if initial is not None:
            self.append(initial)

    def verify(self, *, expected_chain_hash: str | None = None) -> bool:
        """重算内容、父链和链承诺；可选受信承诺可检出协同重写及截断。"""
        if expected_chain_hash is not None:
            _require_hash(expected_chain_hash, "预期链承诺哈希")
        if type(self._records) is not tuple:
            raise ValueError("history 内部版本序列必须是 tuple")
        seen: set[str] = set()
        previous_hash: str | None = None
        chain_hash: str | None = None
        for index, record in enumerate(self._records):
            if type(record) is not CausalIRVersion:
                raise ValueError(f"history 第 {index} 项不是 CausalIRVersion")
            declared_hash = _require_hash(record.content_hash, "版本 content_hash")
            actual_hash = record.graph.content_hash()
            if declared_hash != actual_hash:
                raise ValueError(
                    f"版本内容哈希不符: 声明={declared_hash!r}，实际={actual_hash!r}"
                )
            if declared_hash in seen:
                raise ValueError(f"history 含重复版本内容哈希: {declared_hash!r}")
            seen.add(declared_hash)
            if index == 0:
                if record.parent_hash is not None:
                    raise ValueError("根版本 parent_hash 必须为 None")
            elif record.parent_hash != previous_hash:
                raise ValueError(
                    f"第 {index} 版父哈希不符: 声明={record.parent_hash!r}，"
                    f"应为={previous_hash!r}"
                )
            chain_hash = _advance_chain_hash(chain_hash, declared_hash)
            previous_hash = declared_hash
        if expected_chain_hash is not None and chain_hash != expected_chain_hash:
            raise ValueError(
                f"链承诺哈希不符: 预期={expected_chain_hash!r}，实际={chain_hash!r}"
            )
        return True

    def append(self, graph: CausalIR) -> CausalIRVersion:
        """追加唯一新内容；头部重复幂等，旧内容重复拒绝且不改变历史。"""
        if type(graph) is not CausalIR:
            raise TypeError("CausalIRHistory.append 仅接受 CausalIR")
        self.verify()
        snapshot = _snapshot(graph)
        content_hash = snapshot.content_hash()
        if self._records and self._records[-1].content_hash == content_hash:
            return self._records[-1]
        if any(record.content_hash == content_hash for record in self._records):
            raise ValueError(f"拒绝重复历史内容版本: {content_hash!r}")
        parent_hash = self._records[-1].content_hash if self._records else None
        record = CausalIRVersion(content_hash, parent_hash, snapshot)
        self._records = (*self._records, record)
        return record

    def version(self, content_hash: str) -> CausalIRVersion:
        self.verify()
        _require_hash(content_hash, "查询版本哈希")
        for record in self._records:
            if record.content_hash == content_hash:
                return record
        raise KeyError(f"未知版本哈希: {content_hash!r}")

    def diff(self, from_hash: str, to_hash: str) -> dict[str, object]:
        """返回 from_hash 指向版本 → to_hash 指向版本的确定性图 diff。"""
        return self.version(from_hash).graph.diff(self.version(to_hash).graph)

    def replay(self, content_hash: str | None = None) -> CausalIR:
        """验证完整链后重放头部或指定版本，返回独立图快照。"""
        self.verify()
        if content_hash is None:
            if not self._records:
                raise ValueError("空 history 无头部版本可重放")
            return self._records[-1].graph
        return self.version(content_hash).graph

    @property
    def chain_hash(self) -> str | None:
        """返回完整链的派生承诺；空链为 None，调用方应将其独立保存为信任锚。"""
        self.verify()
        chain_hash: str | None = None
        for record in self._records:
            chain_hash = _advance_chain_hash(chain_hash, record.content_hash)
        return chain_hash

    @property
    def versions(self) -> tuple[CausalIRVersion, ...]:
        self.verify()
        return self._records

    @property
    def head(self) -> CausalIRVersion | None:
        self.verify()
        return self._records[-1] if self._records else None

    def to_dict(self) -> dict[str, object]:
        self.verify()
        return {"versions": [record.to_dict() for record in self._records]}

    @classmethod
    def from_dict(
        cls,
        value: dict[str, object],
        *,
        expected_chain_hash: str | None = None,
    ) -> CausalIRHistory:
        if type(value) is not dict:
            raise TypeError("序列化 CausalIRHistory 必须是 dict")
        actual = set(value)
        if actual != {"versions"}:
            missing = sorted({"versions"} - actual)
            extra = sorted(actual - {"versions"})
            raise ValueError(f"CausalIRHistory 字段不符；缺少={missing}，额外={extra}")
        versions = value["versions"]
        if type(versions) is not list:
            raise TypeError("序列化 CausalIRHistory.versions 必须是 list")
        history = cls()
        history._records = tuple(CausalIRVersion.from_dict(item) for item in versions)
        history.verify(expected_chain_hash=expected_chain_hash)
        return history

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        expected_chain_hash: str | None = None,
    ) -> CausalIRHistory:
        return cls.from_dict(
            _loads_json_object(text), expected_chain_hash=expected_chain_hash
        )

    def __len__(self) -> int:
        self.verify()
        return len(self._records)


__all__ = ["CausalIRHistory", "CausalIRVersion"]
