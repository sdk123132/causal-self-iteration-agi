"""M0-4：append-only 事件日志哈希链与确定性 replay。纲领坐标：Q1/L0。"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re

from ..ir.expr import _canonical_json, _loads_json_object, _validate_name
from ..ir.node import _copy_json


_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")


def _require_hash(value: object, field_name: str) -> str:
    if type(value) is not str or _HASH_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field_name} 必须是 64 位小写 SHA256 十六进制字符串")
    return value


def _compute_event_hash(previous_hash: str | None, kind: str, payload: object) -> str:
    commitment = {
        "schema": "causal-rsi-event-log-v1",
        "previous_hash": previous_hash,
        "kind": kind,
        "payload": payload,
    }
    return hashlib.sha256(_canonical_json(commitment).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class LoggedEvent:
    """单个不可变事件；event_hash 同时承诺内容与前序链。"""

    event_hash: str
    previous_hash: str | None
    kind: str
    _payload: object = field(repr=False)

    def __post_init__(self) -> None:
        _require_hash(self.event_hash, "事件 event_hash")
        if self.previous_hash is not None:
            _require_hash(self.previous_hash, "事件 previous_hash")
        _validate_name(self.kind, "Event.kind")
        payload = _copy_json(self._payload, "payload")
        actual_hash = _compute_event_hash(self.previous_hash, self.kind, payload)
        if actual_hash != self.event_hash:
            raise ValueError(
                f"事件哈希不符: 声明={self.event_hash!r}，实际={actual_hash!r}"
            )
        object.__setattr__(self, "_payload", payload)

    @property
    def payload(self) -> object:
        return _copy_json(self._payload, "payload")

    def to_dict(self) -> dict[str, object]:
        return {
            "event_hash": self.event_hash,
            "previous_hash": self.previous_hash,
            "kind": self.kind,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> LoggedEvent:
        if type(value) is not dict:
            raise TypeError("序列化事件记录必须是 dict")
        required = {"event_hash", "previous_hash", "kind", "payload"}
        if set(value) != required:
            missing = sorted(required - set(value))
            extra = sorted(set(value) - required)
            raise ValueError(f"事件记录字段不符；缺少={missing}，额外={extra}")
        return cls(
            value["event_hash"],
            value["previous_hash"],
            value["kind"],
            value["payload"],
        )


class EventLog:
    """线性只追加事件链；相同事件可重复，顺序与前缀由哈希承诺。"""

    __slots__ = ("_events",)

    def __init__(self) -> None:
        self._events: tuple[LoggedEvent, ...] = ()

    def verify(self, *, expected_head_hash: str | None = None) -> bool:
        """逐事件重算哈希并验链；可选受信头检出协同重写和截断。"""
        if expected_head_hash is not None:
            _require_hash(expected_head_hash, "预期日志头哈希")
        if type(self._events) is not tuple:
            raise ValueError("EventLog 内部事件序列必须是 tuple")
        previous_hash: str | None = None
        for index, event in enumerate(self._events):
            if type(event) is not LoggedEvent:
                raise ValueError(f"EventLog 第 {index} 项不是 LoggedEvent")
            if event.previous_hash != previous_hash:
                raise ValueError(
                    f"第 {index} 个前一事件哈希不符: 声明={event.previous_hash!r}，"
                    f"应为={previous_hash!r}"
                )
            actual_hash = _compute_event_hash(event.previous_hash, event.kind, event.payload)
            if event.event_hash != actual_hash:
                raise ValueError(
                    f"事件哈希不符: 声明={event.event_hash!r}，实际={actual_hash!r}"
                )
            previous_hash = event.event_hash
        if expected_head_hash is not None and previous_hash != expected_head_hash:
            raise ValueError(
                f"日志头哈希不符: 预期={expected_head_hash!r}，实际={previous_hash!r}"
            )
        return True

    def append(self, kind: str, payload: object) -> LoggedEvent:
        """验证并追加一个事件；失败时原日志完全不变。"""
        self.verify()
        _validate_name(kind, "Event.kind")
        snapshot = _copy_json(payload, "payload")
        previous_hash = self._events[-1].event_hash if self._events else None
        event = LoggedEvent(
            _compute_event_hash(previous_hash, kind, snapshot),
            previous_hash,
            kind,
            snapshot,
        )
        self._events = (*self._events, event)
        return event

    def replay(self) -> tuple[tuple[str, object], ...]:
        """先验证完整链，再按原顺序返回 kind 与防御性 payload 副本。"""
        self.verify()
        return tuple((event.kind, event.payload) for event in self._events)

    @property
    def events(self) -> tuple[LoggedEvent, ...]:
        self.verify()
        return self._events

    @property
    def head_hash(self) -> str | None:
        self.verify()
        return self._events[-1].event_hash if self._events else None

    def to_dict(self) -> dict[str, object]:
        self.verify()
        return {"events": [event.to_dict() for event in self._events]}

    @classmethod
    def from_dict(
        cls,
        value: dict[str, object],
        *,
        expected_head_hash: str | None = None,
    ) -> EventLog:
        if type(value) is not dict:
            raise TypeError("序列化 EventLog 必须是 dict")
        if set(value) != {"events"}:
            missing = sorted({"events"} - set(value))
            extra = sorted(set(value) - {"events"})
            raise ValueError(f"EventLog 字段不符；缺少={missing}，额外={extra}")
        if type(value["events"]) is not list:
            raise TypeError("EventLog.events 必须是 list")
        log = cls()
        log._events = tuple(LoggedEvent.from_dict(item) for item in value["events"])
        log.verify(expected_head_hash=expected_head_hash)
        return log

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        expected_head_hash: str | None = None,
    ) -> EventLog:
        return cls.from_dict(
            _loads_json_object(text), expected_head_hash=expected_head_hash
        )

    def __len__(self) -> int:
        self.verify()
        return len(self._events)


__all__ = ["EventLog", "LoggedEvent"]
