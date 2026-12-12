"""M7-4b：从已验证修改轨迹只读投影候选经验。纲领坐标：Q1/Q7/L3。"""
from __future__ import annotations

from collections.abc import Callable, Iterable
import hashlib

from ..audit.eventlog import EventLog
from ..ir.expr import _canonical_json, _validate_name
from ..ir.graph import CausalIR
from .detect import DetectionGap
from .evidence import Evidence
from .loop import ModificationTrace
from .propose import CandidatePatch, propose


CandidateSource = Callable[
    [CausalIR, tuple[DetectionGap, ...], tuple[Evidence, ...]],
    tuple[CandidatePatch, ...],
]


class ProposalExperience:
    """候选历史统计的不可变投影；不持有图、证据或执行权限。"""

    __slots__ = ("_source_heads", "_records", "_ranking", "_digest")

    def __init__(
        self,
        source_heads: tuple[str, ...],
        records: tuple[tuple[str, int, int, int], ...],
    ) -> None:
        if type(source_heads) is not tuple or any(type(item) is not str for item in source_heads):
            raise TypeError("ProposalExperience.source_heads 必须是 str tuple")
        if len(set(source_heads)) != len(source_heads):
            raise ValueError("ProposalExperience 含重复来源头")
        if type(records) is not tuple:
            raise TypeError("ProposalExperience.records 必须是 tuple")
        checked: list[tuple[str, int, int, int]] = []
        seen: set[str] = set()
        for record in records:
            if type(record) is not tuple or len(record) != 4:
                raise TypeError("ProposalExperience 记录必须是四元 tuple")
            candidate_id, applies, passes, failures = record
            _validate_name(candidate_id, "ProposalExperience.candidate_id")
            if candidate_id in seen:
                raise ValueError("ProposalExperience 含重复候选 id")
            if any(type(value) is not int or value < 0 for value in (applies, passes, failures)):
                raise ValueError("ProposalExperience 计数必须是非负 int")
            seen.add(candidate_id)
            checked.append(record)
        ordered_heads = tuple(sorted(source_heads))
        ordered_records = tuple(sorted(checked))
        snapshot = {
            "schema": "causal-rsi-proposal-experience-v1",
            "source_heads": list(ordered_heads),
            "records": [
                {
                    "candidate_id": candidate_id,
                    "applies": applies,
                    "passes": passes,
                    "failures": failures,
                }
                for candidate_id, applies, passes, failures in ordered_records
            ],
        }
        self._source_heads = ordered_heads
        self._records = ordered_records
        self._ranking = {
            candidate_id: (applies, passes, -failures)
            for candidate_id, applies, passes, failures in ordered_records
        }
        self._digest = hashlib.sha256(_canonical_json(snapshot).encode("utf-8")).hexdigest()

    @classmethod
    def from_traces(cls, traces: Iterable[ModificationTrace]) -> "ProposalExperience":
        try:
            items = tuple(traces)
        except TypeError as exc:
            raise TypeError("traces 必须是 ModificationTrace 可迭代对象") from exc
        if any(type(item) is not ModificationTrace for item in items):
            raise TypeError("traces 必须仅含 ModificationTrace")
        verified: list[tuple[str, EventLog, ModificationTrace]] = []
        for trace in items:
            trace.event_log.verify()
            head = trace.event_log.head_hash
            if type(head) is not str:
                raise ValueError("修改轨迹必须含非空事件日志")
            verified.append((head, trace.event_log, trace))
        heads = [head for head, _, _ in verified]
        if len(set(heads)) != len(heads):
            raise ValueError("traces 含重复来源轨迹")

        counts: dict[str, list[int]] = {}
        for _, log, trace in sorted(verified, key=lambda item: item[0]):
            for report in trace.validations:
                candidate_id = report.candidate.candidate_id
                counts.setdefault(candidate_id, [0, 0, 0])[1 if report.passed else 2] += 1
            for event in log.events:
                if event.kind != "apply":
                    continue
                payload = event.payload
                if type(payload) is not dict or "candidate" not in payload:
                    raise ValueError("apply 事件缺少 candidate")
                candidate = CandidatePatch.from_dict(payload["candidate"])
                counts.setdefault(candidate.candidate_id, [0, 0, 0])[0] += 1
        records = tuple(
            (candidate_id, applies, passes, failures)
            for candidate_id, (applies, passes, failures) in sorted(counts.items())
        )
        return cls(tuple(heads), records)

    @property
    def source_heads(self) -> tuple[str, ...]:
        return self._source_heads

    @property
    def digest(self) -> str:
        return self._digest

    def rank(self, candidate_id: str) -> tuple[int, int, int]:
        _validate_name(candidate_id, "ProposalExperience.candidate_id")
        return self._ranking.get(candidate_id, (0, 0, 0))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "causal-rsi-proposal-experience-v1",
            "source_heads": list(self._source_heads),
            "records": [
                {
                    "candidate_id": candidate_id,
                    "applies": applies,
                    "passes": passes,
                    "failures": failures,
                }
                for candidate_id, applies, passes, failures in self._records
            ],
        }


def experience_proposer(
    experience: ProposalExperience,
    *,
    candidate_source: CandidateSource | None = None,
) -> Callable[
    [CausalIR, tuple[DetectionGap, ...], tuple[Evidence, ...]],
    tuple[CandidatePatch, ...],
]:
    """包装候选来源，只按经验稳定重排其原有候选。"""
    if type(experience) is not ProposalExperience:
        raise TypeError("experience 必须是 ProposalExperience")
    if candidate_source is not None and not callable(candidate_source):
        raise TypeError("candidate_source 必须是 callable 或 None")
    source = propose if candidate_source is None else candidate_source

    def ranked_propose(
        graph: CausalIR,
        gaps: tuple[DetectionGap, ...],
        evidence: tuple[Evidence, ...],
    ) -> tuple[CandidatePatch, ...]:
        candidates = source(graph, gaps, evidence)
        if type(candidates) is not tuple:
            raise TypeError("candidate_source 必须返回精确 tuple")
        if any(type(candidate) is not CandidatePatch for candidate in candidates):
            raise TypeError("candidate_source 必须仅返回精确 CandidatePatch")
        candidate_ids = [candidate.candidate_id for candidate in candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("candidate_source 返回重复候选 id")
        indexed = enumerate(candidates)
        ordered = sorted(
            indexed,
            key=lambda item: (
                tuple(-value for value in experience.rank(item[1].candidate_id)),
                item[0],
            ),
        )
        return tuple(candidate for _, candidate in ordered)

    return ranked_propose


__all__ = ["CandidateSource", "ProposalExperience", "experience_proposer"]
