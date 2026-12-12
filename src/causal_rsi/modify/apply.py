"""M1 经验证候选的纯函数 apply 与受信快照 rollback。纲领坐标：Q1/L1。"""
from __future__ import annotations

import re

from collections.abc import Mapping

from ..ir.graph import CausalIR
from .evidence import Evidence
from .patch import materialize_candidate
from .validate import ValidationConfig, ValidationReport, validate


_HASH = re.compile(r"[0-9a-f]{64}")

# 0115 R2：默认绑定原方法（旗标关＝基线逐位路径）；compression.set_compression_enabled
# 开启时替换为一次哈希复用工厂。被测热路径不读取旗标。
_candidate_hash = CausalIR.content_hash


def apply_candidate(
    graph: CausalIR,
    report: ValidationReport,
    evidence: tuple[Evidence, ...],
    probes: Mapping[str, Mapping[str, object]],
    validation_config: ValidationConfig | None = None,
) -> CausalIR:
    """用独立证据重算四关并核对报告；任何失败都不改原图。"""
    if type(graph) is not CausalIR or type(report) is not ValidationReport:
        raise TypeError("apply_candidate 仅接受 CausalIR 与 ValidationReport")
    recomputed = validate(
        graph, report.candidate, evidence, probes, validation_config
    )
    if recomputed.to_json() != report.to_json():
        raise ValueError("apply 报告与受信证据重算不符")
    if not recomputed.passed:
        raise ValueError("受信证据重算四关未全过，禁止 apply")
    candidate_graph = materialize_candidate(graph, report.candidate)
    consistency = recomputed.gates[0].detail
    invariants = recomputed.gates[3].detail
    if consistency.get("candidate_hash") != _candidate_hash(candidate_graph):
        raise ValueError("apply 一致性哈希承诺不符")
    if (
        invariants.get("before_hash") != graph.content_hash()
        or invariants.get("after_hash") != _candidate_hash(candidate_graph)
    ):
        raise ValueError("apply 前后图哈希承诺不符")
    return candidate_graph


def rollback_candidate(
    applied_graph: CausalIR,
    original_graph: CausalIR,
    expected_applied_hash: str,
) -> CausalIR:
    """核对当前修改图哈希后返回原图的全新受信快照。"""
    if type(applied_graph) is not CausalIR or type(original_graph) is not CausalIR:
        raise TypeError("rollback_candidate 仅接受 CausalIR")
    if type(expected_applied_hash) is not str or _HASH.fullmatch(expected_applied_hash) is None:
        raise ValueError("expected_applied_hash 必须是 SHA256")
    if applied_graph.content_hash() != expected_applied_hash:
        raise ValueError("rollback 当前图哈希不符，拒绝回滚到未绑定状态")
    return CausalIR.from_json(original_graph.to_json())


__all__ = ["apply_candidate", "rollback_candidate"]
