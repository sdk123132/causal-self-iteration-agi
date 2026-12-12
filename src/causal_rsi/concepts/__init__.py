"""M3 概念发明线（Q3+Q7/L3）。装置为纯分类器，候选生成属外部受信信任根。"""
from __future__ import annotations

from .decompose import candidate_splits, decompose, should_decompose
from .guard import ConceptCandidate, ConceptVerdict, classify_concept_candidate
from .loop import (
    ConceptLoopResult,
    LadderPoints,
    replay_concept_loop,
    run_concept_loop,
)
from .polyreach import classify_with_polynomial_gate

__all__ = [
    "ConceptCandidate",
    "ConceptLoopResult",
    "ConceptVerdict",
    "LadderPoints",
    "candidate_splits",
    "classify_concept_candidate",
    "classify_with_polynomial_gate",
    "decompose",
    "replay_concept_loop",
    "run_concept_loop",
    "should_decompose",
]
