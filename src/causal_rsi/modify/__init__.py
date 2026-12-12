"""M1 默认关闭的变量修改原语；rule 信任根保持只读。"""

from .detect import DetectionGap, detect
from .evidence import Evidence
from .experience import ProposalExperience, experience_proposer
from .projection import variable_projection
from .propose import CandidatePatch, propose
from .loop import ModificationTrace, self_modify_once
from .replay import replay_modification
from .initiation import InitiationTrace, replay_initiation, run_initiation
from .selection import rank_gaps, select_gap
from .validate import GateResult, ValidationConfig, ValidationReport, validate

__all__ = [
    "CandidatePatch",
    "DetectionGap",
    "Evidence",
    "GateResult",
    "InitiationTrace",
    "ModificationTrace",
    "ProposalExperience",
    "ValidationConfig",
    "ValidationReport",
    "detect",
    "experience_proposer",
    "propose",
    "rank_gaps",
    "replay_initiation",
    "replay_modification",
    "run_initiation",
    "select_gap",
    "self_modify_once",
    "validate",
    "variable_projection",
]
