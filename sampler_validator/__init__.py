"""Distributed sampler consistency validator.

Recomputes the deterministic per-rank sample sequence implied by a
seed-derivation policy and compares it with recorded sampling events to
report global sample coverage, duplicates, and a recovery plan.

This package never reads a real dataset; all inputs are synthetic events.
"""

from .events import (
    BackfillEvent,
    CheckpointRestoredEvent,
    RankFailedEvent,
    RankRestartEvent,
    SampleEvent,
    WorldSizeChangeEvent,
)
from .validator import (
    BackfillTask,
    EpochCoverage,
    RankDivergence,
    RecoveryPlan,
    SamplerConsistencyValidator,
    derive_seed,
)

__all__ = [
    "BackfillEvent",
    "BackfillTask",
    "CheckpointRestoredEvent",
    "EpochCoverage",
    "RankDivergence",
    "RankFailedEvent",
    "RankRestartEvent",
    "RecoveryPlan",
    "SampleEvent",
    "SamplerConsistencyValidator",
    "WorldSizeChangeEvent",
    "derive_seed",
]

__version__ = "0.1.0"
