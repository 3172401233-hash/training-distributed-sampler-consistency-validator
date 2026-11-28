"""Event types fed into the sampler consistency validator.

Events are synthetic inputs describing what a (simulated) training job
did. No real dataset is ever opened; a "sample" is just an integer index
into a logical dataset of ``dataset_size`` items.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class SampleEvent:
    """One sampled index emitted by a rank during an epoch."""

    rank: int
    epoch: int
    index: int
    shard: int = 0
    seq: int = 0  # position of the sample within the rank's epoch stream


@dataclass(frozen=True)
class RankFailedEvent:
    """A rank died; samples it already emitted stay recorded."""

    rank: int
    epoch: int
    step: int = 0


@dataclass(frozen=True)
class RankRestartEvent:
    """A rank restarted.

    ``new_seed`` models the restarted process deriving its seed
    differently (e.g. losing the epoch component). When ``None`` the
    validator assumes the canonical derivation still applies and any
    post-restart samples are checked against the original sequence.
    """

    rank: int
    epoch: int
    step: int = 0
    new_seed: Optional[int] = None


@dataclass(frozen=True)
class WorldSizeChangeEvent:
    """Elastic training changed the world size starting at ``epoch``."""

    epoch: int
    new_world_size: int


@dataclass(frozen=True)
class BackfillEvent:
    """Supplementary sampling used to patch coverage gaps."""

    rank: int
    epoch: int
    indices: List[int] = field(default_factory=list)
    shard: int = 0


@dataclass(frozen=True)
class CheckpointRestoredEvent:
    """State was restored from a checkpoint, possibly with a new size."""

    epoch: int
    world_size: Optional[int] = None
