"""Core consistency-checking logic for distributed sampling.

The validator models the deterministic sampler each rank *should* run:
the dataset is sharded strided across the current world size, and each
rank shuffles its shard with a seed derived from
``(base_seed, epoch, rank, shard)``. Recorded events are then checked
against that model to compute global coverage, duplicates, divergence
points, and a backfill recovery plan.
"""

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set

from .events import (
    BackfillEvent,
    CheckpointRestoredEvent,
    RankFailedEvent,
    RankRestartEvent,
    SampleEvent,
    WorldSizeChangeEvent,
)


def derive_seed(base_seed, epoch, rank, shard=0):
    # type: (int, int, int, int) -> int
    """Deterministically derive a per-rank/epoch/shard seed.

    Uses SHA-256 instead of the builtin ``hash`` so the result is stable
    across processes and platforms (``hash`` is salted for strings).
    """
    material = "{}:{}:{}:{}".format(base_seed, epoch, rank, shard).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


@dataclass
class RankDivergence:
    """First position where a rank's actual stream left the expected one."""

    rank: int
    epoch: int
    position: int
    expected_index: Optional[int]
    actual_index: Optional[int]


@dataclass
class EpochCoverage:
    epoch: int
    world_size: int
    expected_total: int
    sampled_total: int
    missing: List[int]
    duplicates: Dict[int, int]  # index -> number of *extra* occurrences
    per_rank_counts: Dict[int, int]
    divergences: List[RankDivergence] = field(default_factory=list)

    @property
    def covered(self):
        # type: () -> int
        return self.expected_total - len(self.missing)


@dataclass
class BackfillTask:
    rank: int
    epoch: int
    indices: List[int]


@dataclass
class RecoveryPlan:
    epoch: int
    alive_ranks: List[int]
    backfill_tasks: List[BackfillTask]
    duplicate_indices: List[int]
    restart_recommended: List[int]  # diverged ranks to restart w/ canonical seed


_EVENT_TYPES = {
    "sample": SampleEvent,
    "rank_failed": RankFailedEvent,
    "rank_restart": RankRestartEvent,
    "world_size_change": WorldSizeChangeEvent,
    "backfill": BackfillEvent,
    "checkpoint_restored": CheckpointRestoredEvent,
}


class SamplerConsistencyValidator:
    """Validates sampling consistency for a simulated distributed job."""

    def __init__(
        self,
        dataset_size,  # type: int
        world_size,  # type: int
        base_seed,  # type: int
        num_shards=1,  # type: int
        seed_derivation=None,  # type: Optional[Callable[[int, int, int, int], int]]
    ):
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        self.dataset_size = dataset_size
        self.base_seed = base_seed
        self.num_shards = num_shards
        self._derive = seed_derivation or derive_seed
        # World-size history: (from_epoch, world_size), sorted by epoch.
        self._world_size_history = [(0, world_size)]  # type: List
        self._samples = defaultdict(list)  # type: Dict[int, List[SampleEvent]]
        self._backfills = defaultdict(list)  # type: Dict[int, List[BackfillEvent]]
        self._failures = []  # type: List[RankFailedEvent]
        self._restarts = []  # type: List[RankRestartEvent]
        self._events = []  # type: List  # ordered log for checkpointing

    # ------------------------------------------------------------------
    # Event intake
    # ------------------------------------------------------------------
    def record(self, event):
        """Record any supported event object."""
        if isinstance(event, SampleEvent):
            self._validate_sample(event)
            self._samples[event.epoch].append(event)
        elif isinstance(event, BackfillEvent):
            self._backfills[event.epoch].append(event)
        elif isinstance(event, RankFailedEvent):
            self._failures.append(event)
        elif isinstance(event, RankRestartEvent):
            self._restarts.append(event)
        elif isinstance(event, WorldSizeChangeEvent):
            self._set_world_size(event.epoch, event.new_world_size)
        elif isinstance(event, CheckpointRestoredEvent):
            if event.world_size is not None:
                self._set_world_size(event.epoch, event.world_size)
        else:
            raise TypeError("unsupported event: {!r}".format(event))
        self._events.append(event)

    def record_all(self, events):
        # type: (Sequence) -> None
        for event in events:
            self.record(event)

    def _validate_sample(self, event):
        # type: (SampleEvent) -> None
        if not 0 <= event.index < self.dataset_size:
            raise ValueError("sample index {} out of range".format(event.index))
        if not 0 <= event.shard < self.num_shards:
            raise ValueError("shard {} out of range".format(event.shard))

    def _set_world_size(self, epoch, world_size):
        # type: (int, int) -> None
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        self._world_size_history = [
            (e, w) for e, w in self._world_size_history if e != epoch
        ]
        self._world_size_history.append((epoch, world_size))
        self._world_size_history.sort()

    # ------------------------------------------------------------------
    # Expected (canonical) sampling model
    # ------------------------------------------------------------------
    def world_size_at(self, epoch):
        # type: (int) -> int
        size = self._world_size_history[0][1]
        for from_epoch, candidate in self._world_size_history:
            if from_epoch <= epoch:
                size = candidate
            else:
                break
        return size

    def shard_indices(self, rank, epoch, shard=0):
        # type: (int, int, int) -> List[int]
        """Strided shard of the dataset owned by ``rank`` at ``epoch``."""
        world_size = self.world_size_at(epoch)
        if rank >= world_size:
            return []
        shard_size = self.dataset_size // self.num_shards
        start = shard * shard_size
        stop = start + shard_size
        return [i for i in range(start, stop) if i % world_size == rank]

    def expected_seed(self, rank, epoch, shard=0):
        # type: (int, int, int) -> int
        return self._derive(self.base_seed, epoch, rank, shard)

    def expected_sequence(self, rank, epoch, shard=0, seed=None):
        # type: (int, int, int, Optional[int]) -> List[int]
        """The shuffled shard a rank should emit, in order."""
        indices = self.shard_indices(rank, epoch, shard)
        rng = random.Random(
            seed if seed is not None else self.expected_seed(rank, epoch, shard)
        )
        rng.shuffle(indices)
        return indices

    def effective_seed(self, rank, epoch, shard=0):
        # type: (int, int, int) -> int
        """Seed a rank actually uses after any restart with ``new_seed``."""
        seed = self.expected_seed(rank, epoch, shard)
        for restart in self._restarts:
            if (
                restart.rank == rank
                and restart.epoch == epoch
                and restart.new_seed is not None
            ):
                seed = restart.new_seed
        return seed

    # ------------------------------------------------------------------
    # Rank liveness
    # ------------------------------------------------------------------
    def alive_ranks(self, epoch):
        # type: (int) -> List[int]
        """Ranks expected to be serving at ``epoch``."""
        world_size = self.world_size_at(epoch)
        dead = set()  # type: Set[int]
        for failure in self._failures:
            if failure.epoch <= epoch:
                dead.add(failure.rank)
        for restart in self._restarts:
            if restart.epoch <= epoch:
                dead.discard(restart.rank)
        return [r for r in range(world_size) if r not in dead]

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    def coverage(self, epoch):
        # type: (int) -> EpochCoverage
        """Global coverage/duplication report for one epoch."""
        counts = Counter()  # type: Counter
        per_rank = Counter()  # type: Counter
        for event in self._samples.get(epoch, []):
            counts[event.index] += 1
            per_rank[event.rank] += 1
        for backfill in self._backfills.get(epoch, []):
            for index in backfill.indices:
                counts[index] += 1
                per_rank[backfill.rank] += 1

        missing = [i for i in range(self.dataset_size) if counts[i] == 0]
        duplicates = {i: c - 1 for i, c in counts.items() if c > 1}
        return EpochCoverage(
            epoch=epoch,
            world_size=self.world_size_at(epoch),
            expected_total=self.dataset_size,
            sampled_total=sum(counts.values()),
            missing=missing,
            duplicates=duplicates,
            per_rank_counts=dict(per_rank),
            divergences=self.divergences(epoch),
        )

    def divergences(self, epoch):
        # type: (int) -> List[RankDivergence]
        """First mismatch per rank against the canonical seed sequence.

        The canonical sequence always uses :meth:`expected_seed`; a rank
        that restarted with a differently derived seed therefore diverges
        exactly at its restart position.
        """
        by_rank = defaultdict(list)  # type: Dict[int, List[SampleEvent]]
        for event in self._samples.get(epoch, []):
            by_rank[event.rank].append(event)

        found = []
        for rank, events in sorted(by_rank.items()):
            events = sorted(events, key=lambda e: e.seq)
            for shard in sorted({e.shard for e in events}):
                shard_events = [e for e in events if e.shard == shard]
                expected = self.expected_sequence(rank, epoch, shard)
                for position, event in enumerate(shard_events):
                    expected_index = (
                        expected[position] if position < len(expected) else None
                    )
                    if event.index != expected_index:
                        found.append(
                            RankDivergence(
                                rank=rank,
                                epoch=epoch,
                                position=position,
                                expected_index=expected_index,
                                actual_index=event.index,
                            )
                        )
                        break
                else:
                    if len(shard_events) > len(expected):
                        found.append(
                            RankDivergence(
                                rank=rank,
                                epoch=epoch,
                                position=len(expected),
                                expected_index=None,
                                actual_index=shard_events[len(expected)].index,
                            )
                        )
        return found

    def recovery_plan(self, epoch):
        # type: (int) -> RecoveryPlan
        """Backfill assignment of missing samples across alive ranks."""
        report = self.coverage(epoch)
        alive = self.alive_ranks(epoch)
        tasks = []
        if alive and report.missing:
            assignments = {r: [] for r in alive}  # type: Dict[int, List[int]]
            for position, index in enumerate(report.missing):
                assignments[alive[position % len(alive)]].append(index)
            tasks = [
                BackfillTask(rank=rank, epoch=epoch, indices=indices)
                for rank, indices in sorted(assignments.items())
                if indices
            ]
        return RecoveryPlan(
            epoch=epoch,
            alive_ranks=alive,
            backfill_tasks=tasks,
            duplicate_indices=sorted(report.duplicates),
            restart_recommended=sorted({d.rank for d in report.divergences}),
        )

    # ------------------------------------------------------------------
    # Checkpoint / restore
    # ------------------------------------------------------------------
    def checkpoint(self):
        # type: () -> dict
        """Serialize full validator state to a JSON-safe dict."""
        return {
            "dataset_size": self.dataset_size,
            "base_seed": self.base_seed,
            "num_shards": self.num_shards,
            "world_size_history": [list(item) for item in self._world_size_history],
            "events": [self._event_to_dict(e) for e in self._events],
        }

    def checkpoint_json(self):
        # type: () -> str
        return json.dumps(self.checkpoint(), sort_keys=True)

    @classmethod
    def restore(cls, state, new_world_size=None, restore_epoch=None):
        # type: (dict, Optional[int], Optional[int]) -> "SamplerConsistencyValidator"
        """Rebuild a validator from :meth:`checkpoint` output.

        ``new_world_size`` models elastic recovery: the restored job
        re-shards from ``restore_epoch`` (default: the epoch of the last
        recorded event, or 0) onward.
        """
        validator = cls(
            dataset_size=state["dataset_size"],
            world_size=state["world_size_history"][0][1],
            base_seed=state["base_seed"],
            num_shards=state["num_shards"],
        )
        validator._world_size_history = [
            (int(e), int(w)) for e, w in state["world_size_history"]
        ]
        for raw in state["events"]:
            validator.record(cls._event_from_dict(raw))
        if new_world_size is not None:
            if restore_epoch is None:
                restore_epoch = max(
                    (getattr(e, "epoch", 0) for e in validator._events), default=0
                )
            validator.record(
                CheckpointRestoredEvent(epoch=restore_epoch, world_size=new_world_size)
            )
        return validator

    @classmethod
    def restore_json(cls, payload, **kwargs):
        # type: (str, ...) -> "SamplerConsistencyValidator"
        return cls.restore(json.loads(payload), **kwargs)

    # ------------------------------------------------------------------
    # Event (de)serialization helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _event_to_dict(event):
        if isinstance(event, SampleEvent):
            kind, data = "sample", vars(event)
        elif isinstance(event, RankFailedEvent):
            kind, data = "rank_failed", vars(event)
        elif isinstance(event, RankRestartEvent):
            kind, data = "rank_restart", vars(event)
        elif isinstance(event, WorldSizeChangeEvent):
            kind, data = "world_size_change", vars(event)
        elif isinstance(event, BackfillEvent):
            kind, data = "backfill", vars(event)
        elif isinstance(event, CheckpointRestoredEvent):
            kind, data = "checkpoint_restored", vars(event)
        else:
            raise TypeError("cannot serialize event: {!r}".format(event))
        return {"kind": kind, "data": dict(data)}

    @staticmethod
    def _event_from_dict(raw):
        kind = raw["kind"]
        if kind not in _EVENT_TYPES:
            raise ValueError("unknown event kind: {!r}".format(kind))
        return _EVENT_TYPES[kind](**raw["data"])
