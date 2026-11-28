"""Unit tests for the sampler consistency validator.

All tests use synthetic events only; no real dataset is involved.
Run with: python -m unittest
"""

import unittest

from sampler_validator import (
    BackfillEvent,
    RankFailedEvent,
    RankRestartEvent,
    SampleEvent,
    SamplerConsistencyValidator,
    WorldSizeChangeEvent,
    derive_seed,
)


def emit_expected_epoch(validator, epoch, ranks=None, skip=None, start_seq=0):
    """Feed the validator the canonical sample stream for an epoch."""
    world_size = validator.world_size_at(epoch)
    if ranks is None:
        ranks = range(world_size)
    for rank in ranks:
        sequence = validator.expected_sequence(rank, epoch)
        for seq, index in enumerate(sequence):
            if skip is not None and (rank, seq) in skip:
                continue
            validator.record(
                SampleEvent(rank=rank, epoch=epoch, index=index, seq=start_seq + seq)
            )


class CleanEpochTest(unittest.TestCase):
    def test_full_coverage_no_duplicates(self):
        validator = SamplerConsistencyValidator(
            dataset_size=100, world_size=4, base_seed=7
        )
        emit_expected_epoch(validator, epoch=0)
        report = validator.coverage(0)
        self.assertEqual(report.missing, [])
        self.assertEqual(report.duplicates, {})
        self.assertEqual(report.covered, 100)
        self.assertEqual(report.sampled_total, 100)
        self.assertEqual(report.divergences, [])

    def test_seed_derivation_is_stable(self):
        self.assertEqual(derive_seed(1, 2, 3), derive_seed(1, 2, 3))
        self.assertNotEqual(derive_seed(1, 2, 3), derive_seed(1, 2, 4))
        self.assertNotEqual(derive_seed(1, 2, 3), derive_seed(1, 3, 3))


class RankRestartTest(unittest.TestCase):
    def test_restart_with_changed_seed_causes_gaps_and_duplicates(self):
        validator = SamplerConsistencyValidator(
            dataset_size=60, world_size=3, base_seed=11
        )
        # Rank 1 emits half its shard, then "crashes".
        crashed_rank = 1
        sequence = validator.expected_sequence(crashed_rank, epoch=0)
        halfway = len(sequence) // 2
        for rank in (0, 2):
            for seq, index in enumerate(validator.expected_sequence(rank, 0)):
                validator.record(SampleEvent(rank=rank, epoch=0, index=index, seq=seq))
        for seq, index in enumerate(sequence[:halfway]):
            validator.record(
                SampleEvent(rank=crashed_rank, epoch=0, index=index, seq=seq)
            )
        validator.record(RankFailedEvent(rank=crashed_rank, epoch=0, step=halfway))

        # Restart derives the seed differently (epoch component lost), so
        # the replayed stream differs from the canonical one.
        restarted_seed = derive_seed(11, 0, crashed_rank, shard=99)
        validator.record(
            RankRestartEvent(
                rank=crashed_rank, epoch=0, step=halfway, new_seed=restarted_seed
            )
        )
        # The restarted iterator replays from the start of its (different)
        # stream but only has step budget for the rest of the epoch.
        replayed = validator.expected_sequence(
            crashed_rank, 0, seed=restarted_seed
        )[: len(sequence) - halfway]
        for offset, index in enumerate(replayed):
            validator.record(
                SampleEvent(
                    rank=crashed_rank, epoch=0, index=index, seq=halfway + offset
                )
            )

        report = validator.coverage(0)
        # The canonical tail that was never emitted is missing...
        emitted = set(sequence[:halfway]) | set(replayed)
        expected_missing = sorted(set(sequence) - emitted)
        self.assertEqual(report.missing, expected_missing)
        self.assertTrue(report.missing, "restart should leave missing samples")
        # ...and indices sampled both before and after the restart repeat.
        expected_dupes = sorted(set(sequence[:halfway]) & set(replayed))
        self.assertEqual(sorted(report.duplicates), expected_dupes)
        self.assertTrue(report.duplicates, "restart should create duplicates")
        # Divergence is flagged exactly at the restart position.
        self.assertEqual(len(report.divergences), 1)
        divergence = report.divergences[0]
        self.assertEqual(divergence.rank, crashed_rank)
        self.assertEqual(divergence.position, halfway)

        # Recovery plan backfills exactly the missing indices on live ranks.
        plan = validator.recovery_plan(0)
        self.assertEqual(plan.alive_ranks, [0, 1, 2])  # restarted rank is alive
        backfilled = sorted(
            index for task in plan.backfill_tasks for index in task.indices
        )
        self.assertEqual(backfilled, expected_missing)
        self.assertEqual(plan.duplicate_indices, expected_dupes)
        self.assertEqual(plan.restart_recommended, [crashed_rank])

    def test_failed_rank_stays_dead_until_restart(self):
        validator = SamplerConsistencyValidator(
            dataset_size=30, world_size=3, base_seed=5
        )
        validator.record(RankFailedEvent(rank=2, epoch=0, step=3))
        self.assertEqual(validator.alive_ranks(0), [0, 1])
        validator.record(RankRestartEvent(rank=2, epoch=1, step=0))
        self.assertEqual(validator.alive_ranks(1), [0, 1, 2])

    def test_backfill_event_closes_coverage_gap(self):
        validator = SamplerConsistencyValidator(
            dataset_size=40, world_size=2, base_seed=3
        )
        skip = {(0, 0), (1, 2)}
        emit_expected_epoch(validator, epoch=0, skip=skip)
        report = validator.coverage(0)
        missing_before = list(report.missing)
        self.assertEqual(len(missing_before), 2)

        validator.record(
            BackfillEvent(rank=1, epoch=0, indices=missing_before)
        )
        report = validator.coverage(0)
        self.assertEqual(report.missing, [])
        self.assertEqual(report.duplicates, {})


class WorldSizeChangeTest(unittest.TestCase):
    def test_world_size_change_reshards_later_epochs(self):
        validator = SamplerConsistencyValidator(
            dataset_size=80, world_size=2, base_seed=9
        )
        emit_expected_epoch(validator, epoch=0)
        self.assertEqual(validator.coverage(0).missing, [])

        # Elastic scale-out from epoch 1 onward.
        validator.record(WorldSizeChangeEvent(epoch=1, new_world_size=4))
        self.assertEqual(validator.world_size_at(0), 2)
        self.assertEqual(validator.world_size_at(1), 4)

        emit_expected_epoch(validator, epoch=1)
        report = validator.coverage(1)
        self.assertEqual(report.missing, [])
        self.assertEqual(report.duplicates, {})
        self.assertEqual(report.world_size, 4)

    def test_shrink_leaves_orphan_rank_without_breaking_coverage(self):
        validator = SamplerConsistencyValidator(
            dataset_size=60, world_size=4, base_seed=13
        )
        validator.record(WorldSizeChangeEvent(epoch=1, new_world_size=2))
        emit_expected_epoch(validator, epoch=1)
        report = validator.coverage(1)
        self.assertEqual(report.missing, [])
        self.assertEqual(sorted(report.per_rank_counts), [0, 1])


class EpochSwitchTest(unittest.TestCase):
    def test_epochs_are_tracked_independently(self):
        validator = SamplerConsistencyValidator(
            dataset_size=50, world_size=2, base_seed=21
        )
        # Epoch 0 has a gap; epoch 1 is clean. The gap must not leak.
        emit_expected_epoch(validator, epoch=0, skip={(0, 0)})
        emit_expected_epoch(validator, epoch=1)

        epoch0 = validator.coverage(0)
        epoch1 = validator.coverage(1)
        self.assertEqual(len(epoch0.missing), 1)
        self.assertEqual(epoch1.missing, [])
        self.assertEqual(epoch1.duplicates, {})

    def test_sequences_differ_across_epochs(self):
        validator = SamplerConsistencyValidator(
            dataset_size=50, world_size=2, base_seed=21
        )
        seq0 = validator.expected_sequence(0, epoch=0)
        seq1 = validator.expected_sequence(0, epoch=1)
        self.assertEqual(sorted(seq0), sorted(seq1))  # same shard
        self.assertNotEqual(seq0, seq1)  # different order


class CheckpointRestoreTest(unittest.TestCase):
    def test_restore_preserves_coverage_state(self):
        validator = SamplerConsistencyValidator(
            dataset_size=70, world_size=3, base_seed=17
        )
        emit_expected_epoch(validator, epoch=0, skip={(2, 0), (2, 1)})
        validator.record(RankFailedEvent(rank=2, epoch=0, step=5))

        restored = SamplerConsistencyValidator.restore_json(
            validator.checkpoint_json()
        )
        before = validator.coverage(0)
        after = restored.coverage(0)
        self.assertEqual(before.missing, after.missing)
        self.assertEqual(before.duplicates, after.duplicates)
        self.assertEqual(restored.alive_ranks(0), [0, 1])

    def test_restore_with_new_world_size_replans_recovery(self):
        validator = SamplerConsistencyValidator(
            dataset_size=90, world_size=3, base_seed=23
        )
        # Rank 2 dies before emitting anything in epoch 0.
        emit_expected_epoch(validator, epoch=0, ranks=[0, 1])
        validator.record(RankFailedEvent(rank=2, epoch=0, step=0))
        missing = validator.coverage(0).missing
        self.assertEqual(missing, sorted(validator.shard_indices(2, 0)))

        # Elastic recovery: restore with 2 ranks from epoch 1.
        restored = SamplerConsistencyValidator.restore(
            validator.checkpoint(), new_world_size=2, restore_epoch=1
        )
        self.assertEqual(restored.world_size_at(0), 3)
        self.assertEqual(restored.world_size_at(1), 2)
        self.assertEqual(restored.alive_ranks(1), [0, 1])

        # Recovery plan for the damaged epoch only targets live ranks.
        plan = restored.recovery_plan(0)
        self.assertEqual(plan.alive_ranks, [0, 1])
        backfilled = sorted(
            index for task in plan.backfill_tasks for index in task.indices
        )
        self.assertEqual(backfilled, missing)
        self.assertTrue(all(task.rank in (0, 1) for task in plan.backfill_tasks))

        # The restored validator keeps working for the new epoch.
        emit_expected_epoch(restored, epoch=1)
        self.assertEqual(restored.coverage(1).missing, [])


class ValidationTest(unittest.TestCase):
    def test_out_of_range_sample_rejected(self):
        validator = SamplerConsistencyValidator(
            dataset_size=10, world_size=2, base_seed=1
        )
        with self.assertRaises(ValueError):
            validator.record(SampleEvent(rank=0, epoch=0, index=10))

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            SamplerConsistencyValidator(dataset_size=0, world_size=2, base_seed=1)
        with self.assertRaises(ValueError):
            SamplerConsistencyValidator(dataset_size=10, world_size=0, base_seed=1)


if __name__ == "__main__":
    unittest.main()
