"""Unit tests for menthol_replay end-to-end reconciliation, five-mode replay, and O(N) scaling."""

from __future__ import annotations

import unittest

from menthol_cryo.menthol_replay import MentholReplayService, generate_synthetic_cryo_readings
from menthol_cryo.oil_chunker import WindowPolicy
from menthol_cryo.tank_journal import RuleVersionError


class TestMentholReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.service = MentholReplayService()
        self.base_ts = 1_700_000_000_000

    def tearDown(self) -> None:
        self.service.journal.close()

    def test_five_mode_equivalence_replay_produces_identical_digests_and_weights(self) -> None:
        readings = generate_synthetic_cryo_readings(count=24, base_ts_ms=self.base_ts, include_sentinels=True)
        win = WindowPolicy(self.base_ts, self.base_ts + 30_000, microbatch_size=4)
        report = self.service.run_five_mode_equivalence(readings, win)
        self.assertTrue(report.all_digests_identical)
        self.assertTrue(report.all_weights_identical)
        self.assertEqual(report.max_gradient_abs_diff, 0.0)
        self.assertEqual(report.max_weight_abs_diff, 0.0)
        self.assertTrue(report.version_swap_rejected_stale)

    def test_process_batch_reconciles_yield_and_excludes_frost_sentinels(self) -> None:
        readings = generate_synthetic_cryo_readings(
            count=18, tank_code="CRYO-T05", base_ts_ms=self.base_ts, include_sentinels=True
        )
        win = WindowPolicy(self.base_ts, self.base_ts + 25_000, microbatch_size=5, pad_to_capacity=True)
        summary = self.service.process_batch("CRYO-T05", "CARD-R01", readings, win)
        self.assertEqual(summary.verdict_status, "accepted")
        self.assertTrue(summary.step_applied)
        self.assertEqual(summary.checkpoint_revision, 1)
        self.assertEqual(summary.reconcile_digest.excluded_frost_sentinels, 1)
        self.assertGreater(summary.reconcile_digest.excluded_empty_tubes, 0)
        self.assertTrue(summary.reconcile_digest.conserved)

    def test_process_batch_quarantines_mixed_crystal_shard_end_to_end(self) -> None:
        readings = generate_synthetic_cryo_readings(
            count=24, tank_code="CRYO-T06", base_ts_ms=self.base_ts, include_mixed_shard=True
        )
        win = WindowPolicy(self.base_ts, self.base_ts + 30_000, microbatch_size=6)
        summary = self.service.process_batch("CRYO-T06", "CARD-MIX01", readings, win)
        self.assertEqual(summary.verdict_status, "accepted_with_quarantine")
        self.assertEqual(summary.quarantine_count, 1)
        self.assertTrue(summary.reconcile_digest.conserved)

    def test_duplicate_batch_card_is_idempotent_without_double_stepping(self) -> None:
        readings = generate_synthetic_cryo_readings(count=12, tank_code="CRYO-T07", base_ts_ms=self.base_ts)
        win = WindowPolicy(self.base_ts, self.base_ts + 20_000, microbatch_size=4)
        first = self.service.process_batch("CRYO-T07", "CARD-IDEMP", readings, win)
        second = self.service.process_batch("CRYO-T07", "CARD-IDEMP", readings, win)
        self.assertTrue(first.step_applied)
        self.assertFalse(second.step_applied)
        self.assertEqual(first.checkpoint_revision, second.checkpoint_revision)
        self.assertEqual(first.updated_weights, second.updated_weights)

    def test_process_batch_rejects_mismatched_rule_version(self) -> None:
        readings = generate_synthetic_cryo_readings(count=6, tank_code="CRYO-T08", base_ts_ms=self.base_ts)
        win = WindowPolicy(self.base_ts, self.base_ts + 10_000, microbatch_size=3)
        with self.assertRaises(RuleVersionError):
            self.service.process_batch("CRYO-T08", "CARD-BADVER", readings, win, rule_version="cryo-rule-v99")

    def test_scaling_benchmark_verifies_linear_throughput_and_bounded_memory(self) -> None:
        bench = self.service.run_scaling_benchmark(items=400, batch_size=32)
        self.assertEqual(bench.items, 400)
        self.assertGreater(bench.items_per_sec, 100.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertTrue(bench.linear_verified)


if __name__ == "__main__":
    unittest.main()
