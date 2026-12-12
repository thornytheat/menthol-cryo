"""Unit tests for purity_arbiter drift gate, mixed-crystal shard quarantine, retraction, and rollback."""

from __future__ import annotations

import unittest

from menthol_cryo.chiral_scaler import ChiralScalerService
from menthol_cryo.coolant_accum import CoolantAccumService
from menthol_cryo.crystal_fold import CrystalFoldService
from menthol_cryo.oil_chunker import BathProbeReading, OilChunkerService, WindowPolicy
from menthol_cryo.purity_arbiter import DriftPolicy, PurityArbiterService
from menthol_cryo.tank_journal import ProcessRuleVersion, RuleVersionError, TankJournalService


def _build_sharded_readings(mixed_shard: bool = False, yield_offset: float = 0.0) -> list[BathProbeReading]:
    base_ts = 1_700_000_000_000
    items: list[BathProbeReading] = []
    for i in range(18):
        sid = f"shard-{i % 3}"
        y = 120.0 + (i % 3) * 1.2 + yield_offset
        if mixed_shard and sid == "shard-2":
            y = 310.0
        items.append(
            BathProbeReading(
                "CRYO-T01", "GROWTH", i + 1, base_ts + i * 1000,
                -19.0 - (i % 4) * 0.6, -42.0 - (i % 3) * 0.7,
                38.0 + i * 1.1, 9.0 + (i % 4) * 0.5, y, True, sid,
            )
        )
    return items


class TestPurityArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.journal = TankJournalService(":memory:")
        self.chunker = OilChunkerService()
        self.scaler = ChiralScalerService()
        self.folder = CrystalFoldService()
        self.accum = CoolantAccumService(self.journal, self.folder)
        self.arbiter = PurityArbiterService(self.journal, self.accum, DriftPolicy(baseline_yield_kg=120.0, max_yield_drift_ratio=0.25))
        self.base_ts = 1_700_000_000_000

    def tearDown(self) -> None:
        self.journal.close()

    def _fold_all(self, readings: list[BathProbeReading]):
        rule = self.journal.active_rule_version()
        win = WindowPolicy(self.base_ts, self.base_ts + 30_000, microbatch_size=6)
        rep = self.chunker.build_microbatches(readings, win)
        _, scaled = self.scaler.scale_sequence(rep.slices, rule)
        w = self.accum.get_state("CRYO-T01").weights
        return self.folder.fold_microbatch_sequence(scaled, w), self.folder.fold_by_shard(scaled, w)

    def test_clean_batch_passes_purity_gate(self) -> None:
        folded, shards = self._fold_all(_build_sharded_readings(mixed_shard=False))
        verdict = self.arbiter.evaluate_and_commit_batch("CRYO-T01", "CARD-CLEAN", folded, shards, timestamp_ms=1000)
        self.assertEqual(verdict.status, "accepted")
        self.assertEqual(verdict.quarantined_shards, ())
        self.assertEqual(len(verdict.quarantine_tickets), 0)
        self.assertLess(verdict.drift_ratio, 0.05)

    def test_mixed_crystal_outlier_shard_is_downweighted_and_quarantined(self) -> None:
        folded, shards = self._fold_all(_build_sharded_readings(mixed_shard=True))
        verdict = self.arbiter.evaluate_and_commit_batch("CRYO-T01", "CARD-MIX", folded, shards, timestamp_ms=2000)
        self.assertEqual(verdict.quarantined_shards, ("shard-2",))
        self.assertEqual(verdict.status, "accepted_with_quarantine")
        self.assertLess(verdict.adjusted_gradient.mean_yield_kg, folded.mean_yield_kg)
        self.assertEqual(len(self.journal.list_quarantines("CRYO-T01")), 1)

    def test_high_inter_batch_yield_drift_triggers_full_batch_quarantine(self) -> None:
        folded, shards = self._fold_all(_build_sharded_readings(mixed_shard=False, yield_offset=95.0))
        verdict = self.arbiter.evaluate_and_commit_batch("CRYO-T01", "CARD-DRIFT", folded, shards, timestamp_ms=3000)
        self.assertEqual(verdict.status, "quarantined_drift")
        self.assertGreater(verdict.drift_ratio, 0.25)
        self.assertEqual(len(verdict.quarantine_tickets), 1)
        self.assertEqual(verdict.quarantine_tickets[0].shard_id, "ALL")

    def test_late_optical_reassay_retraction_adjusts_yield_idempotently(self) -> None:
        folded, shards = self._fold_all(_build_sharded_readings())
        verdict = self.arbiter.evaluate_and_commit_batch("CRYO-T01", "CARD-RET", folded, shards, timestamp_ms=4000)
        step = self.accum.accumulate_packet("CRYO-T01", verdict.adjusted_gradient, commit_now=True, timestamp_ms=4001)

        out1 = self.arbiter.retract_late_assay(
            retraction_id="RET-001",
            tank_code="CRYO-T01",
            batch_card="CARD-RET",
            probe_key="CRYO-T01|GROWTH|3|1700000002000",
            original_yield_kg=121.2,
            reassayed_yield_kg=114.7,
            timestamp_ms=4500,
        )
        self.assertFalse(out1.already_applied)
        self.assertAlmostEqual(out1.delta_yield_kg, -6.5, places=6)
        self.assertAlmostEqual(out1.recalibrated_yield_kg, step.cumulative_yield_kg - 6.5, places=6)

        out2 = self.arbiter.retract_late_assay(
            retraction_id="RET-001",
            tank_code="CRYO-T01",
            batch_card="CARD-RET",
            probe_key="CRYO-T01|GROWTH|3|1700000002000",
            original_yield_kg=121.2,
            reassayed_yield_kg=114.7,
            timestamp_ms=4600,
        )
        self.assertTrue(out2.already_applied)
        self.assertEqual(out2.checkpoint_revision, out1.checkpoint_revision)

    def test_rollback_process_rule_resets_accumulators_and_rejects_stale_batch(self) -> None:
        v2 = ProcessRuleVersion(version_id="cryo-rule-v2", created_at_ms=5000)
        self.journal.register_rule_version(v2, activate=True)
        folded_v2, shards_v2 = self._fold_all(_build_sharded_readings())
        self.accum.accumulate_packet("CRYO-T01", folded_v2, commit_now=True, timestamp_ms=5100)

        rb = self.arbiter.rollback_process_rule("cryo-rule-v1", reason="optical_drift_incident")
        self.assertEqual(rb.rolled_back_version, "cryo-rule-v2")
        self.assertEqual(rb.active_version, "cryo-rule-v1")
        self.assertIn("CRYO-T01", rb.reset_tanks)
        self.assertEqual(self.accum.get_state("CRYO-T01").rule_version, "cryo-rule-v1")

        with self.assertRaises(RuleVersionError):
            self.arbiter.evaluate_and_commit_batch("CRYO-T01", "CARD-STALE-V2", folded_v2, shards_v2)

    def test_duplicate_batch_card_commit_marks_already_committed(self) -> None:
        folded, shards = self._fold_all(_build_sharded_readings())
        v1 = self.arbiter.evaluate_and_commit_batch("CRYO-T01", "CARD-DUP", folded, shards, timestamp_ms=6000)
        v2 = self.arbiter.evaluate_and_commit_batch("CRYO-T01", "CARD-DUP", folded, shards, timestamp_ms=6100)
        self.assertFalse(v1.already_committed)
        self.assertTrue(v2.already_committed)


if __name__ == "__main__":
    unittest.main()
