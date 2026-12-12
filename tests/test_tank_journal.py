"""Unit tests for tank_journal SQLite WAL ledger, rule versions, and CAS checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from menthol_cryo.tank_journal import (
    BatchCommitReceipt,
    ConcurrencyConflictError,
    DuplicateBatchError,
    ProcessRuleVersion,
    QuarantineTicket,
    RetractionRecord,
    RuleVersionError,
    TankCheckpoint,
    TankJournalService,
)


class TestTankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.journal = TankJournalService(db_path=":memory:")

    def tearDown(self) -> None:
        self.journal.close()

    def test_wal_mode_enabled_on_file_backed_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "cryo_ledger.db")
            svc = TankJournalService(db_path=db_file)
            try:
                self.assertEqual(svc.journal_mode, "wal")
                self.assertEqual(svc.active_rule_version().version_id, "cryo-rule-v1")
            finally:
                svc.close()

    def test_idempotent_batch_commit_and_conflicting_digest_rejection(self) -> None:
        receipt = BatchCommitReceipt(
            tank_code="CRYO-T01",
            batch_card="CARD-001",
            rule_version="cryo-rule-v1",
            sample_count=12,
            digest_sha256="abc123",
            verdict_status="accepted",
            committed_at_ms=1_700_000_100_000,
        )
        first = self.journal.record_batch_commit(receipt)
        self.assertFalse(first.already_committed)

        dup_same = self.journal.record_batch_commit(receipt)
        self.assertTrue(dup_same.already_committed)
        self.assertEqual(dup_same.digest_sha256, "abc123")

        conflicting = BatchCommitReceipt(
            tank_code="CRYO-T01",
            batch_card="CARD-001",
            rule_version="cryo-rule-v1",
            sample_count=12,
            digest_sha256="different-digest",
            verdict_status="accepted",
            committed_at_ms=1_700_000_200_000,
        )
        with self.assertRaises(DuplicateBatchError):
            self.journal.record_batch_commit(conflicting)

    def test_optimistic_lock_checkpoint_cas_conflict(self) -> None:
        ckpt1 = TankCheckpoint(
            tank_code="CRYO-T02",
            rule_version="cryo-rule-v1",
            revision=0,
            weights=(0.8, -0.4, 0.3, 0.5),
            step_index=1,
            cumulative_yield_kg=120.5,
            digest_sha256="dig-1",
            updated_at_ms=1_700_000_100_000,
        )
        saved1 = self.journal.save_checkpoint(ckpt1, expected_revision=0)
        self.assertEqual(saved1.revision, 1)

        with self.assertRaises(ConcurrencyConflictError):
            self.journal.save_checkpoint(ckpt1, expected_revision=0)

        ckpt2 = TankCheckpoint(
            tank_code="CRYO-T02",
            rule_version="cryo-rule-v1",
            revision=1,
            weights=(0.75, -0.35, 0.25, 0.45),
            step_index=2,
            cumulative_yield_kg=241.0,
            digest_sha256="dig-2",
            updated_at_ms=1_700_000_200_000,
        )
        saved2 = self.journal.save_checkpoint(ckpt2, expected_revision=1)
        self.assertEqual(saved2.revision, 2)
        self.assertEqual(self.journal.load_checkpoint("CRYO-T02").step_index, 2)

    def test_rule_version_activation_and_rollback_status(self) -> None:
        v2 = ProcessRuleVersion(version_id="cryo-rule-v2", max_yield_drift_ratio=0.18, created_at_ms=2000)
        self.journal.register_rule_version(v2, activate=True)
        self.assertEqual(self.journal.active_rule_version().version_id, "cryo-rule-v2")
        self.assertEqual(self.journal.get_rule_version("cryo-rule-v1").status, "retired")

        activated, prev_id = self.journal.rollback_rule_version("cryo-rule-v1")
        self.assertEqual(activated.version_id, "cryo-rule-v1")
        self.assertEqual(prev_id, "cryo-rule-v2")
        self.assertEqual(self.journal.get_rule_version("cryo-rule-v2").status, "rolled_back")

    def test_inactive_rule_version_cannot_commit_batch_or_checkpoint(self) -> None:
        self.journal.register_rule_version(ProcessRuleVersion(version_id="cryo-rule-v2", created_at_ms=3000), activate=True)
        stale_receipt = BatchCommitReceipt("CRYO-T01", "CARD-OLD", "cryo-rule-v1", 5, "d1", "accepted", 1000)
        with self.assertRaises(RuleVersionError):
            self.journal.record_batch_commit(stale_receipt)

        stale_ckpt = TankCheckpoint("CRYO-T01", "cryo-rule-v1", 0, (0.1, 0.2, 0.3, 0.4), 1, 50.0, "d1", 1000)
        with self.assertRaises(RuleVersionError):
            self.journal.save_checkpoint(stale_ckpt, expected_revision=0)

    def test_quarantine_tickets_and_idempotent_retraction_ledger(self) -> None:
        ticket = QuarantineTicket(
            "q-1", "CRYO-T03", "CARD-Q1", "shard-2", "cryo-rule-v1", 4.1, 0.1, "mixed_crystal", 1000
        )
        self.journal.record_quarantine(ticket)
        self.assertEqual(len(self.journal.list_quarantines("CRYO-T03")), 1)

        rec = RetractionRecord("ret-1", "CRYO-T03", "CARD-Q1", "CRYO-T03|GROWTH|2|1000", -4.5, 2000, {"lab": "qa"})
        _, existed1 = self.journal.record_retraction(rec)
        _, existed2 = self.journal.record_retraction(rec)
        self.assertFalse(existed1)
        self.assertTrue(existed2)
        self.assertEqual(len(self.journal.list_retractions("CRYO-T03")), 1)


if __name__ == "__main__":
    unittest.main()
