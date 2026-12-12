"""Public service facade for the crystallization tank journal and rule version store."""

from __future__ import annotations

import time

from .contracts import (
    BatchCommitReceipt,
    ProcessRuleVersion,
    QuarantineTicket,
    RetractionRecord,
    RuleVersionError,
    TankCheckpoint,
)
from .journal_db import TankJournalDB


class TankJournalService:
    """Manages versioned crystallization rules, idempotent batch commits, and CAS checkpoints."""

    def __init__(self, db_path: str = ":memory:", bootstrap_default_rule: bool = True) -> None:
        self._db = TankJournalDB(db_path=db_path)
        if bootstrap_default_rule:
            self.register_rule_version(
                ProcessRuleVersion(version_id="cryo-rule-v1", status="active", created_at_ms=int(time.time() * 1000)),
                activate=True,
            )

    @property
    def journal_mode(self) -> str:
        return self._db.journal_mode

    def close(self) -> None:
        self._db.close()

    def register_rule_version(self, rule: ProcessRuleVersion, activate: bool = True) -> ProcessRuleVersion:
        return self._db.upsert_rule_version(rule, activate=activate)

    def get_rule_version(self, version_id: str) -> ProcessRuleVersion:
        return self._db.get_rule_version(version_id)

    def active_rule_version(self) -> ProcessRuleVersion:
        return self._db.get_active_rule_version()

    def assert_rule_active(self, version_id: str) -> ProcessRuleVersion:
        active = self._db.get_active_rule_version()
        if active.version_id != version_id:
            raise RuleVersionError(f"Rule version {version_id} is not active (active={active.version_id}).")
        return active

    def rollback_rule_version(self, target_version_id: str) -> tuple[ProcessRuleVersion, str]:
        return self._db.rollback_rule_version(target_version_id)

    def get_batch_commit(self, tank_code: str, batch_card: str) -> BatchCommitReceipt | None:
        return self._db.get_batch_commit(tank_code, batch_card)

    def record_batch_commit(self, receipt: BatchCommitReceipt) -> BatchCommitReceipt:
        self.assert_rule_active(receipt.rule_version)
        return self._db.commit_batch_idempotent(receipt)

    def save_checkpoint(self, checkpoint: TankCheckpoint, expected_revision: int) -> TankCheckpoint:
        self.assert_rule_active(checkpoint.rule_version)
        return self._db.save_checkpoint_cas(checkpoint, expected_revision=expected_revision)

    def load_checkpoint(self, tank_code: str) -> TankCheckpoint | None:
        return self._db.load_checkpoint(tank_code)

    def list_checkpoints(self) -> list[TankCheckpoint]:
        return self._db.list_checkpoints()

    def record_quarantine(self, ticket: QuarantineTicket) -> QuarantineTicket:
        return self._db.insert_quarantine(ticket)

    def list_quarantines(self, tank_code: str | None = None) -> list[QuarantineTicket]:
        return self._db.list_quarantines(tank_code=tank_code)

    def record_retraction(self, record: RetractionRecord) -> tuple[RetractionRecord, bool]:
        return self._db.insert_retraction(record)

    def list_retractions(self, tank_code: str | None = None) -> list[RetractionRecord]:
        return self._db.list_retractions(tank_code=tank_code)
