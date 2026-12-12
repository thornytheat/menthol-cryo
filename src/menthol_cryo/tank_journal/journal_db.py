"""SQLite WAL storage engine for rule versions, batch commits, checkpoints, and quarantines."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .contracts import (
    BatchCommitReceipt,
    ConcurrencyConflictError,
    DuplicateBatchError,
    ProcessRuleVersion,
    QuarantineTicket,
    RetractionRecord,
    RuleVersionError,
    TankCheckpoint,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS process_rule_versions (version_id TEXT PRIMARY KEY, status TEXT NOT NULL, bounds_json TEXT NOT NULL, max_yield_drift_ratio REAL NOT NULL, created_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS batch_commits (tank_code TEXT NOT NULL, batch_card TEXT NOT NULL, rule_version TEXT NOT NULL, sample_count INTEGER NOT NULL, digest_sha256 TEXT NOT NULL, verdict_status TEXT NOT NULL, committed_at_ms INTEGER NOT NULL, PRIMARY KEY (tank_code, batch_card));
CREATE TABLE IF NOT EXISTS tank_checkpoints (tank_code TEXT PRIMARY KEY, rule_version TEXT NOT NULL, revision INTEGER NOT NULL, weights_json TEXT NOT NULL, step_index INTEGER NOT NULL, cumulative_yield_kg REAL NOT NULL, digest_sha256 TEXT NOT NULL, updated_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS quarantine_tickets (ticket_id TEXT PRIMARY KEY, tank_code TEXT NOT NULL, batch_card TEXT NOT NULL, shard_id TEXT NOT NULL, rule_version TEXT NOT NULL, drift_score REAL NOT NULL, weight_factor REAL NOT NULL, reason TEXT NOT NULL, created_at_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS retraction_ledger (retraction_id TEXT PRIMARY KEY, tank_code TEXT NOT NULL, batch_card TEXT NOT NULL, probe_key TEXT NOT NULL, delta_yield_kg REAL NOT NULL, metadata_json TEXT NOT NULL, applied_at_ms INTEGER NOT NULL);
"""


class TankJournalDB:
    """Low-level SQLite WAL store backing crystallization tank checkpoints and rule versions."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.execute("PRAGMA busy_timeout = 3000;")
        with self._conn:
            self._conn.executescript(SCHEMA_SQL)

    @property
    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def close(self) -> None:
        self._conn.close()

    def upsert_rule_version(self, rule: ProcessRuleVersion, activate: bool = True) -> ProcessRuleVersion:
        with self._conn:
            if activate:
                self._conn.execute(
                    "UPDATE process_rule_versions SET status = 'retired' WHERE status = 'active' AND version_id != ?",
                    (rule.version_id,),
                )
            status = "active" if activate else rule.status
            self._conn.execute(
                "INSERT INTO process_rule_versions VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(version_id) DO UPDATE SET status=excluded.status, "
                "bounds_json=excluded.bounds_json, max_yield_drift_ratio=excluded.max_yield_drift_ratio",
                (rule.version_id, status, json.dumps(rule.bounds_dict(), sort_keys=True), rule.max_yield_drift_ratio, rule.created_at_ms),
            )
        return self.get_rule_version(rule.version_id)

    def get_rule_version(self, version_id: str) -> ProcessRuleVersion:
        row = self._conn.execute("SELECT * FROM process_rule_versions WHERE version_id = ?", (version_id,)).fetchone()
        if row is None:
            raise RuleVersionError(f"Unknown process rule version: {version_id}")
        return self._row_to_rule(row)

    def get_active_rule_version(self) -> ProcessRuleVersion:
        row = self._conn.execute("SELECT * FROM process_rule_versions WHERE status = 'active' ORDER BY created_at_ms DESC LIMIT 1").fetchone()
        if row is None:
            raise RuleVersionError("No active process rule version registered.")
        return self._row_to_rule(row)

    def rollback_rule_version(self, target_version_id: str) -> tuple[ProcessRuleVersion, str]:
        current = self.get_active_rule_version()
        target = self.get_rule_version(target_version_id)
        if target.version_id == current.version_id:
            return target, current.version_id
        with self._conn:
            self._conn.execute("UPDATE process_rule_versions SET status = 'rolled_back' WHERE version_id = ?", (current.version_id,))
            self._conn.execute("UPDATE process_rule_versions SET status = 'active' WHERE version_id = ?", (target.version_id,))
        return self.get_rule_version(target.version_id), current.version_id

    def get_batch_commit(self, tank_code: str, batch_card: str) -> BatchCommitReceipt | None:
        row = self._conn.execute("SELECT * FROM batch_commits WHERE tank_code=? AND batch_card=?", (tank_code, batch_card)).fetchone()
        if row is None:
            return None
        return BatchCommitReceipt(
            row["tank_code"], row["batch_card"], row["rule_version"], int(row["sample_count"]),
            row["digest_sha256"], row["verdict_status"], int(row["committed_at_ms"]), True,
        )

    def commit_batch_idempotent(self, receipt: BatchCommitReceipt) -> BatchCommitReceipt:
        existing = self.get_batch_commit(receipt.tank_code, receipt.batch_card)
        if existing is not None:
            if existing.digest_sha256 != receipt.digest_sha256:
                raise DuplicateBatchError(f"Batch card {receipt.batch_card} for {receipt.tank_code} already committed with different digest.")
            return existing
        with self._conn:
            self._conn.execute(
                "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?)",
                (receipt.tank_code, receipt.batch_card, receipt.rule_version, receipt.sample_count,
                 receipt.digest_sha256, receipt.verdict_status, receipt.committed_at_ms),
            )
        return receipt

    def save_checkpoint_cas(self, checkpoint: TankCheckpoint, expected_revision: int) -> TankCheckpoint:
        with self._conn:
            row = self._conn.execute("SELECT revision FROM tank_checkpoints WHERE tank_code = ?", (checkpoint.tank_code,)).fetchone()
            if row is None:
                if expected_revision != 0:
                    raise ConcurrencyConflictError(f"Tank {checkpoint.tank_code} has no checkpoint; expected rev 0, got {expected_revision}.")
                self._conn.execute(
                    "INSERT INTO tank_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (checkpoint.tank_code, checkpoint.rule_version, 1, json.dumps(list(checkpoint.weights)),
                     checkpoint.step_index, checkpoint.cumulative_yield_kg, checkpoint.digest_sha256, checkpoint.updated_at_ms),
                )
            else:
                current_rev = int(row["revision"])
                if current_rev != expected_revision:
                    raise ConcurrencyConflictError(f"Optimistic lock mismatch for {checkpoint.tank_code}: expected {expected_revision}, actual {current_rev}.")
                cur = self._conn.execute(
                    "UPDATE tank_checkpoints SET rule_version=?, revision=?, weights_json=?, step_index=?, "
                    "cumulative_yield_kg=?, digest_sha256=?, updated_at_ms=? WHERE tank_code=? AND revision=?",
                    (checkpoint.rule_version, current_rev + 1, json.dumps(list(checkpoint.weights)),
                     checkpoint.step_index, checkpoint.cumulative_yield_kg, checkpoint.digest_sha256,
                     checkpoint.updated_at_ms, checkpoint.tank_code, expected_revision),
                )
                if cur.rowcount != 1:
                    raise ConcurrencyConflictError(f"Concurrent update detected on {checkpoint.tank_code}.")
        loaded = self.load_checkpoint(checkpoint.tank_code)
        assert loaded is not None
        return loaded

    def load_checkpoint(self, tank_code: str) -> TankCheckpoint | None:
        row = self._conn.execute("SELECT * FROM tank_checkpoints WHERE tank_code = ?", (tank_code,)).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self) -> list[TankCheckpoint]:
        rows = self._conn.execute("SELECT * FROM tank_checkpoints ORDER BY tank_code ASC").fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def insert_quarantine(self, ticket: QuarantineTicket) -> QuarantineTicket:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO quarantine_tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ticket.ticket_id, ticket.tank_code, ticket.batch_card, ticket.shard_id, ticket.rule_version,
                 ticket.drift_score, ticket.weight_factor, ticket.reason, ticket.created_at_ms),
            )
        return ticket

    def list_quarantines(self, tank_code: str | None = None) -> list[QuarantineTicket]:
        sql = "SELECT * FROM quarantine_tickets WHERE tank_code = ? ORDER BY created_at_ms ASC, ticket_id ASC" if tank_code else "SELECT * FROM quarantine_tickets ORDER BY created_at_ms ASC, ticket_id ASC"
        rows = self._conn.execute(sql, (tank_code,) if tank_code else ()).fetchall()
        return [
            QuarantineTicket(r["ticket_id"], r["tank_code"], r["batch_card"], r["shard_id"], r["rule_version"],
                             float(r["drift_score"]), float(r["weight_factor"]), r["reason"], int(r["created_at_ms"]))
            for r in rows
        ]

    def insert_retraction(self, record: RetractionRecord) -> tuple[RetractionRecord, bool]:
        existing = self._conn.execute("SELECT * FROM retraction_ledger WHERE retraction_id = ?", (record.retraction_id,)).fetchone()
        if existing is not None:
            return (
                RetractionRecord(existing["retraction_id"], existing["tank_code"], existing["batch_card"],
                                 existing["probe_key"], float(existing["delta_yield_kg"]),
                                 int(existing["applied_at_ms"]), json.loads(existing["metadata_json"])),
                True,
            )
        with self._conn:
            self._conn.execute(
                "INSERT INTO retraction_ledger VALUES (?, ?, ?, ?, ?, ?, ?)",
                (record.retraction_id, record.tank_code, record.batch_card, record.probe_key,
                 record.delta_yield_kg, json.dumps(record.metadata, sort_keys=True), record.applied_at_ms),
            )
        return record, False

    def list_retractions(self, tank_code: str | None = None) -> list[RetractionRecord]:
        sql = "SELECT * FROM retraction_ledger WHERE tank_code = ? ORDER BY applied_at_ms ASC, retraction_id ASC" if tank_code else "SELECT * FROM retraction_ledger ORDER BY applied_at_ms ASC, retraction_id ASC"
        rows = self._conn.execute(sql, (tank_code,) if tank_code else ()).fetchall()
        return [
            RetractionRecord(r["retraction_id"], r["tank_code"], r["batch_card"], r["probe_key"],
                             float(r["delta_yield_kg"]), int(r["applied_at_ms"]), json.loads(r["metadata_json"]))
            for r in rows
        ]

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> ProcessRuleVersion:
        b = json.loads(row["bounds_json"])
        return ProcessRuleVersion(
            row["version_id"], row["status"], float(b["brine_temp_min_c"]), float(b["brine_temp_max_c"]),
            float(b["optical_rot_min_deg"]), float(b["optical_rot_max_deg"]), float(b["seed_dose_max_g"]),
            float(b["supercool_max_k"]), float(b["ref_supercool_k"]), float(row["max_yield_drift_ratio"]),
            int(row["created_at_ms"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> TankCheckpoint:
        w = json.loads(row["weights_json"])
        return TankCheckpoint(
            row["tank_code"], row["rule_version"], int(row["revision"]),
            (float(w[0]), float(w[1]), float(w[2]), float(w[3])), int(row["step_index"]),
            float(row["cumulative_yield_kg"]), row["digest_sha256"], int(row["updated_at_ms"]),
        )
