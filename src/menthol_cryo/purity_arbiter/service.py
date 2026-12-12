"""Public service facade for batch drift gating, shard quarantine, retractions, and rollbacks."""

from __future__ import annotations

import hashlib
import time
from typing import Sequence

from menthol_cryo.coolant_accum.service import CoolantAccumService
from menthol_cryo.crystal_fold.contracts import FoldedTankGradient, ShardFoldPacket
from menthol_cryo.tank_journal.contracts import (
    BatchCommitReceipt,
    QuarantineTicket,
    RetractionRecord,
    RuleVersionError,
)
from menthol_cryo.tank_journal.service import TankJournalService

from .contracts import BatchArbiterVerdict, DriftPolicy, RetractionOutcome, RollbackGuardReport
from .isomer_guard import (
    combine_weighted_shards,
    compute_retraction_delta_kg,
    compute_yield_drift_ratio,
    detect_isomer_outlier_shards,
)


class PurityArbiterService:
    """Enforces crystallization yield drift limits, shard quarantine, retractions, and rule rollback."""

    def __init__(
        self,
        journal: TankJournalService,
        accum_service: CoolantAccumService,
        policy: DriftPolicy | None = None,
    ) -> None:
        self._journal = journal
        self._accum = accum_service
        self._policy = policy or DriftPolicy()
        self._policy.validate()

    def evaluate_and_commit_batch(
        self,
        tank_code: str,
        batch_card: str,
        folded: FoldedTankGradient,
        shard_packets: Sequence[ShardFoldPacket] = (),
        timestamp_ms: int | None = None,
    ) -> BatchArbiterVerdict:
        active_rule = self._journal.active_rule_version()
        if folded.rule_version != active_rule.version_id:
            raise RuleVersionError(f"Batch {batch_card} carries stale rule_version {folded.rule_version}; active is {active_rule.version_id}.")
        now_ms = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)

        outlier_map = detect_isomer_outlier_shards(shard_packets, self._policy)
        tickets: list[QuarantineTicket] = []
        effective = folded

        if outlier_map and shard_packets:
            effective = combine_weighted_shards(shard_packets, outlier_map, self._policy.quarantine_weight_factor)
            for shard_id in sorted(outlier_map.keys()):
                score, reason = outlier_map[shard_id]
                tickets.append(
                    self._journal.record_quarantine(
                        QuarantineTicket(
                            f"q-{tank_code}-{batch_card}-{shard_id}", tank_code, batch_card, shard_id,
                            active_rule.version_id, score, self._policy.quarantine_weight_factor, reason, now_ms,
                        )
                    )
                )

        max_drift = min(self._policy.max_yield_drift_ratio, active_rule.max_yield_drift_ratio)
        drift_ratio = compute_yield_drift_ratio(effective.mean_yield_kg, self._policy.baseline_yield_kg)

        if effective.active_sample_count == 0:
            status, reason = "skipped_empty", "no_active_samples_after_masking"
        elif drift_ratio > max_drift:
            status = "quarantined_drift"
            reason = f"batch_yield_drift={drift_ratio:.4f}>limit={max_drift:.4f}"
            tickets.append(
                self._journal.record_quarantine(
                    QuarantineTicket(
                        f"q-drift-{tank_code}-{batch_card}", tank_code, batch_card, "ALL",
                        active_rule.version_id, round(drift_ratio, 6), 0.0, reason, now_ms,
                    )
                )
            )
        elif tickets:
            status, reason = "accepted_with_quarantine", f"downweighted_{len(tickets)}_mixed_crystal_shards"
        else:
            status, reason = "accepted", "within_purity_gate"

        receipt = self._journal.record_batch_commit(
            BatchCommitReceipt(
                tank_code, batch_card, active_rule.version_id,
                effective.active_sample_count, effective.digest_sha256, status, now_ms,
            )
        )
        return BatchArbiterVerdict(
            tank_code, batch_card, active_rule.version_id, receipt.verdict_status,
            round(drift_ratio, 6), tuple(sorted(outlier_map.keys())), tuple(tickets),
            effective, receipt.already_committed, reason,
        )

    def retract_late_assay(
        self,
        retraction_id: str,
        tank_code: str,
        batch_card: str,
        probe_key: str,
        original_yield_kg: float,
        reassayed_yield_kg: float,
        timestamp_ms: int | None = None,
    ) -> RetractionOutcome:
        now_ms = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        delta_kg = compute_retraction_delta_kg(original_yield_kg, reassayed_yield_kg)
        prev = self._accum.get_state(tank_code)

        record, existed = self._journal.record_retraction(
            RetractionRecord(
                retraction_id, tank_code, batch_card, probe_key, delta_kg, now_ms,
                {"original_yield_kg": f"{original_yield_kg:.6f}", "reassayed_yield_kg": f"{reassayed_yield_kg:.6f}"},
            )
        )
        if existed:
            return RetractionOutcome(
                record.retraction_id, tank_code, batch_card, probe_key, record.delta_yield_kg,
                prev.cumulative_yield_kg, prev.cumulative_yield_kg, prev.revision, True,
            )

        digest = hashlib.sha256(f"{retraction_id}|{tank_code}|{probe_key}|{delta_kg:.12f}".encode("utf-8")).hexdigest()
        persisted = self._accum.adjust_yield_after_retraction(tank_code, delta_kg, digest, timestamp_ms=now_ms)
        return RetractionOutcome(
            retraction_id, tank_code, batch_card, probe_key, delta_kg,
            prev.cumulative_yield_kg, persisted.cumulative_yield_kg, persisted.revision, False,
        )

    def rollback_process_rule(self, target_version_id: str, reason: str = "operator_rollback") -> RollbackGuardReport:
        activated_rule, previous_version_id = self._journal.rollback_rule_version(target_version_id)
        reset_tanks = self._accum.reset_all_for_rule_version(activated_rule.version_id)
        return RollbackGuardReport(previous_version_id, activated_rule.version_id, tuple(reset_tanks), reason)
