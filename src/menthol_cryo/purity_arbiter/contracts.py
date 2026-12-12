"""Contracts for drift gating, isomer shard quarantine, late assay retractions, and rollback."""

from __future__ import annotations

from dataclasses import dataclass

from menthol_cryo.crystal_fold.contracts import FoldedTankGradient
from menthol_cryo.tank_journal.contracts import QuarantineTicket


@dataclass(frozen=True)
class DriftPolicy:
    """Thresholds for inter-batch yield drift gating and mixed-crystal shard isolation."""

    baseline_yield_kg: float = 120.0
    max_yield_drift_ratio: float = 0.25
    shard_mad_threshold: float = 2.8
    quarantine_weight_factor: float = 0.10
    min_active_shards_for_mad: int = 3

    def validate(self) -> None:
        if self.baseline_yield_kg <= 0.0:
            raise ValueError("baseline_yield_kg must be positive.")
        if self.max_yield_drift_ratio <= 0.0:
            raise ValueError("max_yield_drift_ratio must be positive.")
        if not (0.0 <= self.quarantine_weight_factor < 1.0):
            raise ValueError("quarantine_weight_factor must be in [0.0, 1.0).")


@dataclass(frozen=True)
class BatchArbiterVerdict:
    """Decision emitted by purity_arbiter for a batch before or during checkpoint commit."""

    tank_code: str
    batch_card: str
    rule_version: str
    status: str
    drift_ratio: float
    quarantined_shards: tuple[str, ...]
    quarantine_tickets: tuple[QuarantineTicket, ...]
    adjusted_gradient: FoldedTankGradient
    already_committed: bool = False
    reason: str = ""


@dataclass(frozen=True)
class RetractionOutcome:
    """Result of retracting a late optical re-assay reading against a tank's cumulative yield."""

    retraction_id: str
    tank_code: str
    batch_card: str
    probe_key: str
    delta_yield_kg: float
    previous_cumulative_yield_kg: float
    recalibrated_yield_kg: float
    checkpoint_revision: int
    already_applied: bool = False


@dataclass(frozen=True)
class RollbackGuardReport:
    """Summary emitted after rolling back an active crystallization rule version."""

    rolled_back_version: str
    active_version: str
    reset_tanks: tuple[str, ...]
    reason: str
