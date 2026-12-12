"""Data contracts and domain errors for the tank crystallization SQLite WAL journal."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


class TankJournalError(RuntimeError):
    """Base error for persistence and state-transition failures in tank_journal."""


class ConcurrencyConflictError(TankJournalError):
    """Raised when optimistic lock revision on a tank checkpoint does not match."""


class DuplicateBatchError(TankJournalError):
    """Raised when a batch_card is submitted with conflicting payload under strict mode."""


class RuleVersionError(TankJournalError):
    """Raised when referencing a missing, retired, or rolled-back process rule version."""


@dataclass(frozen=True)
class ProcessRuleVersion:
    """Versioned crystallization process boundaries and drift guard parameters."""

    version_id: str
    status: str = "active"
    brine_temp_min_c: float = -45.0
    brine_temp_max_c: float = 20.0
    optical_rot_min_deg: float = -60.0
    optical_rot_max_deg: float = -5.0
    seed_dose_max_g: float = 500.0
    supercool_max_k: float = 35.0
    ref_supercool_k: float = 12.0
    max_yield_drift_ratio: float = 0.25
    created_at_ms: int = 0

    def bounds_dict(self) -> dict[str, float]:
        keys = (
            "brine_temp_min_c", "brine_temp_max_c", "optical_rot_min_deg",
            "optical_rot_max_deg", "seed_dose_max_g", "supercool_max_k", "ref_supercool_k",
        )
        return {k: float(getattr(self, k)) for k in keys}


@dataclass(frozen=True)
class TankCheckpoint:
    """Optimistically locked model checkpoint persisted per crystallization tank."""

    tank_code: str
    rule_version: str
    revision: int
    weights: tuple[float, float, float, float]
    step_index: int
    cumulative_yield_kg: float
    digest_sha256: str
    updated_at_ms: int

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class BatchCommitReceipt:
    """Idempotent commit receipt keyed by (tank_code, batch_card)."""

    tank_code: str
    batch_card: str
    rule_version: str
    sample_count: int
    digest_sha256: str
    verdict_status: str
    committed_at_ms: int
    already_committed: bool = False


@dataclass(frozen=True)
class QuarantineTicket:
    """Audit ticket for an outlier or mixed-crystal shard isolated during batch gating."""

    ticket_id: str
    tank_code: str
    batch_card: str
    shard_id: str
    rule_version: str
    drift_score: float
    weight_factor: float
    reason: str
    created_at_ms: int


@dataclass(frozen=True)
class RetractionRecord:
    """Ledger entry recording a late optical re-assay retraction against a committed batch."""

    retraction_id: str
    tank_code: str
    batch_card: str
    probe_key: str
    delta_yield_kg: float
    applied_at_ms: int
    metadata: dict[str, str] = field(default_factory=dict)
