"""Contracts for cancellation-safe feature scaling, frost sentinel audits, and masked samples."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScalingProfile:
    """Order-invariant feature location and scale parameters tied to a process rule version."""

    rule_version: str
    brine_mean: float
    brine_std: float
    optical_mean: float
    optical_std: float
    seed_log_mean: float
    seed_log_std: float
    supercool_log_mean: float
    supercool_log_std: float
    ref_supercool_k: float
    valid_calibration_count: int
    zero_variance_guarded: tuple[str, ...]


@dataclass(frozen=True)
class SentinelAudit:
    """Counts of masked empty chill tubes and isolated frost/out-of-range probe sentinels."""

    total_slots: int
    valid_samples: int
    masked_empty_tubes: int
    frost_sentinels: int
    rejected_probe_keys: tuple[str, ...]


@dataclass(frozen=True)
class ScaledCryoSample:
    """One scaled cryogenic crystallization observation with explicit effective weight."""

    tank_code: str
    chill_stage: str
    probe_seq: int
    sample_ts_ms: int
    shard_id: str
    rule_version: str
    features: tuple[float, float, float, float]
    target_l_menthol_kg: float
    effective_weight: float
    is_active: bool
    exclusion_reason: str = ""

    def canonical_key(self) -> tuple[str, str, int, int]:
        return (self.tank_code, self.chill_stage, self.probe_seq, self.sample_ts_ms)

    def probe_key_str(self) -> str:
        return f"{self.tank_code}|{self.chill_stage}|{self.probe_seq}|{self.sample_ts_ms}"


@dataclass(frozen=True)
class ScaledMicroBatch:
    """Scaled microbatch carrying active samples, zeroed pads/sentinels, and audit stats."""

    slice_index: int
    shard_id: str
    rule_version: str
    samples: tuple[ScaledCryoSample, ...]
    audit: SentinelAudit
