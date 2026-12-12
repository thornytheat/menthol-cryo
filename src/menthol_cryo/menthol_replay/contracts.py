"""Contracts for batch reconciliation, five-mode equivalence replay, and O(N) scaling metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ReconcileDigest:
    """Pre-batch vs post-batch yield and sample count conservation summary."""

    tank_code: str
    batch_card: str
    rule_version: str
    pre_input_count: int
    in_window_count: int
    active_sample_count: int
    excluded_empty_tubes: int
    excluded_frost_sentinels: int
    pre_valid_yield_kg: float
    post_committed_yield_kg: float
    yield_residual_kg: float
    fold_digest_sha256: str
    conserved: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FiveModeEquivalenceReport:
    """Comparison across single, microbatch, full-batch, shuffled, and padded multi-shard paths."""

    rule_version: str
    sample_count: int
    mode_digests: dict[str, str]
    mode_weights: dict[str, list[float]]
    max_gradient_abs_diff: float
    max_weight_abs_diff: float
    all_digests_identical: bool
    all_weights_identical: bool
    version_swap_rejected_stale: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ScalingBenchReport:
    """Throughput, P95 latency, tracemalloc peak KB, and linear scaling ratio diagnostics."""

    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_latency_ms: float
    peak_memory_kb: float
    small_n_ms: float
    large_n_ms: float
    scaling_ratio: float
    linear_verified: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PipelineRunSummary:
    """Combined end-to-end execution result returned by MentholReplayService.process_batch."""

    tank_code: str
    batch_card: str
    active_version: str
    verdict_status: str
    batch_drift: float
    quarantine_count: int
    checkpoint_revision: int
    step_applied: bool
    updated_weights: tuple[float, float, float, float]
    reconcile_digest: ReconcileDigest

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["updated_weights"] = list(self.updated_weights)
        return data
