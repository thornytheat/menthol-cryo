"""Contracts for microbatch accumulation buffers, seed-decay schedules, and step reports."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AccumScheduleConfig:
    """Hyperparameters governing microbatch gradient clipping and seed-dose decay schedule."""

    base_lr: float = 0.02
    seed_decay_rate: float = 0.96
    min_lr: float = 0.001
    max_grad_norm: float = 5.0
    target_accum_microbatches: int = 1
    # Phase-2 extension hook: stage-specific decay overrides (kept optional).
    stage_decay_overrides: tuple[tuple[str, float], ...] = ()

    def validate(self) -> None:
        if self.base_lr <= 0.0 or self.min_lr <= 0.0:
            raise ValueError("Learning rates must be positive.")
        if not (0.0 < self.seed_decay_rate <= 1.0):
            raise ValueError("seed_decay_rate must lie in (0, 1].")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive.")
        if self.target_accum_microbatches <= 0:
            raise ValueError("target_accum_microbatches must be >= 1.")


@dataclass(frozen=True)
class AccumulatorState:
    """Snapshot of a tank's active microbatch accumulation buffer and committed weights."""

    tank_code: str
    rule_version: str
    weights: tuple[float, float, float, float]
    step_index: int
    revision: int
    cumulative_yield_kg: float
    buffered_microbatches: int
    buffered_sample_count: int
    buffered_weight_sum: float


@dataclass(frozen=True)
class StepUpdateReport:
    """Result of applying a clipped gradient step and persisting a CAS tank checkpoint."""

    tank_code: str
    rule_version: str
    applied: bool
    step_index: int
    checkpoint_revision: int
    learning_rate: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    previous_weights: tuple[float, float, float, float]
    updated_weights: tuple[float, float, float, float]
    step_yield_kg: float
    cumulative_yield_kg: float
    digest_sha256: str
