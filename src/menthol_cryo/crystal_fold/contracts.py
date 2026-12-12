"""Contracts for canonical quantized gradient contributions and associative shard folding."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class CrystalGradientContribution:
    """Exact quantized per-sample gradient contribution before associative folding."""

    probe_key: str
    canonical_key: tuple[str, str, int, int]
    shard_id: str
    grad_sum_q: tuple[Decimal, Decimal, Decimal, Decimal]
    loss_sum_q: Decimal
    yield_sum_q: Decimal
    weight_sum_q: Decimal


@dataclass(frozen=True)
class FoldedTankGradient:
    """Associatively folded gradient packet with canonical fixed-precision sums and digest."""

    rule_version: str
    grad_sum_q: tuple[Decimal, Decimal, Decimal, Decimal]
    loss_sum_q: Decimal
    yield_sum_q: Decimal
    weight_sum_q: Decimal
    active_sample_count: int
    excluded_slot_count: int
    mean_gradient: tuple[float, float, float, float]
    mean_loss: float
    mean_yield_kg: float
    digest_sha256: str
    shard_ids: tuple[str, ...]

    def as_summary_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "active_sample_count": self.active_sample_count,
            "excluded_slot_count": self.excluded_slot_count,
            "mean_gradient": list(self.mean_gradient),
            "mean_loss": self.mean_loss,
            "mean_yield_kg": self.mean_yield_kg,
            "total_yield_kg": float(self.yield_sum_q),
            "effective_weight": float(self.weight_sum_q),
            "digest_sha256": self.digest_sha256,
            "shard_ids": list(self.shard_ids),
        }


@dataclass(frozen=True)
class ShardFoldPacket:
    """Per-shard folded gradient alongside its mean yield signature for outlier inspection."""

    shard_id: str
    folded: FoldedTankGradient
    mean_optical_yield_ratio: float
    weight_multiplier: float = 1.0
