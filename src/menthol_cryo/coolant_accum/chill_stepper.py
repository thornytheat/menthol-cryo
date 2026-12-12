"""Microbatch accumulation buffer, global L2 clipping, and seed-decay step update kernel."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN

from menthol_cryo.crystal_fold.contracts import FoldedTankGradient
from menthol_cryo.crystal_fold.service import CrystalFoldService
from menthol_cryo.tank_journal.contracts import RuleVersionError

from .contracts import AccumScheduleConfig

STEP_QUANT = Decimal("0.000000000001")
DEFAULT_INITIAL_WEIGHTS = (0.85, -0.45, 0.35, 0.60)


def compute_scheduled_lr(step_index: int, config: AccumScheduleConfig) -> float:
    """Exponential seed-decay learning rate schedule evaluated deterministically at step_index."""
    config.validate()
    decayed = config.base_lr * (config.seed_decay_rate ** max(0, step_index))
    return max(config.min_lr, round(decayed, 12))


def clip_gradient_l2(
    mean_gradient: tuple[float, float, float, float],
    max_norm: float,
) -> tuple[tuple[float, float, float, float], float, float, bool]:
    """Apply deterministic global L2 norm clipping to an accumulated 4D gradient vector."""
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive.")
    raw_sq = sum(g * g for g in mean_gradient)
    raw_norm = math.sqrt(raw_sq)
    if raw_norm <= max_norm or raw_norm == 0.0:
        return mean_gradient, raw_norm, raw_norm, False
    scale = max_norm / raw_norm
    clipped = (
        float(Decimal.from_float(mean_gradient[0] * scale).quantize(STEP_QUANT, rounding=ROUND_HALF_EVEN)),
        float(Decimal.from_float(mean_gradient[1] * scale).quantize(STEP_QUANT, rounding=ROUND_HALF_EVEN)),
        float(Decimal.from_float(mean_gradient[2] * scale).quantize(STEP_QUANT, rounding=ROUND_HALF_EVEN)),
        float(Decimal.from_float(mean_gradient[3] * scale).quantize(STEP_QUANT, rounding=ROUND_HALF_EVEN)),
    )
    clipped_norm = math.sqrt(sum(c * c for c in clipped))
    return clipped, raw_norm, clipped_norm, True


def apply_weight_step(
    weights: tuple[float, float, float, float],
    clipped_gradient: tuple[float, float, float, float],
    learning_rate: float,
) -> tuple[float, float, float, float]:
    """Perform exact quantized gradient descent step w_next = w - lr * g_clipped."""
    lr_dec = Decimal.from_float(learning_rate).quantize(STEP_QUANT, rounding=ROUND_HALF_EVEN)
    updated: list[float] = []
    for w_val, g_val in zip(weights, clipped_gradient):
        w_dec = Decimal.from_float(w_val).quantize(STEP_QUANT, rounding=ROUND_HALF_EVEN)
        g_dec = Decimal.from_float(g_val).quantize(STEP_QUANT, rounding=ROUND_HALF_EVEN)
        next_dec = (w_dec - lr_dec * g_dec).quantize(STEP_QUANT, rounding=ROUND_HALF_EVEN)
        updated.append(float(next_dec))
    return (updated[0], updated[1], updated[2], updated[3])


class TankAccumBuffer:
    """In-memory microbatch buffer pinned to a single active process rule version."""

    def __init__(
        self,
        tank_code: str,
        rule_version: str,
        weights: tuple[float, float, float, float] = DEFAULT_INITIAL_WEIGHTS,
        step_index: int = 0,
        revision: int = 0,
        cumulative_yield_kg: float = 0.0,
    ) -> None:
        self.tank_code = tank_code
        self.rule_version = rule_version
        self.weights = weights
        self.step_index = step_index
        self.revision = revision
        self.cumulative_yield_kg = cumulative_yield_kg
        self._packets: list[FoldedTankGradient] = []

    def push(self, packet: FoldedTankGradient) -> None:
        if packet.rule_version != self.rule_version:
            raise RuleVersionError(
                f"Stale or mismatched packet version {packet.rule_version} rejected by "
                f"tank {self.tank_code} accumulator pinned to {self.rule_version}."
            )
        self._packets.append(packet)

    @property
    def buffered_count(self) -> int:
        return len(self._packets)

    @property
    def buffered_samples(self) -> int:
        return sum(p.active_sample_count for p in self._packets)

    @property
    def buffered_weight(self) -> float:
        return float(sum(p.weight_sum_q for p in self._packets))

    def drain_merged(self, fold_service: CrystalFoldService) -> FoldedTankGradient | None:
        if not self._packets:
            return None
        merged = fold_service.merge_packets(self._packets)
        self._packets.clear()
        return merged

    def reset_for_version(
        self,
        new_rule_version: str,
        weights: tuple[float, float, float, float] | None = None,
        step_index: int | None = None,
        revision: int | None = None,
        cumulative_yield_kg: float | None = None,
    ) -> None:
        self.rule_version = new_rule_version
        self._packets.clear()
        if weights is not None:
            self.weights = weights
        if step_index is not None:
            self.step_index = step_index
        if revision is not None:
            self.revision = revision
        if cumulative_yield_kg is not None:
            self.cumulative_yield_kg = cumulative_yield_kg
