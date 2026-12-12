"""Mixed-crystal shard outlier detection, inter-batch yield drift gating, and retraction math."""

from __future__ import annotations

import hashlib
import json
import statistics
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Sequence

from menthol_cryo.crystal_fold.contracts import FoldedTankGradient, ShardFoldPacket

from .contracts import DriftPolicy

ARB_QUANT = Decimal("0.000000000001")
ZERO_D = Decimal("0.000000000000")


def _quant(val: float | Decimal) -> Decimal:
    dec = val if isinstance(val, Decimal) else Decimal.from_float(float(val))
    return dec.quantize(ARB_QUANT, rounding=ROUND_HALF_EVEN)


def compute_yield_drift_ratio(mean_yield_kg: float, baseline_yield_kg: float) -> float:
    """Relative absolute drift between observed batch L-menthol yield and process baseline."""
    safe_base = max(1e-6, baseline_yield_kg)
    return abs(mean_yield_kg - safe_base) / safe_base


def detect_isomer_outlier_shards(
    shard_packets: Sequence[ShardFoldPacket],
    policy: DriftPolicy,
) -> dict[str, tuple[float, str]]:
    """Detect mixed-crystal contaminated shards using robust median/MAD deviation on yield ratio."""
    active = [p for p in shard_packets if p.folded.active_sample_count > 0]
    if len(active) < policy.min_active_shards_for_mad:
        return {}

    ratios = [p.mean_optical_yield_ratio for p in active]
    median_ratio = statistics.median(ratios)
    abs_devs = [abs(r - median_ratio) for r in ratios]
    mad = statistics.median(abs_devs)
    scale = max(1.4826 * mad, max(abs(median_ratio) * 0.08, 1e-6))

    outliers: dict[str, tuple[float, str]] = {}
    for pkt in active:
        robust_z = abs(pkt.mean_optical_yield_ratio - median_ratio) / scale
        if robust_z > policy.shard_mad_threshold:
            outliers[pkt.shard_id] = (
                round(robust_z, 6),
                f"mixed_crystal_ratio_z={robust_z:.2f}>threshold={policy.shard_mad_threshold:.2f}",
            )
    return outliers


def combine_weighted_shards(
    shard_packets: Sequence[ShardFoldPacket],
    outlier_shards: dict[str, tuple[float, str]],
    quarantine_weight_factor: float,
) -> FoldedTankGradient:
    """Re-combine shard packets after down-weighting any quarantined isomer-contaminated shards."""
    if not shard_packets:
        raise ValueError("Cannot combine empty shard packet list.")
    rule_version = shard_packets[0].folded.rule_version
    g0 = ZERO_D
    g1 = ZERO_D
    g2 = ZERO_D
    g3 = ZERO_D
    loss_acc = ZERO_D
    yield_acc = ZERO_D
    weight_acc = ZERO_D
    active_cnt = 0
    excluded_cnt = 0
    shard_ids: set[str] = set()

    for pkt in shard_packets:
        if pkt.folded.rule_version != rule_version:
            raise ValueError("Mismatched rule_version across shard packets.")
        factor = _quant(quarantine_weight_factor if pkt.shard_id in outlier_shards else 1.0)
        g0 += _quant(pkt.folded.grad_sum_q[0] * factor)
        g1 += _quant(pkt.folded.grad_sum_q[1] * factor)
        g2 += _quant(pkt.folded.grad_sum_q[2] * factor)
        g3 += _quant(pkt.folded.grad_sum_q[3] * factor)
        loss_acc += _quant(pkt.folded.loss_sum_q * factor)
        yield_acc += _quant(pkt.folded.yield_sum_q * factor)
        weight_acc += _quant(pkt.folded.weight_sum_q * factor)
        if factor > ZERO_D:
            active_cnt += pkt.folded.active_sample_count
        excluded_cnt += pkt.folded.excluded_slot_count
        shard_ids.add(pkt.shard_id)

    if weight_acc > ZERO_D:
        mean_grad = (
            float((g0 / weight_acc).quantize(ARB_QUANT, rounding=ROUND_HALF_EVEN)),
            float((g1 / weight_acc).quantize(ARB_QUANT, rounding=ROUND_HALF_EVEN)),
            float((g2 / weight_acc).quantize(ARB_QUANT, rounding=ROUND_HALF_EVEN)),
            float((g3 / weight_acc).quantize(ARB_QUANT, rounding=ROUND_HALF_EVEN)),
        )
        mean_loss = float((loss_acc / weight_acc).quantize(ARB_QUANT, rounding=ROUND_HALF_EVEN))
        mean_yield = float((yield_acc / weight_acc).quantize(ARB_QUANT, rounding=ROUND_HALF_EVEN))
    else:
        mean_grad = (0.0, 0.0, 0.0, 0.0)
        mean_loss = 0.0
        mean_yield = 0.0

    digest_payload = {
        "rule_version": rule_version,
        "grad_sum_q": [str(g0.quantize(ARB_QUANT)), str(g1.quantize(ARB_QUANT)), str(g2.quantize(ARB_QUANT)), str(g3.quantize(ARB_QUANT))],
        "loss_sum_q": str(loss_acc.quantize(ARB_QUANT)),
        "yield_sum_q": str(yield_acc.quantize(ARB_QUANT)),
        "weight_sum_q": str(weight_acc.quantize(ARB_QUANT)),
        "active_sample_count": active_cnt,
    }
    digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return FoldedTankGradient(
        rule_version=rule_version,
        grad_sum_q=(g0, g1, g2, g3),
        loss_sum_q=loss_acc,
        yield_sum_q=yield_acc,
        weight_sum_q=weight_acc,
        active_sample_count=active_cnt,
        excluded_slot_count=excluded_cnt,
        mean_gradient=mean_grad,
        mean_loss=mean_loss,
        mean_yield_kg=mean_yield,
        digest_sha256=digest,
        shard_ids=tuple(sorted(shard_ids)),
    )


def compute_retraction_delta_kg(original_yield_kg: float, reassayed_yield_kg: float) -> float:
    """Exact net yield delta (reassayed - original) for late optical re-assay correction."""
    if original_yield_kg < 0.0 or reassayed_yield_kg < 0.0:
        raise ValueError("Yield measurements must be non-negative.")
    delta = _quant(reassayed_yield_kg) - _quant(original_yield_kg)
    return float(delta)
