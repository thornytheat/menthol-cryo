"""Canonical probe-key sorting and fixed-precision associative Decimal gradient reduction kernel."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Iterable, Sequence

from menthol_cryo.chiral_scaler.contracts import ScaledCryoSample

from .contracts import CrystalGradientContribution, FoldedTankGradient

QUANT_GRID = Decimal("0.000000000001")
ZERO_D = Decimal("0.000000000000")
TWO_D = Decimal("2")


def quantize_dec(value: float | Decimal) -> Decimal:
    dec = value if isinstance(value, Decimal) else Decimal.from_float(float(value))
    return dec.quantize(QUANT_GRID, rounding=ROUND_HALF_EVEN)


def compute_sample_contribution(
    sample: ScaledCryoSample,
    weights: tuple[float, float, float, float],
    weight_scale: float = 1.0,
) -> CrystalGradientContribution | None:
    """Compute exact quantized gradient and loss contribution for one active scaled sample."""
    if not sample.is_active or sample.effective_weight <= 0.0 or weight_scale <= 0.0:
        return None
    w_eff = quantize_dec(sample.effective_weight * weight_scale)
    if w_eff <= ZERO_D:
        return None
    feats = tuple(quantize_dec(v) for v in sample.features)
    params = tuple(quantize_dec(p) for p in weights)
    target = quantize_dec(sample.target_l_menthol_kg)
    residual = quantize_dec(sum(p * x for p, x in zip(params, feats))) - target
    grad_q = tuple(quantize_dec(TWO_D * w_eff * residual * x) for x in feats)
    return CrystalGradientContribution(
        sample.probe_key_str(), sample.canonical_key(), sample.shard_id,
        (grad_q[0], grad_q[1], grad_q[2], grad_q[3]),
        quantize_dec(w_eff * residual * residual), quantize_dec(w_eff * target), w_eff,
    )


def compute_fold_digest(
    rule_version: str,
    grad_sum_q: tuple[Decimal, Decimal, Decimal, Decimal],
    loss_sum_q: Decimal,
    yield_sum_q: Decimal,
    weight_sum_q: Decimal,
    active_count: int,
) -> str:
    payload = {
        "rule_version": rule_version,
        "grad_sum_q": [str(g.quantize(QUANT_GRID)) for g in grad_sum_q],
        "loss_sum_q": str(loss_sum_q.quantize(QUANT_GRID)),
        "yield_sum_q": str(yield_sum_q.quantize(QUANT_GRID)),
        "weight_sum_q": str(weight_sum_q.quantize(QUANT_GRID)),
        "active_sample_count": active_count,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _finalize_folded(
    rule_version: str,
    grad_sum_q: tuple[Decimal, Decimal, Decimal, Decimal],
    loss_sum_q: Decimal,
    yield_sum_q: Decimal,
    weight_sum_q: Decimal,
    active_count: int,
    excluded_count: int,
    shard_ids: Iterable[str],
) -> FoldedTankGradient:
    if weight_sum_q > ZERO_D:
        mg = tuple(float((g / weight_sum_q).quantize(QUANT_GRID, rounding=ROUND_HALF_EVEN)) for g in grad_sum_q)
        mean_grad = (mg[0], mg[1], mg[2], mg[3])
        mean_loss = float((loss_sum_q / weight_sum_q).quantize(QUANT_GRID, rounding=ROUND_HALF_EVEN))
        mean_yield = float((yield_sum_q / weight_sum_q).quantize(QUANT_GRID, rounding=ROUND_HALF_EVEN))
    else:
        mean_grad, mean_loss, mean_yield = (0.0, 0.0, 0.0, 0.0), 0.0, 0.0
    digest = compute_fold_digest(rule_version, grad_sum_q, loss_sum_q, yield_sum_q, weight_sum_q, active_count)
    return FoldedTankGradient(
        rule_version, grad_sum_q, loss_sum_q, yield_sum_q, weight_sum_q,
        active_count, excluded_count, mean_grad, mean_loss, mean_yield, digest, tuple(sorted(set(shard_ids))),
    )


def fold_scaled_samples(
    samples: Sequence[ScaledCryoSample],
    weights: tuple[float, float, float, float],
    rule_version: str,
    weight_scale: float = 1.0,
) -> FoldedTankGradient:
    """Sort samples by canonical probe key and fold exact quantized gradient sums."""
    contribs: list[CrystalGradientContribution] = []
    excluded = 0
    shards: set[str] = set()
    for sample in samples:
        if sample.rule_version != rule_version:
            raise ValueError(f"Sample rule_version {sample.rule_version} mismatches fold rule_version {rule_version}.")
        shards.add(sample.shard_id)
        item = compute_sample_contribution(sample, weights=weights, weight_scale=weight_scale)
        if item is None:
            excluded += 1
        else:
            contribs.append(item)

    contribs.sort(key=lambda c: c.canonical_key)
    g = [ZERO_D, ZERO_D, ZERO_D, ZERO_D]
    loss_acc = yield_acc = weight_acc = ZERO_D
    for c in contribs:
        for i in range(4):
            g[i] += c.grad_sum_q[i]
        loss_acc += c.loss_sum_q
        yield_acc += c.yield_sum_q
        weight_acc += c.weight_sum_q
    return _finalize_folded(rule_version, (g[0], g[1], g[2], g[3]), loss_acc, yield_acc, weight_acc, len(contribs), excluded, shards)


def merge_folded_gradients(packets: Sequence[FoldedTankGradient]) -> FoldedTankGradient:
    """Associatively combine multiple FoldedTankGradient packets under one rule_version."""
    if not packets:
        raise ValueError("Cannot merge an empty sequence of FoldedTankGradient packets.")
    rule_version = packets[0].rule_version
    g = [ZERO_D, ZERO_D, ZERO_D, ZERO_D]
    loss_acc = yield_acc = weight_acc = ZERO_D
    active_total = excluded_total = 0
    shards: set[str] = set()
    for pkt in packets:
        if pkt.rule_version != rule_version:
            raise ValueError(f"Cannot merge folded packets across mismatched rule versions: {rule_version} vs {pkt.rule_version}.")
        for i in range(4):
            g[i] += pkt.grad_sum_q[i]
        loss_acc += pkt.loss_sum_q
        yield_acc += pkt.yield_sum_q
        weight_acc += pkt.weight_sum_q
        active_total += pkt.active_sample_count
        excluded_total += pkt.excluded_slot_count
        shards.update(pkt.shard_ids)
    return _finalize_folded(rule_version, (g[0], g[1], g[2], g[3]), loss_acc, yield_acc, weight_acc, active_total, excluded_total, shards)


def rescale_folded_packet(packet: FoldedTankGradient, factor: float) -> FoldedTankGradient:
    """Apply an exact quantized down-weight multiplier to a folded shard packet."""
    if factor < 0.0:
        raise ValueError("Down-weight factor must be non-negative.")
    f_dec = quantize_dec(factor)
    scaled_grad = tuple(quantize_dec(g * f_dec) for g in packet.grad_sum_q)
    return _finalize_folded(
        packet.rule_version, (scaled_grad[0], scaled_grad[1], scaled_grad[2], scaled_grad[3]),
        quantize_dec(packet.loss_sum_q * f_dec), quantize_dec(packet.yield_sum_q * f_dec),
        quantize_dec(packet.weight_sum_q * f_dec),
        packet.active_sample_count if f_dec > ZERO_D else 0,
        packet.excluded_slot_count, packet.shard_ids,
    )
