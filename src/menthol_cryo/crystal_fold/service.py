"""Public service facade for deterministic cross-shard and microbatch gradient folding."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from menthol_cryo.chiral_scaler.contracts import ScaledCryoSample, ScaledMicroBatch

from .contracts import FoldedTankGradient, ShardFoldPacket
from .fold_engine import fold_scaled_samples, merge_folded_gradients, rescale_folded_packet


class CrystalFoldService:
    """Computes order-invariant, associative gradients across single, microbatch, and sharded inputs."""

    def fold_microbatch(
        self,
        batch: ScaledMicroBatch,
        weights: tuple[float, float, float, float],
        weight_scale: float = 1.0,
    ) -> FoldedTankGradient:
        return fold_scaled_samples(
            samples=batch.samples,
            weights=weights,
            rule_version=batch.rule_version,
            weight_scale=weight_scale,
        )

    def fold_microbatch_sequence(
        self,
        batches: Sequence[ScaledMicroBatch],
        weights: tuple[float, float, float, float],
    ) -> FoldedTankGradient:
        if not batches:
            raise ValueError("Cannot fold empty microbatch sequence.")
        packets = [self.fold_microbatch(b, weights=weights) for b in batches]
        return merge_folded_gradients(packets)

    def fold_by_shard(
        self,
        batches: Sequence[ScaledMicroBatch],
        weights: tuple[float, float, float, float],
    ) -> list[ShardFoldPacket]:
        if not batches:
            return []
        rule_version = batches[0].rule_version
        grouped: dict[str, list[ScaledCryoSample]] = defaultdict(list)
        for batch in batches:
            for sample in batch.samples:
                grouped[sample.shard_id].append(sample)

        shard_packets: list[ShardFoldPacket] = []
        for shard_id in sorted(grouped.keys()):
            items = grouped[shard_id]
            folded = fold_scaled_samples(items, weights=weights, rule_version=rule_version)
            active_items = [s for s in items if s.is_active]
            mean_ratio = folded.mean_yield_kg if active_items else 0.0
            shard_packets.append(
                ShardFoldPacket(
                    shard_id=shard_id,
                    folded=folded,
                    mean_optical_yield_ratio=mean_ratio,
                    weight_multiplier=1.0,
                )
            )
        return shard_packets

    def merge_packets(self, packets: Sequence[FoldedTankGradient]) -> FoldedTankGradient:
        return merge_folded_gradients(packets)

    def rescale_packet(self, packet: FoldedTankGradient, factor: float) -> FoldedTankGradient:
        return rescale_folded_packet(packet, factor=factor)
