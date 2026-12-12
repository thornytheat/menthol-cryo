"""Deterministic order-invariant gradient folding across microbatches and tank shards."""

from .contracts import CrystalGradientContribution, FoldedTankGradient, ShardFoldPacket
from .service import CrystalFoldService

__all__ = [
    "CrystalFoldService",
    "CrystalGradientContribution",
    "FoldedTankGradient",
    "ShardFoldPacket",
]
