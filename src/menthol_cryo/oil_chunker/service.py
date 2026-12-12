"""Public service facade for cooling window slicing and empty chill-tube mask generation."""

from __future__ import annotations

from typing import Iterable

from .bath_slicer import (
    filter_half_open_window,
    make_empty_tube_pad,
    partition_by_shard_with_padding,
    slice_readings_into_microbatches,
)
from .contracts import BathProbeReading, ChunkerReport, MicroBatchSlice, WindowPolicy


class OilChunkerService:
    """Slices crystallization tank probe streams into window-bounded, masked microbatches."""

    def filter_window(
        self,
        readings: Iterable[BathProbeReading],
        policy: WindowPolicy,
    ) -> tuple[list[BathProbeReading], int, int]:
        return filter_half_open_window(readings, policy)

    def build_microbatches(
        self,
        readings: Iterable[BathProbeReading],
        policy: WindowPolicy,
        sort_canonical: bool = True,
        shard_id: str = "shard-0",
    ) -> ChunkerReport:
        return slice_readings_into_microbatches(
            readings=readings,
            policy=policy,
            sort_canonical=sort_canonical,
            shard_id=shard_id,
        )

    def build_sharded_batches(
        self,
        readings: Iterable[BathProbeReading],
        policy: WindowPolicy,
        shard_count: int = 3,
    ) -> dict[str, ChunkerReport]:
        return partition_by_shard_with_padding(
            readings=readings,
            policy=policy,
            shard_count=shard_count,
        )

    def inject_empty_tubes(
        self,
        microbatch: MicroBatchSlice,
        extra_pad_slots: int,
        policy: WindowPolicy,
    ) -> MicroBatchSlice:
        if extra_pad_slots <= 0:
            return microbatch
        anchor_tank = microbatch.readings[0].tank_code if microbatch.readings else "CRYO-PAD"
        anchor_ts = microbatch.readings[-1].sample_ts_ms if microbatch.readings else policy.start_ts_ms
        padded = list(microbatch.readings)
        for idx in range(extra_pad_slots):
            padded.append(
                make_empty_tube_pad(
                    tank_code=anchor_tank,
                    shard_id=microbatch.shard_id,
                    pad_seq=950_000 + microbatch.slice_index * 100 + idx,
                    sample_ts_ms=anchor_ts,
                    policy=policy,
                )
            )
        return MicroBatchSlice(
            slice_index=microbatch.slice_index,
            shard_id=microbatch.shard_id,
            readings=tuple(padded),
            valid_count=microbatch.valid_count,
            padded_count=microbatch.padded_count + extra_pad_slots,
        )
