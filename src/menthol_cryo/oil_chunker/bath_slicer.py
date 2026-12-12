"""Half-open cooling window filter, canonical ordering, and padded microbatch slicing kernel."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .contracts import BathProbeReading, ChunkerReport, MicroBatchSlice, WindowPolicy


def filter_half_open_window(
    readings: Iterable[BathProbeReading],
    policy: WindowPolicy,
) -> tuple[list[BathProbeReading], int, int]:
    """Keep only readings with start_ts_ms <= sample_ts_ms < end_ts_ms."""
    policy.validate()
    kept: list[BathProbeReading] = []
    before_count = 0
    at_or_after_count = 0
    for item in readings:
        if item.sample_ts_ms < policy.start_ts_ms:
            before_count += 1
        elif item.sample_ts_ms >= policy.end_ts_ms:
            at_or_after_count += 1
        else:
            kept.append(item)
    return kept, before_count, at_or_after_count


def make_empty_tube_pad(
    tank_code: str,
    shard_id: str,
    pad_seq: int,
    sample_ts_ms: int,
    policy: WindowPolicy,
) -> BathProbeReading:
    """Construct a masked empty chill-tube slot whose values must contribute zero."""
    return BathProbeReading(
        tank_code=tank_code,
        chill_stage="PAD_TUBE",
        probe_seq=pad_seq,
        sample_ts_ms=sample_ts_ms,
        brine_temp_c=policy.empty_tube_brine_c,
        optical_rot_deg=-22.5,
        seed_dose_g=42.0,
        supercool_k=9.5,
        l_menthol_kg=policy.empty_tube_yield_kg,
        valid_mask=False,
        shard_id=shard_id,
    )


def slice_readings_into_microbatches(
    readings: Iterable[BathProbeReading],
    policy: WindowPolicy,
    sort_canonical: bool = True,
    shard_id: str = "shard-0",
) -> ChunkerReport:
    """Filter readings by window, optionally canonical-sort, slice, and pad empty tubes."""
    raw_list = list(readings)
    kept, before_count, after_count = filter_half_open_window(raw_list, policy)
    if sort_canonical:
        kept.sort(key=lambda r: r.canonical_key())

    slices: list[MicroBatchSlice] = []
    total_padded = 0
    size = policy.microbatch_size
    fallback_tank = kept[0].tank_code if kept else "CRYO-PAD"

    for idx in range(0, len(kept), size):
        chunk = list(kept[idx : idx + size])
        valid_cnt = sum(1 for r in chunk if r.valid_mask)
        padded_cnt = 0
        if policy.pad_to_capacity and len(chunk) < size:
            needed = size - len(chunk)
            anchor_tank = chunk[0].tank_code if chunk else fallback_tank
            anchor_ts = chunk[-1].sample_ts_ms if chunk else policy.start_ts_ms
            for offset in range(needed):
                chunk.append(
                    make_empty_tube_pad(
                        tank_code=anchor_tank,
                        shard_id=shard_id,
                        pad_seq=900_000 + idx + offset,
                        sample_ts_ms=anchor_ts,
                        policy=policy,
                    )
                )
            padded_cnt = needed
            total_padded += needed
        slices.append(
            MicroBatchSlice(
                slice_index=len(slices),
                shard_id=shard_id,
                readings=tuple(chunk),
                valid_count=valid_cnt,
                padded_count=padded_cnt,
            )
        )

    return ChunkerReport(
        slices=tuple(slices),
        total_input=len(raw_list),
        in_window_count=len(kept),
        dropped_before_start=before_count,
        dropped_at_or_after_end=after_count,
        padded_slot_count=total_padded,
    )


def partition_by_shard_with_padding(
    readings: Iterable[BathProbeReading],
    policy: WindowPolicy,
    shard_count: int,
) -> dict[str, ChunkerReport]:
    """Deterministically partition in-window readings across shards and slice each shard."""
    if shard_count <= 0:
        raise ValueError("shard_count must be >= 1.")
    policy.validate()
    raw_list = list(readings)
    kept, before_count, after_count = filter_half_open_window(raw_list, policy)
    kept.sort(key=lambda r: r.canonical_key())

    buckets: dict[str, list[BathProbeReading]] = defaultdict(list)
    for pos, reading in enumerate(kept):
        target_shard = f"shard-{pos % shard_count}"
        reassigned = BathProbeReading(
            tank_code=reading.tank_code,
            chill_stage=reading.chill_stage,
            probe_seq=reading.probe_seq,
            sample_ts_ms=reading.sample_ts_ms,
            brine_temp_c=reading.brine_temp_c,
            optical_rot_deg=reading.optical_rot_deg,
            seed_dose_g=reading.seed_dose_g,
            supercool_k=reading.supercool_k,
            l_menthol_kg=reading.l_menthol_kg,
            valid_mask=reading.valid_mask,
            shard_id=target_shard,
        )
        buckets[target_shard].append(reassigned)

    reports: dict[str, ChunkerReport] = {}
    for shard_idx in range(shard_count):
        sid = f"shard-{shard_idx}"
        shard_items = buckets.get(sid, [])
        sub_report = slice_readings_into_microbatches(
            shard_items,
            policy=policy,
            sort_canonical=True,
            shard_id=sid,
        )
        reports[sid] = ChunkerReport(
            slices=sub_report.slices,
            total_input=len(shard_items),
            in_window_count=sub_report.in_window_count,
            dropped_before_start=before_count if shard_idx == 0 else 0,
            dropped_at_or_after_end=after_count if shard_idx == 0 else 0,
            padded_slot_count=sub_report.padded_slot_count,
        )
    return reports
