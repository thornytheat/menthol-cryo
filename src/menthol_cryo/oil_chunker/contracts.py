"""Contracts for cryogenic bath probe readings, cooling window cutoffs, and microbatch slices."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BathProbeReading:
    """Single probe telemetry sample from a cryogenic menthol crystallization tank."""

    tank_code: str
    chill_stage: str
    probe_seq: int
    sample_ts_ms: int
    brine_temp_c: float
    optical_rot_deg: float
    seed_dose_g: float
    supercool_k: float
    l_menthol_kg: float
    valid_mask: bool = True
    shard_id: str = "shard-0"

    def canonical_key(self) -> tuple[str, str, int, int]:
        return (self.tank_code, self.chill_stage, self.probe_seq, self.sample_ts_ms)

    def probe_key_str(self) -> str:
        return f"{self.tank_code}|{self.chill_stage}|{self.probe_seq}|{self.sample_ts_ms}"

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "BathProbeReading":
        return cls(
            tank_code=str(payload["tank_code"]),
            chill_stage=str(payload.get("chill_stage", "NUCLEATION")),
            probe_seq=int(payload["probe_seq"]),
            sample_ts_ms=int(payload["sample_ts_ms"]),
            brine_temp_c=float(payload["brine_temp_c"]),
            optical_rot_deg=float(payload["optical_rot_deg"]),
            seed_dose_g=float(payload["seed_dose_g"]),
            supercool_k=float(payload["supercool_k"]),
            l_menthol_kg=float(payload["l_menthol_kg"]),
            valid_mask=bool(payload.get("valid_mask", True)),
            shard_id=str(payload.get("shard_id", "shard-0")),
        )


@dataclass(frozen=True)
class WindowPolicy:
    """Strict half-open cooling window [start_ts_ms, end_ts_ms) and microbatch sizing."""

    start_ts_ms: int
    end_ts_ms: int
    microbatch_size: int = 8
    pad_to_capacity: bool = False
    empty_tube_brine_c: float = 18.5
    empty_tube_yield_kg: float = 0.0

    def validate(self) -> None:
        if self.end_ts_ms <= self.start_ts_ms:
            raise ValueError(
                f"Invalid half-open cooling window: [{self.start_ts_ms}, {self.end_ts_ms})."
            )
        if self.microbatch_size <= 0:
            raise ValueError("microbatch_size must be a positive integer.")


@dataclass(frozen=True)
class MicroBatchSlice:
    """One microbatch slice with explicit valid_mask slots and shard provenance."""

    slice_index: int
    shard_id: str
    readings: tuple[BathProbeReading, ...]
    valid_count: int
    padded_count: int


@dataclass(frozen=True)
class ChunkerReport:
    """Window filtering and slicing summary returned by oil_chunker."""

    slices: tuple[MicroBatchSlice, ...]
    total_input: int
    in_window_count: int
    dropped_before_start: int
    dropped_at_or_after_end: int
    padded_slot_count: int
