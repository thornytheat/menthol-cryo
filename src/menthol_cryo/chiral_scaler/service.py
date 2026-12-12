"""Public service facade for cryogenic crystallization feature scaling and sentinel filtering."""

from __future__ import annotations

from typing import Iterable, Sequence

from menthol_cryo.oil_chunker.contracts import BathProbeReading, MicroBatchSlice
from menthol_cryo.tank_journal.contracts import ProcessRuleVersion

from .contracts import ScaledMicroBatch, ScalingProfile
from .optical_norm import build_scaling_profile, scale_readings_with_profile, shifted_mean_and_std


class ChiralScalerService:
    """Fits cancellation-safe scaling profiles and normalizes microbatches with mask isolation."""

    def fit_profile(
        self,
        readings: Iterable[BathProbeReading],
        rule: ProcessRuleVersion,
    ) -> ScalingProfile:
        return build_scaling_profile(readings=readings, rule=rule)

    def scale_microbatch(
        self,
        microbatch: MicroBatchSlice,
        rule: ProcessRuleVersion,
        profile: ScalingProfile | None = None,
    ) -> ScaledMicroBatch:
        active_profile = profile or build_scaling_profile(microbatch.readings, rule)
        samples, audit = scale_readings_with_profile(
            readings=microbatch.readings,
            rule=rule,
            profile=active_profile,
        )
        return ScaledMicroBatch(
            slice_index=microbatch.slice_index,
            shard_id=microbatch.shard_id,
            rule_version=rule.version_id,
            samples=samples,
            audit=audit,
        )

    def scale_sequence(
        self,
        slices: Sequence[MicroBatchSlice],
        rule: ProcessRuleVersion,
        profile: ScalingProfile | None = None,
    ) -> tuple[ScalingProfile, tuple[ScaledMicroBatch, ...]]:
        if profile is None:
            all_readings = [r for sl in slices for r in sl.readings]
            active_profile = build_scaling_profile(all_readings, rule)
        else:
            active_profile = profile
        scaled = tuple(
            self.scale_microbatch(sl, rule=rule, profile=active_profile)
            for sl in slices
        )
        return active_profile, scaled

    def inspect_shifted_stats(self, values: Sequence[float]) -> tuple[float, float, bool]:
        return shifted_mean_and_std(values)
