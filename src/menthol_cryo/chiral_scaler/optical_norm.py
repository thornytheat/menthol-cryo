"""Cancellation-safe shifted variance, log-domain scaling, and frost sentinel isolation kernel."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Iterable, Sequence

from menthol_cryo.oil_chunker.contracts import BathProbeReading
from menthol_cryo.tank_journal.contracts import ProcessRuleVersion

from .contracts import ScaledCryoSample, ScalingProfile, SentinelAudit

FROST_SENTINEL_LOW = -900.0
FROST_SENTINEL_HIGH = 9000.0
ZERO_VAR_FLOOR = 1e-12
Z_CLAMP_LIMIT = 8.0


def classify_probe_reading(reading: BathProbeReading, rule: ProcessRuleVersion) -> str:
    """Return empty string when reading is physically valid, else exclusion reason code."""
    if not reading.valid_mask:
        return "empty_tube_mask"
    for name, val in (
        ("brine_temp_c", reading.brine_temp_c), ("optical_rot_deg", reading.optical_rot_deg),
        ("seed_dose_g", reading.seed_dose_g), ("supercool_k", reading.supercool_k),
        ("l_menthol_kg", reading.l_menthol_kg),
    ):
        if not math.isfinite(val):
            return f"non_finite_{name}"
        if val <= FROST_SENTINEL_LOW or val >= FROST_SENTINEL_HIGH:
            return f"frost_sentinel_{name}"
    if not (rule.brine_temp_min_c <= reading.brine_temp_c <= rule.brine_temp_max_c):
        return "out_of_bounds_brine_temp"
    if not (rule.optical_rot_min_deg <= reading.optical_rot_deg <= rule.optical_rot_max_deg):
        return "out_of_bounds_optical_rot"
    if not (0.0 <= reading.seed_dose_g <= rule.seed_dose_max_g):
        return "out_of_bounds_seed_dose"
    if not (0.0 <= reading.supercool_k <= rule.supercool_max_k):
        return "out_of_bounds_supercool"
    if not (0.0 <= reading.l_menthol_kg <= 2000.0):
        return "out_of_bounds_l_menthol"
    return ""


def shifted_mean_and_std(values: Sequence[float]) -> tuple[float, float, bool]:
    """Compute shifted two-pass mean and std to prevent catastrophic cancellation on offset data."""
    if not values:
        return 0.0, 1.0, True
    ordered = sorted(values)
    anchor = Decimal.from_float(ordered[0])
    count = Decimal(len(ordered))
    deltas = [Decimal.from_float(v) - anchor for v in ordered]
    mean_shift = sum(deltas, Decimal(0)) / count
    mean_dec = anchor + mean_shift
    sq_sum = sum(((d - mean_shift) * (d - mean_shift) for d in deltas), Decimal(0))
    variance = float(sq_sum / count)
    if variance < ZERO_VAR_FLOOR:
        return float(mean_dec), 1.0, True
    return float(mean_dec), math.sqrt(variance), False


def transform_raw_features(reading: BathProbeReading, ref_supercool_k: float) -> tuple[float, float, float, float]:
    """Map raw sensor values into stabilized log-domain coordinates for seed and supercooling."""
    safe_ref = max(1e-6, ref_supercool_k)
    return (
        reading.brine_temp_c,
        reading.optical_rot_deg,
        math.log1p(max(0.0, reading.seed_dose_g)),
        math.log1p(max(0.0, reading.supercool_k) / safe_ref),
    )


def clamp_z(value: float, mean: float, std: float) -> float:
    return max(-Z_CLAMP_LIMIT, min(Z_CLAMP_LIMIT, (value - mean) / std))


def build_scaling_profile(readings: Iterable[BathProbeReading], rule: ProcessRuleVersion) -> ScalingProfile:
    """Fit a deterministic, order-invariant ScalingProfile over valid in-bounds readings only."""
    valid = sorted((r for r in readings if classify_probe_reading(r, rule) == ""), key=lambda r: r.canonical_key())
    if not valid:
        return ScalingProfile(
            rule.version_id, -15.0, 1.0, -38.0, 1.0, 2.0, 1.0, 0.5, 1.0,
            rule.ref_supercool_k, 0, ("brine", "optical", "seed_log", "supercool_log"),
        )
    cols = list(zip(*(transform_raw_features(item, rule.ref_supercool_k) for item in valid)))
    b_m, b_s, b_g = shifted_mean_and_std(cols[0])
    o_m, o_s, o_g = shifted_mean_and_std(cols[1])
    s_m, s_s, s_g = shifted_mean_and_std(cols[2])
    sc_m, sc_s, sc_g = shifted_mean_and_std(cols[3])
    guarded = tuple(k for k, flg in (("brine", b_g), ("optical", o_g), ("seed_log", s_g), ("supercool_log", sc_g)) if flg)
    return ScalingProfile(rule.version_id, b_m, b_s, o_m, o_s, s_m, s_s, sc_m, sc_s, rule.ref_supercool_k, len(valid), guarded)


def scale_readings_with_profile(
    readings: Sequence[BathProbeReading],
    rule: ProcessRuleVersion,
    profile: ScalingProfile,
) -> tuple[tuple[ScaledCryoSample, ...], SentinelAudit]:
    """Scale readings using profile, enforcing strict zero contribution on pads and sentinels."""
    if profile.rule_version != rule.version_id:
        raise ValueError(f"ScalingProfile version {profile.rule_version} does not match rule {rule.version_id}.")
    scaled: list[ScaledCryoSample] = []
    valid_cnt = empty_cnt = frost_cnt = 0
    rejected_keys: list[str] = []
    for item in readings:
        reason = classify_probe_reading(item, rule)
        if reason != "":
            if reason == "empty_tube_mask":
                empty_cnt += 1
            else:
                frost_cnt += 1
                rejected_keys.append(item.probe_key_str())
            scaled.append(
                ScaledCryoSample(
                    item.tank_code, item.chill_stage, item.probe_seq, item.sample_ts_ms,
                    item.shard_id, rule.version_id, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, False, reason,
                )
            )
            continue
        b_val, o_val, s_log, sc_log = transform_raw_features(item, profile.ref_supercool_k)
        feats = (
            clamp_z(b_val, profile.brine_mean, profile.brine_std),
            clamp_z(o_val, profile.optical_mean, profile.optical_std),
            clamp_z(s_log, profile.seed_log_mean, profile.seed_log_std),
            clamp_z(sc_log, profile.supercool_log_mean, profile.supercool_log_std),
        )
        valid_cnt += 1
        scaled.append(
            ScaledCryoSample(
                item.tank_code, item.chill_stage, item.probe_seq, item.sample_ts_ms,
                item.shard_id, rule.version_id, feats, item.l_menthol_kg, 1.0, True, "",
            )
        )
    audit = SentinelAudit(len(readings), valid_cnt, empty_cnt, frost_cnt, tuple(sorted(rejected_keys)))
    return tuple(scaled), audit
