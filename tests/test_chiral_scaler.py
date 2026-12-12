"""Unit tests for chiral_scaler cancellation-safe scaling, frost sentinel isolation, and masks."""

from __future__ import annotations

import math
import unittest

from menthol_cryo.chiral_scaler import ChiralScalerService
from menthol_cryo.oil_chunker import BathProbeReading, MicroBatchSlice
from menthol_cryo.tank_journal import ProcessRuleVersion


def _make_reading(
    seq: int,
    brine: float = -18.5,
    optical: float = -42.0,
    seed: float = 40.0,
    supercool: float = 9.0,
    yield_kg: float = 120.0,
    valid_mask: bool = True,
) -> BathProbeReading:
    return BathProbeReading(
        tank_code="CRYO-T01",
        chill_stage="NUCLEATION",
        probe_seq=seq,
        sample_ts_ms=1_700_000_000_000 + seq * 1000,
        brine_temp_c=brine,
        optical_rot_deg=optical,
        seed_dose_g=seed,
        supercool_k=supercool,
        l_menthol_kg=yield_kg,
        valid_mask=valid_mask,
    )


class TestChiralScaler(unittest.TestCase):
    def setUp(self) -> None:
        self.scaler = ChiralScalerService()
        self.rule = ProcessRuleVersion(version_id="cryo-rule-v1")

    def test_shifted_variance_avoids_catastrophic_cancellation_on_large_offset(self) -> None:
        offset = 1e9
        vals = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0]
        mean_v, std_v, guarded = self.scaler.inspect_shifted_stats(vals)
        self.assertFalse(guarded)
        self.assertAlmostEqual(mean_v, offset + 2.5, places=6)
        self.assertAlmostEqual(std_v, math.sqrt(1.25), places=9)

    def test_zero_variance_guard_falls_back_safely_without_div_zero(self) -> None:
        readings = [_make_reading(i, brine=-20.0, optical=-44.0, seed=35.0, supercool=10.0) for i in range(1, 5)]
        profile = self.scaler.fit_profile(readings, self.rule)
        self.assertEqual(profile.brine_std, 1.0)
        self.assertEqual(profile.optical_std, 1.0)
        self.assertIn("brine", profile.zero_variance_guarded)

        sl = MicroBatchSlice(0, "shard-0", tuple(readings), 4, 0)
        scaled = self.scaler.scale_microbatch(sl, self.rule, profile=profile)
        for sample in scaled.samples:
            self.assertEqual(sample.features, (0.0, 0.0, 0.0, 0.0))
            self.assertTrue(sample.is_active)

    def test_empty_tube_mask_has_strict_zero_contribution_to_profile_and_features(self) -> None:
        clean = [
            _make_reading(1, brine=-18.0, optical=-41.0, seed=30.0, supercool=8.0, yield_kg=115.0),
            _make_reading(2, brine=-20.0, optical=-45.0, seed=50.0, supercool=12.0, yield_kg=125.0),
        ]
        padded_slot = _make_reading(
            99, brine=15.0, optical=-10.0, seed=450.0, supercool=30.0, yield_kg=999.0, valid_mask=False
        )
        p_clean = self.scaler.fit_profile(clean, self.rule)
        p_with_pad = self.scaler.fit_profile(clean + [padded_slot], self.rule)
        self.assertEqual(p_clean, p_with_pad)

        sl = MicroBatchSlice(0, "shard-0", tuple(clean + [padded_slot]), 2, 1)
        scaled = self.scaler.scale_microbatch(sl, self.rule, profile=p_with_pad)
        self.assertEqual(scaled.audit.masked_empty_tubes, 1)
        self.assertEqual(scaled.audit.valid_samples, 2)
        pad_out = scaled.samples[-1]
        self.assertFalse(pad_out.is_active)
        self.assertEqual(pad_out.effective_weight, 0.0)
        self.assertEqual(pad_out.features, (0.0, 0.0, 0.0, 0.0))

    def test_frost_sentinel_and_non_finite_readings_are_isolated(self) -> None:
        readings = [
            _make_reading(1, brine=-18.0, optical=-41.0),
            _make_reading(2, brine=-21.0, optical=-44.0),
            _make_reading(3, brine=-999.0, optical=-42.0),
            _make_reading(4, brine=float("nan"), optical=-42.0),
            _make_reading(5, brine=-19.0, optical=12.0),
        ]
        sl = MicroBatchSlice(0, "shard-0", tuple(readings), 5, 0)
        scaled = self.scaler.scale_microbatch(sl, self.rule)
        self.assertEqual(scaled.audit.valid_samples, 2)
        self.assertEqual(scaled.audit.frost_sentinels, 3)
        self.assertEqual(len(scaled.audit.rejected_probe_keys), 3)
        for bad in scaled.samples[2:]:
            self.assertFalse(bad.is_active)
            self.assertEqual(bad.effective_weight, 0.0)

    def test_profile_order_invariance_under_input_permutation(self) -> None:
        readings = [_make_reading(i, brine=-17.0 - i * 0.4, optical=-40.0 - i * 0.7, seed=25.0 + i * 5.0) for i in range(1, 9)]
        p1 = self.scaler.fit_profile(readings, self.rule)
        p2 = self.scaler.fit_profile(list(reversed(readings)), self.rule)
        self.assertEqual(p1, p2)

    def test_profile_rule_version_mismatch_raises_value_error(self) -> None:
        readings = [_make_reading(1), _make_reading(2, brine=-20.0)]
        profile_v1 = self.scaler.fit_profile(readings, self.rule)
        rule_v2 = ProcessRuleVersion(version_id="cryo-rule-v2")
        sl = MicroBatchSlice(0, "shard-0", tuple(readings), 2, 0)
        with self.assertRaises(ValueError):
            self.scaler.scale_microbatch(sl, rule_v2, profile=profile_v1)


if __name__ == "__main__":
    unittest.main()
