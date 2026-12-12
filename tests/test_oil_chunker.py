"""Unit tests for oil_chunker cooling window cutoffs, sharding, and empty chill-tube masks."""

from __future__ import annotations

import unittest

from menthol_cryo.oil_chunker import BathProbeReading, OilChunkerService, WindowPolicy


def _reading(seq: int, ts_ms: int, stage: str = "NUCLEATION", tank: str = "CRYO-T01") -> BathProbeReading:
    return BathProbeReading(
        tank_code=tank,
        chill_stage=stage,
        probe_seq=seq,
        sample_ts_ms=ts_ms,
        brine_temp_c=-19.0 - seq * 0.2,
        optical_rot_deg=-43.0,
        seed_dose_g=40.0,
        supercool_k=9.0,
        l_menthol_kg=120.0 + seq,
        valid_mask=True,
    )


class TestOilChunker(unittest.TestCase):
    def setUp(self) -> None:
        self.service = OilChunkerService()

    def test_strict_half_open_window_boundary_cutoff(self) -> None:
        readings = [
            _reading(1, 999),
            _reading(2, 1000),
            _reading(3, 1500),
            _reading(4, 2000),
            _reading(5, 2001),
        ]
        policy = WindowPolicy(start_ts_ms=1000, end_ts_ms=2000, microbatch_size=4)
        kept, before_cnt, after_cnt = self.service.filter_window(readings, policy)
        self.assertEqual([r.probe_seq for r in kept], [2, 3])
        self.assertEqual(before_cnt, 1)
        self.assertEqual(after_cnt, 2)

    def test_canonical_key_sorting_is_permutation_invariant(self) -> None:
        raw = [
            _reading(3, 1300, stage="PRECOOL"),
            _reading(1, 1100, stage="GROWTH"),
            _reading(2, 1200, stage="NUCLEATION"),
            _reading(1, 1050, stage="GROWTH"),
        ]
        policy = WindowPolicy(start_ts_ms=1000, end_ts_ms=2000, microbatch_size=10)
        rep1 = self.service.build_microbatches(raw, policy, sort_canonical=True)
        rep2 = self.service.build_microbatches(list(reversed(raw)), policy, sort_canonical=True)
        keys1 = [r.canonical_key() for r in rep1.slices[0].readings]
        keys2 = [r.canonical_key() for r in rep2.slices[0].readings]
        self.assertEqual(keys1, keys2)
        self.assertEqual(keys1, sorted(keys1))

    def test_padding_empty_chill_tubes_sets_valid_mask_false(self) -> None:
        readings = [_reading(i, 1000 + i * 10) for i in range(1, 6)]
        policy = WindowPolicy(start_ts_ms=1000, end_ts_ms=2000, microbatch_size=4, pad_to_capacity=True)
        rep = self.service.build_microbatches(readings, policy)
        self.assertEqual(len(rep.slices), 2)
        self.assertEqual(rep.slices[0].valid_count, 4)
        self.assertEqual(rep.slices[1].valid_count, 1)
        self.assertEqual(rep.slices[1].padded_count, 3)
        self.assertEqual(rep.padded_slot_count, 3)
        self.assertTrue(all(not r.valid_mask for r in rep.slices[1].readings[1:]))

    def test_sharded_partition_preserves_total_in_window_count(self) -> None:
        readings = [_reading(i, 1000 + i * 10) for i in range(1, 12)]
        policy = WindowPolicy(start_ts_ms=1000, end_ts_ms=2000, microbatch_size=3, pad_to_capacity=True)
        shards = self.service.build_sharded_batches(readings, policy, shard_count=3)
        self.assertEqual(set(shards.keys()), {"shard-0", "shard-1", "shard-2"})
        total_valid = sum(rep.in_window_count for rep in shards.values())
        self.assertEqual(total_valid, 11)
        for sid, rep in shards.items():
            for sl in rep.slices:
                self.assertEqual(sl.shard_id, sid)
                self.assertEqual(len(sl.readings), 3)

    def test_inject_empty_tubes_helper_adds_masked_slots(self) -> None:
        policy = WindowPolicy(start_ts_ms=1000, end_ts_ms=2000, microbatch_size=2)
        rep = self.service.build_microbatches([_reading(1, 1100), _reading(2, 1200)], policy)
        extended = self.service.inject_empty_tubes(rep.slices[0], extra_pad_slots=3, policy=policy)
        self.assertEqual(extended.valid_count, 2)
        self.assertEqual(extended.padded_count, 3)
        self.assertEqual(len(extended.readings), 5)

    def test_invalid_window_or_shard_count_raises_value_error(self) -> None:
        bad_policy = WindowPolicy(start_ts_ms=2000, end_ts_ms=2000, microbatch_size=4)
        with self.assertRaises(ValueError):
            self.service.build_microbatches([_reading(1, 2000)], bad_policy)
        good_policy = WindowPolicy(start_ts_ms=1000, end_ts_ms=2000, microbatch_size=4)
        with self.assertRaises(ValueError):
            self.service.build_sharded_batches([_reading(1, 1100)], good_policy, shard_count=0)


if __name__ == "__main__":
    unittest.main()
