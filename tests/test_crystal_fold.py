"""Unit tests for crystal_fold deterministic canonical-key reduction and associative merging."""

from __future__ import annotations

import random
import unittest

from menthol_cryo.chiral_scaler import ChiralScalerService
from menthol_cryo.crystal_fold import CrystalFoldService
from menthol_cryo.oil_chunker import BathProbeReading, OilChunkerService, WindowPolicy
from menthol_cryo.tank_journal import ProcessRuleVersion


def _sample_batch(count: int = 16) -> list[BathProbeReading]:
    base_ts = 1_700_000_000_000
    return [
        BathProbeReading(
            tank_code="CRYO-T01",
            chill_stage=("PRECOOL", "NUCLEATION", "GROWTH")[i % 3],
            probe_seq=i + 1,
            sample_ts_ms=base_ts + i * 1000,
            brine_temp_c=-18.0 - (i % 6) * 0.7,
            optical_rot_deg=-41.0 - (i % 5) * 0.9,
            seed_dose_g=30.0 + i * 2.5,
            supercool_k=8.0 + (i % 4) * 1.1,
            l_menthol_kg=115.0 + i * 1.35,
            valid_mask=True,
            shard_id=f"shard-{i % 3}",
        )
        for i in range(count)
    ]


class TestCrystalFold(unittest.TestCase):
    def setUp(self) -> None:
        self.chunker = OilChunkerService()
        self.scaler = ChiralScalerService()
        self.folder = CrystalFoldService()
        self.rule = ProcessRuleVersion(version_id="cryo-rule-v1")
        self.weights = (0.85, -0.45, 0.35, 0.60)
        self.base_ts = 1_700_000_000_000

    def test_single_microbatch_and_full_batch_fold_identical(self) -> None:
        readings = _sample_batch(15)
        profile = self.scaler.fit_profile(readings, self.rule)

        def _fold_with_size(size: int):
            win = WindowPolicy(self.base_ts, self.base_ts + 20_000, microbatch_size=size)
            rep = self.chunker.build_microbatches(readings, win)
            _, scaled = self.scaler.scale_sequence(rep.slices, self.rule, profile=profile)
            return self.folder.fold_microbatch_sequence(scaled, self.weights)

        f_single = _fold_with_size(1)
        f_micro = _fold_with_size(4)
        f_full = _fold_with_size(15)

        self.assertEqual(f_single.digest_sha256, f_full.digest_sha256)
        self.assertEqual(f_micro.digest_sha256, f_full.digest_sha256)
        self.assertEqual(f_single.mean_gradient, f_full.mean_gradient)
        self.assertEqual(f_micro.mean_loss, f_full.mean_loss)

    def test_shuffled_and_padded_multi_shard_match_full_batch_exactly(self) -> None:
        readings = _sample_batch(14)
        profile = self.scaler.fit_profile(readings, self.rule)

        win_full = WindowPolicy(self.base_ts, self.base_ts + 20_000, microbatch_size=14)
        _, s_full = self.scaler.scale_sequence(self.chunker.build_microbatches(readings, win_full).slices, self.rule, profile)
        ref = self.folder.fold_microbatch_sequence(s_full, self.weights)

        shuffled = list(readings)
        random.Random(42).shuffle(shuffled)
        win_shuf = WindowPolicy(self.base_ts, self.base_ts + 20_000, microbatch_size=5)
        _, s_shuf = self.scaler.scale_sequence(
            self.chunker.build_microbatches(shuffled, win_shuf, sort_canonical=False).slices, self.rule, profile
        )
        f_shuf = self.folder.fold_microbatch_sequence(s_shuf, self.weights)

        win_shard = WindowPolicy(self.base_ts, self.base_ts + 20_000, microbatch_size=4, pad_to_capacity=True)
        sharded = self.chunker.build_sharded_batches(readings, win_shard, shard_count=3)
        shard_slices = [sl for sid in sorted(sharded) for sl in sharded[sid].slices]
        _, s_shard = self.scaler.scale_sequence(shard_slices, self.rule, profile)
        f_shard = self.folder.fold_microbatch_sequence(s_shard, self.weights)

        self.assertEqual(f_shuf.digest_sha256, ref.digest_sha256)
        self.assertEqual(f_shard.digest_sha256, ref.digest_sha256)
        self.assertEqual(f_shard.mean_gradient, ref.mean_gradient)
        self.assertGreater(f_shard.excluded_slot_count, 0)

    def test_fold_by_shard_groups_and_merges_to_identical_total(self) -> None:
        readings = _sample_batch(12)
        profile = self.scaler.fit_profile(readings, self.rule)
        win = WindowPolicy(self.base_ts, self.base_ts + 20_000, microbatch_size=6)
        _, scaled = self.scaler.scale_sequence(self.chunker.build_microbatches(readings, win).slices, self.rule, profile)
        shard_pkts = self.folder.fold_by_shard(scaled, self.weights)
        self.assertEqual([p.shard_id for p in shard_pkts], ["shard-0", "shard-1", "shard-2"])
        merged = self.folder.merge_packets([p.folded for p in shard_pkts])
        direct = self.folder.fold_microbatch_sequence(scaled, self.weights)
        self.assertEqual(merged.digest_sha256, direct.digest_sha256)

    def test_rescale_packet_halves_sums_while_preserving_mean_gradient(self) -> None:
        readings = _sample_batch(6)
        win = WindowPolicy(self.base_ts, self.base_ts + 10_000, microbatch_size=6)
        _, scaled = self.scaler.scale_sequence(self.chunker.build_microbatches(readings, win).slices, self.rule)
        pkt = self.folder.fold_microbatch(scaled[0], self.weights)
        half = self.folder.rescale_packet(pkt, factor=0.5)
        self.assertAlmostEqual(float(half.weight_sum_q), float(pkt.weight_sum_q) * 0.5, places=9)
        self.assertEqual(half.mean_gradient, pkt.mean_gradient)

    def test_merge_packets_rejects_mismatched_rule_versions(self) -> None:
        readings = _sample_batch(4)
        win = WindowPolicy(self.base_ts, self.base_ts + 10_000, microbatch_size=4)
        rep = self.chunker.build_microbatches(readings, win)
        rule_v2 = ProcessRuleVersion(version_id="cryo-rule-v2")
        p1 = self.folder.fold_microbatch(self.scaler.scale_microbatch(rep.slices[0], self.rule), self.weights)
        p2 = self.folder.fold_microbatch(self.scaler.scale_microbatch(rep.slices[0], rule_v2), self.weights)
        with self.assertRaises(ValueError):
            self.folder.merge_packets([p1, p2])

    def test_all_masked_microbatch_yields_zero_gradient_and_zero_weight(self) -> None:
        masked = [
            BathProbeReading("CRYO-T01", "PAD_TUBE", 1, self.base_ts, -19.0, -42.0, 40.0, 9.0, 120.0, False)
        ]
        win = WindowPolicy(self.base_ts, self.base_ts + 1000, microbatch_size=1)
        rep = self.chunker.build_microbatches(masked, win)
        folded = self.folder.fold_microbatch(self.scaler.scale_microbatch(rep.slices[0], self.rule), self.weights)
        self.assertEqual(folded.active_sample_count, 0)
        self.assertEqual(folded.mean_gradient, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(float(folded.weight_sum_q), 0.0)


if __name__ == "__main__":
    unittest.main()
