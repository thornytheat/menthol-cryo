"""Unit tests for coolant_accum microbatch accumulation, global L2 clipping, and version isolation."""

from __future__ import annotations

import math
import unittest

from menthol_cryo.chiral_scaler import ChiralScalerService
from menthol_cryo.coolant_accum import AccumScheduleConfig, CoolantAccumService
from menthol_cryo.crystal_fold import CrystalFoldService
from menthol_cryo.oil_chunker import BathProbeReading, OilChunkerService, WindowPolicy
from menthol_cryo.tank_journal import ProcessRuleVersion, RuleVersionError, TankJournalService


def _readings(n: int = 12) -> list[BathProbeReading]:
    base_ts = 1_700_000_000_000
    return [
        BathProbeReading(
            "CRYO-T01", "NUCLEATION", i + 1, base_ts + i * 1000,
            -18.0 - (i % 5) * 0.8, -41.0 - (i % 4) * 1.1,
            35.0 + i * 2.0, 8.5 + (i % 3) * 1.2, 120.0 + i * 1.5, True,
        )
        for i in range(n)
    ]


class TestCoolantAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.chunker = OilChunkerService()
        self.scaler = ChiralScalerService()
        self.folder = CrystalFoldService()
        self.base_ts = 1_700_000_000_000

    def test_microbatch_accumulation_equals_full_batch_step_with_clipping(self) -> None:
        raw = _readings(12)
        rule = ProcessRuleVersion(version_id="cryo-rule-v1")
        profile = self.scaler.fit_profile(raw, rule)
        cfg_full = AccumScheduleConfig(base_lr=0.02, seed_decay_rate=0.95, max_grad_norm=2.5, target_accum_microbatches=1)
        cfg_micro = AccumScheduleConfig(base_lr=0.02, seed_decay_rate=0.95, max_grad_norm=2.5, target_accum_microbatches=3)

        j_full = TankJournalService(":memory:")
        a_full = CoolantAccumService(j_full, self.folder, cfg_full)
        win_full = WindowPolicy(self.base_ts, self.base_ts + 20_000, microbatch_size=12)
        _, s_full = self.scaler.scale_sequence(self.chunker.build_microbatches(raw, win_full).slices, rule, profile)
        pkt_full = self.folder.fold_microbatch(s_full[0], a_full.get_state("CRYO-T01").weights)
        rep_full = a_full.accumulate_packet("CRYO-T01", pkt_full, commit_now=True, timestamp_ms=5000)

        j_micro = TankJournalService(":memory:")
        a_micro = CoolantAccumService(j_micro, self.folder, cfg_micro)
        win_micro = WindowPolicy(self.base_ts, self.base_ts + 20_000, microbatch_size=4)
        _, s_micro = self.scaler.scale_sequence(self.chunker.build_microbatches(raw, win_micro).slices, rule, profile)
        init_w = a_micro.get_state("CRYO-T01").weights
        rep_last = None
        for idx, sb in enumerate(s_micro):
            pkt = self.folder.fold_microbatch(sb, init_w)
            rep_last = a_micro.accumulate_packet("CRYO-T01", pkt, commit_now=(idx == 2), timestamp_ms=5000)
            if idx < 2:
                self.assertFalse(rep_last.applied)

        assert rep_last is not None
        self.assertTrue(rep_full.was_clipped)
        self.assertTrue(rep_last.was_clipped)
        self.assertEqual(rep_full.updated_weights, rep_last.updated_weights)
        self.assertEqual(rep_full.clipped_grad_norm, rep_last.clipped_grad_norm)
        self.assertEqual(rep_full.cumulative_yield_kg, rep_last.cumulative_yield_kg)
        j_full.close()
        j_micro.close()

    def test_seed_decay_learning_rate_decreases_across_steps_and_respects_floor(self) -> None:
        journal = TankJournalService(":memory:")
        cfg = AccumScheduleConfig(base_lr=0.05, seed_decay_rate=0.5, min_lr=0.02, max_grad_norm=10.0)
        accum = CoolantAccumService(journal, self.folder, cfg)
        raw = _readings(4)
        rule = journal.active_rule_version()
        win = WindowPolicy(self.base_ts, self.base_ts + 10_000, microbatch_size=4)
        _, scaled = self.scaler.scale_sequence(self.chunker.build_microbatches(raw, win).slices, rule)

        lrs = []
        for step_idx in range(3):
            pkt = self.folder.fold_microbatch(scaled[0], accum.get_state("CRYO-T01").weights)
            rep = accum.accumulate_packet("CRYO-T01", pkt, commit_now=True, timestamp_ms=1000 + step_idx)
            lrs.append(rep.learning_rate)
        self.assertEqual(lrs, [0.05, 0.025, 0.02])
        journal.close()

    def test_global_l2_clipping_bounds_norm_to_max_grad_norm(self) -> None:
        journal = TankJournalService(":memory:")
        cfg = AccumScheduleConfig(base_lr=0.01, max_grad_norm=1.25)
        accum = CoolantAccumService(journal, self.folder, cfg)
        raw = _readings(6)
        rule = journal.active_rule_version()
        win = WindowPolicy(self.base_ts, self.base_ts + 10_000, microbatch_size=6)
        _, scaled = self.scaler.scale_sequence(self.chunker.build_microbatches(raw, win).slices, rule)
        pkt = self.folder.fold_microbatch(scaled[0], accum.get_state("CRYO-T01").weights)
        rep = accum.accumulate_packet("CRYO-T01", pkt, commit_now=True)
        self.assertTrue(rep.was_clipped)
        self.assertLessEqual(rep.clipped_grad_norm, 1.25 + 1e-9)
        self.assertGreater(rep.raw_grad_norm, 1.25)
        journal.close()

    def test_stale_rule_version_packet_rejected_by_accumulator(self) -> None:
        journal = TankJournalService(":memory:")
        accum = CoolantAccumService(journal, self.folder)
        raw = _readings(4)
        rule_v1 = journal.active_rule_version()
        win = WindowPolicy(self.base_ts, self.base_ts + 10_000, microbatch_size=4)
        _, scaled_v1 = self.scaler.scale_sequence(self.chunker.build_microbatches(raw, win).slices, rule_v1)
        stale_pkt = self.folder.fold_microbatch(scaled_v1[0], accum.get_state("CRYO-T01").weights)

        journal.register_rule_version(ProcessRuleVersion(version_id="cryo-rule-v2", created_at_ms=5000), activate=True)
        with self.assertRaises(RuleVersionError):
            accum.accumulate_packet("CRYO-T01", stale_pkt, commit_now=True)
        journal.close()

    def test_reset_all_for_rule_version_clears_buffered_microbatches(self) -> None:
        journal = TankJournalService(":memory:")
        cfg = AccumScheduleConfig(target_accum_microbatches=4)
        accum = CoolantAccumService(journal, self.folder, cfg)
        raw = _readings(4)
        rule = journal.active_rule_version()
        win = WindowPolicy(self.base_ts, self.base_ts + 10_000, microbatch_size=4)
        _, scaled = self.scaler.scale_sequence(self.chunker.build_microbatches(raw, win).slices, rule)
        pkt = self.folder.fold_microbatch(scaled[0], accum.get_state("CRYO-T01").weights)
        accum.accumulate_packet("CRYO-T01", pkt, commit_now=False)
        self.assertEqual(accum.get_state("CRYO-T01").buffered_microbatches, 1)

        journal.register_rule_version(ProcessRuleVersion(version_id="cryo-rule-v2", created_at_ms=9000), activate=True)
        reset_tanks = accum.reset_all_for_rule_version("cryo-rule-v2")
        self.assertEqual(reset_tanks, ["CRYO-T01"])
        st = accum.get_state("CRYO-T01")
        self.assertEqual(st.buffered_microbatches, 0)
        self.assertEqual(st.rule_version, "cryo-rule-v2")
        journal.close()

    def test_reloading_persisted_checkpoint_restores_weights_and_revision(self) -> None:
        journal = TankJournalService(":memory:")
        accum1 = CoolantAccumService(journal, self.folder)
        raw = _readings(4)
        rule = journal.active_rule_version()
        win = WindowPolicy(self.base_ts, self.base_ts + 10_000, microbatch_size=4)
        _, scaled = self.scaler.scale_sequence(self.chunker.build_microbatches(raw, win).slices, rule)
        pkt = self.folder.fold_microbatch(scaled[0], accum1.get_state("CRYO-T01").weights)
        rep = accum1.accumulate_packet("CRYO-T01", pkt, commit_now=True)

        accum2 = CoolantAccumService(journal, self.folder)
        restored = accum2.get_state("CRYO-T01")
        self.assertEqual(restored.weights, rep.updated_weights)
        self.assertEqual(restored.revision, rep.checkpoint_revision)
        self.assertTrue(math.isclose(restored.cumulative_yield_kg, rep.cumulative_yield_kg))
        journal.close()


if __name__ == "__main__":
    unittest.main()
