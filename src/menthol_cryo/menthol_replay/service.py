"""Orchestration facade for batch reconciliation, five-mode equivalence replay, and benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from menthol_cryo.chiral_scaler.service import ChiralScalerService
from menthol_cryo.coolant_accum.contracts import AccumScheduleConfig
from menthol_cryo.coolant_accum.service import CoolantAccumService
from menthol_cryo.crystal_fold.service import CrystalFoldService
from menthol_cryo.oil_chunker.contracts import BathProbeReading, WindowPolicy
from menthol_cryo.oil_chunker.service import OilChunkerService
from menthol_cryo.purity_arbiter.contracts import DriftPolicy
from menthol_cryo.purity_arbiter.service import PurityArbiterService
from menthol_cryo.tank_journal.contracts import ProcessRuleVersion, RuleVersionError
from menthol_cryo.tank_journal.service import TankJournalService

from .contracts import (
    FiveModeEquivalenceReport,
    PipelineRunSummary,
    ReconcileDigest,
    ScalingBenchReport,
)


def generate_synthetic_cryo_readings(
    count: int = 36,
    tank_code: str = "CRYO-T01",
    base_ts_ms: int = 1_700_000_000_000,
    include_sentinels: bool = False,
    include_mixed_shard: bool = False,
) -> list[BathProbeReading]:
    """Generate realistic L-menthol cryogenic crystallization bath probe telemetry."""
    stages = ("PRECOOL", "NUCLEATION", "GROWTH")
    readings: list[BathProbeReading] = []
    for idx in range(count):
        shard = f"shard-{idx % 3}"
        yield_kg = round(118.0 + (idx % 6) * 1.65 + math.sin(idx * 0.5) * 2.1, 6)
        if include_mixed_shard and shard == "shard-2":
            yield_kg = round(yield_kg * 2.45, 6)
        readings.append(
            BathProbeReading(
                tank_code=tank_code,
                chill_stage=stages[idx % 3],
                probe_seq=idx + 1,
                sample_ts_ms=base_ts_ms + idx * 1000,
                brine_temp_c=round(-18.5 - (idx % 9) * 0.75 + math.sin(idx * 0.31) * 0.6, 4),
                optical_rot_deg=round(-42.0 - (idx % 7) * 0.85 + math.cos(idx * 0.27) * 0.5, 4),
                seed_dose_g=round(32.0 + (idx % 11) * 3.2, 4),
                supercool_k=round(8.4 + (idx % 8) * 0.9, 4),
                l_menthol_kg=yield_kg,
                valid_mask=True,
                shard_id=shard,
            )
        )
    if include_sentinels:
        readings.append(
            BathProbeReading(
                tank_code, "NUCLEATION", count + 10, base_ts_ms + 500,
                -999.0, -41.0, 40.0, 9.0, 120.0, True, "shard-0",
            )
        )
    return readings


class MentholReplayService:
    """Coordinates all crystallization modules for reconciled runs, fault replays, and benchmarks."""

    def __init__(
        self,
        journal: TankJournalService | None = None,
        drift_policy: DriftPolicy | None = None,
        accum_config: AccumScheduleConfig | None = None,
    ) -> None:
        self.journal = journal or TankJournalService(db_path=":memory:")
        self.chunker = OilChunkerService()
        self.scaler = ChiralScalerService()
        self.folder = CrystalFoldService()
        self.accum = CoolantAccumService(self.journal, self.folder, accum_config or AccumScheduleConfig())
        self.arbiter = PurityArbiterService(self.journal, self.accum, drift_policy or DriftPolicy())

    def process_batch(
        self,
        tank_code: str,
        batch_card: str,
        readings: Sequence[BathProbeReading],
        window: WindowPolicy,
        rule_version: str | None = None,
        timestamp_ms: int | None = None,
    ) -> PipelineRunSummary:
        active_rule = self.journal.active_rule_version()
        if rule_version is not None and rule_version != active_rule.version_id:
            raise RuleVersionError(f"Submitted rule_version {rule_version} does not match active {active_rule.version_id}.")

        chunk_report = self.chunker.build_microbatches(readings, policy=window, sort_canonical=True)
        _, scaled_batches = self.scaler.scale_sequence(chunk_report.slices, rule=active_rule)
        state = self.accum.get_state(tank_code)

        existing_commit = self.journal.get_batch_commit(tank_code, batch_card)
        if existing_commit is not None and existing_commit.rule_version == active_rule.version_id:
            active_yield = round(sum(s.target_l_menthol_kg for b in scaled_batches for s in b.samples if s.is_active), 9)
            reconcile = ReconcileDigest(
                tank_code, batch_card, active_rule.version_id, len(readings), chunk_report.in_window_count,
                existing_commit.sample_count,
                sum(b.audit.masked_empty_tubes for b in scaled_batches),
                sum(b.audit.frost_sentinels for b in scaled_batches),
                active_yield, active_yield, 0.0, existing_commit.digest_sha256, True,
            )
            return PipelineRunSummary(
                tank_code, batch_card, active_rule.version_id, existing_commit.verdict_status,
                0.0, 0, state.revision, False, state.weights, reconcile,
            )

        if scaled_batches:
            folded = self.folder.fold_microbatch_sequence(scaled_batches, weights=state.weights)
            shard_packets = self.folder.fold_by_shard(scaled_batches, weights=state.weights)
        else:
            pad_only = [BathProbeReading(tank_code, "PAD_TUBE", 0, window.start_ts_ms, 0.0, -20.0, 0.0, 0.0, 0.0, False)]
            pad_rep = self.chunker.build_microbatches(pad_only, policy=window)
            folded = self.folder.fold_microbatch(self.scaler.scale_microbatch(pad_rep.slices[0], active_rule), state.weights)
            shard_packets = []

        verdict = self.arbiter.evaluate_and_commit_batch(tank_code, batch_card, folded, shard_packets, timestamp_ms)
        if verdict.status in ("accepted", "accepted_with_quarantine") and not verdict.already_committed:
            step = self.accum.accumulate_packet(tank_code, verdict.adjusted_gradient, commit_now=True, timestamp_ms=timestamp_ms)
            step_applied, updated_weights, revision, post_yield = step.applied, step.updated_weights, step.checkpoint_revision, step.step_yield_kg
        else:
            cur = self.accum.get_state(tank_code)
            step_applied, updated_weights, revision, post_yield = False, cur.weights, cur.revision, float(verdict.adjusted_gradient.yield_sum_q)

        pre_yield = round(float(verdict.adjusted_gradient.yield_sum_q), 9)
        post_r = round(post_yield, 9)
        residual = round(abs(pre_yield - post_r), 12)
        reconcile = ReconcileDigest(
            tank_code, batch_card, active_rule.version_id, len(readings), chunk_report.in_window_count,
            verdict.adjusted_gradient.active_sample_count,
            sum(b.audit.masked_empty_tubes for b in scaled_batches),
            sum(b.audit.frost_sentinels for b in scaled_batches),
            pre_yield, post_r, residual, verdict.adjusted_gradient.digest_sha256, residual <= 1e-9,
        )
        return PipelineRunSummary(
            tank_code, batch_card, active_rule.version_id, verdict.status, verdict.drift_ratio,
            len(verdict.quarantine_tickets), revision, step_applied, updated_weights, reconcile,
        )

    def run_five_mode_equivalence(
        self,
        readings: Sequence[BathProbeReading],
        window: WindowPolicy,
    ) -> FiveModeEquivalenceReport:
        """Replay single, microbatch, full-batch, shuffled, and padded multi-shard paths."""
        active_rule = self.journal.active_rule_version()
        profile = self.scaler.fit_profile(readings, rule=active_rule)
        init_w = (0.85, -0.45, 0.35, 0.60)

        def _exec(slices_seq: Sequence[object]) -> tuple[str, tuple[float, float, float, float], tuple[float, float, float, float]]:
            iso_j = TankJournalService(db_path=":memory:", bootstrap_default_rule=False)
            iso_j.register_rule_version(active_rule, activate=True)
            iso_a = CoolantAccumService(
                iso_j, self.folder,
                AccumScheduleConfig(base_lr=0.015, seed_decay_rate=0.95, max_grad_norm=4.0, target_accum_microbatches=max(1, len(slices_seq))),
            )
            _, scaled = self.scaler.scale_sequence(slices_seq, rule=active_rule, profile=profile)
            pkts = [self.folder.fold_microbatch(sb, weights=init_w) for sb in scaled]
            merged = self.folder.merge_packets(pkts)
            for idx, pkt in enumerate(pkts):
                iso_a.accumulate_packet("EQUIV-T01", pkt, commit_now=(idx == len(pkts) - 1), timestamp_ms=window.start_ts_ms + 100)
            w_out = iso_a.get_state("EQUIV-T01").weights
            iso_j.close()
            return merged.digest_sha256, merged.mean_gradient, w_out

        shuffled = list(readings)
        random.Random(1706).shuffle(shuffled)
        sharded_map = self.chunker.build_sharded_batches(
            readings, WindowPolicy(window.start_ts_ms, window.end_ts_ms, microbatch_size=5, pad_to_capacity=True), shard_count=3
        )
        full_rep = self.chunker.build_microbatches(readings, WindowPolicy(window.start_ts_ms, window.end_ts_ms, microbatch_size=max(1, len(readings))))
        modes = {
            "single": _exec(self.chunker.build_microbatches(readings, WindowPolicy(window.start_ts_ms, window.end_ts_ms, 1)).slices),
            "microbatch": _exec(self.chunker.build_microbatches(readings, WindowPolicy(window.start_ts_ms, window.end_ts_ms, 4)).slices),
            "full_batch": _exec(full_rep.slices),
            "shuffled": _exec(self.chunker.build_microbatches(shuffled, WindowPolicy(window.start_ts_ms, window.end_ts_ms, 5), sort_canonical=False).slices),
            "padded_multi_shard": _exec([sl for sid in sorted(sharded_map) for sl in sharded_map[sid].slices]),
        }
        ref_dig, ref_g, ref_w = modes["full_batch"]
        digests = {k: v[0] for k, v in modes.items()}
        weights_map = {k: list(v[2]) for k, v in modes.items()}
        max_g = max(max(abs(a - b) for a, b in zip(v[1], ref_g)) for v in modes.values())
        max_w = max(max(abs(a - b) for a, b in zip(v[2], ref_w)) for v in modes.values())
        return FiveModeEquivalenceReport(
            active_rule.version_id, full_rep.in_window_count, digests, weights_map,
            max_g, max_w, len(set(digests.values())) == 1 and ref_dig in digests.values(),
            max_w == 0.0, self._verify_version_swap_isolation(readings[:6], window),
        )

    def _verify_version_swap_isolation(self, sample_readings: Sequence[BathProbeReading], window: WindowPolicy) -> bool:
        iso_j = TankJournalService(db_path=":memory:", bootstrap_default_rule=False)
        r1 = iso_j.register_rule_version(ProcessRuleVersion(version_id="cryo-v1", created_at_ms=1000), activate=True)
        r2 = iso_j.register_rule_version(ProcessRuleVersion(version_id="cryo-v2", created_at_ms=2000), activate=True)
        iso_a = CoolantAccumService(iso_j, self.folder)
        iso_arb = PurityArbiterService(iso_j, iso_a)
        rep = self.chunker.build_microbatches(sample_readings, policy=window)
        _, scaled_v2 = self.scaler.scale_sequence(rep.slices, rule=r2)
        stale_v2 = self.folder.fold_microbatch_sequence(scaled_v2, weights=(0.85, -0.45, 0.35, 0.60))
        iso_arb.rollback_process_rule(r1.version_id, reason="fault_replay_check")
        rejected = False
        try:
            iso_a.accumulate_packet("ISO-T01", stale_v2, commit_now=True)
        except RuleVersionError:
            rejected = True
        iso_j.close()
        return rejected

    def run_scaling_benchmark(self, items: int = 1000, batch_size: int = 32) -> ScalingBenchReport:
        """Measure throughput, P95 batch latency, tracemalloc peak KB, and O(N) scaling ratio."""
        active_rule = self.journal.active_rule_version()
        base_ts = 1_700_000_000_000
        readings = generate_synthetic_cryo_readings(count=items, base_ts_ms=base_ts)
        window = WindowPolicy(base_ts, base_ts + (items + 10) * 1000, microbatch_size=batch_size)

        tracemalloc.start()
        t0 = time.perf_counter()
        chunk_rep = self.chunker.build_microbatches(readings, policy=window)
        profile = self.scaler.fit_profile(readings, rule=active_rule)
        latencies: list[float] = []
        packets = []
        for sl in chunk_rep.slices:
            b0 = time.perf_counter()
            packets.append(self.folder.fold_microbatch(self.scaler.scale_microbatch(sl, active_rule, profile), (0.85, -0.45, 0.35, 0.60)))
            latencies.append((time.perf_counter() - b0) * 1000.0)
        if packets:
            self.folder.merge_packets(packets)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies.sort()
        p95_ms = latencies[min(len(latencies) - 1, max(0, int(math.ceil(0.95 * len(latencies))) - 1))] if latencies else 0.0
        small_n = max(100, items // 4)
        small_ms = self._time_single_fold_run(small_n, batch_size, active_rule)
        large_ms = self._time_single_fold_run(small_n * 4, batch_size, active_rule)
        ratio = large_ms / max(small_ms, 1e-4)
        return ScalingBenchReport(
            items, batch_size, round(elapsed_ms, 3), round(items / max(elapsed_ms / 1000.0, 1e-6), 2),
            round(p95_ms, 4), round(peak_bytes / 1024.0, 2), round(small_ms, 3),
            round(large_ms, 3), round(ratio, 3), ratio < 8.5,
        )

    def _time_single_fold_run(self, count: int, batch_size: int, rule: ProcessRuleVersion) -> float:
        base_ts = 1_700_000_000_000
        data = generate_synthetic_cryo_readings(count=count, base_ts_ms=base_ts)
        win = WindowPolicy(base_ts, base_ts + (count + 5) * 1000, microbatch_size=batch_size)
        t0 = time.perf_counter()
        rep = self.chunker.build_microbatches(data, policy=win)
        _, scaled = self.scaler.scale_sequence(rep.slices, rule=rule)
        if scaled:
            self.folder.fold_microbatch_sequence(scaled, weights=(0.85, -0.45, 0.35, 0.60))
        return (time.perf_counter() - t0) * 1000.0
