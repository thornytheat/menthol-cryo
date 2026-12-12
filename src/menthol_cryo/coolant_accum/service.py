"""Public service facade for microbatch gradient accumulation and checkpointed step updates."""

from __future__ import annotations

import time

from menthol_cryo.crystal_fold.contracts import FoldedTankGradient
from menthol_cryo.crystal_fold.service import CrystalFoldService
from menthol_cryo.tank_journal.contracts import RuleVersionError, TankCheckpoint
from menthol_cryo.tank_journal.service import TankJournalService

from .chill_stepper import (
    DEFAULT_INITIAL_WEIGHTS,
    TankAccumBuffer,
    apply_weight_step,
    clip_gradient_l2,
    compute_scheduled_lr,
)
from .contracts import AccumScheduleConfig, AccumulatorState, StepUpdateReport


class CoolantAccumService:
    """Accumulates folded tank gradients, clips post-accumulation, and commits CAS checkpoints."""

    def __init__(
        self,
        journal: TankJournalService,
        fold_service: CrystalFoldService | None = None,
        config: AccumScheduleConfig | None = None,
    ) -> None:
        self._journal = journal
        self._fold = fold_service or CrystalFoldService()
        self._config = config or AccumScheduleConfig()
        self._config.validate()
        self._buffers: dict[str, TankAccumBuffer] = {}

    @property
    def config(self) -> AccumScheduleConfig:
        return self._config

    def _get_or_init_buffer(self, tank_code: str) -> TankAccumBuffer:
        active_ver = self._journal.active_rule_version().version_id
        buf = self._buffers.get(tank_code)
        ckpt = self._journal.load_checkpoint(tank_code) if (buf is None or buf.rule_version != active_ver) else None
        if buf is None:
            if ckpt is not None and ckpt.rule_version == active_ver:
                buf = TankAccumBuffer(tank_code, active_ver, ckpt.weights, ckpt.step_index, ckpt.revision, ckpt.cumulative_yield_kg)
            else:
                buf = TankAccumBuffer(tank_code, active_ver, DEFAULT_INITIAL_WEIGHTS, 0, ckpt.revision if ckpt else 0, 0.0)
            self._buffers[tank_code] = buf
        elif buf.rule_version != active_ver:
            buf.reset_for_version(active_ver, DEFAULT_INITIAL_WEIGHTS, 0, ckpt.revision if ckpt else buf.revision, 0.0)
        return buf

    def get_state(self, tank_code: str) -> AccumulatorState:
        buf = self._get_or_init_buffer(tank_code)
        return AccumulatorState(
            buf.tank_code, buf.rule_version, buf.weights, buf.step_index, buf.revision,
            buf.cumulative_yield_kg, buf.buffered_count, buf.buffered_samples, buf.buffered_weight,
        )

    def _noop_report(self, tank_code: str, buf: TankAccumBuffer, digest: str) -> StepUpdateReport:
        return StepUpdateReport(
            tank_code, buf.rule_version, False, buf.step_index, buf.revision,
            compute_scheduled_lr(buf.step_index, self._config), 0.0, 0.0, False,
            buf.weights, buf.weights, 0.0, buf.cumulative_yield_kg, digest,
        )

    def accumulate_packet(
        self,
        tank_code: str,
        packet: FoldedTankGradient,
        commit_now: bool = False,
        timestamp_ms: int | None = None,
    ) -> StepUpdateReport:
        active_ver = self._journal.active_rule_version().version_id
        if packet.rule_version != active_ver:
            raise RuleVersionError(f"Packet rule_version {packet.rule_version} rejected; active rule is {active_ver}.")
        buf = self._get_or_init_buffer(tank_code)
        buf.push(packet)
        if commit_now or buf.buffered_count >= self._config.target_accum_microbatches:
            return self.flush_step(tank_code=tank_code, timestamp_ms=timestamp_ms)
        return self._noop_report(tank_code, buf, packet.digest_sha256)

    def flush_step(self, tank_code: str, timestamp_ms: int | None = None) -> StepUpdateReport:
        active_ver = self._journal.active_rule_version().version_id
        buf = self._get_or_init_buffer(tank_code)
        merged = buf.drain_merged(self._fold)
        if merged is None or merged.active_sample_count == 0:
            return self._noop_report(tank_code, buf, merged.digest_sha256 if merged else "")

        lr = compute_scheduled_lr(buf.step_index, self._config)
        clipped_grad, raw_norm, clipped_norm, was_clipped = clip_gradient_l2(merged.mean_gradient, self._config.max_grad_norm)
        prev_weights = buf.weights
        next_weights = apply_weight_step(prev_weights, clipped_grad, learning_rate=lr)
        step_yield = float(merged.yield_sum_q)
        next_cum_yield = round(buf.cumulative_yield_kg + step_yield, 12)
        now_ms = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)

        ckpt = TankCheckpoint(
            tank_code, active_ver, buf.revision, next_weights,
            buf.step_index + 1, next_cum_yield, merged.digest_sha256, now_ms,
        )
        persisted = self._journal.save_checkpoint(ckpt, expected_revision=buf.revision)
        buf.weights, buf.step_index, buf.revision, buf.cumulative_yield_kg = (
            persisted.weights, persisted.step_index, persisted.revision, persisted.cumulative_yield_kg
        )
        return StepUpdateReport(
            tank_code, persisted.rule_version, True, persisted.step_index, persisted.revision,
            lr, raw_norm, clipped_norm, was_clipped, prev_weights, persisted.weights,
            step_yield, persisted.cumulative_yield_kg, persisted.digest_sha256,
        )

    def adjust_yield_after_retraction(
        self,
        tank_code: str,
        delta_yield_kg: float,
        digest_sha256: str,
        timestamp_ms: int | None = None,
    ) -> TankCheckpoint:
        active_ver = self._journal.active_rule_version().version_id
        buf = self._get_or_init_buffer(tank_code)
        next_cum = round(max(0.0, buf.cumulative_yield_kg + delta_yield_kg), 12)
        now_ms = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        ckpt = TankCheckpoint(tank_code, active_ver, buf.revision, buf.weights, buf.step_index, next_cum, digest_sha256, now_ms)
        persisted = self._journal.save_checkpoint(ckpt, expected_revision=buf.revision)
        buf.revision, buf.cumulative_yield_kg = persisted.revision, persisted.cumulative_yield_kg
        return persisted

    def reset_all_for_rule_version(self, target_version_id: str) -> list[str]:
        known_tanks = sorted(set(self._buffers.keys()) | {c.tank_code for c in self._journal.list_checkpoints()})
        for tank_code in known_tanks:
            ckpt = self._journal.load_checkpoint(tank_code)
            rev = ckpt.revision if ckpt is not None else 0
            if tank_code in self._buffers:
                self._buffers[tank_code].reset_for_version(target_version_id, DEFAULT_INITIAL_WEIGHTS, 0, rev, 0.0)
            else:
                self._buffers[tank_code] = TankAccumBuffer(tank_code, target_version_id, DEFAULT_INITIAL_WEIGHTS, 0, rev, 0.0)
        return known_tanks
