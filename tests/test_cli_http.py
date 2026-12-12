"""CLI and HTTP API tests including real-port ThreadingHTTPServer smoke verification."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from menthol_cryo.cli import main as cli_main
from menthol_cryo.http_api import CryoHttpApp, build_http_server
from menthol_cryo.menthol_replay import MentholReplayService, generate_synthetic_cryo_readings
from menthol_cryo.tank_journal import ProcessRuleVersion


def _reading_dicts(count: int = 12) -> list[dict[str, object]]:
    items = generate_synthetic_cryo_readings(count=count, tank_code="CRYO-HTTP-01")
    return [
        {
            "tank_code": r.tank_code,
            "chill_stage": r.chill_stage,
            "probe_seq": r.probe_seq,
            "sample_ts_ms": r.sample_ts_ms,
            "brine_temp_c": r.brine_temp_c,
            "optical_rot_deg": r.optical_rot_deg,
            "seed_dose_g": r.seed_dose_g,
            "supercool_k": r.supercool_k,
            "l_menthol_kg": r.l_menthol_kg,
            "valid_mask": r.valid_mask,
            "shard_id": r.shard_id,
        }
        for r in items
    ]


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_structured_reconcile_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["active_version"], "cryo-rule-v1")
        self.assertTrue(data["reconcile_digest"]["conserved"])
        self.assertGreaterEqual(data["quarantine_count"], 1)

    def test_cli_bench_outputs_throughput_p95_and_peak_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "240", "--batch-size", "32"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["items"], 240)
        self.assertGreater(data["items_per_sec"], 0.0)
        self.assertGreater(data["peak_memory_kb"], 0.0)
        self.assertTrue(data["linear_verified"])

    def test_cli_fault_replay_confirms_five_mode_equivalence_and_version_isolation(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay", "--items", "20"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_digests_identical"])
        self.assertTrue(data["all_weights_identical"])
        self.assertTrue(data["version_swap_rejected_stale"])

    def test_http_direct_dispatch_batches_checkpoints_and_reconcile(self) -> None:
        service = MentholReplayService()
        app = CryoHttpApp(service)
        try:
            st_h, health = app.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ok")

            st_r, routes = app.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 5)

            readings = _reading_dicts(12)
            st_b, batch_res = app.dispatch(
                "POST",
                "/api/tanks/batches",
                {"tank_code": "CRYO-HTTP-01", "batch_card": "HTTP-CARD-01", "readings": readings},
            )
            self.assertEqual(st_b, 200)
            self.assertTrue(batch_res["step_applied"])

            st_c, ckpt_res = app.dispatch("GET", "/api/tanks/checkpoints?tank_code=CRYO-HTTP-01")
            self.assertEqual(st_c, 200)
            self.assertEqual(ckpt_res["checkpoint"]["revision"], 1)

            st_rec, rec_res = app.dispatch("POST", "/api/tanks/reconcile", {"readings": readings})
            self.assertEqual(st_rec, 200)
            self.assertTrue(rec_res["all_digests_identical"])
        finally:
            service.journal.close()

    def test_http_direct_dispatch_version_rollback_endpoint(self) -> None:
        service = MentholReplayService()
        service.journal.register_rule_version(ProcessRuleVersion(version_id="cryo-rule-v2", created_at_ms=2000), activate=True)
        app = CryoHttpApp(service)
        try:
            st, body = app.dispatch(
                "POST",
                "/api/tanks/versions/rollback",
                {"target_version": "cryo-rule-v1", "reason": "api_test_rollback"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(body["active_version"], "cryo-rule-v1")
            self.assertEqual(body["rolled_back_version"], "cryo-rule-v2")
        finally:
            service.journal.close()

    def test_real_port_threading_http_server_smoke(self) -> None:
        service = MentholReplayService()
        app = CryoHttpApp(service)
        server = build_http_server(host="127.0.0.1", port=0, app=app)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            payload = json.dumps(
                {"tank_code": "CRYO-HTTP-01", "batch_card": "SMOKE-01", "readings": _reading_dicts(9)}
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/tanks/batches",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["batch_card"], "SMOKE-01")
                self.assertTrue(data["reconcile_digest"]["conserved"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            service.journal.close()


if __name__ == "__main__":
    unittest.main()
