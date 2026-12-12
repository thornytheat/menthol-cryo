"""Standard-library HTTP API service for L-menthol crystallization batch alignment."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from menthol_cryo.menthol_replay.service import MentholReplayService
from menthol_cryo.oil_chunker.contracts import BathProbeReading, WindowPolicy
from menthol_cryo.tank_journal.contracts import (
    ConcurrencyConflictError,
    DuplicateBatchError,
    RuleVersionError,
)
from menthol_cryo.tank_journal.service import TankJournalService

REGISTERED_ROUTES = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active process rule version"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "POST", "path": "/api/tanks/batches", "summary": "Submit cryogenic bath batch for alignment"},
    {"method": "GET", "path": "/api/tanks/checkpoints", "summary": "Query tank checkpoints and CAS revisions"},
    {"method": "POST", "path": "/api/tanks/versions/rollback", "summary": "Rollback active rule version and reset accumulators"},
    {"method": "POST", "path": "/api/tanks/reconcile", "summary": "Run five-mode equivalence and yield reconciliation"},
)


class CryoHttpApp:
    """Testable WSGI-free JSON router dispatching HTTP requests directly onto MentholReplayService."""

    def __init__(self, replay_service: MentholReplayService | None = None) -> None:
        self.replay = replay_service or MentholReplayService()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes | dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        try:
            payload = self._decode_body(body)
            if method == "GET" and path == "/healthz":
                rule = self.replay.journal.active_rule_version()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "active_version": rule.version_id,
                    "journal_mode": self.replay.journal.journal_mode,
                }
            if method == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(REGISTERED_ROUTES)}
            if method == "POST" and path == "/api/tanks/batches":
                return self._handle_submit_batch(payload)
            if method == "GET" and path == "/api/tanks/checkpoints":
                return self._handle_get_checkpoints(query)
            if method == "POST" and path == "/api/tanks/versions/rollback":
                return self._handle_rollback_version(payload)
            if method == "POST" and path == "/api/tanks/reconcile":
                return self._handle_reconcile(payload)
            return int(HTTPStatus.NOT_FOUND), {"error": f"Route not found: {method} {path}"}
        except (DuplicateBatchError, ConcurrencyConflictError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc)}
        except (RuleVersionError, ValueError, KeyError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}

    @staticmethod
    def _decode_body(body: bytes | dict[str, Any] | None) -> dict[str, Any]:
        if body is None:
            return {}
        if isinstance(body, dict):
            return body
        text = body.decode("utf-8").strip()
        if not text:
            return {}
        loaded = json.loads(text)
        if not isinstance(loaded, dict):
            raise ValueError("JSON body must be an object.")
        return loaded

    def _parse_window_and_readings(self, payload: dict[str, Any]) -> tuple[WindowPolicy, list[BathProbeReading]]:
        raw_readings = payload.get("readings", [])
        if not isinstance(raw_readings, list):
            raise ValueError("readings must be a JSON list.")
        readings = [BathProbeReading.from_dict(item) for item in raw_readings]
        raw_win = payload.get("window", {})
        if not isinstance(raw_win, dict):
            raise ValueError("window must be a JSON object.")
        if raw_win:
            window = WindowPolicy(
                start_ts_ms=int(raw_win["start_ts_ms"]),
                end_ts_ms=int(raw_win["end_ts_ms"]),
                microbatch_size=int(raw_win.get("microbatch_size", 8)),
                pad_to_capacity=bool(raw_win.get("pad_to_capacity", False)),
            )
        else:
            ts_list = [r.sample_ts_ms for r in readings] or [1_700_000_000_000]
            window = WindowPolicy(
                start_ts_ms=min(ts_list),
                end_ts_ms=max(ts_list) + 1000,
                microbatch_size=int(payload.get("microbatch_size", 8)),
            )
        return window, readings

    def _handle_submit_batch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        tank_code = str(payload["tank_code"])
        batch_card = str(payload["batch_card"])
        rule_version = payload.get("rule_version")
        window, readings = self._parse_window_and_readings(payload)
        summary = self.replay.process_batch(
            tank_code=tank_code,
            batch_card=batch_card,
            readings=readings,
            window=window,
            rule_version=str(rule_version) if rule_version is not None else None,
        )
        return int(HTTPStatus.OK), summary.as_dict()

    def _handle_get_checkpoints(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        tank_filter = query.get("tank_code", [None])[0]
        if tank_filter:
            ckpt = self.replay.journal.load_checkpoint(tank_filter)
            if ckpt is None:
                return int(HTTPStatus.NOT_FOUND), {"error": f"No checkpoint for tank {tank_filter}"}
            return int(HTTPStatus.OK), {"checkpoint": ckpt.as_dict()}
        checkpoints = [c.as_dict() for c in self.replay.journal.list_checkpoints()]
        return int(HTTPStatus.OK), {"checkpoints": checkpoints, "count": len(checkpoints)}

    def _handle_rollback_version(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target = str(payload["target_version"])
        reason = str(payload.get("reason", "http_api_rollback"))
        report = self.replay.arbiter.rollback_process_rule(target_version_id=target, reason=reason)
        return int(HTTPStatus.OK), {
            "rolled_back_version": report.rolled_back_version,
            "active_version": report.active_version,
            "reset_tanks": list(report.reset_tanks),
            "reason": report.reason,
        }

    def _handle_reconcile(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        window, readings = self._parse_window_and_readings(payload)
        report = self.replay.run_five_mode_equivalence(readings=readings, window=window)
        return int(HTTPStatus.OK), report.as_dict()


def build_http_server(
    host: str = "127.0.0.1",
    port: int = 18605,
    app: CryoHttpApp | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port serving CryoHttpApp."""
    active_app = app or CryoHttpApp(
        MentholReplayService(
            journal=TankJournalService(db_path=os.environ.get("MENTHOL_CRYO_DB", ":memory:"))
        )
    )

    class _CryoRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, data = active_app.dispatch("GET", self.path)
            self._send_json(status, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status, data = active_app.dispatch("POST", self.path, raw)
            self._send_json(status, data)

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _CryoRequestHandler)
