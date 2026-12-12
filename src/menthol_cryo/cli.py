"""Command-line entry point for demo runs, O(N) benchmarks, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from menthol_cryo.http_api import CryoHttpApp, build_http_server
from menthol_cryo.menthol_replay.service import MentholReplayService, generate_synthetic_cryo_readings
from menthol_cryo.oil_chunker.contracts import WindowPolicy
from menthol_cryo.tank_journal.service import TankJournalService


def run_demo_command(db_path: str = ":memory:") -> dict[str, object]:
    """Execute end-to-end cryogenic crystallization pipeline on a realistic multi-shard batch."""
    journal = TankJournalService(db_path=db_path)
    service = MentholReplayService(journal=journal)
    base_ts = 1_700_000_000_000
    readings = generate_synthetic_cryo_readings(
        count=36,
        tank_code="CRYO-T01",
        base_ts_ms=base_ts,
        include_sentinels=True,
        include_mixed_shard=True,
    )
    window = WindowPolicy(
        start_ts_ms=base_ts,
        end_ts_ms=base_ts + 40_000,
        microbatch_size=6,
        pad_to_capacity=True,
    )
    summary = service.process_batch(
        tank_code="CRYO-T01",
        batch_card="CARD-20261211-001",
        readings=readings,
        window=window,
    )
    journal.close()
    return summary.as_dict()


def run_bench_command(items: int = 1000, batch_size: int = 32) -> dict[str, object]:
    """Run O(N) throughput, P95 latency, and tracemalloc peak memory benchmark."""
    service = MentholReplayService()
    report = service.run_scaling_benchmark(items=items, batch_size=batch_size)
    service.journal.close()
    return report.as_dict()


def run_fault_replay_command(items: int = 32) -> dict[str, object]:
    """Verify five-mode order/sharding equivalence and rule-version swap dirty-batch isolation."""
    service = MentholReplayService()
    base_ts = 1_700_000_000_000
    readings = generate_synthetic_cryo_readings(
        count=items,
        tank_code="CRYO-T02",
        base_ts_ms=base_ts,
        include_sentinels=True,
    )
    window = WindowPolicy(
        start_ts_ms=base_ts,
        end_ts_ms=base_ts + (items + 5) * 1000,
        microbatch_size=4,
    )
    report = service.run_five_mode_equivalence(readings=readings, window=window)
    service.journal.close()
    return report.as_dict()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="menthol-cryo",
        description="Deterministic microbatch gradient alignment for L-menthol cryogenic crystallization.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run full cryogenic crystallization alignment demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite database path (default: :memory:)")

    bench_p = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and O(N) memory")
    bench_p.add_argument("--items", type=int, default=1000, help="Number of bath readings")
    bench_p.add_argument("--batch-size", type=int, default=32, help="Microbatch size")

    replay_p = sub.add_parser("fault-replay", help="Verify 5-mode equivalence and version isolation")
    replay_p.add_argument("--items", type=int, default=32, help="Number of bath readings to replay")

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=18605, help="Bind port")
    serve_p.add_argument("--db", default=":memory:", help="SQLite database path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        result = run_demo_command(db_path=args.db)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        result = run_bench_command(items=args.items, batch_size=args.batch_size)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        result = run_fault_replay_command(items=args.items)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.command == "serve":
        journal = TankJournalService(db_path=args.db)
        app = CryoHttpApp(MentholReplayService(journal=journal))
        server = build_http_server(host=args.host, port=args.port, app=app)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            journal.close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
