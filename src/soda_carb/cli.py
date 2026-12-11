from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from soda_carb.http_api import SodaCarbApp, create_http_server
from soda_carb.pipeline import SodaCarbPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soda_carb",
        description="Ammonia-soda carbonation tower micro-batch numerical alignment CLI",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("SODA_CARB_DB_PATH", ":memory:"),
        help="SQLite ledger file path (default: :memory: or SODA_CARB_DB_PATH)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run end-to-end sample tower batch aggregation")
    demo_cmd.add_argument("--batch-file", default=None, help="Optional JSON batch file path")
    demo_cmd.add_argument("--micro-batch-size", type=int, default=3, help="Micro-batch partition size")

    bench_cmd = sub.add_parser("bench", help="Run O(N) throughput and memory peak benchmark")
    bench_cmd.add_argument("--items", type=int, default=1200, help="Total synthetic tower samples")
    bench_cmd.add_argument("--batches", type=int, default=12, help="Number of micro-batches")

    replay_cmd = sub.add_parser("fault-replay", help="Run 5-mode parity, offset, and rollback replay")
    replay_cmd.add_argument("--batch-file", default=None, help="Optional JSON batch file path")

    serve_cmd = sub.add_parser("serve", help="Start HTTP server for carbonation tower API")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def run_demo(pipeline: SodaCarbPipeline, batch_file: str | None, micro_batch_size: int) -> dict:
    batch_id, window, samples = pipeline.load_sample_batch(batch_file)
    ingest_res = pipeline.process_batch(
        batch_id=batch_id,
        samples=samples,
        window=window,
        micro_batch_size=micro_batch_size,
    )
    reconcile = pipeline.probe.reconcile_batch(samples=samples, window=window)
    return {
        "command": "demo",
        "health": pipeline.health_summary(),
        "ingest": ingest_res,
        "reconcile": reconcile.to_dict(),
    }


def run_bench(pipeline: SodaCarbPipeline, items: int, batches: int) -> dict:
    metrics = pipeline.probe.run_benchmark(total_items=items, num_batches=batches)
    return {
        "command": "bench",
        "metrics": metrics.to_dict(),
    }


def run_fault_replay(pipeline: SodaCarbPipeline, batch_file: str | None) -> dict:
    _, window, samples = pipeline.load_sample_batch(batch_file)
    summary = pipeline.probe.run_fault_replay(samples=samples, window=window)
    return {
        "command": "fault-replay",
        "summary": summary.to_dict(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = SodaCarbPipeline(db_path=args.db)
    try:
        if args.command == "demo":
            result = run_demo(pipeline, args.batch_file, args.micro_batch_size)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "bench":
            result = run_bench(pipeline, args.items, args.batches)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "fault-replay":
            result = run_fault_replay(pipeline, args.batch_file)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["summary"]["all_passed"] else 2
        if args.command == "serve":
            app = SodaCarbApp(pipeline)
            server = create_http_server(app, host=args.host, port=args.port)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
        return 1
    finally:
        pipeline.close()


if __name__ == "__main__":
    sys.exit(main())
