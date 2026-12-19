"""CLI entry point for benchmarking, Medallion rebuilds, WAL stress tests, MCP, and FastAPI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import uvicorn

from apothecary.ledger import ApothecaryLedger
from apothecary.mcp_server import ApothecaryMCPServer
from apothecary.medallion import rebuild_analytics
from apothecary.ml.benchmark import (
    DEFAULT_BENCHMARK_SEEDS,
    ONLINE_SEASON_TICKS,
    run_full_benchmark,
    run_online_adaptation_benchmark,
    write_benchmark_artifacts,
    write_online_adaptation_artifacts,
)
from apothecary.policies import AnalyticsHeuristicPolicy
from apothecary.simulator import ApothecarySimulator
from apothecary.stress import run_concurrency_suite

__all__ = ["main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apothecary",
        description="Rey & Finn's Apothecary CLI for ML benchmarks, Medallion rebuilds, WAL stress tests, MCP, and serving.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("benchmark", help="Run 5-seed Season 4 offline + closed-loop ML benchmarks.")
    bench.add_argument("--results-dir", type=Path, default=Path("results"))
    bench.add_argument("--seeds", type=int, default=len(DEFAULT_BENCHMARK_SEEDS))
    bench.add_argument("--epochs", type=int, default=30)

    online = sub.add_parser("online-benchmark", help="Run 4-season non-stationary online adaptation race.")
    online.add_argument("--results-dir", type=Path, default=Path("results"))
    online.add_argument("--seeds", type=int, default=len(DEFAULT_BENCHMARK_SEEDS))
    online.add_argument("--season-ticks", type=int, default=ONLINE_SEASON_TICKS)

    stress = sub.add_parser("stress-test", help="Run the 5-scenario SQLite WAL threading.Barrier concurrency suite.")
    stress.add_argument("--workers", type=int, default=16)

    analytics = sub.add_parser("analytics", help="Run local Bronze -> Silver -> Gold Medallion commands.")
    analytics.add_argument("action", choices=("rebuild",))
    analytics.add_argument("--db-path", type=Path, default=Path("apothecary.db"))

    mcp = sub.add_parser("mcp", help="Run the local MCP JSON-RPC 2.0 stdio server.")
    mcp.add_argument("--db-path", type=Path, default=Path("apothecary.db"))
    mcp.add_argument("--allow-writes", action="store_true", default=False)

    serve = sub.add_parser("serve", help="Run the local FastAPI backend server.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        seeds = tuple(range(args.seeds))
        payload = run_full_benchmark(seeds=seeds, neural_epochs=args.epochs)
        write_benchmark_artifacts(payload, args.results_dir)
        return 0

    if args.command == "online-benchmark":
        seeds = tuple(range(args.seeds))
        payload = run_online_adaptation_benchmark(seeds=seeds, season_ticks=args.season_ticks)
        write_online_adaptation_artifacts(payload, args.results_dir)
        return 0

    if args.command == "stress-test":
        report = run_concurrency_suite(workers=args.workers)
        print(json.dumps(asdict(report), indent=2))
        return 0

    if args.command == "analytics":
        ledger = ApothecaryLedger(args.db_path, reuse_connection=True)
        try:
            rebuild = rebuild_analytics(ledger)
            print(json.dumps(asdict(rebuild), indent=2))
        finally:
            ledger.close()
        return 0

    if args.command == "mcp":
        ledger = ApothecaryLedger(args.db_path, reuse_connection=True)
        try:
            sim = ApothecarySimulator(
                ledger=ledger,
                policy=AnalyticsHeuristicPolicy(),
                seasonal_drift=True,
                persist_bronze=True,
            )
            sim.current_tick = ledger.max_tick()
            server = ApothecaryMCPServer(sim=sim, allow_writes=bool(args.allow_writes))
            server.serve_stdio()
        finally:
            ledger.close()
        return 0

    if args.command == "serve":
        uvicorn.run(
            "apothecary.api:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=False,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
