"""Phase 4 TDD tests: local stdio JSON-RPC 2.0 MCP server and offline deterministic eval harness."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from apothecary.ledger import ApothecaryLedger
from apothecary.mcp_server import ApothecaryMCPServer
from apothecary.ml.online_models import ClassicalGLMBanditPolicy
from apothecary.ml.registry import ShadowComparisonTracker
from apothecary.policies import AnalyticsHeuristicPolicy
from apothecary.simulator import ApothecarySimulator

EVAL_SCENARIOS_PATH = Path(__file__).resolve().parent.parent / "evals" / "scenarios.json"


def _rpc_call(server: ApothecaryMCPServer, method: str, params: dict[str, Any] | None = None, req_id: int = 1) -> dict[str, Any]:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    response = server.handle_request(payload)
    assert response is not None
    return response


def test_mcp_stdio_handshake_and_tool_listing(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "mcp_ro.db", synchronous="NORMAL", reuse_connection=True)
    try:
        sim = ApothecarySimulator(ledger=ledger, policy=AnalyticsHeuristicPolicy(), seed=3, persist_bronze=True)
        sim.step_many(12)
        server_ro = ApothecaryMCPServer(sim=sim, allow_writes=False)

        init_res = _rpc_call(server_ro, "initialize", {"protocolVersion": "2025-03-26"})
        assert init_res["result"]["serverInfo"]["name"] == "rey-and-finn-apothecary"

        tools_ro = _rpc_call(server_ro, "tools/list")["result"]["tools"]
        names_ro = {t["name"] for t in tools_ro}
        assert len(names_ro) == 6
        assert "apply_catalog_price_update" not in names_ro

        # Stdio JSON-line round-trip test.
        in_stream = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "get_shop_state", "arguments": {}}}) + "\n"
        )
        out_stream = io.StringIO()
        server_ro.serve_stdio(in_stream=in_stream, out_stream=out_stream)
        lines = [json.loads(line) for line in out_stream.getvalue().strip().splitlines()]
        assert len(lines) == 2
        assert lines[0]["id"] == 10
        assert lines[1]["id"] == 11
        state_payload = json.loads(lines[1]["result"]["content"][0]["text"])
        assert state_payload["invariants_ok"] is True

        # Opt-in write mode exposes the 7th guarded write tool.
        server_rw = ApothecaryMCPServer(sim=sim, allow_writes=True)
        tools_rw = _rpc_call(server_rw, "tools/list")["result"]["tools"]
        names_rw = {t["name"] for t in tools_rw}
        assert len(names_rw) == 7
        assert "apply_catalog_price_update" in names_rw
    finally:
        ledger.close()


def test_offline_mcp_eval_scenarios_pass_100_percent(tmp_path: Path) -> None:
    spec = json.loads(EVAL_SCENARIOS_PATH.read_text(encoding="utf-8"))
    scenarios = spec["scenarios"]
    assert len(scenarios) >= 5

    for idx, scenario in enumerate(scenarios):
        ledger = ApothecaryLedger(tmp_path / f"eval_{idx}.db", synchronous="NORMAL", reuse_connection=True)
        try:
            champion = AnalyticsHeuristicPolicy()
            challenger = ClassicalGLMBanditPolicy(seed=scenario["seed"])
            tracker = ShadowComparisonTracker(champion_name=champion.name, challenger_name=challenger.name)
            sim = ApothecarySimulator(
                ledger=ledger,
                policy=champion,
                shadow_policy=challenger,
                shadow_tracker=tracker,
                seed=scenario["seed"],
                demand_shock_season=scenario.get("demand_shock_season"),
                persist_bronze=True,
                seasonal_drift=True,
            )
            sim.step_many(int(scenario["setup_ticks"]))
            server = ApothecaryMCPServer(sim=sim, allow_writes=bool(scenario["allow_writes"]))

            for s_idx, step in enumerate(scenario["steps"]):
                res = _rpc_call(
                    server,
                    "tools/call",
                    {"name": step["tool"], "arguments": step["arguments"]},
                    req_id=s_idx + 1,
                )
                result = res["result"]
                is_error = bool(result.get("isError", False))
                body_text = result["content"][0]["text"]

                if step["expect_error"]:
                    assert is_error is True, f"{scenario['id']} step {s_idx} should have errored"
                    if "expect_error_contains" in step:
                        assert step["expect_error_contains"].lower() in body_text.lower()
                else:
                    assert is_error is False, f"{scenario['id']} step {s_idx} failed: {body_text}"
                    parsed = json.loads(body_text)
                    for key, expected in step.get("expect_fields", {}).items():
                        assert parsed[key] == expected, (
                            f"{scenario['id']} step {s_idx} field {key}: expected {expected}, got {parsed[key]}"
                        )

            assert ledger.verify_invariants().ok is True
        finally:
            ledger.close()


def test_mcp_write_idempotency_persists_across_restart_and_blocks_payload_conflict(tmp_path: Path) -> None:
    db_path = tmp_path / "mcp_persist.db"
    ledger1 = ApothecaryLedger(db_path, synchronous="NORMAL", reuse_connection=True)
    try:
        sim1 = ApothecarySimulator(ledger=ledger1, policy=AnalyticsHeuristicPolicy(), seed=9)
        srv1 = ApothecaryMCPServer(sim=sim1, allow_writes=True)
        res1 = _rpc_call(
            srv1,
            "tools/call",
            {
                "name": "apply_catalog_price_update",
                "arguments": {
                    "sku": "CRIMSON_VIGOR",
                    "new_price_gold": 70,
                    "idempotency_key": "persist-key-1",
                    "reason": "Initial update",
                },
            },
        )["result"]
        assert res1["isError"] is False
        assert json.loads(res1["content"][0]["text"])["replayed"] is False
    finally:
        ledger1.close()

    # Reopen on a fresh server instance: same key + same params replays; different price conflicts.
    ledger2 = ApothecaryLedger(db_path, synchronous="NORMAL", reuse_connection=True)
    try:
        sim2 = ApothecarySimulator(ledger=ledger2, policy=AnalyticsHeuristicPolicy(), seed=9)
        srv2 = ApothecaryMCPServer(sim=sim2, allow_writes=True)
        res2 = _rpc_call(
            srv2,
            "tools/call",
            {
                "name": "apply_catalog_price_update",
                "arguments": {
                    "sku": "CRIMSON_VIGOR",
                    "new_price_gold": 70,
                    "idempotency_key": "persist-key-1",
                    "reason": "Retry after restart",
                },
            },
        )["result"]
        assert res2["isError"] is False
        assert json.loads(res2["content"][0]["text"])["replayed"] is True

        conflict = _rpc_call(
            srv2,
            "tools/call",
            {
                "name": "apply_catalog_price_update",
                "arguments": {
                    "sku": "CRIMSON_VIGOR",
                    "new_price_gold": 74,
                    "idempotency_key": "persist-key-1",
                    "reason": "Mutated payload under same key",
                },
            },
        )["result"]
        assert conflict["isError"] is True
        assert "already used" in conflict["content"][0]["text"].lower()
    finally:
        ledger2.close()
