"""Integration tests for the FastAPI REST backend against a real SQLite WAL database."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from apothecary.api import create_app


def test_api_state_tick_manual_actions_dogs_ledger_and_order_search(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "benchmark_summary.json").write_text(
        json.dumps({"status": "sample", "offline_standard": {}}),
        encoding="utf-8",
    )

    app = create_app(db_path=tmp_path / "api_shop.db", results_dir=results_dir)
    client = TestClient(app)

    state_res = client.get("/api/state")
    assert state_res.status_code == 200
    state = state_res.json()
    assert state["snapshot"]["gold"] == 100
    assert state["invariants"]["ok"] is True
    assert state["dogs"]["rey"]["display_name"] == "Rey"
    assert state["dogs"]["finn"]["display_name"] == "Finn"

    # Interact with Rey and Finn on their doggy beds.
    finn_no_owner = client.post(
        "/api/shop/dogs/finn/interact",
        json={"action": "give_treat", "owner_provided_treat": False},
    )
    assert finn_no_owner.status_code == 200
    assert finn_no_owner.json()["dogs"]["finn"]["treats_received"] == 0

    finn_owner = client.post(
        "/api/shop/dogs/finn/interact",
        json={"action": "give_treat", "owner_provided_treat": True},
    )
    assert finn_owner.status_code == 200
    assert finn_owner.json()["dogs"]["finn"]["treats_received"] == 1

    # Advance 12 ticks under the heuristic policy so sales occur.
    tick_res = client.post("/api/sim/tick", json={"ticks": 12, "policy": "heuristic"})
    assert tick_res.status_code == 200
    after_tick = tick_res.json()
    assert after_tick["tick"] == 12
    assert after_tick["invariants"]["ok"] is True
    assert after_tick["totals"]["potions_sold"] > 0

    # Order search endpoint supports sorting and pagination.
    orders_res = client.get("/api/orders/search?sort_col=line_item_total&sort_order=desc&page=1&page_size=5")
    assert orders_res.status_code == 200
    orders = orders_res.json()
    assert orders["total_count"] > 0
    assert len(orders["results"]) <= 5

    # Double-entry ledger endpoint exposes balanced entries.
    ledger_res = client.get("/api/ledger?limit=20")
    assert ledger_res.status_code == 200
    ledger_payload = ledger_res.json()
    assert ledger_payload["invariants"]["ok"] is True
    assert len(ledger_payload["entries"]) > 0

    # Manual price update and custom brew validation.
    price_res = client.put("/api/shop/catalog/CRIMSON_VIGOR", json={"price_gold": 72, "active": True})
    assert price_res.status_code == 200
    assert price_res.json()["price_gold"] == 72

    # Benchmarks endpoint serves saved JSON summary.
    bench_res = client.get("/api/benchmarks")
    assert bench_res.status_code == 200
    assert bench_res.json()["status"] == "sample"

    # Reset restores 100g initial state cleanly.
    reset_res = client.post("/api/sim/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["tick"] == 0
    assert reset_res.json()["snapshot"]["gold"] == 100


def test_api_finance_medallion_adaptation_shadow_and_stress_endpoints(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    app = create_app(db_path=tmp_path / "api_phase5.db", results_dir=results_dir)
    client = TestClient(app)

    # Before shadow visits accumulate, promotion gate blocks with HTTP 409 Conflict.
    blocked = client.post("/api/ml/promote")
    assert blocked.status_code == 409

    # Advance 18 ticks under analytics_heuristic with shadow classical_glm_ts.
    res = client.post(
        "/api/sim/tick",
        json={"ticks": 18, "policy": "analytics_heuristic", "shadow_policy": "classical_glm_ts"},
    )
    assert res.status_code == 200
    assert res.json()["invariants"]["ok"] is True

    # GAAP finance endpoint returns balanced statements and retail KPIs.
    fin = client.get("/api/finance")
    assert fin.status_code == 200
    fin_data = fin.json()
    bs = fin_data["balance_sheet"]
    assert bs["total_assets_copper"] == bs["total_liabilities_copper"] + bs["total_equity_copper"]
    assert fin_data["cash_flow"]["reconciled"] is True
    assert "gmroi" in fin_data["metrics"]

    # Medallion rebuild is idempotent and reconciles with GL.
    rb1 = client.post("/api/medallion/rebuild")
    rb2 = client.post("/api/medallion/rebuild")
    assert rb1.status_code == 200 and rb2.status_code == 200
    assert rb1.json()["rebuild"]["gold_sha256"] == rb2.json()["rebuild"]["gold_sha256"]
    assert rb1.json()["rebuild"]["pnl_reconciles_with_gl"] is True

    med = client.get("/api/medallion")
    assert med.status_code == 200
    assert med.json()["summary"]["bronze_visit_rows"] > 0

    # Adaptation + live class discovery + Challenger promotion.
    adapt = client.get("/api/adaptation")
    assert adapt.status_code == 200
    adapt_data = adapt.json()
    assert adapt_data["shadow_report"]["ticks_compared"] == 18
    assert len(adapt_data["live_class_matches"]) == 6
    assert len(adapt_data["registered_models"]) >= 1

    promo = client.post("/api/ml/promote", json={"force": True})
    assert promo.status_code == 200
    assert promo.json()["promoted"] == "classical_glm_ts"
    assert "manifest" in promo.json()

    # Stripe-style idempotency payload mismatch returns HTTP 409 Conflict (reset guarantees 100g & 10,000 ml free).
    assert client.post("/api/sim/reset").status_code == 200
    b1 = client.post(
        "/api/shop/barrels/buy",
        json={"channel": "red", "ml_per_barrel": 500, "price_gold": 50, "quantity": 1, "idempotency_key": "k-conflict"},
    )
    assert b1.status_code == 200
    b2 = client.post(
        "/api/shop/barrels/buy",
        json={"channel": "blue", "ml_per_barrel": 500, "price_gold": 50, "quantity": 1, "idempotency_key": "k-conflict"},
    )
    assert b2.status_code == 409

    # Live WAL concurrency stress lab endpoint.
    stress = client.post("/api/ledger/stress-test", json={"workers": 8})
    assert stress.status_code == 200
    stress_data = stress.json()
    assert stress_data["oversell"]["invariants_ok"] is True
    assert stress_data["overdraft"]["invariants_ok"] is True
    assert stress_data["idempotency_storm"]["invariants_ok"] is True
    assert stress_data["mixed_rw"]["invariants_ok"] is True
    assert stress_data["deferred_control"]["immediate_busy_snapshot_errors"] == 0
