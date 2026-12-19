"""Local Model Context Protocol (MCP) JSON-RPC 2.0 stdio server that defaults to read tools and gates writes."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from typing import Any, TextIO

from pydantic import BaseModel, Field, ValidationError

from apothecary.analytics import compute_business_metrics
from apothecary.ledger import COPPER_PER_GOLD, IdempotencyConflictError
from apothecary.simulator import ApothecarySimulator
from apothecary.world import (
    ADVENTURER_CLASSES,
    AdventurerClass,
    AdventurerVisitor,
    calendar_for_tick,
    evaluate_offer_seasonal,
    world_event_for_tick,
)

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "ApothecaryMCPServer",
]

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_NAME = "rey-and-finn-apothecary"
MCP_SERVER_VERSION = "0.2.0"

# Guardrail bounds on the opt-in price write tool.
MIN_MCP_PRICE_GOLD = 20
MAX_MCP_PRICE_GOLD = 250
MAX_PRICE_STEP_FRACTION = 0.35


class SearchOrdersArgs(BaseModel):
    customer_name: str = ""
    potion_sku: str = ""
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=100)


class PriceWhatIfArgs(BaseModel):
    sku: str = Field(min_length=1, max_length=20)
    character_class: AdventurerClass
    candidate_price_gold: int = Field(ge=MIN_MCP_PRICE_GOLD, le=MAX_MCP_PRICE_GOLD)
    level: int = Field(default=8, ge=1, le=20)


class ApplyPriceUpdateArgs(BaseModel):
    sku: str = Field(pattern=r"^[A-Za-z0-9_]{1,20}$")
    new_price_gold: int = Field(ge=MIN_MCP_PRICE_GOLD, le=MAX_MCP_PRICE_GOLD)
    idempotency_key: str = Field(min_length=4, max_length=120)
    reason: str = Field(min_length=3, max_length=240)


class ApothecaryMCPServer:
    """Local MCP JSON-RPC 2.0 stdio server over an ApothecarySimulator instance."""

    def __init__(self, *, sim: ApothecarySimulator, allow_writes: bool = False) -> None:
        self.sim = sim
        self.allow_writes = allow_writes

    def _tool_definitions(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = [
            {
                "name": "get_shop_state",
                "description": "Read current shop tick, season, event, balances, inventory, active catalog, dogs, and invariants.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "get_financial_pnl",
                "description": "Read GAAP Trial Balance, Income Statement, Balance Sheet, Cash Flow Statement, and TWAI/DIO/CCC/GMROI KPIs.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "get_sku_gmroi",
                "description": "Read per-SKU unit sales, revenue, COGS, gross margin, and GMROI.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "search_orders",
                "description": "Search completed adventurer orders by customer name, SKU, or class.",
                "inputSchema": SearchOrdersArgs.model_json_schema(),
            },
            {
                "name": "get_drift_and_shadow_report",
                "description": "Read active Champion/Challenger shadow comparison, Page-Hinkley/ADWIN drift stats, PSI, ECE, and promotion gate.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "simulate_price_what_if",
                "description": "Pure read-only counterfactual estimate of buy probability and expected margin for a candidate price.",
                "inputSchema": PriceWhatIfArgs.model_json_schema(),
            },
        ]
        if self.allow_writes:
            tools.append(
                {
                    "name": "apply_catalog_price_update",
                    "description": "Guarded opt-in price update requiring idempotency_key, [20, 250] bounds, <=35% step guard, and post-write invariant verification.",
                    "inputSchema": ApplyPriceUpdateArgs.model_json_schema(),
                }
            )
        return tools

    def _ok_tool_result(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "isError": False,
            "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
        }

    def _err_tool_result(self, message: str) -> dict[str, Any]:
        return {
            "isError": True,
            "content": [{"type": "text", "text": message}],
        }

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "get_shop_state":
            snap = self.sim.ledger.snapshot()
            inv = self.sim.ledger.verify_invariants()
            cal = calendar_for_tick(self.sim.current_tick, ticks_per_season=self.sim.ticks_per_season)
            ev = world_event_for_tick(
                self.sim.current_tick,
                seed=self.sim.seed,
                demand_shock_season=self.sim.demand_shock_season,
                ticks_per_season=self.sim.ticks_per_season,
            )
            return self._ok_tool_result(
                {
                    "tick": self.sim.current_tick,
                    "season": cal.season,
                    "week": cal.week,
                    "event": ev,
                    "policy": self.sim.policy.name,
                    "gold": snap.gold,
                    "cash_copper": snap.cash_copper,
                    "liquid_ml": dict(snap.liquid_ml),
                    "total_potions": snap.total_potions,
                    "potion_capacity": snap.potion_capacity,
                    "active_recipes": [
                        {
                            "sku": r.sku,
                            "name": r.name,
                            "mix": r.mix.as_dict(),
                            "price_gold": r.price_gold,
                            "on_hand": snap.potion_inventory.get(r.sku, 0),
                        }
                        for r in self.sim.ledger.list_recipes(active_only=True)
                    ],
                    "invariants_ok": inv.ok,
                }
            )

        if name == "get_financial_pnl":
            inc = self.sim.ledger.income_statement()
            bs = self.sim.ledger.balance_sheet()
            cf = self.sim.ledger.cash_flow_statement()
            biz = compute_business_metrics(self.sim.ledger)
            return self._ok_tool_result(
                {
                    "income_statement_gold": {
                        "revenue": round(inc.revenue_copper / COPPER_PER_GOLD, 2),
                        "cogs": round(inc.cogs_copper / COPPER_PER_GOLD, 2),
                        "gross_profit": round(inc.gross_profit_copper / COPPER_PER_GOLD, 2),
                        "net_income": round(inc.net_income_copper / COPPER_PER_GOLD, 2),
                    },
                    "balance_sheet_gold": {
                        "cash": round(bs.cash_copper / COPPER_PER_GOLD, 2),
                        "raw_liquid": round(bs.raw_liquid_inventory_copper / COPPER_PER_GOLD, 2),
                        "finished_goods": round(bs.finished_goods_inventory_copper / COPPER_PER_GOLD, 2),
                        "equipment": round(bs.storage_equipment_copper / COPPER_PER_GOLD, 2),
                        "total_assets": round(bs.total_assets_copper / COPPER_PER_GOLD, 2),
                        "total_equity": round(bs.total_equity_copper / COPPER_PER_GOLD, 2),
                    },
                    "balance_sheet_balanced": bs.total_assets_copper == bs.total_liabilities_copper + bs.total_equity_copper,
                    "cash_flow_reconciled": cf.reconciled,
                    "kpis": {
                        "gross_margin_pct": round(biz.gross_margin_pct, 2),
                        "twai_gold": round(biz.twai_total_gold, 2),
                        "dio_days": round(biz.dio_total_days, 2),
                        "ccc_days": round(biz.ccc_days, 2),
                        "gmroi": round(biz.gmroi, 2),
                        "unit_fill_rate": round(biz.unit_fill_rate, 4),
                        "lost_gross_profit_gold": round(biz.lost_gross_profit_gold, 2),
                    },
                }
            )

        if name == "get_sku_gmroi":
            biz = compute_business_metrics(self.sim.ledger)
            return self._ok_tool_result(
                {"skus": [asdict(row) for row in biz.sku_metrics]}
            )

        if name == "search_orders":
            try:
                args = SearchOrdersArgs.model_validate(arguments)
            except ValidationError as exc:
                return self._err_tool_result(f"Invalid search_orders arguments: {exc}")
            page = self.sim.ledger.search_orders(
                customer_name=args.customer_name,
                potion_sku=args.potion_sku,
                page=args.page,
                page_size=args.limit,
            )
            return self._ok_tool_result(
                {
                    "total_count": page.total_count,
                    "orders": [asdict(item) for item in page.results],
                }
            )

        if name == "get_drift_and_shadow_report":
            if self.sim.shadow_tracker is not None:
                return self._ok_tool_result(self.sim.shadow_tracker.report())
            return self._ok_tool_result(
                {
                    "champion_name": self.sim.policy.name,
                    "challenger_name": None,
                    "ticks_compared": 0,
                    "status": "shadow_mode_inactive",
                }
            )

        if name == "simulate_price_what_if":
            try:
                what_if = PriceWhatIfArgs.model_validate(arguments)
            except ValidationError as exc:
                return self._err_tool_result(f"Invalid simulate_price_what_if arguments: {exc}")
            recipes = {r.sku: r for r in self.sim.ledger.list_recipes()}
            if what_if.sku not in recipes:
                return self._err_tool_result(f"Unknown SKU: {what_if.sku}")
            recipe = recipes[what_if.sku]
            cal = calendar_for_tick(self.sim.current_tick, ticks_per_season=self.sim.ticks_per_season)
            ev = world_event_for_tick(
                self.sim.current_tick,
                seed=self.sim.seed,
                demand_shock_season=self.sim.demand_shock_season,
                ticks_per_season=self.sim.ticks_per_season,
            )
            visitor = AdventurerVisitor(
                name="Counterfactual",
                character_class=what_if.character_class,
                level=what_if.level,
                has_companion_dog=False,
                companion_dog_size="none",
            )
            proposed = recipe.__class__(
                sku=recipe.sku,
                name=recipe.name,
                mix=recipe.mix,
                price_gold=what_if.candidate_price_gold,
                active=recipe.active,
            )
            eval_res = evaluate_offer_seasonal(
                visitor,
                proposed,
                season=cal.season,
                event=ev,
                class_reputation=self.sim.reputation.get(what_if.character_class, 0.5),
            )
            expected_margin = eval_res.buy_probability * max(0.0, what_if.candidate_price_gold - 18.0)
            return self._ok_tool_result(
                {
                    "sku": what_if.sku,
                    "character_class": what_if.character_class,
                    "candidate_price_gold": what_if.candidate_price_gold,
                    "estimated_buy_probability": round(eval_res.buy_probability, 4),
                    "expected_margin_gold": round(expected_margin, 2),
                    "classes_available": list(ADVENTURER_CLASSES),
                }
            )

        if name == "apply_catalog_price_update":
            if not self.allow_writes:
                return self._err_tool_result(
                    "Write tool 'apply_catalog_price_update' is disabled in read-only mode (pass --allow-writes to opt in)."
                )
            try:
                upd = ApplyPriceUpdateArgs.model_validate(arguments)
            except ValidationError as exc:
                return self._err_tool_result(f"Schema validation rejected update: {exc}")

            try:
                res = self.sim.ledger.apply_guarded_price_update(
                    idempotency_key=upd.idempotency_key,
                    sku=upd.sku,
                    new_price_gold=upd.new_price_gold,
                    reason=upd.reason,
                    max_step_fraction=MAX_PRICE_STEP_FRACTION,
                )
            except (IdempotencyConflictError, KeyError, ValueError) as exc:
                return self._err_tool_result(str(exc))

            inv = self.sim.ledger.verify_invariants()
            return self._ok_tool_result(
                {
                    "ok": True,
                    "replayed": res.replayed,
                    "sku": res.sku,
                    "old_price_gold": res.old_price_gold,
                    "new_price_gold": res.new_price_gold,
                    "idempotency_key": res.idempotency_key,
                    "reason": res.reason,
                    "invariants_ok": inv.ok,
                }
            )

        return self._err_tool_result(f"Unknown tool: {name}")

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = str(req.get("method", ""))
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": MCP_SERVER_NAME,
                        "version": MCP_SERVER_VERSION,
                    },
                },
            }
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self._tool_definitions()},
            }
        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") or {}
            if not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": self._err_tool_result("Tool arguments must be a JSON object."),
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": self._dispatch_tool(tool_name, tool_args),
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(
        self,
        *,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> None:
        reader = in_stream or sys.stdin
        writer = out_stream or sys.stdout
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                writer.write(json.dumps(err_resp) + "\n")
                writer.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                writer.write(json.dumps(resp) + "\n")
                writer.flush()
