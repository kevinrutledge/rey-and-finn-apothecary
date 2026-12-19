"""FastAPI REST API for Rey & Finn's Apothecary storefront, GAAP ledger, Medallion, ML race, and WAL lab."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from apothecary.analytics import compute_business_metrics
from apothecary.dogs import DogAction, DogName
from apothecary.ledger import (
    COPPER_PER_GOLD,
    ApothecaryLedger,
    Channel,
    IdempotencyConflictError,
    InsufficientFundsError,
    InsufficientInventoryError,
    LedgerCapacityError,
    LedgerError,
    PotionMix,
    SortColumn,
    SortOrder,
)
from apothecary.medallion import read_medallion_summary, rebuild_analytics
from apothecary.ml.benchmark import ONLINE_SEASON_TICKS
from apothecary.ml.online_models import (
    ClassicalGBDTBanditPolicy,
    ClassicalGLMBanditPolicy,
    NeuralContinualBanditPolicy,
)
from apothecary.ml.registry import (
    FEATURE_SCHEMA_HASH,
    ModelRegistry,
    ShadowComparisonTracker,
)
from apothecary.policies import (
    AnalyticsHeuristicPolicy,
    HeuristicPolicy,
    ManualPolicy,
    ShopPolicy,
)
from apothecary.simulator import ApothecarySimulator
from apothecary.stress import run_concurrency_suite
from apothecary.world import (
    ADVENTURER_CLASSES,
    CLASS_ARCHETYPE,
    BarrelOffer,
    calendar_for_tick,
    generate_barrel_offers,
    l1_distance,
    seasonal_preference,
    world_event_for_tick,
)

__all__ = [
    "PolicyName",
    "create_app",
]

PolicyName = Literal[
    "manual",
    "heuristic",
    "analytics_heuristic",
    "classical_glm_ts",
    "classical_gbdt_ucb",
    "neural_plastic",
]

DEFAULT_DB_PATH = Path("apothecary.db")
DEFAULT_RESULTS_DIR = Path("results")


class TickRequest(BaseModel):
    ticks: int = Field(default=1, ge=1, le=336)
    policy: PolicyName = "analytics_heuristic"
    shadow_policy: PolicyName | None = None


class BarrelBuyRequest(BaseModel):
    channel: Channel
    ml_per_barrel: int = Field(gt=0)
    price_gold: int = Field(ge=0)
    quantity: int = Field(default=1, ge=1, le=10)
    idempotency_key: str | None = None


class BrewRequest(BaseModel):
    sku: str
    quantity: int = Field(default=1, ge=1, le=100)
    idempotency_key: str | None = None


class CatalogUpdateRequest(BaseModel):
    price_gold: int = Field(ge=1, le=500)
    active: bool | None = None


class RegisterRecipeRequest(BaseModel):
    sku: str
    name: str
    red: int = Field(ge=0, le=100)
    green: int = Field(ge=0, le=100)
    blue: int = Field(ge=0, le=100)
    dark: int = Field(ge=0, le=100)
    price_gold: int = Field(ge=1, le=500)
    active: bool = True


class CapacityUpgradeRequest(BaseModel):
    potion_capacity_units: int = Field(default=0, ge=0, le=5)
    ml_capacity_units: int = Field(default=0, ge=0, le=5)
    idempotency_key: str | None = None


class DogInteractRequest(BaseModel):
    action: DogAction
    owner_provided_treat: bool = True


class ShadowConfigRequest(BaseModel):
    shadow_policy: PolicyName | None = None


class PromoteRequest(BaseModel):
    force: bool = False


class StressTestRequest(BaseModel):
    workers: int = Field(default=12, ge=4, le=24)


def _build_policy_pool(seed: int) -> dict[PolicyName, ShopPolicy]:
    return {
        "manual": ManualPolicy(),
        "heuristic": HeuristicPolicy(),
        "analytics_heuristic": AnalyticsHeuristicPolicy(),
        "classical_glm_ts": ClassicalGLMBanditPolicy(seed=seed),
        "classical_gbdt_ucb": ClassicalGBDTBanditPolicy(seed=seed),
        "neural_plastic": NeuralContinualBanditPolicy(seed=seed, mode="plastic"),
    }


class ShopRuntime:
    """Shop runtime guarded by a reentrant lock that wraps ApothecaryLedger, ApothecarySimulator, and shadow scoring."""

    def __init__(self, *, db_path: Path, results_dir: Path, seed: int = 42) -> None:
        self.lock = threading.RLock()
        self.results_dir = results_dir
        self.seed = seed
        self.ledger = ApothecaryLedger(db_path, reuse_connection=True)
        self.registry = ModelRegistry(db_path.with_suffix(".registry.json"))
        self.policies: dict[PolicyName, ShopPolicy] = _build_policy_pool(seed)
        self.shadow_policies: dict[PolicyName, ShopPolicy] = _build_policy_pool(seed + 100)
        self.active_policy_name: PolicyName = "analytics_heuristic"
        self.shadow_policy_name: PolicyName | None = "classical_glm_ts"
        self.shadow_tracker = ShadowComparisonTracker(
            champion_name=self.active_policy_name,
            challenger_name=self.shadow_policy_name,
        )
        self.sim = ApothecarySimulator(
            ledger=self.ledger,
            policy=self.policies[self.active_policy_name],
            shadow_policy=self.shadow_policies[self.shadow_policy_name],
            shadow_tracker=self.shadow_tracker,
            seed=seed,
            seasonal_drift=True,
            persist_bronze=True,
            record_observations=False,
            ticks_per_season=ONLINE_SEASON_TICKS,
        )
        self.manual_counter = 0
        self.last_medallion_rebuild: dict[str, Any] | None = None
        self.registry.register(
            policy_name=self.active_policy_name,
            version="1.0.0",
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            hyperparameters={"seed": seed},
            metrics={"initial_gold": 100.0},
            created_tick=0,
        )

    def set_policies(self, champion: PolicyName, shadow: PolicyName | None) -> None:
        changed = champion != self.active_policy_name or shadow != self.shadow_policy_name
        self.active_policy_name = champion
        self.shadow_policy_name = shadow if shadow != champion else None
        self.sim.policy = self.policies[self.active_policy_name]
        if self.shadow_policy_name is not None:
            self.sim.shadow_policy = self.shadow_policies[self.shadow_policy_name]
            if changed:
                self.shadow_tracker = ShadowComparisonTracker(
                    champion_name=self.active_policy_name,
                    challenger_name=self.shadow_policy_name,
                )
            self.sim.shadow_tracker = self.shadow_tracker
        else:
            self.sim.shadow_policy = None
            self.sim.shadow_tracker = None

    def reset_runtime(self) -> None:
        self.policies = _build_policy_pool(self.seed)
        self.shadow_policies = _build_policy_pool(self.seed + 100)
        self.sim.reset()
        self.sim.policy = self.policies[self.active_policy_name]
        if self.shadow_policy_name is not None:
            self.shadow_tracker = ShadowComparisonTracker(
                champion_name=self.active_policy_name,
                challenger_name=self.shadow_policy_name,
            )
            self.sim.shadow_policy = self.shadow_policies[self.shadow_policy_name]
            self.sim.shadow_tracker = self.shadow_tracker
        self.last_medallion_rebuild = None

    def next_key(self, prefix: str) -> str:
        return f"ui:{prefix}:{self.sim.current_tick}:{uuid.uuid4().hex[:12]}"

    def current_barrel_offers(self) -> list[BarrelOffer]:
        if self.sim.last_barrel_offers:
            return self.sim.last_barrel_offers
        rng = np.random.default_rng(self.sim.seed * 7919 + self.sim.current_tick * 613 + 19)
        return generate_barrel_offers(tick=self.sim.current_tick, rng=rng)

    def serialize_state(self) -> dict[str, Any]:
        tick = self.sim.current_tick
        cal = calendar_for_tick(tick, ticks_per_season=self.sim.ticks_per_season)
        event = world_event_for_tick(tick, seed=self.sim.seed, ticks_per_season=self.sim.ticks_per_season)
        snap = self.ledger.snapshot()
        recipes = self.ledger.list_recipes()
        drift_status = (
            self.shadow_tracker.drift_monitor.summary(current_tick=tick)["status"]
            if self.sim.shadow_tracker is not None
            else "stable"
        )
        return {
            "tick": tick,
            "policy": self.active_policy_name,
            "shadow_policy": self.shadow_policy_name,
            "drift_status": drift_status,
            "calendar": asdict(cal),
            "event": event,
            "snapshot": asdict(snap),
            "invariants": asdict(self.ledger.verify_invariants()),
            "recipes": [
                {
                    "sku": r.sku,
                    "name": r.name,
                    "mix": r.mix.as_dict(),
                    "price_gold": r.price_gold,
                    "active": r.active,
                    "in_stock": snap.potion_inventory.get(r.sku, 0),
                }
                for r in recipes
            ],
            "barrel_offers": [asdict(o) for o in self.current_barrel_offers()],
            "reputation": dict(self.sim.reputation),
            "totals": {
                "visits": self.sim.total_visits,
                "potions_sold": self.sim.total_potions_sold,
                "revenue_gold": self.sim.total_revenue_gold,
                "stockouts": self.sim.total_stockouts,
                "rotations": self.sim.total_rotations,
                "writeoff_bottles": self.sim.total_writeoff_bottles,
            },
            "dogs": {
                "rey": asdict(self.sim.dogs.rey),
                "finn": asdict(self.sim.dogs.finn),
                "recent_events": list(self.sim.dogs.recent_events),
            },
        }


def create_app(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> FastAPI:
    runtime = ShopRuntime(db_path=db_path, results_dir=results_dir)
    api = FastAPI(
        title="Rey & Finn's Apothecary API",
        version="0.2.0",
        description="GAAP double-entry SQLite WAL ledger, Medallion pipeline, online ML race, and concurrency lab.",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "journal_mode": runtime.ledger.journal_mode()}

    @api.get("/api/state")
    def get_state() -> dict[str, Any]:
        with runtime.lock:
            return runtime.serialize_state()

    @api.post("/api/sim/tick")
    def sim_tick(body: TickRequest) -> dict[str, Any]:
        with runtime.lock:
            shadow = body.shadow_policy if body.shadow_policy is not None else runtime.shadow_policy_name
            runtime.set_policies(body.policy, shadow)
            runtime.sim.step_many(body.ticks)
            return runtime.serialize_state()

    @api.post("/api/sim/reset")
    def sim_reset() -> dict[str, Any]:
        with runtime.lock:
            runtime.reset_runtime()
            return runtime.serialize_state()

    @api.post("/api/ml/shadow")
    def configure_shadow(body: ShadowConfigRequest) -> dict[str, Any]:
        with runtime.lock:
            runtime.set_policies(runtime.active_policy_name, body.shadow_policy)
            return {
                "policy": runtime.active_policy_name,
                "shadow_policy": runtime.shadow_policy_name,
                "shadow_report": (
                    runtime.shadow_tracker.report(current_tick=runtime.sim.current_tick)
                    if runtime.sim.shadow_tracker
                    else None
                ),
            }

    @api.post("/api/ml/promote")
    def promote_challenger(body: PromoteRequest | None = None) -> dict[str, Any]:
        force = bool(body.force) if body is not None else False
        with runtime.lock:
            if runtime.shadow_policy_name is None:
                raise HTTPException(status_code=400, detail="No active Shadow Challenger configured")
            gate = runtime.shadow_tracker.evaluate_promotion_gate()
            if not gate["can_promote"] and not force:
                raise HTTPException(
                    status_code=409,
                    detail="Promotion gate not satisfied: " + " | ".join(gate["reasons"]),
                )
            old_champ = runtime.active_policy_name
            new_champ = runtime.shadow_policy_name
            runtime.policies[new_champ] = runtime.shadow_policies[new_champ]
            runtime.set_policies(new_champ, old_champ)
            manifest = runtime.registry.register(
                policy_name=new_champ,
                version="1.0.0",
                feature_schema_hash=FEATURE_SCHEMA_HASH,
                hyperparameters={"forced": force},
                metrics={
                    "challenger_brier": float(gate["challenger_brier"]),
                    "challenger_ece": float(gate["challenger_ece"]),
                },
                created_tick=runtime.sim.current_tick,
            )
            return {
                "promoted": new_champ,
                "previous_champion": old_champ,
                "manifest": asdict(manifest),
                "state": runtime.serialize_state(),
            }

    @api.post("/api/shop/barrels/buy")
    def buy_barrels(body: BarrelBuyRequest) -> dict[str, Any]:
        with runtime.lock:
            key = body.idempotency_key or runtime.next_key("barrel")
            try:
                res = runtime.ledger.record_barrel_purchase(
                    idempotency_key=key,
                    channel=body.channel,
                    ml_added=body.ml_per_barrel * body.quantity,
                    total_cost=body.price_gold * body.quantity,
                    tick=runtime.sim.current_tick,
                )
            except IdempotencyConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except (InsufficientFundsError, LedgerCapacityError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {"write": asdict(res), "state": runtime.serialize_state()}

    @api.post("/api/shop/brew")
    def brew_potions(body: BrewRequest) -> dict[str, Any]:
        with runtime.lock:
            key = body.idempotency_key or runtime.next_key("brew")
            try:
                res = runtime.ledger.record_bottling(
                    idempotency_key=key,
                    sku=body.sku,
                    quantity=body.quantity,
                    tick=runtime.sim.current_tick,
                )
            except IdempotencyConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except (InsufficientInventoryError, LedgerCapacityError, KeyError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {"write": asdict(res), "state": runtime.serialize_state()}

    @api.put("/api/shop/catalog/{sku}")
    def update_catalog(sku: str, body: CatalogUpdateRequest) -> dict[str, Any]:
        with runtime.lock:
            try:
                recipe = runtime.ledger.update_recipe_price(sku, body.price_gold, active=body.active)
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "sku": recipe.sku,
                "name": recipe.name,
                "mix": recipe.mix.as_dict(),
                "price_gold": recipe.price_gold,
                "active": recipe.active,
            }

    @api.post("/api/shop/catalog")
    def register_recipe(body: RegisterRecipeRequest) -> dict[str, Any]:
        with runtime.lock:
            try:
                mix = PotionMix(body.red, body.green, body.blue, body.dark)
                recipe = runtime.ledger.register_recipe(
                    body.sku,
                    body.name,
                    mix,
                    body.price_gold,
                    active=body.active,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "sku": recipe.sku,
                "name": recipe.name,
                "mix": recipe.mix.as_dict(),
                "price_gold": recipe.price_gold,
                "active": recipe.active,
            }

    @api.post("/api/shop/capacity")
    def upgrade_capacity(body: CapacityUpgradeRequest) -> dict[str, Any]:
        with runtime.lock:
            key = body.idempotency_key or runtime.next_key("capacity")
            try:
                res = runtime.ledger.record_capacity_upgrade(
                    idempotency_key=key,
                    potion_capacity_units=body.potion_capacity_units,
                    ml_capacity_units=body.ml_capacity_units,
                    tick=runtime.sim.current_tick,
                )
            except IdempotencyConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except (InsufficientFundsError, LedgerError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {"write": asdict(res), "state": runtime.serialize_state()}

    @api.post("/api/shop/dogs/{dog}/interact")
    def interact_dog(dog: DogName, body: DogInteractRequest) -> dict[str, Any]:
        with runtime.lock:
            res = runtime.sim.dogs.interact(
                dog,
                body.action,
                owner_provided_treat=body.owner_provided_treat,
                seed=runtime.sim.current_tick + runtime.manual_counter,
            )
            runtime.manual_counter += 1
            return {"interaction": asdict(res), "dogs": runtime.serialize_state()["dogs"]}

    @api.get("/api/orders/search")
    def search_orders(
        customer_name: Annotated[str, Query()] = "",
        potion_sku: Annotated[str, Query()] = "",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=50)] = 10,
        sort_col: Annotated[SortColumn, Query()] = "timestamp",
        sort_order: Annotated[SortOrder, Query()] = "desc",
    ) -> dict[str, Any]:
        result = runtime.ledger.search_orders(
            customer_name=customer_name,
            potion_sku=potion_sku,
            page=page,
            page_size=page_size,
            sort_col=sort_col,
            sort_order=sort_order,
        )
        return asdict(result)

    @api.get("/api/ledger")
    def get_ledger(limit: Annotated[int, Query(ge=1, le=200)] = 30) -> dict[str, Any]:
        return {
            "invariants": asdict(runtime.ledger.verify_invariants()),
            "snapshot": asdict(runtime.ledger.snapshot()),
            "entries": [asdict(e) for e in runtime.ledger.recent_journal_entries(limit=limit)],
        }

    @api.get("/api/finance")
    def get_finance() -> dict[str, Any]:
        inc = runtime.ledger.income_statement()
        bs = runtime.ledger.balance_sheet()
        cf = runtime.ledger.cash_flow_statement()
        tb = runtime.ledger.trial_balance()
        biz = compute_business_metrics(runtime.ledger)
        return {
            "copper_per_gold": COPPER_PER_GOLD,
            "income_statement": asdict(inc),
            "balance_sheet": asdict(bs),
            "cash_flow": asdict(cf),
            "trial_balance": [asdict(r) for r in tb],
            "metrics": asdict(biz),
        }

    @api.get("/api/medallion")
    def get_medallion() -> dict[str, Any]:
        summary = read_medallion_summary(runtime.ledger)
        return {
            "last_rebuild": runtime.last_medallion_rebuild,
            "summary": asdict(summary),
        }

    @api.post("/api/medallion/rebuild")
    def trigger_medallion_rebuild() -> dict[str, Any]:
        report = rebuild_analytics(runtime.ledger)
        payload = asdict(report)
        runtime.last_medallion_rebuild = payload
        return {
            "rebuild": payload,
            "summary": payload,
        }

    @api.get("/api/adaptation")
    def get_adaptation() -> dict[str, Any]:
        with runtime.lock:
            online_path = runtime.results_dir / "online_adaptation_summary.json"
            online_summary: dict[str, Any] | None = None
            if online_path.is_file():
                online_summary = json.loads(online_path.read_text(encoding="utf-8"))
            tick = runtime.sim.current_tick
            cal = calendar_for_tick(tick, ticks_per_season=runtime.sim.ticks_per_season)
            snap = runtime.ledger.snapshot()
            active_recipes = runtime.ledger.list_recipes(active_only=True)
            live_class_matches: list[dict[str, Any]] = []
            for cls in ADVENTURER_CLASSES:
                target = seasonal_preference(cls, cal.season)
                if active_recipes:
                    closest = min(active_recipes, key=lambda r: l1_distance(target, r.mix.as_tuple()))
                    dist = l1_distance(target, closest.mix.as_tuple())
                    live_class_matches.append(
                        {
                            "character_class": cls,
                            "archetype": CLASS_ARCHETYPE[cls],
                            "closest_sku": closest.sku,
                            "closest_name": closest.name,
                            "closest_mix": closest.mix.as_dict(),
                            "l1_distance_ml": dist,
                            "discovered": dist <= 20,
                            "in_stock": snap.potion_inventory.get(closest.sku, 0),
                            "reputation": round(runtime.sim.reputation.get(cls, 0.5), 3),
                        }
                    )
            return {
                "feature_schema_hash": FEATURE_SCHEMA_HASH,
                "season": cal.season,
                "active_policy": runtime.active_policy_name,
                "shadow_policy": runtime.shadow_policy_name,
                "registered_models": [asdict(m) for m in runtime.registry.list_manifests()],
                "shadow_report": (
                    runtime.shadow_tracker.report(current_tick=tick)
                    if runtime.sim.shadow_tracker
                    else None
                ),
                "live_class_matches": live_class_matches,
                "online_benchmark": online_summary,
            }

    @api.post("/api/ledger/stress-test")
    def run_stress_test(body: StressTestRequest) -> dict[str, Any]:
        report = run_concurrency_suite(workers=body.workers)
        return asdict(report)

    @api.get("/api/benchmarks")
    def get_benchmarks() -> dict[str, Any]:
        summary_path = runtime.results_dir / "benchmark_summary.json"
        if not summary_path.is_file():
            raise HTTPException(status_code=404, detail="Benchmark summary not generated yet")
        data: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
        return data

    # Serve built Vite production bundle when present so `apothecary serve` works standalone.
    dist_dir = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if (dist_dir / "index.html").is_file():
        api.mount("/", StaticFiles(directory=dist_dir, html=True), name="frontend")

    return api
