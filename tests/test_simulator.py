"""Tests for the closed-loop apothecary tick simulator and heuristic policy."""

from pathlib import Path

from apothecary.ledger import ApothecaryLedger
from apothecary.policies import HeuristicPolicy
from apothecary.simulator import ApothecarySimulator


def test_simulator_runs_one_week_preserving_ledger_invariants_and_earning_gold(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "sim.db")
    sim = ApothecarySimulator(ledger=ledger, policy=HeuristicPolicy(), seed=7)

    results = sim.step_many(84)

    assert len(results) == 84
    assert sim.current_tick == 84
    assert ledger.verify_invariants().ok is True

    snap = ledger.snapshot()
    assert snap.gold >= 0
    assert sim.total_potions_sold > 0
    assert sim.total_revenue_gold > 0
    assert len(sim.visit_records) > 50


def test_simulator_is_reproducible_under_same_seed(tmp_path: Path) -> None:
    sim_a = ApothecarySimulator(ledger=ApothecaryLedger(tmp_path / "a.db"), policy=HeuristicPolicy(), seed=42)
    sim_b = ApothecarySimulator(ledger=ApothecaryLedger(tmp_path / "b.db"), policy=HeuristicPolicy(), seed=42)

    sim_a.step_many(48)
    sim_b.step_many(48)

    assert sim_a.ledger.snapshot() == sim_b.ledger.snapshot()
    assert sim_a.total_revenue_gold == sim_b.total_revenue_gold
    assert sim_a.total_potions_sold == sim_b.total_potions_sold
