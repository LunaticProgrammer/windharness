import pytest

from windharness import EscalationLadder, PartsBudget
from windharness.types import BudgetExceeded, LadderRung


def test_charge_and_remaining():
    budget = PartsBudget(max_tokens=100, max_cost_usd=1.0, max_seconds=10)
    budget.charge(40, 0.25, 1.5)
    left = budget.remaining()
    assert left["tokens"] == 60
    assert left["cost_usd"] == pytest.approx(0.75)
    assert left["seconds"] == pytest.approx(8.5)


def test_budget_blocks_when_spent():
    budget = PartsBudget(max_tokens=50, max_cost_usd=0.01, max_seconds=1)
    budget.charge(50, 0.01, 1)
    assert not budget.can_afford(1, 0.0, 0.0)
    with pytest.raises(BudgetExceeded):
        budget.charge(1, 0.0, 0.0)


def test_ladder_picks_cheapest_affordable():
    ladder = EscalationLadder(
        [
            LadderRung("cache", 0.0),
            LadderRung("small", 0.15),
            LadderRung("large", 2.50),
        ]
    )
    cheap = PartsBudget(max_tokens=1000, max_cost_usd=0.0, max_seconds=10)
    assert ladder.pick(cheap, tokens=200).name == "cache"

    mid = PartsBudget(max_tokens=1000, max_cost_usd=0.05, max_seconds=10)
    mid.charge(0, 0.05, 0)  # cash is spent, free rungs still work
    assert ladder.pick(mid, tokens=200).name == "cache"


def test_ladder_escalate():
    ladder = EscalationLadder(
        [
            LadderRung("cache", 0.0),
            LadderRung("small", 0.15),
            LadderRung("large", 2.50),
        ]
    )
    budget = PartsBudget(max_tokens=10_000, max_cost_usd=10.0, max_seconds=30)
    nxt = ladder.escalate("cache", budget, tokens=1000)
    assert nxt is not None and nxt.name == "small"
    nxt = ladder.escalate("small", budget, tokens=1000)
    assert nxt is not None and nxt.name == "large"
    assert ladder.escalate("large", budget, tokens=1000) is None
