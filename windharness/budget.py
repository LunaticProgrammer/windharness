"""Scrap first: a parts budget, and a cheap-to-dear escalation ladder."""

from __future__ import annotations

from dataclasses import dataclass, field

from windharness.types import BudgetExceeded, LadderRung


@dataclass
class PartsBudget:
    """Tokens, money, and time the agent may spend in one run."""

    max_tokens: int = 8000
    max_cost_usd: float = 0.50
    max_seconds: float = 30.0
    tokens_used: int = 0
    cost_used: float = 0.0
    seconds_used: float = 0.0

    def remaining(self) -> dict[str, float]:
        return {
            "tokens": max(0, self.max_tokens - self.tokens_used),
            "cost_usd": max(0.0, round(self.max_cost_usd - self.cost_used, 6)),
            "seconds": max(0.0, round(self.max_seconds - self.seconds_used, 4)),
        }

    def can_afford(self, tokens: int = 0, cost_usd: float = 0.0, seconds: float = 0.0) -> bool:
        return (
            self.tokens_used + tokens <= self.max_tokens
            and self.cost_used + cost_usd <= self.max_cost_usd + 1e-12
            and self.seconds_used + seconds <= self.max_seconds + 1e-12
        )

    def charge(self, tokens: int = 0, cost_usd: float = 0.0, seconds: float = 0.0) -> None:
        if not self.can_afford(tokens, cost_usd, seconds):
            left = self.remaining()
            raise BudgetExceeded(
                "Parts budget is spent. "
                f"Asked for {tokens} tokens, ${cost_usd:.4f}, {seconds:.2f}s. "
                f"Left: {int(left['tokens'])} tokens, ${left['cost_usd']:.4f}, "
                f"{left['seconds']:.2f}s."
            )
        self.tokens_used += tokens
        self.cost_used += cost_usd
        self.seconds_used += seconds

    def snapshot(self) -> dict[str, float | int]:
        left = self.remaining()
        return {
            "tokens_used": self.tokens_used,
            "tokens_max": self.max_tokens,
            "cost_used": round(self.cost_used, 6),
            "cost_max": self.max_cost_usd,
            "seconds_used": round(self.seconds_used, 4),
            "seconds_max": self.max_seconds,
            "tokens_left": int(left["tokens"]),
            "cost_left": left["cost_usd"],
            "seconds_left": left["seconds"],
        }


@dataclass
class EscalationLadder:
    """Start with scrap. Climb only when a cheaper rung cannot do the work."""

    rungs: list[LadderRung] = field(default_factory=list)

    def by_name(self, name: str) -> LadderRung:
        for rung in self.rungs:
            if rung.name == name:
                return rung
        if self.rungs:
            return self.rungs[0]
        return LadderRung(name=name or "local", cost_per_1k_tokens=0.0)

    def cheapest(self) -> LadderRung:
        if not self.rungs:
            return LadderRung("local", 0.0)
        return min(self.rungs, key=lambda r: (r.cost_per_1k_tokens, r.name))

    def pick(self, budget: PartsBudget, tokens: int = 150) -> LadderRung:
        """Return the cheapest rung this budget can still afford."""
        ordered = sorted(self.rungs, key=lambda r: (r.cost_per_1k_tokens, r.name))
        if not ordered:
            return LadderRung("local", 0.0)
        for rung in ordered:
            cost = cost_for(rung, tokens)
            if budget.can_afford(tokens, cost, 0.0):
                return rung
        # Nothing fits. Stay on scrap: the cheapest rung.
        # The budget guard will stop the run when the parts actually run out.
        return ordered[0]

    def escalate(self, current: str, budget: PartsBudget, tokens: int = 150) -> LadderRung | None:
        """The next dearer rung, if the budget can cover it."""
        ordered = sorted(self.rungs, key=lambda r: (r.cost_per_1k_tokens, r.name))
        names = [r.name for r in ordered]
        try:
            idx = names.index(current)
        except ValueError:
            idx = -1
        for rung in ordered[idx + 1 :]:
            cost = cost_for(rung, tokens)
            if budget.can_afford(tokens, cost, 0.0):
                return rung
        return None


def cost_for(rung: LadderRung, tokens: int) -> float:
    return (max(0, tokens) / 1000.0) * rung.cost_per_1k_tokens
