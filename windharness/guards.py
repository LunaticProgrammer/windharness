"""Pluggable guards: budget, consent, and a no-fabrication stub."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from windharness.budget import EscalationLadder, PartsBudget, cost_for
from windharness.config import HonestyConfig
from windharness.consent import ConsentGate
from windharness.types import (
    ActionOutcome,
    BudgetExceeded,
    ConsentDenied,
    HonestyError,
    LearnedNote,
    PlannedAction,
)


@dataclass
class GuardDecision:
    ok: bool
    reason: str = ""


class Guard(ABC):
    """A hook that can block an action or a finished run."""

    name: str = "guard"

    def before_action(self, action: PlannedAction, context: Any) -> GuardDecision:
        return GuardDecision(ok=True)

    def after_run(self, output: Any, learned: Optional[LearnedNote], context: Any) -> GuardDecision:
        return GuardDecision(ok=True)

    def after_action(self, action: PlannedAction, outcome: Any, context: Any) -> None:
        """Called after an action ran (successfully or not). Default: nothing."""
        return None


class BudgetGuard(Guard):
    """Scrap first: refuse work the parts budget cannot cover."""

    name = "budget"

    def __init__(self, budget: PartsBudget, ladder: EscalationLadder, enabled: bool = True):
        self.budget = budget
        self.ladder = ladder
        self.enabled = enabled

    def estimate(self, action: PlannedAction, rung_name: str) -> tuple[int, float, float]:
        tokens = action.estimated_tokens or 150
        seconds = action.estimated_seconds or 0.0
        cost = cost_for(self.ladder.by_name(rung_name), tokens)
        return tokens, cost, seconds

    def before_action(self, action: PlannedAction, context: Any) -> GuardDecision:
        if not self.enabled:
            return GuardDecision(ok=True)
        rung_name = getattr(context, "rung_name", "local")
        tokens, cost, seconds = self.estimate(action, rung_name)
        if self.budget.can_afford(tokens, cost, seconds):
            return GuardDecision(ok=True, reason="within budget")
        left = self.budget.remaining()
        return GuardDecision(
            ok=False,
            reason=(
                "Parts budget cannot cover this action. "
                f"Need {tokens} tokens, ${cost:.4f}, {seconds:.2f}s. "
                f"Left: {int(left['tokens'])} tokens, ${left['cost_usd']:.4f}, "
                f"{left['seconds']:.2f}s."
            ),
        )

    def charge(self, tokens: int, cost_usd: float, seconds: float) -> None:
        if not self.enabled:
            return
        self.budget.charge(tokens, cost_usd, seconds)


class ConsentGuard(Guard):
    """Village first: wrap the consent gate as a guard."""

    name = "consent"

    def __init__(self, gate: ConsentGate):
        self.gate = gate

    def after_action(self, action: PlannedAction, outcome: Any, context: Any) -> None:
        # Taint tracking: the agent has now seen this tool's output.
        self.gate.observe_tool_output(action.tool, getattr(outcome, "output", outcome))

    def before_action(self, action: PlannedAction, context: Any) -> GuardDecision:
        if not self.gate.needs_consent(action):
            return GuardDecision(ok=True)
        if self.gate.approve(action):
            return GuardDecision(ok=True, reason="human said yes")
        return GuardDecision(
            ok=False,
            reason=(
                f"Village first: '{action.what}' ({action.kind.value}) "
                "needs a human yes, and did not get one."
            ),
        )


_UNSOURCED_MARK = re.compile(r"\[unsourced\]", re.IGNORECASE)


class HonestyGuard(Guard):
    """Stub for a no-fabrication check. Does not call a model.

    A real version would compare claims against sources.
    This stub flags a run if:
    - the output text contains the marker [unsourced], or
    - a claim dict is missing a source, when flag_if_no_sources is on.
    """

    name = "honesty"

    def __init__(self, config: HonestyConfig):
        self.config = config

    def after_run(self, output: Any, learned: Optional[LearnedNote], context: Any) -> GuardDecision:
        if not self.config.enabled:
            return GuardDecision(ok=True)

        claims = _collect_claims(output)
        text = output if isinstance(output, str) else str(output or "")

        if _UNSOURCED_MARK.search(text):
            return GuardDecision(
                ok=False,
                reason="Honesty stub: the output contains [unsourced] text.",
            )

        if self.config.flag_if_no_sources:
            missing = [
                claim
                for claim in claims
                if not str(claim.get("source") or claim.get("sources") or "").strip()
            ]
            if missing:
                return GuardDecision(
                    ok=False,
                    reason=(
                        "Honesty stub: "
                        f"{len(missing)} claim(s) have no source."
                    ),
                )

        return GuardDecision(ok=True, reason="no unsourced claims flagged")


def _collect_claims(output: Any) -> list[dict[str, Any]]:
    if output is None:
        return []
    if isinstance(output, dict) and isinstance(output.get("claims"), list):
        return [c for c in output["claims"] if isinstance(c, dict)]
    if isinstance(output, list) and output and isinstance(output[0], ActionOutcome):
        claims: list[dict[str, Any]] = []
        for item in output:
            claims.extend(item.claims or [])
            if isinstance(item.output, dict) and isinstance(item.output.get("claims"), list):
                claims.extend(c for c in item.output["claims"] if isinstance(c, dict))
        return claims
    return []


def raise_if_blocked(decision: GuardDecision, exc_type: type[Exception]) -> None:
    if not decision.ok:
        if exc_type is BudgetExceeded:
            raise BudgetExceeded(decision.reason)
        if exc_type is ConsentDenied:
            raise ConsentDenied(decision.reason)
        if exc_type is HonestyError:
            raise HonestyError(decision.reason)
        raise exc_type(decision.reason)
