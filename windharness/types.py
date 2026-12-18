"""Shared types for the windharness core loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ActionKind(str, Enum):
    """What an action does, in plain terms."""

    READ = "read"
    WRITE = "write"
    SEND = "send"
    PAY = "pay"
    DELETE = "delete"
    CALL = "call"
    OTHER = "other"


# Actions that can touch other people or their things.
SENSITIVE_KINDS = frozenset({ActionKind.SEND, ActionKind.PAY, ActionKind.DELETE})


class BuildError(Exception):
    """Raised when one action in the build step fails."""


class GuardError(Exception):
    """Raised when a guard blocks a step."""


class LearnError(Exception):
    """Raised when the agent tries to act without first learning."""


class BudgetExceeded(GuardError):
    """Raised when the parts budget is spent."""


class ConsentDenied(GuardError):
    """Raised when a human says no, or no one is there to say yes."""


class HonestyError(GuardError):
    """Raised when the honesty stub flags unsourced claims."""


@dataclass
class LadderRung:
    name: str
    cost_per_1k_tokens: float = 0.0


@dataclass
class LearnedNote:
    """What the agent learned before acting. Required when library_book is on."""

    summary: str
    sources: list[str] = field(default_factory=list)
    from_lessons: list[str] = field(default_factory=list)

    def is_present(self) -> bool:
        return bool(self.summary and self.summary.strip())


@dataclass
class PlannedAction:
    kind: ActionKind
    what: str
    why: str
    tool: str = "default"
    estimated_tokens: int = 150
    estimated_seconds: float = 0.2
    # Optional tool arguments. The consent gate reads them (for example to see
    # whether a SQL statement only reads). Never required.
    args: dict[str, Any] = field(default_factory=dict)
    # Optional structured claims used by the honesty stub.
    claims: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Plan:
    rationale: str
    actions: list[PlannedAction] = field(default_factory=list)
    rung: str = "local"


@dataclass
class ActionOutcome:
    ok: bool
    output: Any = None
    error: Optional[str] = None
    tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    claims: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CheckResult:
    ok: bool
    notes: str = ""
    error: Optional[str] = None


@dataclass
class Lesson:
    what_failed: str
    why: str
    what_to_try_next: str
    task: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "what_failed": self.what_failed,
            "why": self.why,
            "what_to_try_next": self.what_to_try_next,
            "task": self.task,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Lesson":
        return cls(
            what_failed=str(data.get("what_failed", "")),
            why=str(data.get("why", "")),
            what_to_try_next=str(data.get("what_to_try_next", "")),
            task=str(data.get("task", "")),
        )


@dataclass
class RunResult:
    ok: bool
    output: Any = None
    learned: Optional[LearnedNote] = None
    plan: Optional[Plan] = None
    error: Optional[str] = None
    lessons_saved: list[Lesson] = field(default_factory=list)
    attempts: int = 1
    tokens_used: int = 0
    cost_used: float = 0.0
    seconds_used: float = 0.0
    jsonl_path: str = ""
    human_path: str = ""
    lessons_path: str = ""
