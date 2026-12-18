"""windharness: a values-first agent harness.

Inspired by William Kamkwamba and The Boy Who Harnessed the Wind.
"""

from windharness.adapters import Adapter, CallableAdapter, LangGraphAdapter, RunContext
from windharness.ollama import OllamaAdapter, OllamaError, OllamaNotRunning
from windharness.budget import EscalationLadder, PartsBudget
from windharness.config import ValuesConfig, load_values
from windharness.consent import ConsentGate
from windharness.guards import BudgetGuard, ConsentGuard, Guard, HonestyGuard
from windharness.harness import Harness
from windharness.learn import LessonStore
from windharness.types import (
    ActionKind,
    ActionOutcome,
    BudgetExceeded,
    BuildError,
    CheckResult,
    ConsentDenied,
    HonestyError,
    LearnError,
    LearnedNote,
    Lesson,
    Plan,
    PlannedAction,
    RunResult,
)

__version__ = "0.1.0"

__all__ = [
    "Adapter",
    "ActionKind",
    "ActionOutcome",
    "BudgetExceeded",
    "BudgetGuard",
    "BuildError",
    "CallableAdapter",
    "CheckResult",
    "ConsentDenied",
    "ConsentGate",
    "ConsentGuard",
    "EscalationLadder",
    "Guard",
    "Harness",
    "HonestyError",
    "HonestyGuard",
    "LangGraphAdapter",
    "LearnError",
    "LearnedNote",
    "Lesson",
    "LessonStore",
    "OllamaAdapter",
    "OllamaError",
    "OllamaNotRunning",
    "PartsBudget",
    "Plan",
    "PlannedAction",
    "RunContext",
    "RunResult",
    "ValuesConfig",
    "load_values",
    "__version__",
]
