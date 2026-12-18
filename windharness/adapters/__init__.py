"""Adapter interface, a plain Python callable adapter, and a LangGraph sketch."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from windharness.learn import default_learn
from windharness.types import (
    ActionKind,
    ActionOutcome,
    CheckResult,
    LearnedNote,
    Lesson,
    Plan,
    PlannedAction,
)


class RunContext:
    """What an adapter may read during a run. The harness fills this in."""

    def __init__(
        self,
        *,
        task: str,
        docs: list[str],
        lessons: list[Lesson],
        memory: list[str],
        budget: Any,
        ladder: Any,
        values: Any,
        log: Any,
        run_id: str,
        rung_name: str = "local",
    ):
        self.task = task
        self.docs = docs
        self.lessons = lessons
        self.memory = memory
        self.budget = budget
        self.ladder = ladder
        self.values = values
        self.log = log
        self.run_id = run_id
        self.rung_name = rung_name


LearnFn = Callable[[str, RunContext], LearnedNote]
PlanFn = Callable[[str, LearnedNote, RunContext], Plan]
BuildFn = Callable[[PlannedAction, RunContext], ActionOutcome | Any]
CheckFn = Callable[[list[ActionOutcome], RunContext], CheckResult]
RollbackFn = Callable[[PlannedAction, RunContext], None]


class Adapter(ABC):
    """Wrap any agent or framework so the harness can run it.

    Implement the five steps, or subclass CallableAdapter and pass hooks.
    """

    def learn(self, task: str, context: RunContext) -> LearnedNote:
        return default_learn(task, context.docs, context.lessons, context.memory)

    @abstractmethod
    def plan(self, task: str, learned: LearnedNote, context: RunContext) -> Plan:
        raise NotImplementedError

    @abstractmethod
    def build_action(self, action: PlannedAction, context: RunContext) -> ActionOutcome:
        raise NotImplementedError

    def check(self, outputs: list[ActionOutcome], context: RunContext) -> CheckResult:
        failed = [item for item in outputs if not item.ok]
        if failed:
            return CheckResult(ok=False, error=failed[-1].error or "an action failed")
        return CheckResult(ok=True, notes="all actions succeeded")

    def rollback(self, action: PlannedAction, context: RunContext) -> None:
        """Undo a failed or rejected action, if you can."""
        return None


class CallableAdapter(Adapter):
    """Run a plain Python function as the agent.

    Pass a single callable for the build step, or separate hooks
    for learn, plan, build, check, and rollback.
    """

    def __init__(
        self,
        fn: BuildFn | None = None,
        *,
        learn: LearnFn | None = None,
        plan: PlanFn | None = None,
        build: BuildFn | None = None,
        check: CheckFn | None = None,
        rollback: RollbackFn | None = None,
    ):
        self._fn = build or fn
        self._learn = learn
        self._plan = plan
        self._check = check
        self._rollback = rollback
        if self._fn is None and self._plan is None:
            raise TypeError("CallableAdapter needs a build function, or a plan hook.")

    def learn(self, task: str, context: RunContext) -> LearnedNote:
        if self._learn is not None:
            return self._learn(task, context)
        return super().learn(task, context)

    def plan(self, task: str, learned: LearnedNote, context: RunContext) -> Plan:
        if self._plan is not None:
            return self._plan(task, learned, context)
        return Plan(
            rationale="Run the given function once, using the cheapest rung we can afford.",
            rung=context.ladder.pick(context.budget).name if context.ladder else "local",
            actions=[
                PlannedAction(
                    kind=ActionKind.CALL,
                    what=task,
                    why="This is the work the caller asked for.",
                )
            ],
        )

    def build_action(self, action: PlannedAction, context: RunContext) -> ActionOutcome:
        if self._fn is None:
            raise TypeError("CallableAdapter has no build function.")
        result = self._fn(action, context)
        if isinstance(result, ActionOutcome):
            return result
        return ActionOutcome(ok=True, output=result)

    def check(self, outputs: list[ActionOutcome], context: RunContext) -> CheckResult:
        if self._check is not None:
            return self._check(outputs, context)
        return super().check(outputs, context)

    def rollback(self, action: PlannedAction, context: RunContext) -> None:
        if self._rollback is not None:
            self._rollback(action, context)
            return
        return super().rollback(action, context)


class LangGraphAdapter(Adapter):
    """Wrap a compiled LangGraph graph (or anything with ``invoke``).

    windharness keeps the loop (learn, plan, build, check, share) and the
    guards. The graph does the model and tool work. LangGraph itself is an
    optional extra: ``pip install -e ".[langgraph]"``. This class only needs
    an object with an ``invoke(state)`` method.

    Two ways to wire it:

    1. One graph that routes on ``state["phase"]``:
       - ``{"phase": "plan", "task", "docs", "lessons", "learned"}``
         should return a state with ``"actions"``: a list of dicts
         ``{"kind", "what", "why", "tool"}`` (or PlannedAction objects),
         and optionally ``"rationale"`` and ``"tokens"``.
       - ``{"phase": "build", "task", "action", "kind", "why", "tool",
         "action_obj", "learned"}`` runs ONE action. Return a dict. If it has
         ``"ok": False`` the step failed (``"error"`` says why). ``"output"``
         is the result (else the whole dict). ``"tokens"`` is optional.
    2. Separate ``planner=`` and ``executor=`` graphs with the same states.

    If the plan state has no ``"actions"``, the whole task becomes one CALL
    action, so a graph that just "does the task" still works.
    """

    def __init__(self, graph: Any = None, *, planner: Any = None, executor: Any = None,
                 config: Optional[dict] = None):
        self.graph = graph
        self.planner = planner or graph
        self.executor = executor or graph
        self.config = config
        for name, obj in (("planner", self.planner), ("executor", self.executor)):
            if obj is None or not callable(getattr(obj, "invoke", None)):
                raise TypeError(
                    f"LangGraphAdapter needs a compiled graph (an object with invoke()) "
                    f"for the {name}. Pass graph=..., or planner=... and executor=..."
                )

    def _invoke(self, runnable: Any, state: dict) -> Any:
        if self.config is not None:
            return runnable.invoke(state, self.config)
        return runnable.invoke(state)

    def plan(self, task: str, learned: LearnedNote, context: RunContext) -> Plan:
        rung = context.ladder.pick(context.budget).name if context.ladder else "local"
        state = {
            "phase": "plan",
            "task": task,
            "docs": list(context.docs),
            "lessons": [lesson.what_to_try_next for lesson in context.lessons if lesson.what_to_try_next],
            "learned": learned.summary,
        }
        out = self._invoke(self.planner, state)
        out = out if isinstance(out, dict) else {}
        tokens = int(out.get("tokens") or 0)
        if tokens and context.budget is not None:
            context.budget.charge(tokens, 0.0, 0.0)
        raw = out.get("actions")
        if not raw:
            return Plan(
                rationale=str(out.get("rationale") or "The graph gave no plan. Run it once for the task."),
                rung=rung,
                actions=[PlannedAction(kind=ActionKind.CALL, what=task, why="Run the graph for the task.")],
            )
        actions: list[PlannedAction] = []
        for item in raw:
            if isinstance(item, PlannedAction):
                actions.append(item)
            elif isinstance(item, dict) and str(item.get("what") or "").strip():
                actions.append(
                    PlannedAction(
                        kind=_kind(item.get("kind")),
                        what=str(item["what"]).strip(),
                        why=str(item.get("why") or "graph did not say"),
                        tool=str(item.get("tool") or "default"),
                        args=item["args"] if isinstance(item.get("args"), dict) else {},
                    )
                )
        return Plan(rationale=str(out.get("rationale") or "graph plan"), actions=actions, rung=rung)

    def build_action(self, action: PlannedAction, context: RunContext) -> ActionOutcome:
        state = {
            "phase": "build",
            "task": context.task,
            "action": action.what,
            "kind": action.kind.value,
            "why": action.why,
            "tool": action.tool,
            "action_obj": {"kind": action.kind.value, "what": action.what,
                           "why": action.why, "tool": action.tool},
            "learned": [lesson.what_to_try_next for lesson in context.lessons],
        }
        out = self._invoke(self.executor, state)
        if isinstance(out, dict):
            tokens = int(out.get("tokens") or 0)
            if out.get("ok") is False:
                return ActionOutcome(ok=False, error=str(out.get("error") or "graph step failed"), tokens=tokens)
            return ActionOutcome(ok=True, output=out.get("output", out), tokens=tokens)
        return ActionOutcome(ok=True, output=out)


def _kind(value: Any) -> ActionKind:
    raw = str(value or "").strip().lower()
    for kind in ActionKind:
        if raw == kind.value:
            return kind
    return ActionKind.OTHER


# Real local model support. Imported last to avoid a circular import.
from windharness.ollama import OllamaAdapter, OllamaError, OllamaNotRunning  # noqa: E402,F401

# Drop-in tool-call adapters for LangGraph and MCP. Optional extras only:
# neither framework is imported unless it is installed and a tool needs it.
from windharness.adapters._common import BlockedToolCallError, ConsentDeniedError  # noqa: E402
from windharness.adapters.langgraph import (  # noqa: E402
    LangGraphGuard,
    wrap_langgraph_tool,
    wrap_langgraph_tools,
)
from windharness.adapters.mcp import (  # noqa: E402
    BlockedMCPResult,
    GuardedMCPSession,
    wrap_mcp_session,
)

__all__ = [
    "Adapter",
    "BlockedMCPResult",
    "BlockedToolCallError",
    "CallableAdapter",
    "ConsentDeniedError",
    "GuardedMCPSession",
    "LangGraphAdapter",
    "LangGraphGuard",
    "OllamaAdapter",
    "OllamaError",
    "OllamaNotRunning",
    "RunContext",
    "wrap_langgraph_tool",
    "wrap_langgraph_tools",
    "wrap_mcp_session",
]
