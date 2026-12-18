import pytest

from windharness import CallableAdapter, LangGraphAdapter, LearnedNote, Plan
from windharness.adapters import RunContext
from windharness.budget import EscalationLadder, PartsBudget
from windharness.types import ActionKind, LadderRung


def _ctx():
    return RunContext(
        task="demo",
        docs=["a note"],
        lessons=[],
        memory=[],
        budget=PartsBudget(),
        ladder=EscalationLadder([LadderRung("local", 0.0)]),
        values=None,
        log=None,
        run_id="test",
    )


def test_callable_adapter_needs_a_function():
    with pytest.raises(TypeError):
        CallableAdapter()


def test_langgraph_adapter_needs_a_graph():
    with pytest.raises(TypeError, match="compiled graph"):
        LangGraphAdapter()


def test_langgraph_adapter_calls_invoke_when_given_a_graph():
    class FakeGraph:
        def invoke(self, state):
            return {"echo": state.get("action")}

    adapter = LangGraphAdapter(FakeGraph())
    ctx = _ctx()
    learned = LearnedNote(summary="read the docs", sources=["docs"])
    plan = adapter.plan("do work", learned, ctx)
    assert isinstance(plan, Plan)
    assert plan.actions[0].kind == ActionKind.CALL
    outcome = adapter.build_action(plan.actions[0], ctx)
    assert outcome.ok is True
    assert outcome.output["echo"] == "do work"
