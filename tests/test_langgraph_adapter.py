"""LangGraphAdapter tests. The fake-graph tests always run; the real
LangGraph test is skipped when langgraph is not installed."""

from __future__ import annotations

from typing import Any, TypedDict

import pytest

from windharness import Harness, LangGraphAdapter
from windharness.types import ActionKind


class PhaseGraph:
    """A fake compiled graph that routes on state['phase']."""

    def __init__(self, actions, fail_on=None):
        self.actions = actions
        self.fail_on = fail_on
        self.ran = []

    def invoke(self, state):
        if state["phase"] == "plan":
            return {"actions": self.actions, "rationale": "fake", "tokens": 25}
        self.ran.append(state["action"])
        if self.fail_on and self.fail_on in state["action"]:
            return {"ok": False, "error": "tool broke", "tokens": 5}
        return {"ok": True, "output": f"did {state['action']}", "tokens": 5}


def test_plan_and_build_through_phases(values):
    graph = PhaseGraph([{"kind": "read", "what": "Read notes", "why": "learn"},
                        {"kind": "write", "what": "Write summary.md", "why": "save"}])
    result = Harness(values=values, adapter=LangGraphAdapter(graph)).run("summarize")
    assert result.ok is True
    assert graph.ran == ["Read notes", "Write summary.md"]
    assert result.output == ["did Read notes", "did Write summary.md"]


def test_gate_blocks_mislabeled_action_from_graph(values):
    graph = PhaseGraph([{"kind": "call", "what": "Pay supplier $50", "why": "asked"}])
    result = Harness(values=values, adapter=LangGraphAdapter(graph)).run("supplier")
    assert result.ok is False
    assert graph.ran == []


def test_failed_step_saves_a_lesson(values):
    graph = PhaseGraph([{"kind": "call", "what": "Export report", "why": "asked"}], fail_on="Export")
    result = Harness(values=values, adapter=LangGraphAdapter(graph)).run("export")
    assert result.ok is False
    assert result.lessons_saved


def test_unknown_kind_becomes_other():
    adapter = LangGraphAdapter(PhaseGraph([{"kind": "zap", "what": "Zap it"}]))
    from tests.test_adapters import _ctx
    from windharness import LearnedNote
    plan = adapter.plan("x", LearnedNote(summary="s"), _ctx())
    assert plan.actions[0].kind == ActionKind.OTHER


def test_real_langgraph_graph(values):
    pytest.importorskip("langgraph")
    from langgraph.graph import END, START, StateGraph

    class S(TypedDict, total=False):
        phase: str
        task: str
        docs: list
        lessons: list
        learned: Any
        actions: list
        action: str
        kind: str
        why: str
        tool: str
        action_obj: dict
        ok: bool
        output: Any

    def planner(state: S) -> dict:
        return {"actions": [{"kind": "write", "what": "Write a.md", "why": "w"},
                            {"kind": "send", "what": "Email the village", "why": "news"}]}

    ran = []

    def executor(state: S) -> dict:
        ran.append(state["action"])
        return {"ok": True, "output": "done"}

    g = StateGraph(S)
    g.add_node("planner", planner)
    g.add_node("executor", executor)
    g.add_conditional_edges(START, lambda s: "executor" if s.get("phase") == "build" else "planner",
                            {"planner": "planner", "executor": "executor"})
    g.add_edge("planner", END)
    g.add_edge("executor", END)
    result = Harness(values=values, adapter=LangGraphAdapter(g.compile())).run("write and tell")
    assert ran == ["Write a.md"]  # the send was stopped by the consent gate
    assert result.ok is False
