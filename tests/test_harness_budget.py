from windharness import (
    ActionKind,
    ActionOutcome,
    CallableAdapter,
    Harness,
    LearnedNote,
    Plan,
    PlannedAction,
)


def test_harness_stops_when_parts_budget_is_too_small(tight_budget_values):
    def learn(task, context):
        return LearnedNote(summary="I read the notes.", sources=["notes"])

    def plan(task, learned, context):
        return Plan(
            rationale="three expensive steps",
            rung="local",
            actions=[
                PlannedAction(
                    kind=ActionKind.CALL,
                    what=f"Step {i}",
                    why="needs tokens",
                    estimated_tokens=80,
                )
                for i in range(3)
            ],
        )

    def build(action, context):
        return ActionOutcome(ok=True, output=action.what, tokens=80)

    result = Harness(
        values=tight_budget_values,
        adapter=CallableAdapter(learn=learn, plan=plan, build=build),
    ).run("Spend it all")
    assert result.ok is False
    assert result.error and "budget" in result.error.lower()
    # First step should have been charged (80 of 100 tokens).
    assert result.tokens_used >= 80
    assert result.tokens_used <= 100


def test_default_callable_adapter_runs_a_plain_function(values):
    def fn(action, context):
        return f"hello {context.task}"

    result = Harness(values=values, adapter=CallableAdapter(fn)).run("world")
    assert result.ok is True
    assert result.output == ["hello world"]
    assert result.learned is not None and result.learned.summary
