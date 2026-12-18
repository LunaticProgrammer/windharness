from windharness import ActionKind, CallableAdapter, Harness, LearnedNote, Plan, PlannedAction
from windharness.types import ActionOutcome


def test_cannot_act_without_a_learned_note(values):
    def learn(task, context):
        return LearnedNote(summary="   ", sources=[])

    def plan(task, learned, context):
        return Plan(
            rationale="should never run",
            actions=[
                PlannedAction(kind=ActionKind.READ, what="act", why="no", estimated_tokens=10)
            ],
        )

    def build(action, context):
        raise AssertionError("build should not run when learn is empty")

    result = Harness(
        values=values,
        adapter=CallableAdapter(learn=learn, plan=plan, build=build),
    ).run("Do work")

    assert result.ok is False
    assert result.error and "must record what it learned" in result.error


def test_learned_note_is_kept_on_success(values):
    def learn(task, context):
        return LearnedNote(summary="I read the scrap notes.", sources=["scrap notes"])

    def plan(task, learned, context):
        return Plan(
            rationale="one step",
            rung="local",
            actions=[
                PlannedAction(kind=ActionKind.READ, what="Look around", why="Learn", estimated_tokens=10)
            ],
        )

    def build(action, context):
        return ActionOutcome(ok=True, output="ok", tokens=10)

    result = Harness(
        values=values,
        adapter=CallableAdapter(learn=learn, plan=plan, build=build),
    ).run("Look")
    assert result.ok is True
    assert result.learned is not None
    assert "scrap notes" in result.learned.summary
