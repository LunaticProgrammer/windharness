from pathlib import Path

from windharness import (
    ActionKind,
    ActionOutcome,
    BuildError,
    CallableAdapter,
    Harness,
    LearnedNote,
    LessonStore,
    Plan,
    PlannedAction,
)


def test_failed_run_writes_a_lesson_and_next_run_reads_it(values, tmp_path: Path):
    attempts = {"n": 0}

    def learn(task, context):
        hints = [lesson.what_to_try_next for lesson in context.lessons]
        summary = "I read the notes."
        if hints:
            summary += " Lessons: " + " ".join(hints)
        return LearnedNote(summary=summary, sources=["notes"], from_lessons=hints)

    def plan(task, learned, context):
        return Plan(
            rationale="mount the dynamo",
            rung="local",
            actions=[
                PlannedAction(
                    kind=ActionKind.WRITE,
                    what="Mount the dynamo on the tower",
                    why="This makes the power",
                    estimated_tokens=20,
                )
            ],
        )

    def build(action, context):
        attempts["n"] += 1
        # First call fails. After a lesson exists, succeed.
        if not context.lessons:
            raise BuildError("The tower fell. The dynamo was not tested.")
        return ActionOutcome(ok=True, output="it holds", tokens=20)

    harness = Harness(
        values=values,
        adapter=CallableAdapter(learn=learn, plan=plan, build=build),
    )
    first = harness.run("Build a windmill")
    # max_retries is 1, so the first failure saves a lesson and the retry should succeed.
    assert first.lessons_saved
    assert any("test the dynamo" in lesson.what_to_try_next.lower() for lesson in first.lessons_saved)
    assert first.ok is True
    assert attempts["n"] == 2

    store = LessonStore(first.lessons_path)
    saved = store.load()
    assert saved
    assert "Mount the dynamo" in saved[0].what_failed

    # A brand new harness with the same values (same lessons path) should see them
    # even before it does any work.
    seen = {"lessons": []}

    def learn_again(task, context):
        seen["lessons"] = list(context.lessons)
        return LearnedNote(
            summary="I remember the fall.",
            sources=["notes"],
            from_lessons=[lesson.what_to_try_next for lesson in context.lessons],
        )

    def always_ok(action, context):
        return ActionOutcome(ok=True, output="ok", tokens=20)

    second = Harness(
        values=values,
        adapter=CallableAdapter(learn=learn_again, plan=plan, build=always_ok),
    ).run("Build a windmill again")
    assert second.ok is True
    assert seen["lessons"], "the second run should load lessons from disk"
    assert "test the dynamo" in seen["lessons"][0].what_to_try_next.lower()


def test_rollback_is_called_on_failure(values):
    rolled = []

    def learn(task, context):
        return LearnedNote(summary="ready", sources=["x"])

    def plan(task, learned, context):
        return Plan(
            rationale="one risky step",
            actions=[
                PlannedAction(
                    kind=ActionKind.WRITE,
                    what="Tighten the bolts",
                    why="Hold the frame",
                    estimated_tokens=10,
                )
            ],
        )

    def build(action, context):
        raise BuildError("A bolt snapped.")

    def rollback(action, context):
        rolled.append(action.what)

    # No retries, so we stop after the first failure.
    values.failure_is_part_of_the_build.max_retries = 0
    result = Harness(
        values=values,
        adapter=CallableAdapter(learn=learn, plan=plan, build=build, rollback=rollback),
    ).run("Tighten")
    assert result.ok is False
    assert rolled == ["Tighten the bolts"]
    assert result.lessons_saved
