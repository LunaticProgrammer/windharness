from windharness import ActionKind, CallableAdapter, Harness, PlannedAction, Plan
from windharness.types import ActionOutcome, LearnedNote


def _adapter(plan_actions, build=None):
    def learn(task, context):
        return LearnedNote(summary="I read the notes.", sources=["notes"])

    def plan(task, learned, context):
        return Plan(rationale="test plan", rung="local", actions=plan_actions)

    def default_build(action, context):
        return ActionOutcome(ok=True, output="did it", tokens=10)

    return CallableAdapter(learn=learn, plan=plan, build=build or default_build)


def test_sensitive_actions_denied_without_callback(values):
    adapter = _adapter(
        [
            PlannedAction(
                kind=ActionKind.SEND,
                what="Email the village",
                why="Share the news",
                estimated_tokens=10,
            )
        ]
    )
    harness = Harness(values=values, adapter=adapter)  # no on_consent
    result = harness.run("Send a note")
    assert result.ok is False
    assert result.error and "human yes" in result.error


def test_callback_can_approve_send(values):
    adapter = _adapter(
        [
            PlannedAction(
                kind=ActionKind.SEND,
                what="Email the village",
                why="Share the news",
                estimated_tokens=10,
            )
        ]
    )
    harness = Harness(values=values, adapter=adapter, on_consent=lambda action: True)
    result = harness.run("Send a note")
    assert result.ok is True
    assert result.output == ["did it"]


def test_callback_can_deny_pay(values):
    adapter = _adapter(
        [
            PlannedAction(
                kind=ActionKind.PAY,
                what="Pay a supplier",
                why="We used their parts",
                estimated_tokens=10,
            )
        ]
    )
    harness = Harness(values=values, adapter=adapter, on_consent=lambda action: False)
    result = harness.run("Pay someone")
    assert result.ok is False
    assert "Pay a supplier" in (result.error or "")


def test_delete_needs_consent(values):
    adapter = _adapter(
        [
            PlannedAction(
                kind=ActionKind.DELETE,
                what="Delete the old plan",
                why="It was wrong",
                estimated_tokens=10,
            )
        ]
    )
    result = Harness(values=values, adapter=adapter, on_consent=lambda a: False).run("clean up")
    assert result.ok is False


def test_read_does_not_need_consent(values):
    adapter = _adapter(
        [
            PlannedAction(
                kind=ActionKind.READ,
                what="Read a book",
                why="Learn first",
                estimated_tokens=10,
            )
        ]
    )
    result = Harness(values=values, adapter=adapter).run("Read")
    assert result.ok is True
