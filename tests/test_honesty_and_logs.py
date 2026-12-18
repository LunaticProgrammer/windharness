from pathlib import Path

from windharness import (
    ActionKind,
    ActionOutcome,
    CallableAdapter,
    Harness,
    LearnedNote,
    Plan,
    PlannedAction,
)


def _simple(values, output, claims=None):
    def learn(task, context):
        return LearnedNote(summary="I read a book about energy.", sources=["a book"])

    def plan(task, learned, context):
        return Plan(
            rationale="one step",
            actions=[
                PlannedAction(
                    kind=ActionKind.READ,
                    what="State a fact",
                    why="Share what I learned",
                    estimated_tokens=10,
                )
            ],
        )

    def build(action, context):
        return ActionOutcome(ok=True, output=output, tokens=10, claims=claims or [])

    return Harness(values=values, adapter=CallableAdapter(learn=learn, plan=plan, build=build))


def test_honesty_stub_flags_unsourced_marker(values):
    result = _simple(values, "The river is dry [unsourced].").run("Speak")
    assert result.ok is False
    assert result.error and "unsourced" in result.error.lower()


def test_honesty_stub_flags_claim_without_source(values):
    result = _simple(
        values,
        {"text": "The river is dry", "claims": [{"text": "The river is dry"}]},
        claims=[{"text": "The river is dry"}],
    ).run("Speak")
    assert result.ok is False
    assert result.error and "no source" in result.error.lower()


def test_honesty_stub_allows_sourced_claim(values):
    result = _simple(
        values,
        {"text": "The river is dry", "claims": [{"text": "The river is dry", "source": "a book"}]},
        claims=[{"text": "The river is dry", "source": "a book"}],
    ).run("Speak")
    assert result.ok is True


def test_logs_are_written_in_jsonl_and_markdown(values):
    result = _simple(values, "The bulb lit.", claims=[{"text": "The bulb lit", "source": "eyes"}]).run(
        "Build a light"
    )
    assert result.ok is True
    jsonl = Path(result.jsonl_path)
    human = Path(result.human_path)
    assert jsonl.exists()
    assert human.exists()
    jsonl_text = jsonl.read_text(encoding="utf-8")
    human_text = human.read_text(encoding="utf-8")
    assert "Build a light" in jsonl_text
    assert '"phase": "learn"' in jsonl_text
    assert '"phase": "plan"' in jsonl_text
    assert '"phase": "build"' in jsonl_text
    assert '"phase": "check"' in jsonl_text
    assert "## Run" in human_text
    assert "**Task:** Build a light" in human_text
    assert "### Learn" in human_text
    assert "### Plan" in human_text
    assert "### Build" in human_text
    assert "Why:" in human_text
