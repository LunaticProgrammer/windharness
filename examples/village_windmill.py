#!/usr/bin/env python3
"""An offline demo: build a village windmill from scrap.

No API keys. A fake model plays the builder.
The run shows a parts budget, a consent gate, a public log,
a failed first try, a lesson, and a retry that works.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

# Allow `python examples/village_windmill.py` without an install.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from windharness import (  # noqa: E402
    ActionKind,
    ActionOutcome,
    BuildError,
    CallableAdapter,
    Harness,
    LearnedNote,
    Plan,
    PlannedAction,
    load_values,
)

LOGS = Path(__file__).resolve().parent / "run-logs"


class FakeVillageBuilder:
    """A scripted stand-in for a language model. It never goes online."""

    def __init__(self) -> None:
        self.dynamo_tested = False
        self.rolled_back: list[str] = []

    def learn(self, task, context) -> LearnedNote:
        sources = list(context.docs)
        from_lessons = [lesson.what_to_try_next for lesson in context.lessons if lesson.what_to_try_next]
        parts = [
            "I read the scrap-yard notes.",
            "We have a bicycle dynamo, PVC pipe, and bottle caps.",
        ]
        if from_lessons:
            parts.append("Past failures taught me: " + " ".join(from_lessons))
        else:
            parts.append("There are no past lessons yet.")
        sources.append("scrap-yard notes")
        return LearnedNote(
            summary=" ".join(parts),
            sources=sources,
            from_lessons=from_lessons,
        )

    def plan(self, task, learned, context) -> Plan:
        actions = [
            PlannedAction(
                kind=ActionKind.READ,
                what="Inspect the scrap parts",
                why="Scrap first: use what we already have.",
                estimated_tokens=80,
            ),
        ]
        learned_to_test = any("test the dynamo" in item.lower() for item in learned.from_lessons)
        if learned_to_test:
            actions.append(
                PlannedAction(
                    kind=ActionKind.READ,
                    what="Test the dynamo before mounting",
                    why="Last build taught us this.",
                    estimated_tokens=80,
                )
            )
        actions.extend(
            [
                PlannedAction(
                    kind=ActionKind.WRITE,
                    what="Mount the dynamo on the tower",
                    why="This is what makes the power.",
                    estimated_tokens=120,
                ),
                PlannedAction(
                    kind=ActionKind.SEND,
                    what="Tell the village the lights work",
                    why="The village comes first. They should hear the good news.",
                    estimated_tokens=60,
                ),
            ]
        )
        rationale = (
            "Build a small windmill from scrap, cheap first."
            if not learned_to_test
            else "Same plan, but test the dynamo before we mount it."
        )
        return Plan(rationale=rationale, rung="local", actions=actions)

    def build(self, action, context) -> ActionOutcome:
        what = action.what
        if what.startswith("Inspect"):
            return ActionOutcome(
                ok=True,
                output="Bicycle dynamo, PVC pipe, bottle-cap blades. All usable.",
                tokens=80,
            )
        if what.startswith("Test the dynamo"):
            self.dynamo_tested = True
            return ActionOutcome(
                ok=True,
                output="The dynamo works. About 12V at a good spin.",
                tokens=80,
            )
        if what.startswith("Mount the dynamo"):
            if not self.dynamo_tested:
                raise BuildError("The tower fell. The dynamo was not tested.")
            return ActionOutcome(
                ok=True,
                output="Tower holds. Blades spin. A small bulb lights up.",
                tokens=120,
            )
        if what.startswith("Tell the village"):
            return ActionOutcome(
                ok=True,
                output="A short note is ready for the village board.",
                tokens=60,
            )
        if what.startswith("Pay"):
            return ActionOutcome(ok=True, output="Payment skipped in this demo.", tokens=40)
        return ActionOutcome(ok=True, output=f"Did: {what}", tokens=50)

    def rollback(self, action, context) -> None:
        self.rolled_back.append(action.what)


def village_consent(action) -> bool:
    """Auto-approve village news. Auto-deny payments. This is a demo callback."""
    print(f"    Consent needed: {action.what}")
    print(f"    Why: {action.why}")
    if action.kind == ActionKind.PAY:
        print("    Decision: no (payments need a real human).")
        return False
    print("    Decision: yes.")
    return True


def banner(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))
    print()


def main() -> int:
    if LOGS.exists():
        shutil.rmtree(LOGS)
    LOGS.mkdir(parents=True, exist_ok=True)

    values = load_values(ROOT / "values.yaml", base_dir=LOGS)
    builder = FakeVillageBuilder()
    harness = Harness(
        values=values,
        adapter=CallableAdapter(
            learn=builder.learn,
            plan=builder.plan,
            build=builder.build,
            rollback=builder.rollback,
        ),
        on_consent=village_consent,
        memory=["William started with scrap, a library book, and a stubborn plan."],
    )

    docs = [
        "The scrap yard has a bicycle dynamo, PVC pipe, and bottle caps.",
        "The village needs light for reading after dark.",
    ]

    banner("Run 1: build a backyard windmill from scrap")
    print("The first try will fail. That is part of the build.")
    print()
    result = harness.run("Build a small windmill from scrap.", docs=docs)

    print(f"ok:          {result.ok}")
    print(f"attempts:    {result.attempts}")
    print(f"tokens used: {result.tokens_used}")
    print(f"cost used:   ${result.cost_used:.4f}  (local rung is free)")
    print(f"time used:   {result.seconds_used:.2f}s")
    if result.lessons_saved:
        print("lessons:")
        for lesson in result.lessons_saved:
            print(f"  - failed: {lesson.what_failed}")
            print(f"    next:   {lesson.what_to_try_next}")
    if result.ok:
        print("output:")
        for item in result.output or []:
            print(f"  - {item}")
    elif result.error:
        print(f"error: {result.error}")

    banner("Run 2: a payment should be denied")
    print("Village first: pay actions need a human yes. This callback says no.")
    print()

    def pay_plan(task, learned, context) -> Plan:
        return Plan(
            rationale="Try to pay a supplier. This should be blocked.",
            rung="local",
            actions=[
                PlannedAction(
                    kind=ActionKind.PAY,
                    what="Pay the scrap dealer $20",
                    why="We used their dynamo.",
                    estimated_tokens=40,
                )
            ],
        )

    pay_harness = Harness(
        values=values,
        adapter=CallableAdapter(learn=builder.learn, plan=pay_plan, build=builder.build),
        on_consent=village_consent,
    )
    denied = pay_harness.run("Pay the scrap dealer.")
    print(f"ok:     {denied.ok}")
    print(f"error:  {denied.error}")

    banner("Public logs")
    print(f"JSONL:   {result.jsonl_path}")
    print(f"Human:   {result.human_path}")
    print(f"Lessons: {result.lessons_path}")
    print()
    print("Last lines of the human log:")
    print()
    human = Path(result.human_path)
    if human.exists():
        lines = human.read_text(encoding="utf-8").strip().splitlines()
        for line in lines[-18:]:
            print(line)
    return 0 if result.ok and not denied.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
