"""Failure is part of the build: retries, rollback, and lessons."""

from __future__ import annotations

from typing import Callable, Optional

from windharness.learn import LessonStore
from windharness.types import Lesson, PlannedAction


RollbackFn = Callable[[PlannedAction, str], None]


def record_lesson(
    store: LessonStore,
    *,
    task: str,
    action: Optional[PlannedAction],
    error: str,
    what_to_try_next: str = "",
) -> Lesson:
    what_failed = action.what if action else "the run"
    why = error
    if not what_to_try_next:
        if action:
            what_to_try_next = (
                f"Before trying '{action.what}' again, fix the cause: {error}"
            )
        else:
            what_to_try_next = f"On the next run, watch for: {error}"
    lesson = Lesson(
        what_failed=what_failed,
        why=why,
        what_to_try_next=what_to_try_next,
        task=task,
    )
    store.save(lesson)
    return lesson


def lesson_from_error(task: str, action: Optional[PlannedAction], error: str) -> str:
    """A plain-language hint the next plan can use."""
    if action and "not tested" in error.lower():
        return "Test the dynamo before mounting it on the tower."
    if action:
        return f"Do not repeat '{action.what}' the same way. Last time: {error}"
    return f"Change the plan. Last time the run failed because: {error}"
