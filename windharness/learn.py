"""Library book: learn before you build, and keep lessons from past runs."""

from __future__ import annotations

import json
from pathlib import Path

from windharness.types import LearnedNote, LearnError, Lesson


class LessonStore:
    """A JSONL file of lessons from failed builds."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> list[Lesson]:
        if not self.path.exists():
            return []
        lessons: list[Lesson] = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    lessons.append(Lesson.from_dict(json.loads(line)))
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
        return lessons

    def save(self, lesson: Lesson) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(lesson.as_dict(), ensure_ascii=False) + "\n")


def default_learn(
    task: str,
    docs: list[str],
    lessons: list[Lesson],
    memory: list[str],
) -> LearnedNote:
    """A simple learned note, used when an adapter does not supply its own."""
    parts: list[str] = []
    if task:
        parts.append(f"The task is: {task}")
    if docs:
        parts.append("I read these notes: " + " | ".join(docs))
    if memory:
        parts.append("I also remember: " + " | ".join(memory))
    from_lessons = [lesson.what_to_try_next for lesson in lessons if lesson.what_to_try_next]
    if from_lessons:
        parts.append("Past failures taught me: " + " | ".join(from_lessons))
    if not parts:
        parts.append("I paused to look around. There were no notes or past lessons yet.")
    sources = list(docs) + list(memory)
    sources.extend(f"lesson:{lesson.what_failed}" for lesson in lessons)
    return LearnedNote(summary=" ".join(parts), sources=sources, from_lessons=from_lessons)


def require_learned_note(note: LearnedNote | None, required: bool) -> LearnedNote:
    """Block the plan/build steps if a learned note is required but missing."""
    if not required:
        return note or LearnedNote(summary="")
    if note is None or not note.is_present():
        raise LearnError(
            "Library book rule: the agent must record what it learned "
            "before it is allowed to act."
        )
    return note
