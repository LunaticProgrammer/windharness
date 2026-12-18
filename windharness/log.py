"""Build in public: a JSONL log plus a plain-language human log."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PublicLog:
    """Two files, one story: machine lines and a human-readable diary."""

    def __init__(self, jsonl_path: str | Path, human_path: str | Path, enabled: bool = True):
        self.jsonl_path = Path(jsonl_path)
        self.human_path = Path(human_path)
        self.enabled = enabled
        self._human_lines: list[str] = []
        self._started = False

    def start_run(self, run_id: str, task: str) -> None:
        if not self.enabled:
            return
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.human_path.parent.mkdir(parents=True, exist_ok=True)
        stamp = _now()
        self._append_json(
            {
                "ts": stamp,
                "run_id": run_id,
                "phase": "start",
                "what": "Start a run",
                "why": task,
                "task": task,
            }
        )
        # Space between runs so the diary is easy to scan.
        prefix = "\n" if self.human_path.exists() and self.human_path.stat().st_size else ""
        self._human_lines = [
            f"{prefix}## Run {run_id}",
            f"",
            f"Started at {stamp} (UTC).",
            f"",
            f"**Task:** {task}",
            f"",
        ]
        self._flush_human()
        self._started = True

    def event(
        self,
        *,
        phase: str,
        what: str,
        why: str = "",
        kind: str = "",
        outcome: str = "",
        error: Optional[str] = None,
        approved: Optional[bool] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self.enabled:
            return
        record: dict[str, Any] = {
            "ts": _now(),
            "phase": phase,
            "what": what,
            "why": why,
            "kind": kind,
            "outcome": outcome,
        }
        if approved is not None:
            record["approved"] = approved
        if error:
            record["error"] = error
        if extra:
            record.update(extra)
        self._append_json(record)
        line = self._human_line(phase, what, why, outcome, error, approved)
        self._human_lines.append(line)
        self._flush_human()

    def section(self, title: str, body: str = "") -> None:
        if not self.enabled:
            return
        block = f"### {title}\n"
        if body:
            block += f"\n{body.strip()}\n"
        block += "\n"
        self._human_lines.append(block)
        self._flush_human()

    def close(self, ok: bool, summary: str = "") -> None:
        if not self.enabled:
            return
        result = "ok" if ok else "failed"
        self.event(phase="share", what="End of run", why=summary, outcome=result)
        self._human_lines.append(f"**Result:** {result}." + (f" {summary}" if summary else ""))
        self._human_lines.append("")
        self._flush_human()

    def _append_json(self, record: dict[str, Any]) -> None:
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _flush_human(self) -> None:
        self.human_path.parent.mkdir(parents=True, exist_ok=True)
        # Rewrite the tail of the current run by appending only new text
        # in one go at start, then appending each later line.
        # Simpler and safer: keep a sidecar of the current run and rewrite
        # that run's block. For a prototype, append line-by-line, but avoid
        # duplicating the header. We write each new chunk once.
        # To keep this honest, we write incrementally: only the latest line.
        # start_run writes the header; later calls write the newest item.
        if not hasattr(self, "_written"):
            self._written = 0
        new = self._human_lines[self._written :]
        if not new:
            return
        with self.human_path.open("a", encoding="utf-8") as fh:
            for item in new:
                text = item if item.endswith("\n") else item + "\n"
                fh.write(text)
        self._written = len(self._human_lines)

    @staticmethod
    def _human_line(
        phase: str,
        what: str,
        why: str,
        outcome: str,
        error: Optional[str],
        approved: Optional[bool],
    ) -> str:
        bits = [f"- **{phase}:** {what}"]
        if why:
            bits.append(f"  Why: {why}")
        if approved is True:
            bits.append("  Consent: yes")
        elif approved is False:
            bits.append("  Consent: no")
        if outcome:
            bits.append(f"  Outcome: {outcome}")
        if error:
            bits.append(f"  Error: {error}")
        return "\n".join(bits) + "\n"
