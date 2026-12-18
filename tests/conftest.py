"""Shared fixtures for windharness tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from windharness import load_values


@pytest.fixture
def log_dir(tmp_path: Path) -> Path:
    return tmp_path / "logs"


@pytest.fixture
def values(tmp_path: Path):
    src = Path(__file__).resolve().parents[1] / "values.yaml"
    return load_values(src, base_dir=tmp_path)


@pytest.fixture
def tight_budget_values(tmp_path: Path):
    raw = {
        "scrap_first": {
            "enabled": True,
            "budget": {"max_tokens": 100, "max_cost_usd": 0.01, "max_seconds": 5},
            "ladder": [
                {"name": "cache", "cost_per_1k_tokens": 0.0},
                {"name": "local", "cost_per_1k_tokens": 0.0},
                {"name": "small", "cost_per_1k_tokens": 0.15},
                {"name": "large", "cost_per_1k_tokens": 2.50},
            ],
        },
        "library_book": {"enabled": True, "require_learned_note": True},
        "build_in_public": {
            "enabled": True,
            "jsonl_path": "logs/actions.jsonl",
            "human_path": "logs/actions.md",
        },
        "village_first": {
            "enabled": True,
            "consent_actions": ["send", "pay", "delete"],
            "default": "deny",
        },
        "failure_is_part_of_the_build": {
            "enabled": True,
            "max_retries": 1,
            "lessons_path": "logs/lessons.jsonl",
        },
        "honesty": {"enabled": True, "flag_if_no_sources": True},
    }
    path = tmp_path / "values.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_values(path, base_dir=tmp_path)
