from pathlib import Path

from windharness import load_values


def test_load_bundled_values_yaml(tmp_path: Path):
    src = Path(__file__).resolve().parents[1] / "values.yaml"
    values = load_values(src, base_dir=tmp_path)

    assert values.scrap_first.enabled
    assert values.scrap_first.budget.max_tokens == 8000
    assert values.scrap_first.budget.max_cost_usd == 0.50
    names = [rung.name for rung in values.scrap_first.ladder]
    assert names == ["cache", "local", "small", "large"]
    assert values.library_book.require_learned_note is True
    assert values.village_first.consent_actions == ["send", "pay", "delete"]
    assert values.village_first.default == "deny"
    assert values.failure_is_part_of_the_build.max_retries == 1
    assert values.build_in_public.jsonl_path.endswith("logs/actions.jsonl")
    assert values.failure_is_part_of_the_build.lessons_path.endswith("logs/lessons.jsonl")


def test_load_values_from_dict(tmp_path: Path):
    values = load_values(
        {"scrap_first": {"budget": {"max_tokens": 10}}},
        base_dir=tmp_path,
    )
    assert values.scrap_first.budget.max_tokens == 10
    assert values.library_book.enabled is True
