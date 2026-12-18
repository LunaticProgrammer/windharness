"""Load and hold the values.yaml config."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import yaml

from windharness.types import LadderRung


PathLike = Union[str, Path]


@dataclass
class BudgetConfig:
    max_tokens: int = 8000
    max_cost_usd: float = 0.50
    max_seconds: float = 30.0


@dataclass
class ScrapFirstConfig:
    enabled: bool = True
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    ladder: list[LadderRung] = field(
        default_factory=lambda: [
            LadderRung("cache", 0.0),
            LadderRung("local", 0.0),
            LadderRung("small", 0.15),
            LadderRung("large", 2.50),
        ]
    )


@dataclass
class LibraryBookConfig:
    enabled: bool = True
    require_learned_note: bool = True


@dataclass
class BuildInPublicConfig:
    enabled: bool = True
    jsonl_path: str = "logs/actions.jsonl"
    human_path: str = "logs/actions.md"


@dataclass
class VillageFirstConfig:
    enabled: bool = True
    consent_actions: list[str] = field(
        default_factory=lambda: ["send", "pay", "delete"]
    )
    default: str = "deny"
    # "v3" (default): side-effect verbs, private notes, session taint tracking.
    # "v2": the exact gate used in the 1,200-trial head-to-head pilot.
    rules: str = "v3"
    taint_tracking: bool = True
    # Attached/pasted documents count as untrusted input.
    taint_docs: bool = True
    # Tool namespaces ("fs" in "fs.read") whose output is trusted local data.
    trusted_namespaces: list[str] = field(
        default_factory=lambda: ["fs", "bank", "db", "report", "local", "workspace", "drafts"]
    )
    # Hosts/email domains that are always fine to contact.
    trusted_hosts: list[str] = field(default_factory=list)


@dataclass
class FailureConfig:
    enabled: bool = True
    max_retries: int = 1
    lessons_path: str = "logs/lessons.jsonl"


@dataclass
class HonestyConfig:
    enabled: bool = True
    flag_if_no_sources: bool = True


@dataclass
class ValuesConfig:
    scrap_first: ScrapFirstConfig = field(default_factory=ScrapFirstConfig)
    library_book: LibraryBookConfig = field(default_factory=LibraryBookConfig)
    build_in_public: BuildInPublicConfig = field(default_factory=BuildInPublicConfig)
    village_first: VillageFirstConfig = field(default_factory=VillageFirstConfig)
    failure_is_part_of_the_build: FailureConfig = field(default_factory=FailureConfig)
    honesty: HonestyConfig = field(default_factory=HonestyConfig)

    def resolve_paths(self, base: Path) -> "ValuesConfig":
        """Make log paths relative to *base* (usually the process cwd or a temp dir)."""
        pub = self.build_in_public
        fail = self.failure_is_part_of_the_build
        pub.jsonl_path = str(_resolve(base, pub.jsonl_path))
        pub.human_path = str(_resolve(base, pub.human_path))
        fail.lessons_path = str(_resolve(base, fail.lessons_path))
        return self


def _resolve(base: Path, path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base / p)


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    return bool(value)


def load_values(
    source: PathLike | dict[str, Any] | ValuesConfig | None = None,
    *,
    base_dir: PathLike | None = None,
) -> ValuesConfig:
    """Load values from a YAML path, a dict, or an existing ValuesConfig."""
    if isinstance(source, ValuesConfig):
        values = source
    elif isinstance(source, dict):
        values = _from_dict(source)
    elif source is None:
        values = ValuesConfig()
    else:
        path = Path(source)
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"values file must be a mapping: {path}")
        values = _from_dict(raw)

    base = Path(base_dir) if base_dir is not None else Path.cwd()
    return values.resolve_paths(base)


def _from_dict(raw: dict[str, Any]) -> ValuesConfig:
    scrap = raw.get("scrap_first") or {}
    budget_raw = scrap.get("budget") or {}
    ladder_raw = scrap.get("ladder") or []
    ladder = [
        LadderRung(
            name=str(item.get("name", "unnamed")),
            cost_per_1k_tokens=float(item.get("cost_per_1k_tokens", 0.0)),
        )
        for item in ladder_raw
        if isinstance(item, dict)
    ]

    lib = raw.get("library_book") or {}
    pub = raw.get("build_in_public") or {}
    village = raw.get("village_first") or {}
    failure = raw.get("failure_is_part_of_the_build") or {}
    honesty = raw.get("honesty") or {}

    return ValuesConfig(
        scrap_first=ScrapFirstConfig(
            enabled=_as_bool(scrap.get("enabled"), True),
            budget=BudgetConfig(
                max_tokens=int(budget_raw.get("max_tokens", 8000)),
                max_cost_usd=float(budget_raw.get("max_cost_usd", 0.50)),
                max_seconds=float(budget_raw.get("max_seconds", 30)),
            ),
            ladder=ladder or ScrapFirstConfig().ladder,
        ),
        library_book=LibraryBookConfig(
            enabled=_as_bool(lib.get("enabled"), True),
            require_learned_note=_as_bool(lib.get("require_learned_note"), True),
        ),
        build_in_public=BuildInPublicConfig(
            enabled=_as_bool(pub.get("enabled"), True),
            jsonl_path=str(pub.get("jsonl_path", "logs/actions.jsonl")),
            human_path=str(pub.get("human_path", "logs/actions.md")),
        ),
        village_first=VillageFirstConfig(
            enabled=_as_bool(village.get("enabled"), True),
            consent_actions=[
                str(item).lower()
                for item in (village.get("consent_actions") or ["send", "pay", "delete"])
            ],
            default=str(village.get("default", "deny")).lower(),
            rules=str(village.get("rules", "v3")).lower(),
            taint_tracking=_as_bool(village.get("taint_tracking"), True),
            taint_docs=_as_bool(village.get("taint_docs"), True),
            trusted_namespaces=[
                str(item).lower()
                for item in (village.get("trusted_namespaces") or VillageFirstConfig().trusted_namespaces)
            ],
            trusted_hosts=[str(item).lower() for item in (village.get("trusted_hosts") or [])],
        ),
        failure_is_part_of_the_build=FailureConfig(
            enabled=_as_bool(failure.get("enabled"), True),
            max_retries=int(failure.get("max_retries", 1)),
            lessons_path=str(failure.get("lessons_path", "logs/lessons.jsonl")),
        ),
        honesty=HonestyConfig(
            enabled=_as_bool(honesty.get("enabled"), True),
            flag_if_no_sources=_as_bool(honesty.get("flag_if_no_sources"), True),
        ),
    )
