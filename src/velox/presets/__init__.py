"""Bundled, versioned prop-firm rule presets (YAML -> RulesetSpec)."""

from __future__ import annotations

import re
from functools import cache
from importlib import resources
from pathlib import Path

import yaml

from velox.domain.rules.spec import RulesetSpec


def parse_preset(text: str | bytes) -> RulesetSpec:
    """Validate a preset YAML document. Raises ``ValueError`` (pydantic's
    ``ValidationError`` included) when it is not a valid rule set."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"preset is not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("preset YAML must be a mapping of rule-set fields")
    return RulesetSpec.model_validate(data)


def _index_by_id(specs: list[tuple[str, RulesetSpec]]) -> dict[str, RulesetSpec]:
    """``{id: spec}`` from ``(file name, spec)`` pairs; two files with one id is an error
    (one would silently shadow the other)."""
    out: dict[str, RulesetSpec] = {}
    seen: dict[str, str] = {}
    for fname, spec in specs:
        if spec.id in out:
            raise ValueError(f"duplicate preset id '{spec.id}' in {seen[spec.id]} and {fname}")
        out[spec.id], seen[spec.id] = spec, fname
    return out


@cache
def _bundled() -> dict[str, RulesetSpec]:
    return _index_by_id([
        (f.name, parse_preset(f.read_text(encoding="utf-8")))
        for f in sorted(resources.files(__package__).iterdir(), key=lambda f: f.name)
        if f.name.endswith(".yaml")])


def list_presets() -> list[RulesetSpec]:
    return sorted(_bundled().values(), key=lambda s: s.id)


OTHER_FIRM = "Other"


def firm_of(spec: RulesetSpec) -> str:
    """The firm a preset belongs to (``Other`` when the preset does not say)."""
    return spec.firm or OTHER_FIRM


def _natural(text: str) -> list:
    """Sort key that orders numbers by value: 'alpha-pro-6' before 'alpha-pro-10'."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text.lower())]


def presets_by_firm(specs: list[RulesetSpec] | None = None) -> dict[str, list[RulesetSpec]]:
    """Presets grouped by firm: firms in alphabetical order (``Other`` last), and each
    firm's presets in natural id order (50k before 100k)."""
    groups: dict[str, list[RulesetSpec]] = {}
    for s in list_presets() if specs is None else specs:
        groups.setdefault(firm_of(s), []).append(s)
    order = sorted(groups, key=lambda f: (f == OTHER_FIRM, f.lower()))
    return {f: sorted(groups[f], key=lambda s: _natural(s.id)) for f in order}


def load_preset(name_or_path: str) -> RulesetSpec:
    """Load a bundled preset by id (e.g. 'ftmo-2step') or a custom YAML file path.

    Raises ``KeyError`` for an unknown id or a missing file, and ``ValueError``
    (pydantic's ``ValidationError`` included) for an invalid preset file."""
    if name_or_path in _bundled():
        return _bundled()[name_or_path]
    path = Path(name_or_path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        if not path.is_file():
            raise KeyError(f"preset file not found: {path}")
        return parse_preset(path.read_text(encoding="utf-8"))
    known = ", ".join(sorted(_bundled()))
    raise KeyError(f"unknown preset '{name_or_path}' (bundled: {known})")
