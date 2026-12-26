"""Canonical initial faultsrc catalog and release stage.

The production catalog is one canonical dataset: the built-in scenarios plus
the initial additions stored under ``data/initial``.
"""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.scenario_data import load_family
from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
    StageManifest,
    all_s1_scenarios,
    register_stage,
)
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
    all_s2_scenarios,
    make_s2_combined_spec,
)
from data_designer.pipelines.faultsrc.validators import validate_scenario


_INITIAL_DIR = Path(__file__).parent / "data" / "initial"
_SPEC_EXTENSIONS_PATH = (
    Path(__file__).parent / "initial_spec_extensions.json"
)
_COMPLETE_SPEC_EXTENSION_KEYS = frozenset(
    {"vocab", "families", "domains", "domain_labels", "entry_anchors"}
)
_VOCAB_EXTENSION_KEYS = frozenset(
    {"root_cause_types", "root_cause_targets", "locations"}
)


def base_catalog() -> tuple[FaultScenario, ...]:
    """Return the built-in base scenarios before initial additions."""
    return tuple(build_scenarios()) + all_s1_scenarios() + all_s2_scenarios()


@functools.lru_cache(maxsize=1)
def initial_additions() -> tuple[FaultScenario, ...]:
    """Load the canonical initial additions from ``data/initial``."""
    if not _INITIAL_DIR.is_dir():
        raise ValueError(f"initial scenario data directory is missing: {_INITIAL_DIR}")
    scenarios: list[FaultScenario] = []
    for path in sorted(_INITIAL_DIR.glob("*.json")):
        scenarios.extend(load_family(path.stem, data_dir=_INITIAL_DIR))
    return tuple(scenarios)


def initial_addition_ids() -> frozenset[str]:
    return frozenset(
        scenario.scenario_id for scenario in initial_additions()
    )


def initial_catalog() -> tuple[FaultScenario, ...]:
    """Return the complete initial 200-task catalog."""
    scenarios = base_catalog() + initial_additions()
    ids = [scenario.scenario_id for scenario in scenarios]
    if len(ids) != len(set(ids)):
        duplicates = sorted(
            scenario_id for scenario_id in set(ids) if ids.count(scenario_id) > 1
        )
        raise ValueError(f"initial catalog has duplicate scenario IDs: {duplicates}")
    return scenarios


def _ordered_union(*groups: Sequence[str]) -> tuple[str, ...]:
    result: list[str] = []
    for group in groups:
        for value in group:
            if value not in result:
                result.append(value)
    return tuple(result)


def _require_str_list(value: Any, label: str) -> None:
    if (
        not isinstance(value, (list, tuple))
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(f"{label} must be a non-empty list of non-empty strings")


def _coerce_entry_anchors(payload: Any) -> dict[str, tuple[AnchorRef, ...]]:
    if not isinstance(payload, dict):
        raise ValueError("spec_extension.entry_anchors must be a mapping")
    result: dict[str, tuple[AnchorRef, ...]] = {}
    for code, anchors in payload.items():
        if not isinstance(code, str) or not code.strip():
            raise ValueError("entry_anchors keys must be non-empty strings")
        if not isinstance(anchors, (list, tuple)) or not anchors:
            raise ValueError(f"entry_anchors[{code!r}] must be a non-empty list")
        coerced: list[AnchorRef] = []
        for item in anchors:
            if not isinstance(item, dict):
                raise ValueError(
                    f"entry_anchors[{code!r}] entries must be anchor mappings"
                )
            anchor = AnchorRef(**item)
            anchor.validate()
            coerced.append(anchor)
        result[code] = tuple(coerced)
    return result


def _apply_spec_extension(
    spec: ScenarioSpec, extension: Mapping[str, Any]
) -> ScenarioSpec:
    if not isinstance(extension, Mapping):
        raise ValueError("spec_extension must be a mapping")
    unknown = sorted(set(extension) - _COMPLETE_SPEC_EXTENSION_KEYS)
    if unknown:
        raise ValueError(f"spec_extension has unsupported keys: {unknown}")
    vocab = dict(spec.vocab)
    raw_vocab = extension.get("vocab", {})
    if not isinstance(raw_vocab, Mapping):
        raise ValueError("spec_extension.vocab must be a mapping")
    unknown_vocab = sorted(set(raw_vocab) - _VOCAB_EXTENSION_KEYS)
    if unknown_vocab:
        raise ValueError(
            f"spec_extension.vocab has unsupported keys: {unknown_vocab}"
        )
    for key, values in raw_vocab.items():
        _require_str_list(values, f"spec_extension.vocab[{key!r}]")
        vocab[key] = _ordered_union(vocab.get(key, ()), values)
    for key in ("families", "domains"):
        if key in extension:
            _require_str_list(extension[key], f"spec_extension[{key!r}]")
    domain_labels = extension.get("domain_labels", {})
    if not isinstance(domain_labels, Mapping):
        raise ValueError("spec_extension.domain_labels must be a mapping")
    extended_anchors = _coerce_entry_anchors(extension.get("entry_anchors", {}))
    entry_anchors = dict(spec.entry_anchors or {})
    for code, anchors in extended_anchors.items():
        merged = list(entry_anchors.get(code, ()))
        for anchor in anchors:
            if anchor not in merged:
                merged.append(anchor)
        entry_anchors[code] = tuple(merged)
    return dataclasses.replace(
        spec,
        vocab=vocab,
        families=_ordered_union(spec.families, extension.get("families", ())),
        domains=_ordered_union(spec.domains, extension.get("domains", ())),
        domain_labels={**spec.domain_labels, **domain_labels},
        entry_anchors=entry_anchors,
    ).validate()


@functools.lru_cache(maxsize=1)
def initial_spec() -> ScenarioSpec:
    """Return the cumulative spec for the initial catalog."""
    spec = make_s2_combined_spec()
    if not _SPEC_EXTENSIONS_PATH.is_file():
        raise ValueError(
            f"initial spec extensions are missing: {_SPEC_EXTENSIONS_PATH}"
        )
    payload = json.loads(_SPEC_EXTENSIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("initial spec extensions must be a JSON list")
    for extension in payload:
        spec = _apply_spec_extension(spec, extension)
    return spec


def validate_initial_catalog(
    scenarios: Sequence[FaultScenario], spec: ScenarioSpec
) -> None:
    """Validate the complete initial catalog against its cumulative spec."""
    indexed = {scenario.scenario_id: scenario for scenario in scenarios}
    if len(indexed) != len(scenarios):
        raise ValueError("initial catalog contains duplicate scenario IDs")
    base_index = {scenario.scenario_id: scenario for scenario in base_catalog()}
    for scenario_id, original in base_index.items():
        if scenario_id not in indexed:
            raise ValueError(f"initial catalog is missing base scenario {scenario_id!r}")
        if indexed[scenario_id] != original:
            raise ValueError(f"initial catalog changed base scenario {scenario_id!r}")
    # Built-in scenarios keep the validators and vocabularies they were
    # authored against. The cumulative initial spec is wider, so re-validating
    # every built-in scenario against it would create a false leak failure.
    from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
        validate_s2_manifest_catalog,
    )

    validate_s2_manifest_catalog(
        tuple(base_index[scenario_id] for scenario_id in base_index),
        make_s2_combined_spec(),
        require_complete=True,
    )
    addition_ids = initial_addition_ids()
    unknown = sorted(set(indexed) - set(base_index) - addition_ids)
    if unknown:
        raise ValueError(f"initial catalog contains unexpected scenario IDs: {unknown}")
    for scenario in scenarios:
        if scenario.scenario_id in addition_ids:
            validate_scenario(scenario, spec)


def validate_initial_manifest(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    require_complete: bool = False,
) -> None:
    """Validate the initial catalog boundary; final releases require all 200."""
    scenarios = tuple(scenarios)
    expected_catalog = initial_catalog()
    expected_ids = {scenario.scenario_id for scenario in expected_catalog}
    actual_ids = [scenario.scenario_id for scenario in scenarios]
    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError("initial catalog contains duplicate scenario IDs")
    unknown = sorted(set(actual_ids) - expected_ids)
    if unknown:
        raise ValueError(f"initial catalog contains unexpected scenario IDs: {unknown}")
    if require_complete and set(actual_ids) != expected_ids:
        missing = sorted(expected_ids - set(actual_ids))
        raise ValueError(
            f"complete initial catalog required; missing scenario IDs: {missing}"
        )
    validate_initial_catalog(scenarios, spec)


register_stage(
    StageManifest(
        stage_id="initial",
        scenario_ids=initial_addition_ids(),
        catalog_validator=validate_initial_catalog,
        manifest_validator=validate_initial_manifest,
    )
)


__all__ = [
    "base_catalog",
    "initial_addition_ids",
    "initial_additions",
    "initial_catalog",
    "initial_spec",
    "validate_initial_catalog",
    "validate_initial_manifest",
]
