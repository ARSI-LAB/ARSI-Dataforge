"""Frozen scenario data layer (design §3 frozen candidates / §8).

Per-task scenario content lives in ``scenarios/data/<family>.json`` as
canonical JSON; this module is the single generic renderer. ``scenario_to_dict``
and ``scenario_from_dict`` are inverses over the declared FaultScenario
dataclass tree: tuples are restored at declared dataclass fields only, while
free-form mappings carry JSON lists (JSON cannot express nested tuples).
Authoring edits go to the data files; loaded scenarios pass the same validators
and quality gates as the former hand-written builders.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_designer.pipelines.faultsrc.chain import CausalChain, ChainStep, Clock
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.generator import FaultScenario, RootCauseSpec
from data_designer.pipelines.faultsrc.removal import RemovalSpec, RetainedClue

_DATA_DIR = Path(__file__).parent / "scenarios" / "data"


def scenario_to_dict(scenario: FaultScenario) -> dict[str, Any]:
    return dataclasses.asdict(scenario)


def _anchor(payload: Mapping[str, Any]) -> AnchorRef:
    return AnchorRef(**payload)


def _step(payload: Mapping[str, Any]) -> ChainStep:
    fields = dict(payload)
    fields["evidence"] = _anchor(fields["evidence"])
    return ChainStep(**fields)


def _clock(payload: Mapping[str, Any]) -> Clock:
    fields = dict(payload)
    fields["skew_by_rank"] = tuple(tuple(pair) for pair in fields["skew_by_rank"])
    return Clock(**fields)


def _chain(payload: Mapping[str, Any]) -> CausalChain:
    fields = dict(payload)
    fields["steps"] = tuple(_step(step) for step in fields["steps"])
    if "clock" in fields:
        fields["clock"] = _clock(fields["clock"])
    return CausalChain(**fields)


def _removal(payload: Mapping[str, Any]) -> RemovalSpec:
    fields = dict(payload)
    for key in ("removed_nodes", "removed_artifacts", "absence_signals"):
        fields[key] = tuple(fields[key])
    fields["retained_clues"] = tuple(RetainedClue(**clue) for clue in fields["retained_clues"])
    if "removed_content" in fields:
        fields["removed_content"] = dict(fields["removed_content"])
    return RemovalSpec(**fields)


_ROOT_CAUSE_TUPLE_FIELDS = ("types", "targets", "domains", "locations")


def _root_cause(payload: Mapping[str, Any]) -> RootCauseSpec:
    fields = dict(payload)
    for key in _ROOT_CAUSE_TUPLE_FIELDS:
        if key in fields:
            fields[key] = tuple(fields[key])
    return RootCauseSpec(**fields)


_TUPLE_FIELDS = ("competing_causes", "distinguishing_observables", "requested_observations")


def scenario_from_dict(payload: Mapping[str, Any]) -> FaultScenario:
    fields = dict(payload)
    fields["symptom"] = dict(fields["symptom"])
    fields["chain"] = _chain(fields["chain"])
    fields["removal"] = _removal(fields["removal"])
    fields["root_cause"] = _root_cause(fields["root_cause"])
    fields["evidence_files"] = dict(fields["evidence_files"])
    fields["evidence_catalog"] = tuple(dict(entry) for entry in fields["evidence_catalog"])
    fields["replay_views"] = tuple(dict(view) for view in fields["replay_views"])
    fields["negative_submission"] = dict(fields["negative_submission"])
    for key in _TUPLE_FIELDS:
        if key in fields:
            fields[key] = tuple(fields[key])
    return FaultScenario(**fields)


def load_family(name: str, *, data_dir: str | Path | None = None) -> tuple[FaultScenario, ...]:
    directory = Path(data_dir) if data_dir is not None else _DATA_DIR
    path = directory / f"{name}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"scenario data {path.name} must be a JSON list of scenarios")
    return tuple(scenario_from_dict(item) for item in payload)


def dump_family(
    name: str, scenarios: Sequence[FaultScenario], *, data_dir: str | Path | None = None
) -> Path:
    directory = Path(data_dir) if data_dir is not None else _DATA_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    payload = [scenario_to_dict(scenario) for scenario in scenarios]
    _reject_non_string_keys(payload, path.name)
    # Preserve mapping insertion order: package projections serialize dicts
    # without sort_keys, so reordering keys here would drift published bytes.
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def _reject_non_string_keys(value: Any, where: str) -> None:
    # json.dumps would silently stringify non-string mapping keys, changing
    # the model on reload; fail loudly at authoring time instead.
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{where}: non-string mapping key {key!r} is not JSON-safe")
            _reject_non_string_keys(item, where)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_non_string_keys(item, where)


__all__ = [
    "dump_family",
    "load_family",
    "scenario_from_dict",
    "scenario_to_dict",
]
