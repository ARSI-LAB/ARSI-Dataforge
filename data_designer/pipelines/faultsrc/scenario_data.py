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
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_designer.pipelines.faultsrc.chain import CausalChain, ChainStep, Clock
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.generator import FaultScenario, RootCauseSpec
from data_designer.pipelines.faultsrc.removal import RemovalSpec, RetainedClue

_DATA_DIR = Path(__file__).parent / "scenarios" / "data"
_SAFE_FAMILY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_DEPLOYMENT_TOPOLOGY_KIND = "deployment_topology"
_DEPLOYMENT_TOPOLOGY_ID = "ev.topology.deployment"
DEPLOYMENT_TOPOLOGY_SCHEMA_VERSION = "deployment-topology/v1"
DEPLOYMENT_TOPOLOGY_SOURCE_KIND = "authored_deployment_snapshot"
DEPLOYMENT_TOPOLOGY_SOURCE_REVISION = "faultsrc-scenario-data-v1"


def scenario_to_dict(scenario: FaultScenario) -> dict[str, Any]:
    payload = dataclasses.asdict(scenario)
    chain = payload.get("chain")
    if isinstance(chain, dict) and chain.get("root_step_index") == 0:
        chain.pop("root_step_index", None)
    return payload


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


def attach_deployment_topology(
    scenario: FaultScenario,
    *,
    server_list: Sequence[Mapping[str, Any]],
    source_kind: str = DEPLOYMENT_TOPOLOGY_SOURCE_KIND,
    source_revision: str = DEPLOYMENT_TOPOLOGY_SOURCE_REVISION,
) -> FaultScenario:
    """Attach an explicit, independently authored rank-to-host snapshot.

    Callers must provide deployment facts; this helper never derives topology
    from the gold root-cause location.
    """
    if not server_list:
        raise ValueError("deployment topology requires a non-empty server_list")
    if not source_kind.strip():
        raise ValueError("deployment topology requires a non-empty source kind")
    if not source_revision.strip():
        raise ValueError("deployment topology requires a non-empty source revision")
    topology_path = (
        f"/data/evidence/{scenario.scenario_id}/topology/deployment-topology.json"
    )
    old_topology_paths = {
        entry.get("path")
        for entry in scenario.evidence_catalog
        if entry.get("kind") == _DEPLOYMENT_TOPOLOGY_KIND
    }
    old_topology_paths.add(topology_path)
    evidence_files = {
        path: content
        for path, content in scenario.evidence_files.items()
        if path not in old_topology_paths
    }
    evidence_catalog = tuple(
        entry
        for entry in scenario.evidence_catalog
        if entry.get("kind") != _DEPLOYMENT_TOPOLOGY_KIND
        and entry.get("id") != _DEPLOYMENT_TOPOLOGY_ID
        and entry.get("path") not in old_topology_paths
    )
    evidence_files[topology_path] = (
        json.dumps(
            {
                "schema_version": DEPLOYMENT_TOPOLOGY_SCHEMA_VERSION,
                "source": {
                    "kind": source_kind,
                    "revision": source_revision,
                },
                "server_list": [dict(server) for server in server_list],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )
    evidence_catalog += (
        {
            "id": _DEPLOYMENT_TOPOLOGY_ID,
            "path": topology_path,
            "kind": _DEPLOYMENT_TOPOLOGY_KIND,
            "description": "authoritative device-to-host deployment topology",
        },
    )
    return dataclasses.replace(
        scenario,
        evidence_files=evidence_files,
        evidence_catalog=evidence_catalog,
    )


_TUPLE_FIELDS = ("competing_causes", "distinguishing_observables", "requested_observations")


def scenario_from_dict(payload: Mapping[str, Any]) -> FaultScenario:
    fields = dict(payload)
    if fields.get("retired") and not str(fields.get("retired_reason", "")).strip():
        raise ValueError(
            f"retired scenario {fields.get('scenario_id')!r} requires a non-empty retired_reason"
        )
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


def _family_path(name: str, data_dir: str | Path | None) -> Path:
    if not isinstance(name, str) or not _SAFE_FAMILY_RE.fullmatch(name):
        raise ValueError(f"family name must be a safe identifier: {name!r}")
    directory = Path(data_dir).expanduser() if data_dir is not None else _DATA_DIR
    if directory.is_symlink():
        raise ValueError(f"family data directory must not be a symlink: {directory}")
    directory = directory.resolve()
    path = directory / f"{name}.json"
    if path.is_symlink():
        raise ValueError(f"family file must not be a symlink: {path}")
    resolved = path.resolve()
    if not resolved.is_relative_to(directory):
        raise ValueError(f"family file escapes its data directory: {path}")
    return resolved


def load_family(
    name: str,
    *,
    data_dir: str | Path | None = None,
    include_retired: bool = False,
) -> tuple[FaultScenario, ...]:
    """Load one family file; retired scenarios are filtered unless requested.

    Retirement (§12.3) keeps the ID and history in the frozen data file; the
    active set drives catalog gates and the exact split partition.
    """
    path = _family_path(name, data_dir)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"scenario data {path.name} must be a JSON list of scenarios")
    scenarios = tuple(scenario_from_dict(item) for item in payload)
    if include_retired:
        return scenarios
    return tuple(scenario for scenario in scenarios if not scenario.retired)


def dump_family(
    name: str, scenarios: Sequence[FaultScenario], *, data_dir: str | Path | None = None
) -> Path:
    if not isinstance(name, str) or not _SAFE_FAMILY_RE.fullmatch(name):
        raise ValueError(f"family name must be a safe identifier: {name!r}")
    requested_dir = Path(data_dir).expanduser() if data_dir is not None else _DATA_DIR
    if requested_dir.is_symlink():
        raise ValueError(f"family data directory must not be a symlink: {requested_dir}")
    requested_dir.mkdir(parents=True, exist_ok=True)
    path = _family_path(name, requested_dir)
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
    "DEPLOYMENT_TOPOLOGY_SCHEMA_VERSION",
    "DEPLOYMENT_TOPOLOGY_SOURCE_KIND",
    "DEPLOYMENT_TOPOLOGY_SOURCE_REVISION",
    "attach_deployment_topology",
    "dump_family",
    "load_family",
    "scenario_from_dict",
    "scenario_to_dict",
]
