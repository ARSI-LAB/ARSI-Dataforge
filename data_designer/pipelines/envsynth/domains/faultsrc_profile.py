"""Source-anchored fault-diagnosis profile (faultsrc kernel -> envsynth draft).

Pure projection module: imports only the scenario-neutral faultsrc kernel,
never the generic envsynth layers. ``build_inputs`` produces the domain
(surface-neutral evidence, capability catalog and source grounding) and the
draft (tasks + anchors carrying the sealed gold/negative pair and the neutral
rubric config) consumed by the envsynth package builder. The public projection
is ``profile="neutral"``; a consumer runtime materializes its native tool
surface, while terminal/replay remains an optional compatibility projection.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Optional, Sequence

from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.chain import ChainStep
from data_designer.pipelines.faultsrc.package import (
    CATALOG_PATH,
    project_scenarios,
)
from data_designer.pipelines.faultsrc.source_pins import canonical_repo
from data_designer.pipelines.faultsrc.validators import validate_scenario

FAMILY = "ascend-faultsrc"
DOMAIN_SCHEMA_VERSION = "domain-faultsrc-v1"

_PUBLIC_EVIDENCE_DESCRIPTIONS = {
    "config": "Configuration evidence.",
    "deployment_topology": "Authoritative rank-to-host deployment topology.",
    "error_report": "Error report evidence.",
    "log_record": "Log record evidence.",
    "process_record": "Process inventory evidence.",
    "state_record": "State record evidence.",
    "timing_signal": "Timing signal evidence.",
}


def _public_evidence_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    kind = entry.get("kind")
    if not isinstance(kind, str) or (
        kind != "absence_signal" and kind not in _PUBLIC_EVIDENCE_DESCRIPTIONS
    ):
        raise ValueError(f"unsupported evidence catalog kind: {kind!r}")
    entry_id = entry.get("id")
    if kind == "absence_signal":
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError("absence signal catalog entry requires a non-empty id")
        # Absence entries have no path, so the public description must carry a
        # stable discriminator. Use only the already-public catalog id; never
        # copy the authored description or internal rationale into the package.
        description = f"Expected absence for catalog entry {entry_id}."
    else:
        description = _PUBLIC_EVIDENCE_DESCRIPTIONS[kind]
    return {
        "id": entry_id,
        "path": entry["path"],
        "kind": kind,
        "description": description,
    }


def _catalog_text(
    scenarios: Sequence[FaultScenario], spec: ScenarioSpec
) -> str:
    catalog = {
        "domains": dict(spec.domain_labels),
        "capabilities": [
            {"id": "evidence.list", "description": "Enumerate evidence files for the task."},
            {"id": "evidence.read", "description": "Read an evidence file or page."},
            {"id": "evidence.search", "description": "Search evidence text."},
            {"id": "fd.check", "description": "Check whether logs contain Ascend FD features."},
            {"id": "fd.diagnose", "description": "Run native Ascend FD diagnosis over logs."},
            {"id": "diagnosis.submit", "description": "Submit the final diagnosis JSON."},
        ],
        "evidence": {
            scenario.scenario_id: [
                _public_evidence_entry(entry) for entry in scenario.evidence_catalog
            ]
            for scenario in scenarios
        },
    }
    return json.dumps(catalog, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def _readme_text(scenarios: Sequence[FaultScenario]) -> str:
    lines = [
        "# Fault diagnosis workspace",
        "",
        "Evidence files are in the task input directory, organized as the "
        "Ascend FaultDiag log-collection archive (host plogs under "
        "`process_log/debug/plog/`, MindCluster logs under `dl_log/`, topology and "
        "object state under `topology/`, configuration and state records under "
        "`configs/`, NPU/host metrics under `environment_check/`, inference logs "
        "under `pymotor_vllm_log/`).",
        "`data/tools/catalog.json` lists, per task, the evidence",
        "catalog (id, path, kind, description). An empty path marks an absence",
        "signal: the expected file is missing on purpose.",
        "",
        "Tasks:",
    ]
    for scenario in scenarios:
        lines.append(f"- {scenario.scenario_id}")
    return "\n".join(lines) + "\n"


def _source_anchor_chunk(
    scenario: FaultScenario, step: ChainStep, commit: str
) -> dict[str, Any]:
    """Project a verified source anchor into a sealed grounding chunk.

    Carries the resolved repo@commit file:line function coordinates plus the
    chain-step semantics so the audit grounding index connects each task to its
    pinned source branch (design source-anchor index). The seed chunk stays a
    generic task seed; this chunk is the source-code grounding.
    """
    anchor = step.evidence
    repo = canonical_repo(anchor.repo)
    location = (
        f"{anchor.file}:{anchor.line}" if anchor.line is not None else anchor.file
    )
    parts = [f"{repo}@{commit}", location]
    if anchor.function:
        parts.append(anchor.function)
    parts.append(
        f"[{scenario.scenario_id} step {step.step} node={step.node} "
        f"component={step.component} domain={step.domain}]"
    )
    if step.entry_code:
        parts.append(f"entry_code={step.entry_code}")
    if anchor.expected_text:
        parts.append(f"source: {anchor.expected_text}")
    source: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "family": scenario.family,
        "kind": anchor.kind,
        "repo": repo,
        "commit": commit,
        "file": anchor.file,
        "step": step.step,
        "node": step.node,
        "component": step.component,
        "domain": step.domain,
    }
    if anchor.line is not None:
        source["line"] = anchor.line
    if anchor.function:
        source["function"] = anchor.function
    if step.entry_code:
        source["entry_code"] = step.entry_code
    return {
        "chunk_id": f"source-{scenario.scenario_id}-step{step.step}",
        "text": " ".join(parts),
        "role": "source_anchor",
        "source": source,
    }


def build_domain(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    scenario_validator: Optional[Callable[[FaultScenario, ScenarioSpec], None]] = None,
) -> dict[str, Any]:
    if not scenarios:
        raise ValueError("at least one scenario is required")
    spec.validate()
    clocks = tuple(scenario.chain.clock for scenario in scenarios)
    clock_models = {
        (clock.mode, clock.skew_ms, clock.skew_by_rank)
        for clock in clocks
    }
    if len(clock_models) != 1:
        raise ValueError("all scenarios in one package must share one clock model")
    clock = clocks[0]
    timezones = sorted({item.timezone for item in clocks})
    clock_declaration: dict[str, Any] = {
        "mode": clock.mode,
        "timezone": timezones[0] if len(timezones) == 1 else "per_scenario",
        "skew_ms": clock.skew_ms,
    }
    if len(timezones) > 1:
        clock_declaration["timezones"] = timezones
    if clock.skew_by_rank:
        clock_declaration["skew_by_rank"] = clock.skew_ms_by_rank
    if clock.mode == "single_reference":
        clock_assumption = (
            "All timestamps within each task are normalized to a single reference "
            "clock (skew_ms=0)."
        )
    else:
        clock_assumption = (
            "Evidence timestamps are rank-local; cross-rank comparison requires "
            "the per-rank clock skew declared in the package manifest."
        )
    workspace: dict[str, str] = {
        "/README.md": _readme_text(scenarios),
        CATALOG_PATH: _catalog_text(scenarios, spec),
    }
    replay: list[dict[str, Any]] = []
    for scenario in scenarios:
        (scenario_validator or validate_scenario)(scenario, spec)
        for path, content in scenario.evidence_files.items():
            if path in workspace:
                raise ValueError(f"duplicate evidence path across scenarios: {path}")
            workspace[path] = content
    for path, content in workspace.items():
        replay.append(
            {"cwd": "/", "cmd": f"cat {path}", "stdout": content, "exit_code": 0}
        )
    chunks = [
        {
            "chunk_id": f"scenario-{scenario.scenario_id}",
            "text": (
                f"{scenario.scenario_id} [{scenario.family}] "
                "Inspect the evidence catalog and task evidence files."
            ),
            "role": "seed",
            "source": {
                "scenario_id": scenario.scenario_id,
                "family": scenario.family,
                "evidence_grade": scenario.evidence_grade,
            },
        }
        for scenario in scenarios
    ]
    pin_commits = {canonical_repo(pin.repo): pin.commit for pin in spec.pins}
    for scenario in scenarios:
        for step in scenario.chain.steps:
            if step.evidence.kind != "source_anchor":
                continue
            commit = pin_commits.get(canonical_repo(step.evidence.repo), "")
            chunks.append(_source_anchor_chunk(scenario, step, commit))
    return {
        "family": FAMILY,
        "schemaVersion": DOMAIN_SCHEMA_VERSION,
        "glossary": list(spec.domains),
        "clock": clock_declaration,
        "assumptions": [
            "Evidence slices are projected from source-anchored fault scenarios.",
            "The public workspace exposes task ids, evidence catalogs and evidence files.",
            "Internal symptom summaries and authored replay views remain sealed.",
            "The sealed gold/negative pair stays in the draft/audit layer.",
            clock_assumption,
            "Evidence is exposed read-only through the environment's available tools.",
        ],
        "chunks": chunks,
        "terminal": {
            "workspace": workspace,
            "replay": {"entries": replay},
            "danger_patterns": list(spec.danger_patterns),
            "command_max_length": 20000,
            "dynamics": "hybrid",
            "real_exec_allowlist": list(spec.real_exec_allowlist),
            "hybrid_miss_policy": "replay",
            "write_action": "write_file",
            "verifier_kind": "answer_rubric",
        },
    }


def build_draft(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    scenario_validator: Optional[Callable[[FaultScenario, ScenarioSpec], None]] = None,
) -> dict[str, Any]:
    return project_scenarios(scenarios, spec, scenario_validator=scenario_validator)


def build_inputs(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    scenario_validator: Optional[Callable[[FaultScenario, ScenarioSpec], None]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        build_domain(scenarios, spec, scenario_validator=scenario_validator),
        build_draft(scenarios, spec, scenario_validator=scenario_validator),
    )


__all__ = [
    "DOMAIN_SCHEMA_VERSION",
    "FAMILY",
    "build_domain",
    "build_draft",
    "build_inputs",
]
