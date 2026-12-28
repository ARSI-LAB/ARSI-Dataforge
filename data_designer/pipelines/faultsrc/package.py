"""Single-oracle dual projection (design §5.4/§5.7).

One sealed oracle (``FaultScenario.gold_submission``) is projected twice:

* DataForge draft verifier: ``artifact_compare`` with the frozen gold, used by
  the envsynth anchor gate (positive must pass, negative must fail).
* Gym scoring transport: a neutral rubric config in ``metadata["rubric"]``.
  The public projection keeps field names, weights, comparison types and
  ``pass_score``; the Host-only projection joins the references from the same
  sealed gold into ``answer_rubric`` at publish time. The kernel never emits
  Gym wire keys or a concrete tool binding itself.

Scenario-neutral: all vocabulary comes from ``ScenarioSpec``.
"""

from __future__ import annotations

import json
import zlib
from typing import Any, Callable, Iterable, Mapping, Optional

from data_designer.pipelines.faultsrc.generator import (
    DIAGNOSIS_SCHEMA_VERSION,
    SUBMISSION_FIELDS,
    FaultScenario,
    ScenarioSpec,
)
from data_designer.pipelines.faultsrc.validators import validate_scenario

# Internal DD/Gym projection coordinates. They may appear in evaluation
# payloads and execution projections, never in the public goal.
OUTPUT_PATH = "/out/diagnosis.json"
CATALOG_PATH = "/data/tools/catalog.json"
EVIDENCE_ROOT = "/data/evidence"
PASS_SCORE = 0.7
ABSTAIN_FLOOR = 0.25
REQUIRED_FIELDS = ("schema_version", "task_id")
FAULTSRC_RESULT_CONTRACT = "faultsrc-diagnosis-v1"
FAULTSRC_FINAL_RESPONSE_CONTRACT = (
    "Return the complete faultsrc-diagnosis-v1 JSON object as the final response."
)
FAULTSRC_FINAL_RESPONSE_RULE = (
    "The response must be the JSON object itself, without a wrapper or a "
    "separate summary."
)
TASK_METADATA_SCHEMA_VERSION = 2
TASK_METADATA_FINGERPRINT_SCOPE = "package-excluding-task-metadata"

# §5.7 frozen scoring tables (weight, compare type); zero-weight fields omitted.
_IDENTIFIABLE_FIELDS: tuple[tuple[str, int, str], ...] = (
    ("status", 1, "exact"),
    ("root_cause_types", 3, "set"),
    ("root_cause_targets", 2, "set"),
    ("domains", 1, "set"),
    ("locations", 1, "set"),
    ("evidence_refs", 2, "set"),
)
_AMBIGUOUS_FIELDS: tuple[tuple[str, int, str], ...] = (
    ("status", 2, "exact"),
    ("competing_causes", 3, "set"),
    ("requested_observations", 3, "set"),
    ("evidence_refs", 2, "set"),
)
_GATE_THEN_ZERO = (
    "status",
    "root_cause_targets",
    "domains",
    "locations",
    "evidence_refs",
)

# Controlled observation menu (DG9 mitigation): free-text observation requests
# never match the English gold phrases, so the goal offers a fixed-size menu
# the agent copies verbatim. Every task gets a menu of the same size; only
# ambiguous tasks' menus contain their gold phrases, so menu presence/size
# never reveals the abstain answer. Distractors are generic, identifier-free
# and disjoint from the authored gold phrases.
OBSERVATION_MENU_SIZE = 9
_OBSERVATION_DISTRACTORS: tuple[str, ...] = (
    "BMC out-of-band event log",
    "TLS certificate validity records",
    "device plugin allocation logs",
    "host NIC configuration dump",
    "image pull status on the pending pod",
    "peer pod scheduling events",
    "queue quota admission history",
    "ranktable configuration snapshot",
    "switch port error counters",
)


def observation_menu(scenario: FaultScenario) -> tuple[str, ...]:
    """Uniform-size menu: the task's gold phrases padded with distractors.

    Per-task, never the union across tasks (that would leak holdout gold).
    If a task ever carries more gold phrases than the menu size, the menu
    grows to fit them; distractors never displace gold phrases.
    """
    menu = set(scenario.requested_observations)
    for phrase in _OBSERVATION_DISTRACTORS:
        if len(menu) >= OBSERVATION_MENU_SIZE:
            break
        menu.add(phrase)
    return tuple(sorted(menu))


def canonical_submission_text(submission: Mapping[str, Any]) -> str:
    """Frozen wire form: flat §5.2 fields, sorted keys, 2-space indent, newline.

    DD json comparison is order-sensitive, so list values must already be
    sorted by the producer (``gold_submission`` guarantees this).
    """
    if set(submission) != set(SUBMISSION_FIELDS):
        missing = sorted(set(SUBMISSION_FIELDS) - set(submission))
        extra = sorted(set(submission) - set(SUBMISSION_FIELDS))
        raise ValueError(
            f"submission fields mismatch: missing={missing}, extra={extra}"
        )
    return json.dumps(dict(submission), ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def rubric_config(
    scenario: FaultScenario, *, pass_score: float = PASS_SCORE
) -> dict[str, Any]:
    """Neutral per-task scoring config transported via ``metadata['rubric']``."""
    rows = _AMBIGUOUS_FIELDS if scenario.ambiguous else _IDENTIFIABLE_FIELDS
    config: dict[str, Any] = {
        "required_fields": list(REQUIRED_FIELDS),
        "fields": {
            name: {"weight": weight, "type": compare}
            for name, weight, compare in rows
            if weight > 0
        },
        "pass_score": pass_score,
    }
    if not scenario.ambiguous:
        config["abstain"] = {
            "field": "status",
            "value": "insufficient_evidence",
            "floor": ABSTAIN_FLOOR,
        }
        config["gate"] = {
            "if_zero": "root_cause_types",
            "then_zero": list(_GATE_THEN_ZERO),
        }
    return config


def _dd_field_spec(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, str):
        return {"type": "string"}
    return {"type": "json"}


def _dd_verifier_spec(scenario: FaultScenario, gold: Mapping[str, Any], seed: int) -> dict[str, Any]:
    return {
        "kind": "artifact_compare",
        "payload": {
            "artifact": {"path": OUTPUT_PATH, "format": "json"},
            "gold": dict(gold),
            "fields": {name: _dd_field_spec(value) for name, value in gold.items()},
        },
        "generator_ref": f"faultsrc@{scenario.scenario_id}#seed={seed}",
    }


def _goal_text(
    scenario: FaultScenario,
    spec: ScenarioSpec,
    vocab: Optional[Mapping[str, Iterable[str]]] = None,
) -> str:
    """Disclose the submission contract and vocabulary; never the answer."""
    vocabulary = vocab if vocab is not None else spec.vocab
    vocab_lines = []
    for key in ("root_cause_types", "root_cause_targets", "locations"):
        words = vocabulary.get(key, ())
        if words:
            vocab_lines.append(f"- {key}: {', '.join(words)}")
    vocab_lines.append(f"- domains: {', '.join(spec.domains)}")
    menu_lines = "\n".join(f"- {phrase}" for phrase in observation_menu(scenario))
    symptom_summary = str(scenario.symptom.get("summary") or "").strip()
    entry_codes = ", ".join(
        sorted(str(code) for code in scenario.symptom.get("entry_codes", ()))
    )
    return (
        "You are diagnosing a distributed training/inference fault from collected evidence.\n"
        + (f"Symptom: {symptom_summary}\n" if symptom_summary else "")
        + f"Fault family: {scenario.family}\n"
        + (f"Entry codes: {entry_codes}\n" if entry_codes else "")
        + "Evidence files for this task are available in the task input directory, "
        "organized as the "
        "Ascend FaultDiag log-collection archive layout (host plogs under "
        "process_log/debug/plog/, MindCluster logs under dl_log/, topology and "
        "object state under topology/, configuration and state records under "
        "configs/, NPU/host metrics under environment_check/, inference logs under "
        "pymotor_vllm_log/); the evidence catalog is data/tools/catalog.json "
        "(ids, paths, kinds, descriptions).\n"
        "Inspect the evidence with the tools available in this environment.\n"
        f"{FAULTSRC_FINAL_RESPONSE_CONTRACT} {FAULTSRC_FINAL_RESPONSE_RULE}\n"
        f'The JSON must use schema_version "{DIAGNOSIS_SCHEMA_VERSION}" and '
        f'task_id "{scenario.scenario_id}", with exactly these fields: '
        f"{', '.join(SUBMISSION_FIELDS)}.\n"
        "Serialize with keys in lexicographic order, 2-space indent, a trailing "
        "newline, and every list value sorted lexicographically.\n"
        'status is either "concluded" or "insufficient_evidence". If the evidence '
        "cannot distinguish between competing causes, answer "
        '"insufficient_evidence", leave root_cause_types/root_cause_targets/'
        "domains/locations empty, and fill competing_causes plus "
        "requested_observations instead.\n"
        'If status is "concluded", root_cause_types, root_cause_targets, domains '
        "and locations must all be non-empty, and competing_causes and "
        "requested_observations must be empty.\n"
        "Use only the controlled vocabulary below for the listed fields; "
        "evidence_refs must be ids from the evidence catalog.\n"
        + "\n".join(vocab_lines)
        + "\nValues must contain only the bare code, never a label or parenthesis.\n"
        + "\nWhen you answer \"insufficient_evidence\", requested_observations "
        "must be copied verbatim from this menu (pick only the observations "
        "that would actually distinguish the competing causes):\n"
        + menu_lines
        + "\nDo not modify the evidence files."
    )


def project_task(
    scenario: FaultScenario,
    spec: ScenarioSpec,
    *,
    scenario_validator: Optional[Callable[[FaultScenario, ScenarioSpec], None]] = None,
    pass_score: float = PASS_SCORE,
    vocab: Optional[Mapping[str, Iterable[str]]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project one scenario into a draft task + anchor sharing one oracle."""
    (scenario_validator or validate_scenario)(scenario, spec)
    gold = scenario.gold_submission()
    negative = {
        "schema_version": DIAGNOSIS_SCHEMA_VERSION,
        "task_id": scenario.scenario_id,
        **scenario.negative_submission,
    }
    if set(negative) != set(SUBMISSION_FIELDS):
        raise ValueError(
            f"{scenario.scenario_id}: negative_submission must carry all "
            "non-identity submission fields"
        )
    seed = zlib.crc32(scenario.scenario_id.encode("utf-8"))
    anchor_id = f"anchor-{scenario.scenario_id}"
    instruction = _goal_text(scenario, spec, vocab)
    task = {
        "task_id": scenario.scenario_id,
        "anchor_id": anchor_id,
        "instruction": instruction,
        "initial_state": {"env": {"cwd": "/"}},
        "gold_solution": gold,
        "negative_solution": negative,
        "verifier_spec": _dd_verifier_spec(scenario, gold, seed),
        "expected_files": {OUTPUT_PATH: canonical_submission_text(gold)},
        "max_steps": spec.max_steps,
        "seed": seed,
        "metadata": {
            "family": scenario.family,
            "track": scenario.track,
            "evidence_grade": scenario.evidence_grade,
            "difficulty": scenario.difficulty,
            "ambiguous": scenario.ambiguous,
            "distribution_context": " ".join(
                part
                for part in (
                    str(scenario.symptom.get("summary") or "").strip(),
                    scenario.family,
                    ", ".join(
                        sorted(
                            str(code)
                            for code in scenario.symptom.get("entry_codes", ())
                        )
                    ),
                )
                if part
            ),
            "rubric": rubric_config(scenario, pass_score=pass_score),
        },
    }
    anchor = {
        "anchor_id": anchor_id,
        "text": (
            f"[{scenario.family}] {scenario.causal_summary} "
            f"(grade={scenario.evidence_grade})"
        ),
        "gold_solution": gold,
        "negative_solution": negative,
    }
    return task, anchor


def project_scenarios(
    scenarios: Iterable[FaultScenario],
    spec: ScenarioSpec,
    *,
    scenario_validator: Optional[Callable[[FaultScenario, ScenarioSpec], None]] = None,
    pass_score: float = PASS_SCORE,
) -> dict[str, Any]:
    """Deterministic draft bundle consumed by the envsynth faultsrc profile."""
    tasks: list[dict[str, Any]] = []
    anchors: list[dict[str, Any]] = []
    seen: set[str] = set()
    clock_modes: set[str] = set()
    scenarios = tuple(scenarios)
    vocab_by_family: dict[str, dict[str, tuple[str, ...]]] = {}
    for family in sorted({scenario.family for scenario in scenarios}):
        family_scenarios = tuple(
            scenario for scenario in scenarios if scenario.family == family
        )
        vocab_by_family[family] = {
            "root_cause_types": tuple(
                sorted(
                    {
                        root
                        for scenario in family_scenarios
                        for root in (
                            *scenario.root_cause.types,
                            *scenario.competing_causes,
                        )
                    }
                )
            ),
            "root_cause_targets": tuple(
                sorted(
                    {
                        target
                        for scenario in family_scenarios
                        for target in scenario.root_cause.targets
                    }
                )
            ),
            "locations": tuple(
                sorted(
                    {
                        location
                        for scenario in family_scenarios
                        for location in scenario.root_cause.locations
                    }
                )
            ),
        }
    for scenario in scenarios:
        if scenario.scenario_id in seen:
            raise ValueError(f"duplicate scenario id: {scenario.scenario_id}")
        seen.add(scenario.scenario_id)
        clock_modes.add(scenario.chain.clock.mode)
        task, anchor = project_task(
            scenario,
            spec,
            scenario_validator=scenario_validator,
            pass_score=pass_score,
            vocab=vocab_by_family[scenario.family],
        )
        tasks.append(task)
        anchors.append(anchor)
    if not tasks:
        raise ValueError("at least one scenario is required")
    return {
        "tasks": tasks,
        "anchors": anchors,
        "rules": [],
        "assumptions": [
            "Draft generated deterministically from FaultScenario objects; no LLM synthesis.",
            "gold/negative pairs derive from one sealed oracle (causal chain + removal boundary).",
            (
                "All timestamps are normalized to a single reference clock (skew_ms=0)."
                if clock_modes == {"single_reference"}
                else "Evidence timestamps are rank-local; cross-rank comparison "
                "requires the per-rank clock skew declared in the package manifest."
            ),
            "Gym scoring uses metadata.rubric compiled into answer_rubric payloads.",
        ],
    }


__all__ = [
    "ABSTAIN_FLOOR",
    "CATALOG_PATH",
    "EVIDENCE_ROOT",
    "FAULTSRC_FINAL_RESPONSE_CONTRACT",
    "FAULTSRC_FINAL_RESPONSE_RULE",
    "FAULTSRC_RESULT_CONTRACT",
    "OBSERVATION_MENU_SIZE",
    "OUTPUT_PATH",
    "PASS_SCORE",
    "REQUIRED_FIELDS",
    "TASK_METADATA_FINGERPRINT_SCOPE",
    "TASK_METADATA_SCHEMA_VERSION",
    "canonical_submission_text",
    "observation_menu",
    "project_scenarios",
    "project_task",
    "rubric_config",
]
