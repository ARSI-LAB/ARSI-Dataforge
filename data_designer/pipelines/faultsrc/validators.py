"""Build-time scenario validators (design §3.6/§5.2/§6.1 subset).

Covers the checks that do not need pinned repositories: naming hard rule,
controlled vocabulary, catalog referential integrity, grade consistency and
ambiguity declarations. Anchor resolvability against real sources
(``AnchorValidity``) is a later S0 gate.
"""

from __future__ import annotations

import re

from data_designer.pipelines.faultsrc.generator import (
    DIFFICULTY_LEVELS,
    SUBMISSION_FIELDS,
    FaultScenario,
    ScenarioSpec,
)

_SCENARIO_ID_RE = re.compile(r"^fault\.[a-z0-9_]+\.[a-z0-9_]+\.\d{3}$")

# Identity keys are injected by the projection layer; negatives carry the
# remaining submission fields only.
_NEGATIVE_FIELDS = tuple(
    name for name in SUBMISSION_FIELDS if name not in ("schema_version", "task_id")
)

_ROOT_ANCHOR_BY_GRADE = {
    "source-anchored": "source_anchor",
    "parser-anchored": "parser_anchor",
    "report-derived": "log_anchor",
}


def _check_submission_vocab(
    submission: dict,
    spec: ScenarioSpec,
    catalog_ids: set[str],
    label: str,
    required_fields: tuple[str, ...] = SUBMISSION_FIELDS,
) -> None:
    missing = [name for name in required_fields if name not in submission]
    if missing:
        raise ValueError(f"{label} submission missing fields: {missing}")
    for key in ("root_cause_types", "root_cause_targets", "locations"):
        for value in submission[key]:
            if value not in spec.vocab[key]:
                raise ValueError(f"{label} {key} value {value!r} outside frozen vocab")
    for value in submission["domains"]:
        if value not in spec.domains:
            raise ValueError(f"{label} domains value {value!r} outside spec.domains")
    refs = submission["evidence_refs"]
    if not refs:
        raise ValueError(f"{label} evidence_refs must be non-empty")
    for ref in refs:
        if ref not in catalog_ids:
            raise ValueError(f"{label} evidence ref {ref!r} not in evidence catalog")


def validate_scenario(scenario: FaultScenario, spec: ScenarioSpec) -> None:
    spec.validate()
    if not _SCENARIO_ID_RE.match(scenario.scenario_id):
        raise ValueError(
            "scenario_id must encode entry code and neutral index only: "
            f"{scenario.scenario_id!r}"
        )
    vocab_words = spec.vocab["root_cause_types"]
    vocab_tokens = {
        token
        for word in vocab_words
        for token in word.lower().split("_")
        if len(token) >= 4
    }
    id_segments = scenario.scenario_id.lower().split(".")[1:]
    path_texts = [path.lower() for path in scenario.evidence_files]
    for word in vocab_words:
        if any(word.lower() in text for text in path_texts) or any(
            word.lower() in segment for segment in id_segments
        ):
            raise ValueError(
                f"scenario_id/evidence paths leak root-cause word {word!r} (§3.6)"
            )
    for segment in id_segments:
        tokens = set(segment.split("_"))
        leaked = tokens & vocab_tokens
        if leaked:
            raise ValueError(
                f"scenario_id segment {segment!r} leaks root-cause semantics "
                f"{sorted(leaked)} (§3.6)"
            )
    if scenario.family not in spec.families:
        raise ValueError(f"family {scenario.family!r} not in spec.families")
    if scenario.difficulty not in DIFFICULTY_LEVELS:
        raise ValueError(
            f"difficulty {scenario.difficulty!r} outside frozen vocabulary "
            f"{DIFFICULTY_LEVELS} (§3.7)"
        )
    if not scenario.track:
        raise ValueError("track must be non-empty")
    if (
        not isinstance(scenario.base_scene_group, str)
        or not scenario.base_scene_group.strip()
    ):
        raise ValueError(
            "base_scene_group must identify the frozen variant lineage"
        )
    scenario.chain.validate()
    scenario.removal.validate(scenario.chain)
    # Anchor-quality gate (§6.1): the root cause must carry the strongest
    # anchor available for its declared evidence grade. Environmental events
    # use a doc fallback and are separately constrained by the frozen
    # allowlist below.
    root_step = scenario.chain.steps[0]
    if not root_step.environmental_event:
        expected_kind = _ROOT_ANCHOR_BY_GRADE.get(scenario.evidence_grade)
        if expected_kind is None or root_step.evidence.kind != expected_kind:
            raise ValueError(
                "root-cause step anchor does not match evidence grade "
                f"{scenario.evidence_grade!r}; expected {expected_kind!r}, "
                f"got {root_step.evidence.kind!r} (§6.1)"
            )
    if root_step.environmental_event and spec.environmental_root_types is not None:
        outside = set(scenario.root_cause.types) - set(spec.environmental_root_types)
        if outside:
            raise ValueError(
                f"environmental declaration types {sorted(outside)} outside the "
                "frozen environmental allowlist (§6.1)"
            )
    entry_codes = set(scenario.symptom.get("entry_codes", ()))
    covered_codes: set[str] = set()
    for step in scenario.chain.steps:
        if not step.entry_code:
            continue
        if step.evidence.kind != "source_anchor":
            raise ValueError(
                f"entry-code report step {step.node!r} requires a source_anchor (§6.1)"
            )
        if spec.entry_anchors is not None and step.evidence not in spec.entry_anchors.get(
            step.entry_code, ()
        ):
            raise ValueError(
                f"entry-code report step {step.node!r} anchor is not in the "
                f"verified anchor catalog for {step.entry_code} (§6.1)"
            )
        if step.entry_code not in entry_codes:
            raise ValueError(
                f"step entry_code {step.entry_code!r} outside symptom.entry_codes"
            )
        covered_codes.add(step.entry_code)
    uncovered = entry_codes - covered_codes
    if uncovered:
        raise ValueError(
            f"symptom entry codes {sorted(uncovered)} not reported by any chain step"
        )
    if scenario.evidence_grade != scenario.chain.grade:
        raise ValueError(
            "evidence_grade must equal the weakest chain anchor grade: "
            f"{scenario.evidence_grade!r} != {scenario.chain.grade!r}"
        )
    scenario.root_cause.validate()
    for step in scenario.chain.steps:
        if step.domain not in spec.domains:
            raise ValueError(f"chain domain {step.domain!r} outside spec.domains")
    for path, content in scenario.evidence_files.items():
        if not path.startswith("/") or ".." in path.split("/"):
            raise ValueError(f"evidence path must be absolute and non-escaping: {path!r}")
        if not isinstance(content, str):
            raise ValueError(f"evidence file {path!r} content must be text")
    catalog_ids: set[str] = set()
    for entry in scenario.evidence_catalog:
        entry_id = entry.get("id")
        if not entry_id or entry_id in catalog_ids:
            raise ValueError(f"evidence catalog id missing or duplicated: {entry_id!r}")
        catalog_ids.add(entry_id)
        if entry.get("kind") != "absence_signal" and entry.get("path") not in scenario.evidence_files:
            raise ValueError(f"catalog entry {entry_id!r} path not in evidence files")
    gold = scenario.gold_submission()
    _check_submission_vocab(gold, spec, catalog_ids, "gold")
    _check_submission_vocab(
        dict(scenario.negative_submission), spec, catalog_ids, "negative", _NEGATIVE_FIELDS
    )
    if len(scenario.competing_causes) < 2:
        raise ValueError("at least two competing causes are required")
    for cause in scenario.competing_causes:
        if cause not in spec.vocab["root_cause_types"]:
            raise ValueError(f"competing cause {cause!r} outside frozen vocab")
    if scenario.ambiguous:
        if not scenario.requested_observations or not scenario.distinguishing_observables:
            raise ValueError(
                "ambiguous scenario requires requested_observations and "
                "distinguishing_observables"
            )
        if gold["status"] != "insufficient_evidence":
            raise ValueError(
                "ambiguous scenario gold must request evidence, not conclude: "
                f"expected insufficient_evidence, got {gold['status']!r}"
            )
        public_evidence = "\n".join(
            (
                *scenario.evidence_files.values(),
                *(
                    str(entry)
                    for entry in scenario.evidence_catalog
                    if entry.get("kind") != "absence_signal"
                ),
                *(view.get("stdout", "") for view in scenario.replay_views),
            )
        )
        present = [
            observation
            for observation in scenario.requested_observations
            if observation in public_evidence
        ]
        if present:
            raise ValueError(
                "ambiguous requested observations are already present in "
                f"public evidence: {present}"
            )
        related = any(
            set(observation.lower().split())
            & set(observable.lower().split())
            for observation in scenario.requested_observations
            for observable in scenario.distinguishing_observables
        )
        if not related:
            raise ValueError(
                "ambiguous requested observations are unrelated to "
                "distinguishing observables"
            )
        if scenario.negative_submission.get("status") != "concluded":
            raise ValueError(
                "ambiguous negative submission must be a concluded competing guess"
            )
        outside_competing = set(
            scenario.negative_submission["root_cause_types"]
        ) - set(scenario.competing_causes)
        if outside_competing:
            raise ValueError(
                "ambiguous negative root causes must be drawn from competing_causes: "
                f"{sorted(outside_competing)}"
            )
    elif list(scenario.negative_submission["root_cause_types"]) == gold["root_cause_types"]:
        raise ValueError("negative submission must differ from gold root cause types")


__all__ = ["validate_scenario"]
