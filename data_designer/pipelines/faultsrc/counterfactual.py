"""Counterfactual removal fixtures with pre-registered boolean assertions (§3.8).

Each fixture records ``fixture_id``, a canonical input digest, the frozen
assertion text and the actual boolean result; nothing passes by prose. The
``root_reinsertion`` fixture executes once RemovalSpec.removed_content
preserves every removed artifact's text; without it the fixture stays
explicitly unexecuted (fail-closed). ``reference_consistency`` exercises the
identifier-perturbation operator (variants.py) on every scenario; the shipped
holdout members are perturbed twins, and the operator's roundtrip/label-sync
assertions are validated mechanically (with tamper tests that must fail).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from typing import Any, Sequence

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.variants import perturb_identifiers

CHECKER_VERSION = "faultsrc-counterfactual-v4"

EXECUTED_FIXTURES = (
    "removal_boundary",
    "clue_necessity",
    "root_substitution",
    "noise_perturbation",
    "root_reinsertion",
    "reference_consistency",
)

_REINSERTION_PENDING_REASON = (
    "RemovalSpec.removed_content does not preserve text for every removed "
    "artifact; the reinsertion control cannot run (§3.8)"
)

# All six fixtures are applicable at build time; per-scenario noise perturbation
# may still be na when evidence carries no timestamps.
NOT_APPLICABLE_FIXTURES: dict[str, str] = {}

# plog-style, ISO-style, and 13-digit epoch-millisecond timestamps; perturbation
# replaces each match with a fixed far-future value of the same shape so clue
# text cannot rely on them.
_TIMESTAMP_PATTERNS = (
    re.compile(r"\d{4}-\d{2}-\d{2}-\d{2}:\d{2}:\d{2}\.\d{3}\.\d{3}"),
    re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?"),
)
_EPOCH_MS_PATTERN = re.compile(r"(?<!\d)\d{13}(?!\d)")
_PERTURBED = "2099-01-01-00:00:00.000.000"
_PERTURBED_EPOCH_MS = "4070908800000"


def _digest(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fixture(
    fixture_id: str, scenario_id: str, inputs: Any, assertion: str,
    passed: bool, detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "fixture_id": fixture_id,
        "input_sha256": _digest({"scenario_id": scenario_id, "inputs": inputs}),
        "assertion": assertion,
        "passed": bool(passed),
    }
    if detail is not None:
        record["detail"] = detail
    return record


def _removal_boundary(scenario: FaultScenario) -> dict[str, Any]:
    removed = set(scenario.removal.removed_artifacts)
    public_paths = set(scenario.evidence_files)
    catalog_paths = {
        entry.get('path')
        for entry in scenario.evidence_catalog
        if entry.get('path')
    }
    overlap = removed & (public_paths | catalog_paths)
    root_removed = scenario.chain.root_node in scenario.removal.removed_nodes
    return _fixture(
        "removal_boundary",
        scenario.scenario_id,
        {"removed": sorted(removed), "public": sorted(public_paths)},
        "no removed artifact appears in public evidence or the catalog, and "
        "the root node is inside the removal boundary",
        not overlap and root_removed,
        {"overlap": sorted(overlap), "root_removed": root_removed},
    )


def _clue_necessity(scenario: FaultScenario) -> dict[str, Any]:
    gold = scenario.gold_submission()
    catalog_by_id = {entry["id"]: entry for entry in scenario.evidence_catalog}
    refs = gold["evidence_refs"]
    resolved = all(ref in catalog_by_id for ref in refs)
    file_refs = [
        ref
        for ref in refs
        if ref in catalog_by_id and catalog_by_id[ref].get('path')
    ]
    backing = {catalog_by_id[ref]["path"] for ref in file_refs}
    present = backing <= set(scenario.evidence_files)
    counterfactual_view = {
        path
        for path in scenario.evidence_files
        if path not in backing
    }
    unresolvable = [
        ref
        for ref in file_refs
        if catalog_by_id[ref]['path'] not in counterfactual_view
    ]
    passed = resolved and present and bool(file_refs) and (
        len(unresolvable) == len(file_refs)
    )
    return _fixture(
        "clue_necessity",
        scenario.scenario_id,
        {"refs": refs, "backing": sorted(backing)},
        "every reference evidence_ref resolves in the public view, and removing "
        "all files backing the reference evidence renders every file-backed "
        "reference evidence_ref unresolvable",
        passed,
        {
            "file_refs": file_refs,
            "unresolvable_after_removal": unresolvable,
            "all_refs_resolve": resolved,
            "backing_present": present,
        },
    )


def _root_substitution(scenario: FaultScenario) -> dict[str, Any]:
    gold = scenario.gold_submission()
    negative = dict(scenario.negative_submission)
    differs = list(negative.get("root_cause_types", ())) != list(gold["root_cause_types"])
    if scenario.ambiguous:
        passed = differs and negative.get("status") == "concluded"
        assertion = (
            "on an ambiguous task the competing-cause guess is a concluded "
            "submission whose root-cause types differ from the sealed escalate gold"
        )
    else:
        passed = differs
        assertion = (
            "the competing-root-cause negative submission differs from the "
            "sealed gold on root-cause types (scoring failure is witnessed by "
            "the anchor gate, reported under NegativeControls)"
        )
    return _fixture(
        "root_substitution",
        scenario.scenario_id,
        {
            "gold_types": gold["root_cause_types"],
            "negative_types": negative.get("root_cause_types", []),
        },
        assertion,
        passed,
    )


def _perturb_evidence(scenario: FaultScenario) -> tuple[dict[str, str], int]:
    perturbed: dict[str, str] = {}
    count = 0
    for path, text in scenario.evidence_files.items():
        new_text = text
        for pattern in _TIMESTAMP_PATTERNS:
            new_text, n = pattern.subn(_PERTURBED, new_text)
            count += n
        new_text, n = _EPOCH_MS_PATTERN.subn(_PERTURBED_EPOCH_MS, new_text)
        count += n
        perturbed[path] = new_text
    return perturbed, count


def perturb_timestamps(scenario: FaultScenario) -> FaultScenario:
    """Evidence view with every timestamp replaced by a fixed far-future value.

    dataclasses.replace keeps the scenario's type and gold derivation, so
    re-deriving gold from this view is a real invariance check rather than a
    second call of the same pure function on the base.
    """
    perturbed, _ = _perturb_evidence(scenario)
    return dataclasses.replace(scenario, evidence_files=perturbed)


def check_noise_perturbation(
    base: FaultScenario, perturbed: FaultScenario
) -> dict[str, Any]:
    """Pre-registered assertions for one timestamp-perturbed evidence view.

    Exposed separately so tamper tests can feed a deliberately broken view.
    Gold is re-derived from the perturbed scenario itself; the catalog is
    compared across the two views and must still resolve in the perturbed
    evidence.
    """
    changed = set(perturbed.evidence_files) == set(base.evidence_files) and any(
        perturbed.evidence_files[path] != text
        for path, text in base.evidence_files.items()
    )
    gold_invariant = perturbed.gold_submission() == base.gold_submission()
    catalog_invariant = list(perturbed.evidence_catalog) == list(base.evidence_catalog)
    catalog_resolves = all(
        entry["path"] in perturbed.evidence_files
        for entry in perturbed.evidence_catalog
        if entry.get("path")
    )
    return _fixture(
        "noise_perturbation",
        base.scenario_id,
        {"files": sorted(base.evidence_files)},
        "perturbing every supported evidence timestamp (wall-clock, ISO, and "
        "13-digit epoch milliseconds) changes the evidence text but "
        "neither the gold submission re-derived from the perturbed view nor "
        "the evidence catalog, and every catalog path still resolves in the "
        "perturbed evidence",
        changed and gold_invariant and catalog_invariant and catalog_resolves,
        {
            "evidence_changed": changed,
            "gold_invariant": gold_invariant,
            "catalog_invariant": catalog_invariant,
            "catalog_resolves": catalog_resolves,
        },
    )


def _noise_perturbation(scenario: FaultScenario) -> dict[str, Any]:
    perturbed, count = _perturb_evidence(scenario)
    if count == 0:
        return {
            "fixture_id": "noise_perturbation",
            "not_applicable": True,
            "reason": "evidence carries no timestamps to perturb",
        }
    view = dataclasses.replace(scenario, evidence_files=perturbed)
    result = check_noise_perturbation(scenario, view)
    result["detail"]["perturbed_timestamps"] = count
    return result


def _root_reinsertion(scenario: FaultScenario) -> dict[str, Any]:
    content = scenario.removal.removed_content
    removed = scenario.removal.removed_artifacts
    missing = [name for name in removed if not str(content.get(name, "")).strip()]
    if missing:
        return {
            "fixture_id": "root_reinsertion",
            "unexecuted": True,
            "reason": _REINSERTION_PENDING_REASON + " (missing: {})".format(
                ", ".join(sorted(missing))
            ),
        }
    view = dataclasses.replace(
        scenario,
        evidence_files={
            **scenario.evidence_files,
            **{name: content[name] for name in removed},
        },
    )
    return check_root_reinsertion(scenario, view)


def check_root_reinsertion(
    base: FaultScenario, reinserted: FaultScenario
) -> dict[str, Any]:
    """Pre-registered assertions for one reinserted evidence view.

    Exposed separately so tamper tests can feed a deliberately broken view.
    Gold is re-derived from the reinserted scenario and every public evidence
    entry must survive the reinsertion unchanged.
    """
    content = base.removal.removed_content
    removed = base.removal.removed_artifacts
    public_texts = set(base.evidence_files.values())
    collisions = sorted(set(content) & set(base.evidence_files))
    targets = base.root_cause.targets
    names_target = sorted(
        name for name in removed
        if not any(target in content[name] for target in targets)
    )
    duplicates = sorted(name for name in removed if content[name] in public_texts)
    public_preserved = all(
        reinserted.evidence_files.get(path) == text
        for path, text in base.evidence_files.items()
    )
    gold_invariant = reinserted.gold_submission() == base.gold_submission()
    passed = (
        not collisions and not names_target and not duplicates
        and public_preserved and gold_invariant
    )
    return _fixture(
        "root_reinsertion",
        base.scenario_id,
        {
            "removed": sorted(removed),
            "content_sha256": {
                name: hashlib.sha256(content[name].encode("utf-8")).hexdigest()
                for name in sorted(removed)
            },
        },
        "reinserting the preserved removed artifacts restores exactly the "
        "removal boundary without altering public evidence or the gold "
        "submission re-derived from the reinserted view, and every restored "
        "artifact directly names a sealed root-cause target (the resulting "
        "difficulty collapse is witnessed under ExpertReview)",
        passed,
        {
            "path_collisions": collisions,
            "missing_root_target": names_target,
            "duplicates_public_text": duplicates,
            "public_evidence_preserved": public_preserved,
            "gold_invariant": gold_invariant,
        },
    )


def _timestamp_multiset(scenario: FaultScenario) -> list[str]:
    found: list[str] = []
    for text in scenario.evidence_files.values():
        for pattern in _TIMESTAMP_PATTERNS:
            found.extend(pattern.findall(text))
        found.extend(_EPOCH_MS_PATTERN.findall(text))
    return sorted(found)


def check_reference_consistency(
    base: FaultScenario, variant: FaultScenario
) -> dict[str, Any]:
    """Pre-registered assertions for one identifier-perturbed twin (§3.8).

    Exposed separately so tamper tests can feed a deliberately broken variant.
    """
    changed = (
        dict(variant.evidence_files) != dict(base.evidence_files)
        or variant.gold_submission() != base.gold_submission()
        or list(variant.replay_views) != list(base.replay_views)
        or list(variant.evidence_catalog) != list(base.evidence_catalog)
    )
    roundtrip = perturb_identifiers(variant) == base
    gold, vgold = base.gold_submission(), variant.gold_submission()
    semantics = (
        vgold["status"] == gold["status"]
        and vgold["root_cause_types"] == gold["root_cause_types"]
        and vgold["domains"] == gold["domains"]
        and variant.ambiguous == base.ambiguous
        and variant.competing_causes == base.competing_causes
        and variant.scenario_id == base.scenario_id
    )
    catalog_by_id = {entry["id"]: entry for entry in variant.evidence_catalog}
    refs = vgold["evidence_refs"]
    refs_resolve = all(ref in catalog_by_id for ref in refs) and all(
        catalog_by_id[ref]["path"] in variant.evidence_files
        for ref in refs
        if ref in catalog_by_id and catalog_by_id[ref].get("path")
    )
    timestamps = _timestamp_multiset(variant) == _timestamp_multiset(base)
    return _fixture(
        "reference_consistency",
        base.scenario_id,
        {
            "files": sorted(base.evidence_files),
            "variant_files": sorted(variant.evidence_files),
        },
        "the identifier-perturbed twin changes identifiers but keeps gold "
        "semantics; applying the operator twice restores the base scenario "
        "exactly; every variant evidence_ref resolves in the variant catalog "
        "and workspace; the evidence timestamp multiset is unchanged",
        changed and roundtrip and semantics and refs_resolve and timestamps,
        {
            "changed": changed,
            "roundtrip_identity": roundtrip,
            "semantics_preserved": semantics,
            "refs_resolve": refs_resolve,
            "timestamps_preserved": timestamps,
        },
    )


def _reference_consistency(scenario: FaultScenario) -> dict[str, Any]:
    return check_reference_consistency(scenario, perturb_identifiers(scenario))


_RUNNERS = {
    "removal_boundary": _removal_boundary,
    "clue_necessity": _clue_necessity,
    "root_substitution": _root_substitution,
    "noise_perturbation": _noise_perturbation,
    "root_reinsertion": _root_reinsertion,
    "reference_consistency": _reference_consistency,
}


def run_fixtures(scenario: FaultScenario) -> dict[str, Any]:
    """Run every applicable fixture for one scenario; never raise on failure."""
    fixtures: list[dict[str, Any]] = []
    unexecuted: list[dict[str, Any]] = []
    not_applicable = [
        {"fixture_id": name, "reason": reason}
        for name, reason in sorted(NOT_APPLICABLE_FIXTURES.items())
    ]
    for name in EXECUTED_FIXTURES:
        result = _RUNNERS[name](scenario)
        if result.get("not_applicable"):
            not_applicable.append(
                {"fixture_id": name, "reason": result["reason"]}
            )
        elif result.get("unexecuted"):
            unexecuted.append(
                {"fixture_id": name, "reason": result["reason"]}
            )
        else:
            fixtures.append(result)
    return {
        "scenario_id": scenario.scenario_id,
        "checker_version": CHECKER_VERSION,
        "fixtures": fixtures,
        "unexecuted": unexecuted,
        "not_applicable": not_applicable,
    }


def run_catalog(scenarios: Sequence[FaultScenario]) -> dict[str, Any]:
    records = [run_fixtures(scenario) for scenario in scenarios]
    executed = sum(len(record["fixtures"]) for record in records)
    passed = sum(
        1 for record in records for fixture in record["fixtures"] if fixture["passed"]
    )
    unexecuted = sum(len(record["unexecuted"]) for record in records)
    not_applicable = sum(len(record["not_applicable"]) for record in records)
    applicable = executed + unexecuted
    return {
        "checker_version": CHECKER_VERSION,
        "records": records,
        "summary": {
            "scenarios": len(records),
            "executed": executed,
            "passed": passed,
            "failed": executed - passed,
            "unexecuted": unexecuted,
            "not_applicable": not_applicable,
            "applicable_total": applicable,
            "pass_rate": (passed / applicable) if applicable else None,
        },
    }


__all__ = [
    "CHECKER_VERSION",
    "EXECUTED_FIXTURES",
    "NOT_APPLICABLE_FIXTURES",
    "check_noise_perturbation",
    "check_reference_consistency",
    "check_root_reinsertion",
    "perturb_timestamps",
    "run_catalog",
    "run_fixtures",
]
