"""Recomputable formal-publication readiness for faultsrc releases."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

READINESS_SCHEMA_VERSION = 1
FORMAL_RELEASE_GRADE = "dataset-preview"

# A gate's basis describes the evidence family that produced it. The mapping is
# frozen so a caller cannot relabel, for example, a coordinate-only anchor check
# as source proof merely by changing a free-form basis string.
GATE_DATA_BASIS = {
    "AnchorMechanism": "source-pins",
    "AnchorValidity": "source-pins",
    "AntiMemorization": "split-plan",
    "Counterfactual": "effective-shipped-scenarios",
    "Coverage": "canonical-scenarios",
    "Determinism": "package",
    "DomainConsistency": "canonical-scenarios",
    "ExpertReview": "expert-evidence",
    "ForwardConsistency": "runtime-report",
    "Identifiability": "canonical-scenarios",
    "Leakage": "effective-shipped-scenarios",
    "NegativeControls": "effective-shipped-scenarios",
    "Provenance/License": "canonical-scenarios",
    "RemovalConsistency": "canonical-scenarios",
    "Safety/Privacy": "canonical-scenarios",
    "Schema/Completeness": "canonical-scenarios",
    "ScoreClosure": "effective-shipped-scenarios",
    "SliceValidity": "canonical-scenarios",
    "Solvability": "package",
    "SourcePin": "source-pins",
    "SplitIndependence": "split-plan",
    "VersionDrift": "source-pins",
}

REQUIRED_GATES = tuple(GATE_DATA_BASIS)

_COUNT_FIELDS = (
    "input_total",
    "not_applicable",
    "applicable_total",
    "passed",
    "failed",
    "skipped_or_unexecuted",
)


class FaultsrcReadinessError(ValueError):
    """Publication readiness is malformed or does not match recomputation."""


def _gate_blockers(name: str, gate: Mapping[str, Any]) -> list[str]:
    blockers: list[str] = []
    expected_basis = GATE_DATA_BASIS[name]
    actual_basis = gate.get("data_basis")
    if actual_basis is None:
        blockers.append(f"{name} is missing data_basis")
    elif actual_basis != expected_basis:
        blockers.append(f"{name} has unknown data_basis: {actual_basis}")

    for field in _COUNT_FIELDS:
        value = gate.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            blockers.append(f"{name} has invalid {field}")
    if blockers:
        return blockers

    applicable = (
        gate["passed"] + gate["failed"] + gate["skipped_or_unexecuted"]
    )
    if gate["applicable_total"] != applicable:
        blockers.append(f"{name} has inconsistent applicable_total")
    if gate["input_total"] != applicable + gate["not_applicable"]:
        blockers.append(f"{name} has inconsistent input_total")
    expected_rate = (gate["passed"] / applicable) if applicable else None
    if gate.get("pass_rate") != expected_rate:
        blockers.append(f"{name} has inconsistent pass_rate")

    explicit_versiondrift_na = (
        name == "VersionDrift"
        and gate["input_total"] == 1
        and gate["not_applicable"] == 1
        and gate["applicable_total"] == 0
    )
    if (
        not explicit_versiondrift_na
        and (
            gate["applicable_total"] < 1
            or gate["failed"] != 0
            or gate["skipped_or_unexecuted"] != 0
            or gate.get("pass_rate") != 1.0
        )
    ):
        blockers.append(f"{name} did not pass")
    return blockers


def evaluate_publication_readiness(
    quality: Mapping[str, Any],
    release_mode: str,
) -> dict[str, Any]:
    """Derive publication state from referenced gate evidence."""
    if release_mode not in {"candidate", "final"}:
        raise FaultsrcReadinessError(
            f"release_mode must be 'candidate' or 'final', got {release_mode!r}"
        )
    gates = quality.get("gates")
    if not isinstance(gates, Sequence) or isinstance(
        gates, (str, bytes, bytearray)
    ):
        raise FaultsrcReadinessError("quality gates must be an array")

    by_name: dict[str, Mapping[str, Any]] = {}
    blockers: list[str] = []
    for index, gate in enumerate(gates):
        if not isinstance(gate, Mapping):
            blockers.append(f"gate {index} is not an object")
            continue
        name = gate.get("gate")
        if not isinstance(name, str) or not name:
            blockers.append(f"gate {index} has no name")
            continue
        if name not in GATE_DATA_BASIS:
            blockers.append(f"unknown gate: {name}")
            continue
        if name in by_name:
            blockers.append(f"duplicate gate: {name}")
            continue
        by_name[name] = gate

    for name in REQUIRED_GATES:
        if name not in by_name:
            blockers.append(f"missing required gate: {name}")
            continue
        blockers.extend(_gate_blockers(name, by_name[name]))

    levels = quality.get("quality_levels")
    if not isinstance(levels, Mapping):
        blockers.append("quality_levels is missing")
    else:
        for level in ("G1", "G2"):
            if levels.get(level) != "passed":
                blockers.append(f"{level} is not passed")

    if quality.get("release_grade") != FORMAL_RELEASE_GRADE:
        blockers.append(
            f"release_grade is not {FORMAL_RELEASE_GRADE}"
        )

    expert = quality.get("expert_review")
    if not isinstance(expert, Mapping) or expert.get("status") != "passed":
        blockers.append("ExpertReview status is not passed")
    elif (
        "ExpertReview" in by_name
        and expert.get("reviewed") != by_name["ExpertReview"]["passed"]
    ):
        blockers.append("ExpertReview reviewed count is inconsistent")

    waivers = []
    if isinstance(expert, Mapping) and expert.get("status") == "waived":
        waivers.append(
            {
                "gate": "ExpertReview",
                "reason": "expert review was explicitly waived",
                "formal_release_eligible": False,
            }
        )

    blockers = list(dict.fromkeys(blockers))
    formal_ready = not blockers
    return {
        "schema_version": READINESS_SCHEMA_VERSION,
        "release_mode": release_mode,
        "publishable": formal_ready if release_mode == "final" else False,
        "buildable": True,
        "formal_release_ready": formal_ready,
        "required_gates": list(REQUIRED_GATES),
        "gate_data_basis": dict(GATE_DATA_BASIS),
        "blockers": blockers,
        "waivers": waivers,
    }


def validate_readiness_record(
    record: Mapping[str, Any],
    quality: Mapping[str, Any],
    release_mode: str,
) -> dict[str, Any]:
    """Reject an embedded readiness record unless it recomputes exactly."""
    if not isinstance(record, Mapping):
        raise FaultsrcReadinessError("publication readiness must be an object")
    expected = evaluate_publication_readiness(quality, release_mode)
    if dict(record) != expected:
        raise FaultsrcReadinessError(
            "embedded publication readiness does not match recomputed readiness"
        )
    return expected


__all__ = [
    "FORMAL_RELEASE_GRADE",
    "FaultsrcReadinessError",
    "GATE_DATA_BASIS",
    "READINESS_SCHEMA_VERSION",
    "REQUIRED_GATES",
    "evaluate_publication_readiness",
    "validate_readiness_record",
]
