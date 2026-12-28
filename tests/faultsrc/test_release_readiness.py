"""Formal-publication readiness contracts for faultsrc releases."""

from __future__ import annotations

import dataclasses

import pytest

from data_designer.pipelines.faultsrc import api, release
from data_designer.pipelines.faultsrc import readiness
from tests.faultsrc.fixtures import identifiable_scenario


REQUIRED_GATES = (
    "AnchorMechanism",
    "AnchorValidity",
    "AntiMemorization",
    "Counterfactual",
    "Coverage",
    "Determinism",
    "DomainConsistency",
    "ExpertReview",
    "ForwardConsistency",
    "Identifiability",
    "Leakage",
    "NegativeControls",
    "Provenance/License",
    "RemovalConsistency",
    "Safety/Privacy",
    "Schema/Completeness",
    "ScoreClosure",
    "SliceValidity",
    "Solvability",
    "SourcePin",
    "SplitIndependence",
    "VersionDrift",
)


def _gate(
    name,
    *,
    passed=3,
    failed=0,
    unexecuted=0,
    not_applicable=0,
    data_basis=None,
):
    applicable = passed + failed + unexecuted
    return {
        "gate": name,
        "input_total": applicable + not_applicable,
        "not_applicable": not_applicable,
        "applicable_total": applicable,
        "passed": passed,
        "failed": failed,
        "skipped_or_unexecuted": unexecuted,
        "pass_rate": (passed / applicable) if applicable else None,
        "basis": "test evidence",
        "data_basis": data_basis or readiness.GATE_DATA_BASIS[name],
    }


def _quality(*, overrides=None, omit=()):
    omitted = set(omit)
    gates = [
        _gate(name)
        for name in REQUIRED_GATES
        if name not in omitted
    ]
    by_name = {gate["gate"]: gate for gate in gates}
    version_drift = by_name.get("VersionDrift")
    if version_drift is not None:
        version_drift.update(
            {
                "input_total": 1,
                "not_applicable": 1,
                "applicable_total": 0,
                "passed": 0,
                "failed": 0,
                "skipped_or_unexecuted": 0,
                "pass_rate": None,
            }
        )
    for name, values in (overrides or {}).items():
        by_name[name].update(values)
    return {
        "release_grade": "dataset-preview",
        "quality_levels": {
            "G1": "passed",
            "G2": "passed",
            "G3": "not_claimed",
        },
        "gates": gates,
        "expert_review": {
            "status": "passed",
            "reviewed": 3,
            "sample_rate": 1.0,
        },
    }


def test_effective_shipped_duplicate_fails_closed():
    first = identifiable_scenario()
    second = dataclasses.replace(
        first,
        scenario_id="fault.hccl.ei0006.999",
        base_scene_group="fault.hccl.ei0006",
    )

    with pytest.raises(
        api.FaultsrcPackageError,
        match=r"shipped.*effective duplicate content.*fault\.hccl\.ei0006",
    ):
        release._validate_effective_shipped_dedup([first, second])


def test_formal_readiness_requires_every_gate_and_accepts_versiondrift_na():
    record = readiness.evaluate_publication_readiness(
        _quality(),
        release_mode="final",
    )

    assert record["schema_version"] == readiness.READINESS_SCHEMA_VERSION
    assert record["release_mode"] == "final"
    assert record["publishable"] is True
    assert record["formal_release_ready"] is True
    assert record["blockers"] == []


def test_candidate_readiness_is_buildable_but_never_publishable():
    quality = _quality(
        overrides={
            "ExpertReview": {
                "passed": 0,
                "failed": 0,
                "skipped_or_unexecuted": 3,
                "pass_rate": 0.0,
            }
        }
    )
    quality["expert_review"]["status"] = "waived"
    quality["expert_review"]["reviewed"] = 0

    record = readiness.evaluate_publication_readiness(
        quality,
        release_mode="candidate",
    )

    assert record["publishable"] is False
    assert record["buildable"] is True
    assert record["formal_release_ready"] is False
    assert "ExpertReview did not pass" in record["blockers"]


@pytest.mark.parametrize("omitted", REQUIRED_GATES)
def test_formal_readiness_rejects_each_missing_gate(omitted):
    record = readiness.evaluate_publication_readiness(
        _quality(omit=(omitted,)),
        release_mode="final",
    )

    assert record["publishable"] is False
    assert "missing required gate: {}".format(omitted) in record["blockers"]


def test_formal_readiness_rejects_failed_and_unexecuted_gates():
    record = readiness.evaluate_publication_readiness(
        _quality(
            overrides={
                "Leakage": {
                    "passed": 2,
                    "failed": 1,
                    "pass_rate": 2.0 / 3.0,
                },
                "ScoreClosure": {
                    "passed": 0,
                    "failed": 0,
                    "skipped_or_unexecuted": 3,
                    "pass_rate": 0.0,
                },
            }
        ),
        release_mode="final",
    )

    assert record["publishable"] is False
    assert "Leakage did not pass" in record["blockers"]
    assert "ScoreClosure did not pass" in record["blockers"]


def test_formal_readiness_rejects_waived_expert_review():
    quality = _quality(
        overrides={
            "ExpertReview": {
                "passed": 0,
                "failed": 0,
                "skipped_or_unexecuted": 3,
                "pass_rate": 0.0,
            }
        }
    )
    quality["expert_review"]["status"] = "waived"
    quality["expert_review"]["reviewed"] = 0

    record = readiness.evaluate_publication_readiness(
        quality,
        release_mode="final",
    )

    assert record["publishable"] is False
    assert "ExpertReview status is not passed" in record["blockers"]


def test_formal_readiness_rejects_unknown_data_basis():
    quality = _quality()
    next(
        gate for gate in quality["gates"] if gate["gate"] == "AnchorMechanism"
    )["data_basis"] = "model-opinion"

    record = readiness.evaluate_publication_readiness(
        quality,
        release_mode="final",
    )

    assert record["publishable"] is False
    assert "AnchorMechanism has unknown data_basis: model-opinion" in record["blockers"]


def test_validate_readiness_record_rejects_tampering():
    quality = _quality()
    record = readiness.evaluate_publication_readiness(
        quality,
        release_mode="final",
    )
    tampered = dict(record)
    tampered["publishable"] = False

    with pytest.raises(
        readiness.FaultsrcReadinessError,
        match="does not match recomputed readiness",
    ):
        readiness.validate_readiness_record(
            tampered,
            quality,
            release_mode="final",
        )
