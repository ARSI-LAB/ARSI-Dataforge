"""Terminal compiler: per-task rubric config transport (metadata['rubric']).

A rubric task without an explicit config fails closed (the legacy implicit
fuzzy-text rubric is retired, I3/Q3); with a neutral config the compiler builds
the Gym artifact_rubric payload, taking references from the single oracle
(gold_solution).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from data_designer.pipelines.envsynth.profile_compilers.terminal import (
    ProfileCompileError,
    _rubric_payload,
)


def _task(gold, metadata=None):
    return SimpleNamespace(
        task_id="t1", gold_solution=gold, metadata=metadata or {}
    )


def _config():
    return {
        "required_fields": ["schema_version", "task_id"],
        "fields": {
            "status": {"weight": 1, "type": "exact"},
            "root_cause_types": {"weight": 3, "type": "set"},
            "evidence_refs": {"weight": 2, "type": "set"},
        },
        "pass_score": 0.6,
        "abstain": {
            "field": "status",
            "value": "insufficient_evidence",
            "floor": 0.25,
        },
        "gate": {"if_zero": "root_cause_types", "then_zero": ["status", "evidence_refs"]},
    }


GOLD = {
    "schema_version": "faultsrc-diagnosis-v1",
    "task_id": "t1",
    "status": "concluded",
    "root_cause_types": ["peer_process_exit"],
    "evidence_refs": ["ev.a", "ev.b"],
}


def test_no_config_fails_closed():
    # I3/Q3: the legacy implicit fuzzy rubric (untyped fields + hardcoded
    # pass_score 0.65) is retired. A rubric task without metadata.rubric must
    # fail closed instead of silently emitting a fuzzy payload.
    gold = {
        "schema_version": "ascend-fault-diagnosis-v1",
        "case_id": "c1",
        "root_cause": "x",
        "checks": ["a"],
        "actions": ["b"],
    }
    with pytest.raises(ProfileCompileError, match="explicit"):
        _rubric_payload(_task(gold), {"/out/c1/diagnosis.json": "{}"})


def test_config_payload_references_come_from_gold():
    payload = _rubric_payload(
        _task(GOLD, {"rubric": _config()}), {"/out/diagnosis.json": "{}"}
    )
    assert payload == {
        "path": "/out/diagnosis.json",
        "required": {
            "schema_version": "faultsrc-diagnosis-v1",
            "task_id": "t1",
        },
        "fields": {
            "status": {"reference": "concluded", "weight": 1, "type": "exact"},
            "root_cause_types": {
                "reference": ["peer_process_exit"],
                "weight": 3,
                "type": "set",
            },
            "evidence_refs": {"reference": ["ev.a", "ev.b"], "weight": 2, "type": "set"},
        },
        "pass_score": 0.6,
        "abstain": {
            "field": "status",
            "value": "insufficient_evidence",
            "floor": 0.25,
        },
        "gate": {"if_zero": "root_cause_types", "then_zero": ["status", "evidence_refs"]},
    }


def test_config_without_abstain_or_gate():
    config = _config()
    del config["abstain"]
    del config["gate"]
    payload = _rubric_payload(
        _task(GOLD, {"rubric": config}), {"/out/diagnosis.json": "{}"}
    )
    assert "abstain" not in payload
    assert "gate" not in payload


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update({"unknown": 1}),
        lambda c: c.update({"fields": {}}),
        lambda c: c["fields"].update({"status": {"weight": 1}}),
        lambda c: c["fields"].update({"status": {"type": "exact"}}),
        lambda c: c["fields"].update({"status": {"weight": 1, "type": "fuzzy"}}),
        lambda c: c["fields"].update({"status": {"weight": 0, "type": "exact"}}),
        lambda c: c["fields"].update({"status": {"weight": True, "type": "exact"}}),
        lambda c: c["fields"].update({"not_in_gold": {"weight": 1, "type": "exact"}}),
        lambda c: c.update({"required_fields": []}),
        lambda c: c.update({"required_fields": ["missing_from_gold"]}),
        lambda c: c.update({"pass_score": 1.5}),
        lambda c: c.pop("pass_score"),
        lambda c: c.update({"abstain": {"field": "status", "value": "x"}}),
        lambda c: c.update(
            {"abstain": {"field": "not_declared", "value": "x", "floor": 0.2}}
        ),
        lambda c: c.update({"gate": {"if_zero": "root_cause_types"}}),
        lambda c: c.update(
            {"gate": {"if_zero": "not_declared", "then_zero": ["status"]}}
        ),
        lambda c: c.update(
            {"gate": {"if_zero": "root_cause_types", "then_zero": ["not_declared"]}}
        ),
    ],
)
def test_invalid_config_raises_compile_error(mutate):
    config = _config()
    mutate(config)
    with pytest.raises(ProfileCompileError):
        _rubric_payload(_task(GOLD, {"rubric": config}), {"/out/diagnosis.json": "{}"})


def test_non_mapping_config_raises():
    with pytest.raises(ProfileCompileError):
        _rubric_payload(
            _task(GOLD, {"rubric": ["not", "a", "mapping"]}),
            {"/out/diagnosis.json": "{}"},
        )
