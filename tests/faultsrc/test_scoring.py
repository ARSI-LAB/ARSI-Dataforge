"""Executable scoring contract for frozen faultsrc rubrics."""

from __future__ import annotations

import copy

import pytest

from data_designer.pipelines.faultsrc.package import rubric_config
from data_designer.pipelines.faultsrc.scoring import (
    score_scenario_submission,
    score_submission,
)
from tests.faultsrc.fixtures import ambiguous_scenario, identifiable_scenario


def _assert_score_close(actual: float, expected: float) -> None:
    assert round(actual, 12) == round(expected, 12)


def test_gold_identifiable_submission_scores_one():
    scenario = identifiable_scenario()

    result = score_scenario_submission(scenario, scenario.gold_submission())

    assert result["passed"] is True
    _assert_score_close(result["score"], 1.0)


def test_empty_root_cause_types_triggers_gate_then_zero():
    scenario = identifiable_scenario()
    submission = scenario.gold_submission()
    submission["root_cause_types"] = []

    result = score_scenario_submission(scenario, submission)

    assert result["field_scores"]["root_cause_types"] == 0.0
    for field in (
        "status",
        "root_cause_targets",
        "domains",
        "locations",
        "evidence_refs",
    ):
        assert result["field_scores"][field] == 0.0
    _assert_score_close(result["score"], 0.0)
    assert result["passed"] is False


def test_identifiable_abstain_is_capped_at_abstain_floor():
    scenario = identifiable_scenario()
    submission = scenario.gold_submission()
    submission["status"] = "insufficient_evidence"

    result = score_scenario_submission(scenario, submission)

    assert result["score"] == 0.25
    assert result["passed"] is False
    assert result["abstain_applied"] is True


def test_gold_ambiguous_submission_scores_one():
    scenario = ambiguous_scenario()

    result = score_scenario_submission(scenario, scenario.gold_submission())

    assert result["passed"] is True
    _assert_score_close(result["score"], 1.0)


def test_missing_required_fields_fail_closed():
    scenario = identifiable_scenario()
    submission = scenario.gold_submission()
    submission.pop("task_id")

    result = score_scenario_submission(scenario, submission)

    assert result == {
        "score": 0.0,
        "passed": False,
        "missing_required": ["task_id"],
        "field_scores": {},
        "abstain_applied": False,
    }


def test_wrong_task_id_scores_zero():
    scenario = identifiable_scenario()
    submission = scenario.gold_submission()
    submission["task_id"] = "different-task"

    result = score_scenario_submission(scenario, submission)

    assert result == {
        "score": 0.0,
        "passed": False,
        "missing_required": [],
        "field_scores": {},
        "abstain_applied": False,
    }


def test_wrong_schema_version_scores_zero():
    scenario = identifiable_scenario()
    submission = scenario.gold_submission()
    submission["schema_version"] = "faultsrc-diagnosis-v0"

    result = score_scenario_submission(scenario, submission)

    assert result == {
        "score": 0.0,
        "passed": False,
        "missing_required": [],
        "field_scores": {},
        "abstain_applied": False,
    }


def test_set_f1_deduplicates_repeated_values():
    config = {
        "required_fields": ["schema_version", "task_id"],
        "fields": {"evidence_refs": {"weight": 2, "type": "set"}},
        "pass_score": 0.7,
    }
    reference = {
        "schema_version": "faultsrc-diagnosis-v1",
        "task_id": "task-a",
        "evidence_refs": ["a", "b"],
    }
    submission = {
        "schema_version": "faultsrc-diagnosis-v1",
        "task_id": "task-a",
        "evidence_refs": ["a", "a"],
    }

    result = score_submission(config, reference, submission)

    _assert_score_close(result["field_scores"]["evidence_refs"], 2.0 / 3.0)
    _assert_score_close(result["score"], 2.0 / 3.0)


@pytest.mark.parametrize(
    "submitted",
    [
        ["a", ["nested"]],
        ["a", {"nested": True}],
        ["a", 3],
    ],
)
def test_set_f1_rejects_non_string_elements_without_mutating_inputs(submitted):
    config = {
        "required_fields": ["schema_version", "task_id"],
        "fields": {"evidence_refs": {"weight": 1, "type": "set"}},
        "pass_score": 0.7,
    }
    reference = {
        "schema_version": "faultsrc-diagnosis-v1",
        "task_id": "task-a",
        "evidence_refs": ["a", "b"],
    }
    submission = {
        "schema_version": "faultsrc-diagnosis-v1",
        "task_id": "task-a",
        "evidence_refs": submitted,
    }
    original_reference = copy.deepcopy(reference)
    original_submission = copy.deepcopy(submission)

    result = score_submission(config, reference, submission)

    assert result["field_scores"]["evidence_refs"] == 0.0
    assert result["score"] == 0.0
    assert reference == original_reference
    assert submission == original_submission


def test_set_f1_keeps_both_empty_sets_at_full_score():
    config = {
        "required_fields": ["schema_version", "task_id"],
        "fields": {"evidence_refs": {"weight": 1, "type": "set"}},
        "pass_score": 0.7,
    }
    reference = {
        "schema_version": "faultsrc-diagnosis-v1",
        "task_id": "task-a",
        "evidence_refs": [],
    }
    submission = {
        "schema_version": "faultsrc-diagnosis-v1",
        "task_id": "task-a",
        "evidence_refs": [],
    }

    result = score_submission(config, reference, submission)

    assert result["field_scores"]["evidence_refs"] == 1.0
    assert result["score"] == 1.0


def test_incorrect_root_cause_zeroes_dependent_fields():
    scenario = identifiable_scenario()
    submission = scenario.gold_submission()
    submission["root_cause_types"] = ["not-the-gold-root"]

    result = score_scenario_submission(scenario, submission)

    assert result["field_scores"]["root_cause_types"] == 0.0
    assert result["field_scores"]["root_cause_targets"] == 0.0
    assert result["field_scores"]["domains"] == 0.0
    assert result["field_scores"]["locations"] == 0.0
    assert result["field_scores"]["evidence_refs"] == 0.0
    _assert_score_close(result["score"], 0.0)


def test_negative_submission_does_not_meet_threshold():
    scenario = identifiable_scenario()

    result = score_scenario_submission(scenario, scenario.negative_submission)

    assert result["score"] < rubric_config(scenario)["pass_score"]
    assert result["passed"] is False
