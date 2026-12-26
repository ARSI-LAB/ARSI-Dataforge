"""Executable scoring for frozen faultsrc rubric configurations."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.package import rubric_config


def _set_f1(reference: Any, submission: Any) -> float:
    if not isinstance(reference, Sequence) or isinstance(
        reference, (str, bytes, bytearray)
    ):
        return 0.0
    if not isinstance(submission, Sequence) or isinstance(
        submission, (str, bytes, bytearray)
    ):
        return 0.0
    if any(not isinstance(item, str) for item in reference):
        return 0.0
    if any(not isinstance(item, str) for item in submission):
        return 0.0
    expected = set(reference)
    actual = set(submission)
    if not expected and not actual:
        return 1.0
    if not expected or not actual:
        return 0.0
    overlap = len(expected & actual)
    if overlap == 0:
        return 0.0
    precision = overlap / len(actual)
    recall = overlap / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def _field_score(
    compare: Any,
    reference: Any,
    submission: Mapping[str, Any],
    name: str,
) -> float:
    if name not in submission:
        return 0.0
    actual = submission[name]
    if compare == "exact":
        return 1.0 if actual == reference else 0.0
    if compare == "set":
        return _set_f1(reference, actual)
    return 0.0


def score_submission(
    config: Mapping[str, Any],
    reference: Mapping[str, Any],
    submission: Mapping[str, Any],
) -> dict[str, Any]:
    """Score one submission without trusting or mutating the input objects."""
    if not isinstance(reference, Mapping) or not isinstance(submission, Mapping):
        return {
            "score": 0.0,
            "passed": False,
            "missing_required": [],
            "field_scores": {},
            "abstain_applied": False,
        }
    required_fields = config.get("required_fields", ())
    missing_required = [
        name
        for name in required_fields
        if not isinstance(submission, Mapping) or name not in submission
    ]
    if missing_required:
        return {
            "score": 0.0,
            "passed": False,
            "missing_required": missing_required,
            "field_scores": {},
            "abstain_applied": False,
        }
    for identity_field in ("task_id", "schema_version"):
        reference_value = reference.get(identity_field)
        if (
            not isinstance(reference_value, str)
            or not reference_value
            or submission.get(identity_field) != reference_value
        ):
            return {
                "score": 0.0,
                "passed": False,
                "missing_required": [],
                "field_scores": {},
                "abstain_applied": False,
            }

    raw_fields = config.get("fields")
    if not isinstance(raw_fields, Mapping) or not raw_fields:
        return {
            "score": 0.0,
            "passed": False,
            "missing_required": [],
            "field_scores": {},
            "abstain_applied": False,
        }

    weights: dict[str, float] = {}
    field_scores: dict[str, float] = {}
    for name, field_spec in raw_fields.items():
        if not isinstance(name, str) or not isinstance(field_spec, Mapping):
            return {
                "score": 0.0,
                "passed": False,
                "missing_required": [],
                "field_scores": {},
                "abstain_applied": False,
            }
        weight = field_spec.get("weight")
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(float(weight))
            or weight <= 0
        ):
            return {
                "score": 0.0,
                "passed": False,
                "missing_required": [],
                "field_scores": {},
                "abstain_applied": False,
            }
        weights[name] = float(weight)
        field_scores[name] = _field_score(
            field_spec.get("type"),
            reference.get(name),
            submission,
            name,
        )

    gate = config.get("gate")
    if isinstance(gate, Mapping):
        if_zero = gate.get("if_zero")
        then_zero = gate.get("then_zero")
        if (
            isinstance(if_zero, str)
            and if_zero in field_scores
            and isinstance(then_zero, Sequence)
            and not isinstance(then_zero, (str, bytes, bytearray))
            and field_scores[if_zero] == 0.0
        ):
            for name in then_zero:
                if name in field_scores:
                    field_scores[name] = 0.0

    total_weight = sum(weights.values())
    score = sum(
        field_scores[name] * weight for name, weight in weights.items()
    ) / total_weight
    abstain_applied = False
    abstain = config.get("abstain")
    if isinstance(abstain, Mapping):
        field = abstain.get("field")
        floor = abstain.get("floor")
        if (
            isinstance(field, str)
            and field in submission
            and submission[field] == abstain.get("value")
            and isinstance(floor, (int, float))
            and not isinstance(floor, bool)
        ):
            score = min(score, float(floor))
            abstain_applied = True

    pass_score = config.get("pass_score")
    passed = (
        isinstance(pass_score, (int, float))
        and not isinstance(pass_score, bool)
        and score >= float(pass_score)
    )
    return {
        "score": score,
        "passed": passed,
        "missing_required": [],
        "field_scores": field_scores,
        "abstain_applied": abstain_applied,
    }


def score_scenario_submission(
    scenario: FaultScenario,
    submission: Mapping[str, Any],
) -> dict[str, Any]:
    """Score against the scenario's frozen rubric and sealed gold."""
    return score_submission(
        rubric_config(scenario),
        scenario.gold_submission(),
        submission,
    )


__all__ = ["score_scenario_submission", "score_submission"]
