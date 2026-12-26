"""Family-balance objective and gate regression tests."""

from __future__ import annotations

import dataclasses

from data_designer.pipelines.faultsrc.split import (
    _assignment_score,
    validate_split_quota_gate,
)
from tests.faultsrc.fixtures import identifiable_scenario


def _balance_scenarios(family: str, total: int, offset: int = 0) -> list:
    return [
        dataclasses.replace(
            identifiable_scenario(),
            scenario_id=f"fault.balance{offset}.{index:03d}",
            family=family,
            base_scene_group=f"{family}.g{offset}-{index:03d}",
            difficulty="L2",
            ambiguous=False,
            requested_observations=(),
        )
        for index in range(total)
    ]


def test_assignment_score_penalizes_small_family_imbalance():
    family_a = _balance_scenarios("small-a", 10, offset=1)
    family_b = _balance_scenarios("small-b", 10, offset=2)
    all_scenarios = family_a + family_b

    balanced = {
        "search_train": [{"scenarios": family_a[:5] + family_b[:5]}],
        "validation": [{"scenarios": family_a[5:7] + family_b[5:8]}],
        "holdout": [{"scenarios": family_a[7:] + family_b[8:]}],
    }
    imbalanced = {
        "search_train": [{"scenarios": family_a + family_b[:0]}],
        "validation": [{"scenarios": family_b[0:5]}],
        "holdout": [{"scenarios": family_b[5:]}],
    }
    targets = {
        "search_train": 10,
        "validation": 5,
        "holdout": 5,
    }

    balanced_score = _assignment_score(
        balanced,
        targets=targets,
        all_scenarios=all_scenarios,
    )
    imbalanced_score = _assignment_score(
        imbalanced,
        targets=targets,
        all_scenarios=all_scenarios,
    )

    assert imbalanced_score > balanced_score


def test_split_quota_gate_reports_small_family_coverage_limit():
    family_a = _balance_scenarios("small-a", 15, offset=3)
    family_b = _balance_scenarios("small-b", 15, offset=4)
    mapping = {
        "search_train": family_a + family_b[:5],
        "validation": family_b[5:10],
        "holdout": family_b[10:],
    }

    audit = validate_split_quota_gate(mapping)

    assert audit["status"] == "degraded"
    assert audit["family"]["small-a"]["status"] == "limited_coverage"
    assert any(
        limit["dimension"] == "family" and limit["key"] == "small-a"
        for limit in audit["coverage_limits"]
    )
