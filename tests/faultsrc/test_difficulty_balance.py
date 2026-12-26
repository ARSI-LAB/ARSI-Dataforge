"""§12.1 difficulty-composition balance across splits (soft convergence gate).

The three splits should carry roughly the same L1/L2/L3 mix so validation is a
reliable proxy for holdout. Balance is measured against the overall catalog mix
(stratification reference), with a per-level task-count tolerance mirroring
validate_target_ratio. This is a report/convergence gate, not a re-split rule:
existing assignment stays drift-free.
"""

from __future__ import annotations

import dataclasses

import pytest

from data_designer.pipelines.faultsrc.split import (
    DIFFICULTY_LEVELS,
    SPLIT_PLAN_SCHEMA_VERSION,
    difficulty_by_split,
    validate_difficulty_balance,
)
from data_designer.pipelines.faultsrc import api, counterfactual, quality
from tests.faultsrc.fixtures import identifiable_scenario, make_spec, scenario_variant


def _scenarios(difficulty: str, n: int):
    base = identifiable_scenario()
    return [
        dataclasses.replace(
            base, scenario_id=f"fault.hccl.ei0006.{i:03d}", difficulty=difficulty
        )
        for i in range(n)
    ]


def _mix():
    return _scenarios("L1", 2) + _scenarios("L2", 4) + _scenarios("L3", 2)


def test_levels_vocabulary():
    assert DIFFICULTY_LEVELS == ("L1", "L2", "L3")


def test_balanced_splits_pass():
    ss = {"search_train": _mix(), "validation": _mix(), "holdout": _mix()}
    validate_difficulty_balance(ss)


def test_reference_is_overall_mix_not_fixed_thirds():
    # All-L2 catalog: a dynamic reference passes; a fixed-thirds rule would fail.
    ss = {k: _scenarios("L2", 5) for k in ("search_train", "validation", "holdout")}
    validate_difficulty_balance(ss)


def test_imbalanced_split_raises_naming_split():
    ss = {
        "search_train": _scenarios("L3", 8),
        "validation": _scenarios("L1", 8),
        "holdout": _scenarios("L2", 8),
    }
    with pytest.raises(ValueError, match="search_train"):
        validate_difficulty_balance(ss)


def test_tolerance_boundary():
    ss = {
        "search_train": _scenarios("L1", 4) + _scenarios("L2", 1) + _scenarios("L3", 1),
        "validation": _scenarios("L1", 1) + _scenarios("L2", 4) + _scenarios("L3", 1),
        "holdout": _scenarios("L1", 1) + _scenarios("L2", 1) + _scenarios("L3", 4),
    }
    # union L1=L2=L3=6, reference 1/3 each, expected 2 per split/level.
    # search_train L1 actual 4 -> deviation 2: passes at tolerance 2, fails at 1.
    validate_difficulty_balance(ss, tolerance=2)
    with pytest.raises(ValueError, match="search_train"):
        validate_difficulty_balance(ss, tolerance=1)


def test_empty_split_and_empty_catalog_handled():
    ss = {
        "search_train": _scenarios("L2", 4),
        "validation": _scenarios("L2", 4),
        "holdout": [],
    }
    validate_difficulty_balance(ss)
    validate_difficulty_balance({"search_train": [], "validation": [], "holdout": []})


def test_difficulty_by_split_counts():
    ss = {
        "search_train": _scenarios("L1", 2) + _scenarios("L2", 3),
        "validation": _scenarios("L3", 1),
        "holdout": [],
    }
    result = difficulty_by_split(ss)
    assert result["search_train"] == {"L1": 2, "L2": 3, "L3": 0}
    assert result["validation"] == {"L1": 0, "L2": 0, "L3": 1}
    assert result["holdout"] == {"L1": 0, "L2": 0, "L3": 0}


def test_rejects_unknown_split_keys():
    with pytest.raises(ValueError):
        validate_difficulty_balance({"search_train": _mix(), "validation": _mix()})


def _report_with_plan():
    train = scenario_variant(0, difficulty="L1")
    val = scenario_variant(1, difficulty="L2")
    hold = scenario_variant(2, difficulty="L3", family="execution-sync")
    scenarios = [train, val, hold]
    plan = {
        "schemaVersion": SPLIT_PLAN_SCHEMA_VERSION,
        "search_train": [train.scenario_id],
        "validation": [val.scenario_id],
        "holdout": [hold.scenario_id],
        "holdout_families": [hold.family],
        "ambiguity_coverage": "none",
    }
    bundle = api.build_package(
        scenarios, make_spec(), ref_id="difficulty-disclosure-test"
    )
    report = quality.build_quality_report(
        scenarios,
        make_spec(),
        bundle,
        plan,
        counterfactual_report=counterfactual.run_catalog(scenarios),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": bundle.asset_sha256,
        },
    )
    return report


def test_quality_report_discloses_per_split_difficulty():
    report = _report_with_plan()
    assert report["public"]["split"]["difficulty"] == {
        "search_train": {"L1": 1, "L2": 0, "L3": 0},
        "validation": {"L1": 0, "L2": 1, "L3": 0},
        "holdout": {"L1": 0, "L2": 0, "L3": 1},
    }


def test_data_card_discloses_per_split_difficulty():
    report = _report_with_plan()
    card = quality.build_data_card(report["public"], make_spec())
    assert "每切分难度" in card
