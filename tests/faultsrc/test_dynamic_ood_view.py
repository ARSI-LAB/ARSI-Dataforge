"""Dynamic OOD view contract for the public 120/40/40 split."""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.faultsrc import split as split_module
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.split import (
    _audit_main_partitions,
    build_split_plan,
    public_split_plan,
    validate_split_plan,
)
from tests.faultsrc.fixtures import identifiable_scenario, scenario_variant


def _production_plan():
    recipe = load_recipe("full")
    catalog = list(recipe.catalog_factory())
    return catalog, build_split_plan(
        catalog,
        holdout_families=recipe.holdout_families,
        root_coverage_policy=recipe.root_coverage_policy,
    )


def test_public_plan_has_one_holdout_and_derives_both_report_views():
    catalog, plan = _production_plan()

    assert {
        split: len(plan[split])
        for split in ("search_train", "validation", "holdout")
    } == {"search_train": 120, "validation": 40, "holdout": 40}
    assert "promotion_holdout" not in plan
    assert "ood_probe" not in plan
    assert set(plan["views"]) == {"ood_probe", "non_ood_holdout"}
    assert set(plan["views"]["ood_probe"]) <= set(plan["holdout"])
    assert set(plan["views"]["non_ood_holdout"]) == (
        set(plan["holdout"]) - set(plan["views"]["ood_probe"])
    )
    assert plan["views"]["ood_probe"]

    validate_split_plan(
        plan,
        catalog,
        root_coverage_policy=load_recipe("full").root_coverage_policy,
    )


def test_ood_novelty_is_deterministic_and_uses_only_train_validation_baseline():
    catalog, first = _production_plan()
    scenario_by_id = {scenario.scenario_id: scenario for scenario in catalog}
    baseline_ids = set(first["search_train"]) | set(first["validation"])
    ood_ids = set(first["views"]["ood_probe"])

    baseline_families = {
        scenario_by_id[scenario_id].family
        for scenario_id in baseline_ids
    }
    baseline_roots = {
        root
        for scenario_id in baseline_ids
        for root in scenario_by_id[scenario_id].root_cause.types
    }
    baseline_codes = {
        code
        for scenario_id in baseline_ids
        for code in scenario_by_id[scenario_id].symptom.get("entry_codes", ())
    }
    ood_families = {
        scenario_by_id[scenario_id].family
        for scenario_id in ood_ids
    }
    ood_roots = {
        root
        for scenario_id in ood_ids
        for root in scenario_by_id[scenario_id].root_cause.types
    }
    ood_codes = {
        code
        for scenario_id in ood_ids
        for code in scenario_by_id[scenario_id].symptom.get("entry_codes", ())
    }

    assert first["ood_coverage"]["unseen_families"] == sorted(
        ood_families - baseline_families
    )
    assert first["ood_coverage"]["unseen_root_cause_types"] == sorted(
        ood_roots - baseline_roots
    )
    assert first["ood_coverage"]["unseen_entry_codes"] == sorted(
        ood_codes - baseline_codes
    )

    del scenario_by_id
    _, second = _production_plan()
    assert second["views"] == first["views"]
    assert second["ood_coverage"] == first["ood_coverage"]


def test_public_split_transport_exposes_views_without_novelty_labels():
    _, plan = _production_plan()

    transported = public_split_plan(plan)
    payload = json.dumps(transported, sort_keys=True)

    assert transported["views"] == plan["views"]
    assert "unseen_families" not in payload
    assert "unseen_root_cause_types" not in payload
    assert "unseen_entry_codes" not in payload
    assert "promotion_holdout" not in transported
    assert "ood_probe" not in transported


def test_final_release_accepts_degraded_quota_only_with_atomic_blockers():
    catalog, plan = _production_plan()
    plan = {**plan, "target_size": len(catalog)}

    assert plan["quota_policy"] == "strict"
    assert plan["quota_audit"]["status"] == "degraded"
    assert plan["quota_audit"]["failures"] == []
    assert plan["quota_audit"]["degraded"] == []
    assert plan["quota_audit"]["coverage_limits"]
    assert all(
        item.get("blocking_atomic_components")
        for item in plan["quota_audit"]["coverage_limits"]
    )

    validate_split_plan(
        plan,
        catalog,
        root_coverage_policy=load_recipe("full").root_coverage_policy,
        require_target_size=True,
        require_strict_quota=True,
    )


def test_final_release_rejects_unexplained_limited_coverage(monkeypatch):
    catalog, plan = _production_plan()
    fake_audit = {
        "status": "degraded",
        "failures": [],
        "degraded": [],
        "coverage_limits": [
            {
                "dimension": "family",
                "key": "cluster-attach",
                "reason": "synthetic unexplained coverage gap",
            }
        ],
    }
    monkeypatch.setattr(
        split_module,
        "_audit_main_partitions",
        lambda *args, **kwargs: fake_audit,
    )

    with pytest.raises(ValueError, match="blocking_atomic_components"):
        validate_split_plan(
            {**plan, "target_size": len(catalog), "quota_audit": fake_audit},
            catalog,
            root_coverage_policy=load_recipe("full").root_coverage_policy,
            require_target_size=True,
            require_strict_quota=True,
        )


def test_final_release_rejects_non_coverage_degradation(monkeypatch):
    catalog, plan = _production_plan()
    fake_audit = {
        "status": "degraded",
        "failures": [],
        "degraded": [
            {
                "dimension": "ambiguity",
                "key": "insufficient_ambiguous_tasks",
                "reason": "synthetic non-coverage degradation",
            }
        ],
        "coverage_limits": [
            {
                "dimension": "family",
                "key": "cluster-attach",
                "blocking_atomic_components": [["fault.cluster.001"]],
            }
        ],
    }
    monkeypatch.setattr(
        split_module,
        "_audit_main_partitions",
        lambda *args, **kwargs: fake_audit,
    )

    with pytest.raises(ValueError, match="limited_coverage degradation"):
        validate_split_plan(
            {**plan, "target_size": len(catalog), "quota_audit": fake_audit},
            catalog,
            root_coverage_policy=load_recipe("full").root_coverage_policy,
            require_target_size=True,
            require_strict_quota=True,
        )


def test_structure_tradeoff_is_recorded_as_limited_coverage_with_blockers():
    scenarios = [
        dataclasses.replace(
            identifiable_scenario(),
            scenario_id=f"fault.limited.{index:03d}",
            family="large-family" if index < 15 else f"small-{index:03d}",
            base_scene_group=f"group-{index:03d}",
            difficulty="L2" if index % 2 else "L1",
            ambiguous=False,
            requested_observations=(),
        )
        for index in range(40)
    ]
    splits = {
        "search_train": scenarios[:20],
        "validation": scenarios[20:30],
        "holdout": scenarios[30:],
    }

    audit = _audit_main_partitions(
        splits,
        targets={"search_train": 20, "validation": 10, "holdout": 10},
        strict=False,
    )

    assert audit["status"] == "degraded"
    limited = [
        item
        for dimension in ("family", "domain", "difficulty")
        for item in audit[dimension].values()
        if item["status"] == "limited_coverage"
    ]
    assert limited
    assert any(
        item.get("actual") != item.get("expected")
        and item.get("blocking_atomic_components")
        for item in limited
    )


def test_degraded_plan_records_ood_shortage_without_failing_main_partitions():
    scenarios = []
    for index in range(30):
        scenario = scenario_variant(
            index,
            code=f"EI{index:04d}",
            family="heldout-target" if index < 7 else "baseline-family",
            difficulty=("L1", "L2", "L3")[index % 3],
            root_type=(
                "peer_process_exit"
                if index < 7
                else "host_nic_misconfig"
            ),
        )
        steps = tuple(
            dataclasses.replace(
                step,
                evidence=dataclasses.replace(
                    step.evidence,
                    line=10_000 + index * 10 + step.step,
                ),
            )
            for step in scenario.chain.steps
        )
        scenarios.append(
            dataclasses.replace(
                scenario,
                base_scene_group=(
                    "heldout-atomic-group"
                    if index < 7
                    else f"baseline-group-{index:03d}"
                ),
                chain=dataclasses.replace(scenario.chain, steps=steps),
                ambiguous=False,
                requested_observations=(),
            )
        )

    previous_plan = {
        "search_train": [
            scenario.scenario_id for scenario in scenarios[:7]
        ]
        + [scenario.scenario_id for scenario in scenarios[19:]],
        "validation": [
            scenario.scenario_id for scenario in scenarios[13:19]
        ],
        "holdout": [
            scenario.scenario_id for scenario in scenarios[7:13]
        ],
    }
    plan = build_split_plan(
        scenarios,
        holdout_families=["heldout-target"],
        strict_quotas=False,
        previous_plan=previous_plan,
    )

    assert {
        split: len(plan[split])
        for split in ("search_train", "validation", "holdout")
    } == {"search_train": 18, "validation": 6, "holdout": 6}
    assert plan["views"]["ood_probe"] == []
    assert plan["views"]["non_ood_holdout"] == plan["holdout"]
    assert plan["ood_coverage"]["actual_size"] == 0
    assert plan["ood_coverage"]["size_status"] == "degraded"
    assert plan["ood_coverage"]["status"] == "limited_coverage"
    assert plan["ood_coverage"]["coverage_limits"]

    limited = plan["quota_audit"]["family"]["heldout-target"]
    assert limited["status"] == "limited_coverage"
    assert limited["blocking_atomic_components"]

    with pytest.raises(ValueError, match="OOD"):
        build_split_plan(
            scenarios,
            holdout_families=["heldout-target"],
            strict_quotas=True,
            previous_plan=previous_plan,
        )
