"""S0 split-plan builder/validator (design §7.1, plan Task 2).

Holdout must be non-empty, whole-family and family-disjoint; validation must
keep ambiguity coverage unless every ambiguous task is in holdout (recorded).
"""

from __future__ import annotations

import copy
import dataclasses

import pytest

from data_designer.pipelines.faultsrc import api, counterfactual, quality
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenarios.ascend import make_s1b13_spec
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.split import (
    SPLIT_PLAN_SCHEMA_VERSION,
    _canonical_assignment,
    _near_duplicate_review,
    build_split_plan,
    validate_split_plan,
)

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    ambiguous_scenario_at,
    identifiable_scenario,
    scenario_variant,
)


def _with_root_type(scenario, root_type):
    return dataclasses.replace(
        scenario,
        root_cause=dataclasses.replace(
            scenario.root_cause,
            types=(root_type,),
        ),
    )


def test_split_plan_records_structured_cross_split_near_duplicate_review():
    recipe = load_recipe("full")
    catalog = list(recipe.catalog_factory())
    plan = build_split_plan(
        catalog,
        holdout_families=recipe.holdout_families,
        root_coverage_policy=recipe.root_coverage_policy,
    )

    review = plan["holdout_independence"]["near_duplicate_review"]

    assert review["status"] == "passed"
    assert review["algorithm"] == "gold-evidence-signature-v1"
    assert review["version"] == 1
    assert review["threshold"] == 1.0
    assert review["scope"] == "cross_split"
    assert review["cross_split_matches"] == []


def test_structured_near_duplicate_review_detects_cross_split_collision():
    first = identifiable_scenario()
    second = dataclasses.replace(
        first,
        scenario_id="fault.hccl.ei0006.999",
        base_scene_group="fault.hccl.ei0006.999",
        causal_summary=first.causal_summary + " (rephrased)",
        difficulty="L3",
    )

    review = _near_duplicate_review(
        [first, second],
        {
            "search_train": {first.scenario_id},
            "validation": {second.scenario_id},
            "holdout": set(),
        },
    )

    assert review["status"] == "failed"
    assert review["cross_split_matches"] == [
        {
            "splits": ["search_train", "validation"],
            "scenario_ids": [first.scenario_id, second.scenario_id],
        }
    ]


def _scenarios():
    bh1 = dataclasses.replace(
        scenario_variant(
            1,
            code="EI0006",
            family="build-handshake",
            root_type="peer_process_exit",
        ),
        base_scene_group="incident.bh1",
    )
    bh2 = dataclasses.replace(
        scenario_variant(
            2,
            code="EI0006",
            family="build-handshake",
            root_type="host_nic_misconfig",
        ),
        base_scene_group="incident.bh2",
    )
    es1 = _with_root_type(
        dataclasses.replace(
            ambiguous_scenario_at(1), base_scene_group="incident.es1"
        ),
        "slow_node",
    )
    es2 = _with_root_type(
        dataclasses.replace(
            ambiguous_scenario_at(2), base_scene_group="incident.es2"
        ),
        "network_degradation",
    )
    ca1 = dataclasses.replace(
        scenario_variant(
            3,
            code="EI0006",
            family="cluster-attach",
            root_type="peer_process_exit",
        ),
        base_scene_group="incident.ca1",
    )
    ca2 = dataclasses.replace(
        scenario_variant(
            4,
            code="EI0006",
            family="cluster-attach",
            root_type="host_nic_misconfig",
        ),
        base_scene_group="incident.ca2",
    )
    return [bh1, bh2, es1, es2, ca1, ca2]


def test_build_partitions_and_holdout_whole_family():
    scenarios = _scenarios()
    plan = build_split_plan(scenarios, holdout_families=["cluster-attach"])
    assert plan["schemaVersion"] == SPLIT_PLAN_SCHEMA_VERSION
    assert plan["holdout"] == ["fault.hccl.ei0006.003", "fault.hccl.ei0006.004"]
    assert plan["search_train"] == ["fault.hccl.ei0002.001", "fault.hccl.ei0006.001"]
    assert plan["validation"] == ["fault.hccl.ei0002.002", "fault.hccl.ei0006.002"]
    assert plan["holdout_families"] == ["cluster-attach"]
    assert plan["ambiguity_coverage"] == "stratified"
    validate_split_plan(plan, scenarios)


def test_ambiguous_family_in_holdout_records_coverage():
    scenarios = _scenarios()
    plan = build_split_plan(scenarios, holdout_families=["execution-sync"])
    assert plan["holdout"] == ["fault.hccl.ei0002.001", "fault.hccl.ei0002.002"]
    assert plan["ambiguity_coverage"] == "holdout"
    validate_split_plan(plan, scenarios)


def test_empty_or_unknown_holdout_family_rejected():
    scenarios = _scenarios()
    with pytest.raises(ValueError):
        build_split_plan(scenarios, holdout_families=[])
    with pytest.raises(ValueError):
        build_split_plan(scenarios, holdout_families=["no-such-family"])


def test_validation_empty_rejected():
    scenarios = [identifiable_scenario(), ambiguous_scenario()]
    with pytest.raises(ValueError):
        build_split_plan(scenarios, holdout_families=["execution-sync"])


def test_validate_rejects_duplicate_missing_and_mixed_family_plans():
    scenarios = _scenarios()
    base = build_split_plan(scenarios, holdout_families=["cluster-attach"])

    duplicate = copy.deepcopy(base)
    duplicate["validation"].append("fault.hccl.ei0006.001")
    with pytest.raises(ValueError):
        validate_split_plan(duplicate, scenarios)

    missing = copy.deepcopy(base)
    missing["validation"].remove("fault.hccl.ei0006.002")
    with pytest.raises(ValueError):
        validate_split_plan(missing, scenarios)

    mixed = copy.deepcopy(base)
    mixed["holdout"].remove("fault.hccl.ei0006.003")
    mixed["search_train"].append("fault.hccl.ei0006.003")
    with pytest.raises(ValueError):
        validate_split_plan(mixed, scenarios)


def test_validate_rejects_wrong_ambiguity_coverage_label():
    scenarios = _scenarios()
    plan = build_split_plan(scenarios, holdout_families=["cluster-attach"])
    plan["ambiguity_coverage"] = "holdout"
    with pytest.raises(ValueError):
        validate_split_plan(plan, scenarios)


def test_ambiguous_in_search_train_only_rejected():
    bh1 = scenario_variant(1)
    bh2 = scenario_variant(2, root_type="host_nic_misconfig")
    es1 = ambiguous_scenario_at(1)
    ca1 = dataclasses.replace(
        scenario_variant(3),
        family="cluster-attach",
    )
    ca2 = dataclasses.replace(
        scenario_variant(
            4,
            root_type="host_nic_misconfig",
        ),
        family="cluster-attach",
    )
    with pytest.raises(ValueError):
        build_split_plan([bh1, bh2, es1, ca1, ca2], holdout_families=["cluster-attach"])


def test_validate_rejects_noncanonical_train_validation_assignment():
    scenarios = _scenarios()
    base = build_split_plan(scenarios, holdout_families=["cluster-attach"])

    all_validation = copy.deepcopy(base)
    all_validation["validation"] = sorted(
        all_validation["validation"] + all_validation["search_train"]
    )
    all_validation["search_train"] = []
    with pytest.raises(ValueError):
        validate_split_plan(all_validation, scenarios)

    swapped = copy.deepcopy(base)
    swapped["search_train"] = ["fault.hccl.ei0002.001", "fault.hccl.ei0006.002"]
    swapped["validation"] = ["fault.hccl.ei0002.002", "fault.hccl.ei0006.001"]
    with pytest.raises(ValueError):
        validate_split_plan(swapped, scenarios)


def test_validate_rejects_wrong_schema_and_non_list_splits():
    scenarios = _scenarios()
    base = build_split_plan(scenarios, holdout_families=["cluster-attach"])

    wrong_schema = copy.deepcopy(base)
    wrong_schema["schemaVersion"] = "faultsrc-split-plan-v0"
    with pytest.raises(ValueError):
        validate_split_plan(wrong_schema, scenarios)

    non_list = copy.deepcopy(base)
    non_list["validation"] = "fault.hccl.ei0006.002"
    with pytest.raises(ValueError):
        validate_split_plan(non_list, scenarios)


def test_duplicate_input_scenario_ids_rejected():
    scenarios = _scenarios()
    base = build_split_plan(scenarios, holdout_families=["cluster-attach"])
    with pytest.raises(ValueError):
        validate_split_plan(base, scenarios + [scenarios[0]])


def test_non_string_holdout_family_rejected():
    scenarios = _scenarios()
    with pytest.raises(ValueError):
        build_split_plan(scenarios, holdout_families=[["cluster-attach"]])
    base = build_split_plan(scenarios, holdout_families=["cluster-attach"])
    base["holdout_families"] = [42]
    with pytest.raises(ValueError):
        validate_split_plan(base, scenarios)


def test_ambiguous_in_both_train_and_validation_is_allowed():
    scenarios = _scenarios()
    es3 = dataclasses.replace(
        ambiguous_scenario(),
        scenario_id="fault.hccl.ei0002.003",
        base_scene_group="incident.es3",
    )
    plan = build_split_plan(scenarios + [es3], holdout_families=["cluster-attach"])
    assert "fault.hccl.ei0002.001" in plan["search_train"]
    assert "fault.hccl.ei0002.002" in plan["validation"]
    assert "fault.hccl.ei0002.003" in plan["search_train"]
    assert plan["ambiguity_coverage"] == "stratified"
    validate_split_plan(plan, scenarios + [es3])


def test_base_scene_group_cannot_cross_train_validation():
    first = dataclasses.replace(
        scenario_variant(1, root_type="peer_process_exit"),
        base_scene_group="incident.001",
    )
    second = dataclasses.replace(
        scenario_variant(2, root_type="peer_process_exit"),
        base_scene_group="incident.001",
    )
    third = dataclasses.replace(
        scenario_variant(3, root_type="host_nic_misconfig"),
        base_scene_group="incident.002",
    )
    holdout_one = dataclasses.replace(
        scenario_variant(4, root_type="peer_process_exit"),
        family="cluster-attach",
        base_scene_group="incident.003",
    )
    holdout_two = dataclasses.replace(
        scenario_variant(5, root_type="host_nic_misconfig"),
        family="cluster-attach",
        base_scene_group="incident.003",
    )
    scenarios = [first, second, third, holdout_one, holdout_two]

    plan = build_split_plan(scenarios, holdout_families=["cluster-attach"])
    assert {first.scenario_id, second.scenario_id} <= set(plan["search_train"])
    assert third.scenario_id in plan["validation"]

    leaked = copy.deepcopy(plan)
    leaked["search_train"].remove(second.scenario_id)
    leaked["validation"].append(second.scenario_id)
    with pytest.raises(ValueError, match="base_scene_group"):
        validate_split_plan(leaked, scenarios)


def test_canonical_assignment_treats_shared_anchor_sequence_as_soft_signal():
    from tests.faultsrc.fixtures import scenario_variant

    left = dataclasses.replace(
        scenario_variant(901, code="EI9001", family="family-a"),
        base_scene_group="scene.family-a",
    )
    right = dataclasses.replace(
        scenario_variant(
            902,
            code="EI9002",
            root_type="host_nic_misconfig",
            family="family-a",
        ),
        chain=left.chain,
        base_scene_group="scene.family-b",
    )

    train, validation = _canonical_assignment([left, right], set())

    assert (left.scenario_id in train) != (right.scenario_id in train)
    assert (left.scenario_id in validation) != (
        right.scenario_id in validation
    )


def test_empty_base_scene_group_rejected():
    first = dataclasses.replace(
        identifiable_scenario(), base_scene_group=" "
    )
    second = dataclasses.replace(
        first,
        scenario_id="fault.hccl.ei0006.002",
        family="cluster-attach",
    )
    with pytest.raises(ValueError, match="base_scene_group"):
        build_split_plan(
            [first, second], holdout_families=["cluster-attach"]
        )


def test_production_variant_lineages_do_not_cross_splits():
    recipe = load_recipe("full")
    scenarios = tuple(recipe.catalog_factory())
    plan = build_split_plan(scenarios, holdout_families=recipe.holdout_families)

    assert all(scenario.base_scene_group for scenario in scenarios)
    group_splits: dict[str, set[str]] = {}
    for split in ("search_train", "validation", "holdout"):
        for scenario_id in plan[split]:
            scenario = next(s for s in scenarios if s.scenario_id == scenario_id)
            group_splits.setdefault(scenario.base_scene_group, set()).add(split)
    assert all(
        len(splits) == 1 for splits in group_splits.values()
    ), {group: splits for group, splits in group_splits.items() if len(splits) > 1}

    mem_group = {
        scenario.scenario_id
        for scenario in scenarios
        if scenario.base_scene_group == "fault.cann.mem207001"
    }
    assert mem_group == {
        "fault.cann.mem207001.001",
        "fault.cann.mem207001.002",
        "fault.cann.mem207001.003",
    }
    assert any(
        mem_group <= set(plan[split])
        for split in ("search_train", "validation", "holdout")
    )


def test_degraded_plan_supports_intermediate_catalog_without_relaxing_strict_contract():
    from data_designer.pipelines.faultsrc.recipe import frozen_catalog

    recipe = load_recipe("full")
    scenarios = frozen_catalog()

    plan = build_split_plan(
        scenarios,
        holdout_families=recipe.holdout_families,
        strict_quotas=False,
    )

    assert plan["quota_audit"]["status"] == "degraded"
    assert set(plan["views"]) == {"ood_probe", "non_ood_holdout"}
    assert set(plan["views"]["non_ood_holdout"]) == (
        set(plan["holdout"]) - set(plan["views"]["ood_probe"])
    )
    assert sum(
        len(plan[split])
        for split in ("search_train", "validation", "holdout")
    ) == len(scenarios)


def test_quality_split_gates_reflect_crossed_lineage_failure():
    catalog = build_scenarios()
    first = dataclasses.replace(catalog[0], base_scene_group="incident.shared")
    second = dataclasses.replace(
        catalog[1],
        base_scene_group="incident.shared",
    )
    holdout = next(
        scenario
        for scenario in catalog
        if scenario.family == "execution-sync"
    )
    scenarios = [first, second, holdout]
    spec = make_s1b13_spec()
    bundle = api.build_package(scenarios, spec, ref_id="split-gate-regression")
    invalid_plan = {
        "schemaVersion": SPLIT_PLAN_SCHEMA_VERSION,
        "search_train": [first.scenario_id],
        "validation": [second.scenario_id],
        "holdout": [holdout.scenario_id],
        "views": {
            "ood_probe": [],
            "non_ood_holdout": [holdout.scenario_id],
        },
        "holdout_families": ["execution-sync"],
        "ambiguity_coverage": "none",
    }

    report = quality.build_quality_report(
        scenarios,
        spec,
        bundle,
        invalid_plan,
        counterfactual_report=counterfactual.run_catalog(scenarios),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": bundle.asset_sha256,
        },
    )
    gates = {gate["gate"]: gate for gate in report["public"]["gates"]}
    assert gates["SplitIndependence"]["failed"] == 1
    assert gates["SplitIndependence"]["passed"] == 0
    assert "base_scene_group" in gates["SplitIndependence"]["basis"]


def test_validation_holdout_shared_group_rejected_by_builder_and_validator():
    other = dataclasses.replace(
        scenario_variant(801, code="EI8001", root_type="peer_process_exit"),
        scenario_id="fault.test.other",
        base_scene_group="other",
    )
    shared = dataclasses.replace(
        scenario_variant(
            802,
            code="EI8002",
            root_type="host_nic_misconfig",
        ),
        scenario_id="fault.test.shared",
        base_scene_group="shared",
    )
    holdout = dataclasses.replace(
        scenario_variant(
            803,
            code="EI8003",
            root_type="peer_pod_unscheduled",
        ),
        scenario_id="fault.test.holdout",
        family="holdout-family",
        base_scene_group="shared",
    )
    scenarios = [other, shared, holdout]
    plan = {
        "schemaVersion": SPLIT_PLAN_SCHEMA_VERSION,
        "search_train": ["fault.test.other"],
        "validation": ["fault.test.shared"],
        "holdout": ["fault.test.holdout"],
        "views": {
            "ood_probe": [],
            "non_ood_holdout": ["fault.test.holdout"],
        },
        "holdout_families": ["holdout-family"],
        "ambiguity_coverage": "none",
    }

    with pytest.raises(ValueError) as build_error:
        build_split_plan(scenarios, holdout_families=["holdout-family"])
    with pytest.raises(ValueError) as validate_error:
        validate_split_plan(plan, scenarios)

    for error in (build_error, validate_error):
        assert "shared" in str(error.value)
        assert "validation" in str(error.value)
        assert "holdout" in str(error.value)


def test_search_train_holdout_shared_group_rejected():
    train = dataclasses.replace(
        scenario_variant(811, code="EI8011", root_type="peer_process_exit"),
        scenario_id="fault.test.train",
        base_scene_group="shared",
    )
    validation = dataclasses.replace(
        scenario_variant(
            812,
            code="EI8012",
            root_type="host_nic_misconfig",
        ),
        scenario_id="fault.test.validation",
        base_scene_group="z-other",
    )
    holdout = dataclasses.replace(
        scenario_variant(
            813,
            code="EI8013",
            root_type="peer_pod_unscheduled",
        ),
        scenario_id="fault.test.holdout",
        family="holdout-family",
        base_scene_group="shared",
    )

    with pytest.raises(ValueError) as error:
        build_split_plan(
            [train, validation, holdout], holdout_families=["holdout-family"]
        )

    assert "shared" in str(error.value)
    assert "search_train" in str(error.value)
    assert "holdout" in str(error.value)


def test_cross_family_shared_group_stays_in_one_split():
    train = dataclasses.replace(
        scenario_variant(821, code="EI8021", root_type="peer_process_exit"),
        scenario_id="fault.test.train",
        family="family-a",
        base_scene_group="shared",
    )
    family_b_train = dataclasses.replace(
        scenario_variant(
            822,
            code="EI8022",
            root_type="host_nic_misconfig",
        ),
        scenario_id="fault.test.family-b-train",
        family="family-b",
        base_scene_group="a-other",
    )
    validation = dataclasses.replace(
        scenario_variant(
            823,
            code="EI8023",
            root_type="peer_pod_unscheduled",
        ),
        scenario_id="fault.test.validation",
        family="family-b",
        base_scene_group="shared",
    )
    holdout = dataclasses.replace(
        scenario_variant(
            824,
            code="EI8024",
            root_type="network_degradation",
        ),
        scenario_id="fault.test.holdout",
        family="holdout-family",
        base_scene_group="holdout",
    )
    validation_other = dataclasses.replace(
        scenario_variant(
            825,
            code="EI8025",
            root_type="network_unreachable",
        ),
        scenario_id="fault.test.validation-other",
        family="family-b",
        base_scene_group="validation-other",
    )

    plan = build_split_plan(
        [train, family_b_train, validation, validation_other, holdout],
        holdout_families=["holdout-family"],
    )

    assert (train.scenario_id in plan["search_train"]) == (
        validation.scenario_id in plan["search_train"]
    )
    assert train.scenario_id in plan["search_train"]
    assert validation.scenario_id in plan["search_train"]
    assert validation_other.scenario_id in plan["validation"]
