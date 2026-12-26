"""Complete-holdout and stratified split-quota contracts."""

from __future__ import annotations

import copy
import dataclasses
import json
from collections import defaultdict

import pytest

from data_designer.pipelines.faultsrc import api, cli
from data_designer.pipelines.faultsrc.dedup import (
    canonical_content_digest,
    mechanism_signature,
)
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.split import (
    RootCoveragePolicy,
    _atomic_components,
    _validate_group_independence,
    build_split_plan,
    public_split_plan,
    validate_split_plan,
    validate_split_quota_gate,
)
from tests.faultsrc.fixtures import identifiable_scenario


@pytest.fixture(scope="module")
def catalog():
    return list(load_recipe("full").catalog_factory())


@pytest.fixture(scope="module")
def production_plan(catalog):
    """Production split with quota conflicts recorded rather than hidden."""
    recipe = load_recipe("full")
    return build_split_plan(
        catalog,
        holdout_families=recipe.holdout_families,
        root_coverage_policy=recipe.root_coverage_policy,
    )


def _logical_members(plan):
    return {
        name: set(plan[name])
        for name in ("search_train", "validation", "holdout")
    }


def test_production_plan_uses_complete_holdout_and_derived_views(production_plan):
    assert production_plan["quota_policy"] == "strict"
    assert production_plan["quota_audit"]["status"] == "degraded"
    assert {
        split: len(production_plan[split])
        for split in ("search_train", "validation", "holdout")
    } == {"search_train": 120, "validation": 40, "holdout": 40}
    assert "promotion_holdout" not in production_plan
    assert "ood_probe" not in production_plan
    assert set(production_plan["views"]) == {
        "ood_probe",
        "non_ood_holdout",
    }
    ood = set(production_plan["views"]["ood_probe"])
    assert ood <= set(production_plan["holdout"])
    assert set(production_plan["views"]["non_ood_holdout"]) == (
        set(production_plan["holdout"]) - ood
    )
    assert production_plan["ood_coverage"]["target_size"] == 8
    assert production_plan["ood_coverage"]["actual_size"] == len(ood)


def test_ood_probe_has_unseen_coverage_audit(catalog, production_plan):
    ood = set(production_plan["views"]["ood_probe"])
    main = set(production_plan["search_train"]) | set(
        production_plan["validation"]
    )
    main_families = {s.family for s in catalog if s.scenario_id in main}
    main_roots = {
        root
        for scenario in catalog
        if scenario.scenario_id in main
        for root in scenario.root_cause.types
    }
    ood_families = {s.family for s in catalog if s.scenario_id in ood}
    ood_roots = {
        root
        for scenario in catalog
        if scenario.scenario_id in ood
        for root in scenario.root_cause.types
    }

    coverage = production_plan["ood_coverage"]
    assert coverage["status"] == "passed"
    assert set(coverage["unseen_families"]) == ood_families - main_families
    assert set(coverage["unseen_root_cause_types"]) == ood_roots - main_roots
    assert coverage["unseen_families"] or coverage["unseen_root_cause_types"]


def test_scene_groups_stay_with_one_logical_split(catalog, production_plan):
    scenario_by_id = {scenario.scenario_id: scenario for scenario in catalog}
    group_splits = defaultdict(set)
    for split, ids in _logical_members(production_plan).items():
        for scenario_id in ids:
            scenario = scenario_by_id[scenario_id]
            group_splits[scenario.base_scene_group].add(split)

    assert all(len(splits) == 1 for splits in group_splits.values())


def test_atomic_components_only_join_the_same_base_scene_group():
    base = identifiable_scenario()
    left = dataclasses.replace(
        base,
        scenario_id="fault.anchor.left.001",
        base_scene_group="scene.anchor-shared-a",
    )
    right = dataclasses.replace(
        base,
        scenario_id="fault.anchor.right.001",
        base_scene_group="scene.anchor-shared-b",
        causal_summary=base.causal_summary + " (distinct task content)",
    )
    left_anchors = tuple(
        step.evidence.reference_key() for step in left.chain.steps
    )
    right_anchors = tuple(
        step.evidence.reference_key() for step in right.chain.steps
    )
    assert left.base_scene_group != right.base_scene_group
    assert mechanism_signature(left) == mechanism_signature(right)
    assert left_anchors == right_anchors

    components = _atomic_components([left, right])

    assert len(components) == 2
    assert [component["scenario_ids"] for component in components] == [
        [left.scenario_id],
        [right.scenario_id],
    ]


def test_shared_mechanism_and_anchor_sequence_may_cross_main_splits():
    base = identifiable_scenario()
    train = dataclasses.replace(
        base,
        scenario_id="fault.shared.train.001",
        base_scene_group="scene.shared.train",
    )
    validation = dataclasses.replace(
        base,
        scenario_id="fault.shared.validation.001",
        base_scene_group="scene.shared.validation",
        causal_summary=base.causal_summary + " (distinct task content)",
    )
    assert mechanism_signature(train) == mechanism_signature(validation)
    assert tuple(
        step.evidence.reference_key() for step in train.chain.steps
    ) == tuple(
        step.evidence.reference_key() for step in validation.chain.steps
    )
    assert canonical_content_digest(train) != canonical_content_digest(validation)

    _validate_group_independence(
        {
            "search_train": {train.scenario_id},
            "validation": {validation.scenario_id},
            "holdout": set(),
        },
        {
            train.scenario_id: train,
            validation.scenario_id: validation,
        },
        ("search_train", "validation", "holdout"),
    )


def test_validation_rejects_canonical_content_duplicate_across_main_splits():
    train = dataclasses.replace(
        identifiable_scenario(),
        scenario_id="fault.canonical.train.001",
        base_scene_group="scene.canonical.train",
    )
    validation = dataclasses.replace(
        train,
        scenario_id="fault.canonical.validation.001",
        base_scene_group="scene.canonical.validation",
    )
    assert canonical_content_digest(train) == canonical_content_digest(validation)

    with pytest.raises(ValueError, match="canonical content duplicate crosses splits"):
        _validate_group_independence(
            {
                "search_train": {train.scenario_id},
                "validation": {validation.scenario_id},
                "holdout": set(),
            },
            {
                train.scenario_id: train,
                validation.scenario_id: validation,
            },
            ("search_train", "validation", "holdout"),
        )


def test_strict_plan_balances_every_family_across_main_splits(catalog):
    recipe = load_recipe("full")

    plan = build_split_plan(
        catalog,
        holdout_families=recipe.holdout_families,
        root_coverage_policy=recipe.root_coverage_policy,
    )

    assert plan["quota_policy"] == "strict"
    assert plan["quota_audit"]["status"] == "degraded"
    assert not plan["quota_audit"]["failures"]
    assert len(_atomic_components(catalog)) == 91
    assert {
        family
        for family, audit in plan["quota_audit"]["family"].items()
        if audit["status"] != "passed"
    } == set()
    assert {
        family
        for family, audit in plan["quota_audit"]["family"].items()
        if 0 in audit["counts"].values()
    } == set()
    assert {
        item["dimension"]
        for item in plan["quota_audit"]["coverage_limits"]
    } == {"root_cause", "confusion_pair"}


def test_degraded_quota_audit_keeps_only_long_tail_coverage_limits(
    catalog, production_plan
):
    quota = production_plan["quota_audit"]
    assert quota["status"] == "degraded"
    assert "family" in quota
    assert "domain" in quota
    assert "difficulty" in quota
    assert "ambiguity" in quota
    assert "root_cause" in quota
    assert all(item["status"] == "passed" for item in quota["family"].values())
    assert all(item["status"] == "passed" for item in quota["domain"].values())
    assert all(
        item["status"] == "passed" for item in quota["difficulty"].values()
    )
    assert quota["coverage_limits"]
    assert {
        item["dimension"] for item in quota["coverage_limits"]
    } == {"root_cause", "confusion_pair"}

    family_totals = defaultdict(set)
    for scenario in catalog:
        family_totals[scenario.family].add(scenario.scenario_id)
    holdout = set(production_plan["holdout"])
    assert all(not ids <= holdout for ids in family_totals.values())


def test_root_coverage_policy_normalizes_pairs_and_discards_self_pairs():
    policy = RootCoveragePolicy(
        critical_root_causes=("retry_strategy_missing", "fault_persistent"),
        confusion_pairs=(
            ("retry_strategy_missing", "fault_persistent"),
            ("fault_persistent", "retry_strategy_missing"),
            ("slow_node", "slow_node"),
        ),
    )

    assert policy.critical_root_causes == (
        "fault_persistent",
        "retry_strategy_missing",
    )
    assert policy.confusion_pairs == (
        ("fault_persistent", "retry_strategy_missing"),
    )


def test_root_coverage_policy_rejects_string_in_place_of_confusion_pair():
    with pytest.raises(ValueError, match="confusion_pairs"):
        RootCoveragePolicy.from_dict({"confusion_pairs": ["ab"]})


def test_unconfigured_long_tail_roots_are_limited_without_failing(
    production_plan,
):
    root_audit = production_plan["quota_audit"]["root_cause"]

    assert root_audit["status"] == "limited_coverage"
    assert any(
        item["total"] == 1 and item["status"] == "limited_coverage"
        for item in root_audit["items"].values()
    )
    assert not production_plan["quota_audit"]["failures"]


def test_strict_plan_records_key_coverage_limits(catalog):
    recipe = load_recipe("full")
    policy = RootCoveragePolicy(
        critical_root_causes=(
            "host_memory_exhausted",
            "fault_persistent",
            "network_degradation",
            "slow_node",
        ),
        confusion_pairs=(
            ("host_memory_exhausted", "host_alloc_limit_misconfig"),
            ("retry_strategy_missing", "fault_persistent"),
            ("network_degradation", "link_unstable"),
            ("network_unreachable", "slow_node"),
        ),
    )

    plan = build_split_plan(
        catalog,
        holdout_families=recipe.holdout_families,
        root_coverage_policy=policy,
    )

    assert plan["quota_policy"] == "strict"
    assert plan["quota_audit"]["status"] == "degraded"
    assert not plan["quota_audit"]["failures"]
    assert plan["quota_audit"]["root_cause"]["status"] == "limited_coverage"
    assert (
        plan["quota_audit"]["confusion_pair"]["status"]
        == "limited_coverage"
    )
    assert plan["quota_audit"]["coverage_limits"]


def test_missing_critical_root_fails_the_coverage_gate(catalog):
    recipe = load_recipe("full")

    with pytest.raises(ValueError, match="critical root"):
        build_split_plan(
            catalog,
            holdout_families=recipe.holdout_families,
            root_coverage_policy=RootCoveragePolicy(
                critical_root_causes=("not_in_the_catalog",)
            ),
        )


def test_missing_confusion_pair_fails_the_coverage_gate(catalog):
    recipe = load_recipe("full")

    with pytest.raises(ValueError, match="confusion pair"):
        build_split_plan(
            catalog,
            holdout_families=recipe.holdout_families,
            root_coverage_policy=RootCoveragePolicy(
                confusion_pairs=(("not_in_the_catalog", "slow_node"),)
            ),
        )


def test_relaxed_quota_plan_is_explicitly_degraded_and_valid(catalog):
    plan = build_split_plan(
        catalog,
        holdout_families=load_recipe("full").holdout_families,
        strict_quotas=False,
    )

    assert plan["quota_policy"] == "degraded"
    assert plan["quota_audit"]["status"] == "degraded"
    assert plan["quota_audit"]["degraded"]
    assert {
        "search_train": len(plan["search_train"]),
        "validation": len(plan["validation"]),
        "holdout": len(plan["holdout"]),
    } == {
        "search_train": 120,
        "validation": 40,
        "holdout": 40,
    }
    validate_split_plan(plan, catalog)


def test_validator_rejects_ood_view_outside_holdout_or_bad_complement(
    production_plan,
):
    outside_holdout = copy.deepcopy(production_plan)
    outside_holdout["views"]["ood_probe"].append(
        outside_holdout["search_train"][0]
    )
    with pytest.raises(ValueError, match="subset of holdout"):
        validate_split_plan(
            outside_holdout,
            load_recipe("full").catalog_factory(),
        )

    mismatch = copy.deepcopy(production_plan)
    mismatch["views"]["ood_probe"].pop()
    with pytest.raises(ValueError, match="holdout minus views.ood_probe"):
        validate_split_plan(mismatch, load_recipe("full").catalog_factory())


@pytest.mark.parametrize("view", ["ood_probe", "non_ood_holdout"])
def test_validator_rejects_duplicate_ids_within_holdout_view(
    catalog, production_plan, view
):
    duplicated = copy.deepcopy(production_plan)
    duplicated["views"][view].append(duplicated["views"][view][0])

    with pytest.raises(ValueError, match="duplicate"):
        validate_split_plan(duplicated, catalog)


def test_quota_audit_records_balance_limits_and_rejects_missing_ambiguity(
    catalog,
):
    families = sorted({scenario.family for scenario in catalog})
    by_family = {}
    for family in families:
        by_family[family] = [
            scenario
            for scenario in catalog
            if scenario.family == family
        ]

    family_imbalance = {
        "search_train": [s for family in families[:3] for s in by_family[family]],
        "validation": [s for family in families[3:6] for s in by_family[family]],
        "holdout": [
            s for family in families[6:] for s in by_family[family]
        ],
    }
    ambiguous = [scenario for scenario in catalog if scenario.ambiguous]
    if not any(scenario.ambiguous for scenario in family_imbalance["holdout"]):
        donor_split = max(
            ("search_train", "validation"),
            key=lambda split: sum(
                scenario.ambiguous
                for scenario in family_imbalance[split]
            ),
        )
        donor = next(
            scenario
            for scenario in family_imbalance[donor_split]
            if scenario.ambiguous
        )
        recipient = next(
            scenario
            for scenario in family_imbalance["holdout"]
            if not scenario.ambiguous
        )
        donor_index = family_imbalance[donor_split].index(donor)
        recipient_index = family_imbalance["holdout"].index(recipient)
        family_imbalance[donor_split][donor_index] = recipient
        family_imbalance["holdout"][recipient_index] = donor
    assert all(
        any(scenario.ambiguous for scenario in family_imbalance[split])
        for split in ("search_train", "validation", "holdout")
    )
    family_audit = validate_split_quota_gate(family_imbalance)
    assert family_audit["status"] == "degraded"
    assert any(
        item["dimension"] == "family"
        for item in family_audit["coverage_limits"]
    )

    identifiable = [scenario for scenario in catalog if not scenario.ambiguous]
    difficulty_imbalance = {
        level: [
            scenario
            for scenario in identifiable
            if scenario.difficulty == level
        ]
        for level in ("L1", "L2", "L3")
    }
    difficulty_imbalance = dict(
        zip(
            ("search_train", "validation", "holdout"),
            difficulty_imbalance.values(),
        )
    )
    difficulty_audit = validate_split_quota_gate(difficulty_imbalance)
    assert difficulty_audit["status"] == "degraded"
    assert any(
        item["dimension"] == "difficulty"
        for item in difficulty_audit["coverage_limits"]
    )

    ambiguous = [scenario for scenario in catalog if scenario.ambiguous]
    ambiguity_imbalance = {
        "search_train": ambiguous,
        "validation": identifiable[: len(identifiable) // 2],
        "holdout": identifiable[len(identifiable) // 2 :],
    }
    with pytest.raises(ValueError, match="ambiguity"):
        validate_split_quota_gate(ambiguity_imbalance)


def test_api_audit_exposes_holdout_views_and_quota_status(
    catalog, production_plan
):
    assets = api._s0_audit_assets(catalog, None, production_plan)
    transported = json.loads(assets["audit/split_plan.json"])
    assert transported == public_split_plan(production_plan)
    assert transported["quota_audit"] == {
        "status": production_plan["quota_audit"]["status"]
    }
    assert transported["views"] == production_plan["views"]
    assert "holdout_families" not in transported
    assert "ood_source_families" not in transported
    assert "holdout_independence" not in transported


def test_cli_split_audit_summary_exposes_holdout_views(production_plan):
    summary = cli.split_audit_summary(production_plan)
    assert summary["split_counts"] == {
        "search_train": 120,
        "validation": 40,
        "holdout": 40,
    }
    assert summary["holdout_views"] == {
        "holdout": 40,
        "ood_probe": 8,
        "non_ood_holdout": 32,
    }
    assert summary["quota_status"] == production_plan["quota_audit"]["status"]
    assert summary["ood_coverage_status"] == "passed"
    assert summary["root_coverage_status"] == "limited_coverage"
    assert summary["confusion_pair_status"] == "limited_coverage"
