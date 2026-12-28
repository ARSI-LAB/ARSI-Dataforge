"""Target-size and ratio contracts for the production split command."""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.faultsrc import cli
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.split import _target_sizes, build_split_plan

from tests.faultsrc.fixtures import ambiguous_scenario_at, identifiable_scenario


DEFAULT_RATIO = {"search_train": 0.6, "validation": 0.2, "holdout": 0.2}


def _with_root_type(scenario, root_type):
    return dataclasses.replace(
        scenario,
        root_cause=dataclasses.replace(
            scenario.root_cause,
            types=(root_type,),
        ),
    )


def _with_anchor_line_offset(scenario, offset):
    steps = tuple(
        dataclasses.replace(
            step,
            evidence=dataclasses.replace(
                step.evidence,
                line=step.evidence.line + offset,
            ),
        )
        for step in scenario.chain.steps
    )
    return dataclasses.replace(
        scenario,
        chain=dataclasses.replace(scenario.chain, steps=steps),
    )


def _small_catalog():
    bh1 = dataclasses.replace(
        identifiable_scenario(), base_scene_group="incident.bh1"
    )
    bh2 = _with_anchor_line_offset(
        dataclasses.replace(
            bh1,
            scenario_id="fault.hccl.ei0006.002",
            base_scene_group="incident.bh2",
        ),
        100,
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
    ca1 = _with_anchor_line_offset(
        dataclasses.replace(
            bh1,
            scenario_id="fault.hccl.ei0006.003",
            family="cluster-attach",
            base_scene_group="incident.ca1",
        ),
        300,
    )
    ca2 = _with_anchor_line_offset(
        dataclasses.replace(ca1, scenario_id="fault.hccl.ei0006.004"),
        100,
    )
    return [bh1, bh2, es1, es2, ca1, ca2]


def test_expected_size_mismatch_reports_catalog_gap():
    recipe = load_recipe("full")
    catalog = list(recipe.catalog_factory())
    assert len(catalog) == 200

    with pytest.raises(ValueError) as error:
        build_split_plan(
            catalog,
            holdout_families=recipe.holdout_families,
            expected_size=250,
        )

    message = str(error.value)
    assert "200" in message
    assert "250" in message
    assert "50-task gap" in message


def test_default_ratio_target_counts_for_150_and_200():
    assert _target_sizes(150, ratio=DEFAULT_RATIO) == {
        "search_train": 90,
        "validation": 30,
        "holdout": 30,
    }
    assert _target_sizes(200, ratio=DEFAULT_RATIO) == {
        "search_train": 120,
        "validation": 40,
        "holdout": 40,
    }


@pytest.mark.parametrize("ratio", ["6:2:2", "3:1:1"])
def test_split_plan_cli_writes_explicit_200_task_plan_with_holdout_views(
    tmp_path, ratio
):
    output = tmp_path / "split-plan.json"

    summary = cli.main(
        [
            "split-plan",
            "--recipe",
            "full",
            "--target-size",
            "200",
            "--ratio",
            ratio,
            "--output",
            str(output),
        ]
    )
    plan = json.loads(output.read_text(encoding="utf-8"))

    assert summary["split_counts"] == {
        "search_train": 120,
        "validation": 40,
        "holdout": 40,
    }
    assert summary["holdout_views"]["holdout"] == 40
    assert (
        summary["holdout_views"]["ood_probe"]
        + summary["holdout_views"]["non_ood_holdout"]
        == 40
    )
    assert summary["quota_status"] == "degraded"
    assert set(plan["views"]["ood_probe"]) <= set(plan["holdout"])
    assert set(plan["views"]["non_ood_holdout"]) == (
        set(plan["holdout"]) - set(plan["views"]["ood_probe"])
    )


@pytest.mark.parametrize("ratio", ["6:2", "6:2:0", "6:2:-2", "six:two:two"])
def test_split_plan_cli_rejects_invalid_ratio(tmp_path, ratio):
    with pytest.raises(ValueError, match="ratio"):
        cli.main(
            [
                "split-plan",
                "--target-size",
                "200",
                "--ratio",
                ratio,
                "--output",
                str(tmp_path / "split-plan.json"),
            ]
        )


def test_build_split_plan_rejects_incomplete_ratio():
    recipe = load_recipe("full")

    with pytest.raises(ValueError, match="ratio"):
        build_split_plan(
            list(recipe.catalog_factory()),
            holdout_families=recipe.holdout_families,
            ratio={"search_train": 0.6, "validation": 0.4},
        )


def test_small_catalog_is_explicitly_degraded():
    catalog = _small_catalog()

    plan = build_split_plan(
        catalog,
        holdout_families=["cluster-attach"],
        expected_size=len(catalog),
    )

    assert plan["quota_policy"] == "degraded"
    assert plan["quota_audit"]["status"] == "degraded"
    assert plan["quota_audit"]["degraded"]
