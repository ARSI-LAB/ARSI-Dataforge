"""T3 (§12.2c): append-order group naming, cross-version assignment-drift gate
and target-ratio acceptance. The canonical assignment rule itself is unchanged.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

from data_designer.pipelines.faultsrc.split import (
    build_split_plan,
    check_assignment_drift,
    validate_append_order,
    validate_target_ratio,
)

from tests.faultsrc.fixtures import (
    _reanchor_chain,
    ambiguous_scenario,
    identifiable_scenario,
)


def _base():
    bh1 = dataclasses.replace(identifiable_scenario(), base_scene_group="incident.bh1")
    bh2 = _new_scenario(
        bh1,
        "fault.hccl.ei0006.002",
        "incident.bh2",
        root_type="host_nic_misconfig",
    )
    es1 = dataclasses.replace(ambiguous_scenario(), base_scene_group="incident.es1")
    es2 = _new_scenario(
        es1,
        "fault.hccl.ei0002.002",
        "incident.es2",
        root_type="network_degradation",
    )
    ca1 = _new_scenario(
        bh1,
        "fault.hccl.ei0006.003",
        "incident.ca1",
        family="cluster-attach",
    )
    return [bh1, bh2, es1, es2, ca1]


def _new_scenario(base, scenario_id, group, family=None, root_type=None):
    fields = {"scenario_id": scenario_id, "base_scene_group": group}
    if family is not None:
        fields["family"] = family
    chain = base.chain
    if root_type is not None:
        root_node = f"rc.{root_type}"
        chain = dataclasses.replace(
            chain,
            steps=tuple(
                dataclasses.replace(step, node=root_node)
                if step.step == 0
                else step
                for step in chain.steps
            ),
        )
        fields["root_cause"] = dataclasses.replace(
            base.root_cause,
            types=(root_type,),
        )
        fields["removal"] = dataclasses.replace(
            base.removal,
            removed_nodes=(root_node,),
        )
    return dataclasses.replace(
        base,
        chain=_reanchor_chain(chain, scenario_id),
        **fields,
    )


def test_append_order_accepts_trailing_groups_and_group_growth():
    prev = _base()
    extra_group = _new_scenario(prev[0], "fault.hccl.ei0006.010", "incident.zz1")
    extra_member = _new_scenario(prev[0], "fault.hccl.ei0006.011", "incident.bh1")
    new_family = _new_scenario(prev[0], "fault.hccl.ei0006.012", "incident.nf1", family="brand-new")
    validate_append_order(prev, prev + [extra_group, extra_member, new_family])


def test_append_order_rejects_group_sorting_before_existing():
    prev = _base()
    early = _new_scenario(prev[0], "fault.hccl.ei0006.010", "incident.aa0")
    with pytest.raises(ValueError, match="append order"):
        validate_append_order(prev, prev + [early])


def test_append_order_rejects_regrouping_existing_scenario():
    prev = _base()
    moved = dataclasses.replace(prev[0], base_scene_group="incident.zz9")
    with pytest.raises(ValueError, match="base_scene_group"):
        validate_append_order(prev, [moved] + prev[1:])


def test_append_order_rejects_undeclared_removal():
    prev = _base()
    with pytest.raises(ValueError, match="removed"):
        validate_append_order(prev, prev[1:])
    validate_append_order(prev, prev[1:], retired_ids=[prev[0].scenario_id])


def test_append_order_rejects_retired_scenario_that_remains_current():
    scenarios = _base()

    with pytest.raises(ValueError, match="retired"):
        validate_append_order(
            scenarios,
            scenarios,
            retired_ids=[scenarios[0].scenario_id],
        )


def test_assignment_drift_gate():
    prev = _base()
    plan = build_split_plan(prev, holdout_families=["cluster-attach"])
    grown = prev + [_new_scenario(prev[0], "fault.hccl.ei0006.010", "incident.zz1")]
    new_plan = build_split_plan(grown, holdout_families=["cluster-attach"])
    check_assignment_drift(plan, new_plan)

    drifted = {
        "search_train": [i for i in plan["search_train"] if i != "fault.hccl.ei0006.001"],
        "validation": plan["validation"] + ["fault.hccl.ei0006.001"],
        "holdout": plan["holdout"],
    }
    with pytest.raises(ValueError, match="drift"):
        check_assignment_drift(plan, drifted)


def test_assignment_drift_rejects_retired_id_that_reappears_in_another_split():
    scenarios = _base()
    plan = build_split_plan(scenarios, holdout_families=["cluster-attach"])
    retired_id = plan["search_train"][0]
    reappeared = {
        "search_train": [
            scenario_id
            for scenario_id in plan["search_train"]
            if scenario_id != retired_id
        ],
        "validation": plan["validation"] + [retired_id],
        "holdout": plan["holdout"],
    }

    with pytest.raises(ValueError, match="retired"):
        check_assignment_drift(plan, reappeared, retired_ids=[retired_id])


def test_target_ratio_acceptance():
    validate_target_ratio(
        {"search_train": 120, "validation": 40, "holdout": 40}, target_size=200
    )
    validate_target_ratio(
        {"search_train": 118, "validation": 41, "holdout": 42}, target_size=200
    )
    with pytest.raises(ValueError, match="search_train"):
        validate_target_ratio(
            {"search_train": 117, "validation": 40, "holdout": 43}, target_size=200
        )
    with pytest.raises(ValueError):
        validate_target_ratio({"search_train": 120, "validation": 80}, target_size=200)


@pytest.mark.parametrize(
    ("ratio", "counts"),
    [
        (
            {"search_train": math.nan, "validation": 0.2, "holdout": 0.2},
            {"search_train": 60, "validation": 20, "holdout": 20},
        ),
        (
            {"search_train": math.inf, "validation": 0.2, "holdout": 0.2},
            {"search_train": 100, "validation": 0, "holdout": 0},
        ),
        (
            {"search_train": -0.1, "validation": 0.55, "holdout": 0.55},
            {"search_train": 0, "validation": 55, "holdout": 45},
        ),
        (
            {"search_train": 0.5, "validation": 0.2, "holdout": 0.2},
            {"search_train": 50, "validation": 20, "holdout": 20},
        ),
    ],
)
def test_target_ratio_rejects_invalid_weights(ratio, counts):
    with pytest.raises(ValueError, match="ratio"):
        validate_target_ratio(counts, target_size=100, ratio=ratio)
