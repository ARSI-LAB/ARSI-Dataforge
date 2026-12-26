"""Operator-exec expert follow-up checks for OPAQ MatMul evidence records."""

from __future__ import annotations

import json
from functools import lru_cache

import pytest

from data_designer.pipelines.faultsrc.recipe import load_recipe


@lru_cache(maxsize=1)
def _catalog_by_id():
    return {
        scenario.scenario_id: scenario
        for scenario in load_recipe("full").catalog_factory()
    }


@pytest.mark.parametrize(
    ("scenario_id", "expected_families"),
    [
        (
            "fault.opaq.m04.001",
            {
                "broadcast_checked": False,
                "dtype_valid": True,
                "format_valid": True,
                "k_axis_checked": False,
            },
        ),
        (
            "fault.opaq.m04.002",
            {
                "bf16_capability_checked": True,
                "shape_checked": False,
                "weight_stride_checked": False,
            },
        ),
    ],
)
def test_opaq_absence_json_is_indexed_as_real_state_record(
    scenario_id, expected_families
):
    scenario = _catalog_by_id()[scenario_id]
    path = f"/data/evidence/{scenario_id}/configs/absence.json"
    entry = next(
        item for item in scenario.evidence_catalog if item["id"] == "ev.absence"
    )

    assert entry["path"] == path
    assert entry["kind"] == "state_record"
    assert "state" in entry["description"].lower()
    assert "workspace-size" in entry["description"].lower()

    state = json.loads(scenario.evidence_files[path])
    assert state["parameter_families"] == expected_families
    assert state["stage_progress"] == {
        "executor_created": False,
        "infershape_entered": False,
        "launcher_entered": False,
        "workspace_size_entered": True,
    }

    retained = next(
        clue
        for clue in scenario.removal.retained_clues
        if clue.id == "ev.absence"
    )
    assert retained.kind == "state_record"
    assert "ev.absence" in scenario.gold_submission()["evidence_refs"]
