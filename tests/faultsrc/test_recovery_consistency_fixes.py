"""Regression tests for wsub8605 duration and catalog consistency."""

from __future__ import annotations

from data_designer.pipelines.faultsrc.recipe import load_recipe


def _by_id():
    return {
        scenario.scenario_id: scenario
        for scenario in load_recipe("full").catalog_factory()
    }


def test_wsub8605_004_catalog_description_matches_14_minute_window():
    scenario = _by_id()["fault.mindcluster.wsub8605.004"]
    entry = next(
        item
        for item in scenario.evidence_catalog
        if item["id"] == "ev.rank3.windows"
    )

    assert "14 minutes" in entry["description"]
    assert "five minutes" not in entry["description"]


def test_wsub8605_006_recovery_timestamp_supports_61_seconds():
    scenario = _by_id()["fault.mindcluster.wsub8605.006"]
    fault_cm = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("/configs/fault-cm.yaml")
    )
    public_text = "\n".join(scenario.evidence_files.values())

    assert "timestamp: 2026-03-25T19:51:32Z" in fault_cm
    assert (
        "2026-03-25T19:51:32Z 81078605 fault recover duration "
        "61.00 seconds > 60 seconds"
    ) in public_text
