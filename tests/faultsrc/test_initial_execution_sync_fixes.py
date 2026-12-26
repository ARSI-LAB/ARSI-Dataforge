"""Regression tests for initial execution-sync scenario consistency."""

from __future__ import annotations

from data_designer.pipelines.faultsrc.recipe import load_recipe


def _by_id():
    return {
        scenario.scenario_id: scenario
        for scenario in load_recipe("full").catalog_factory()
    }


def test_ei0002_002_host_deadlock_is_environmental_and_absence_ref_is_unique():
    scenario = _by_id()["fault.ic.ei0002.002"]
    root = scenario.chain.steps[0]
    catalog_ids = {
        entry['id']
        for entry in scenario.evidence_catalog
    }
    gold = scenario.gold_submission()

    assert root.node == "rc.host_deadlock"
    assert root.component == "pytorch"
    assert root.environmental_event is True
    assert root.evidence.kind == "doc_anchor"
    assert "notify_wait_timeout_EI0002" not in root.evidence.ref
    assert "ev.rank3.no_cqe" in catalog_ids
    assert "ev.absence.signal" not in catalog_ids
    assert gold["status"] == "concluded"
    assert gold["evidence_refs"].count("ev.rank3.no_cqe") == 1
    assert "ev.absence.signal" not in gold["evidence_refs"]
