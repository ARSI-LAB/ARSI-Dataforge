"""S0 catalog budget gate and grouping report (design §7.1, plan Task 5)."""

from __future__ import annotations

import dataclasses

import pytest

from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.catalog import (
    catalog_report,
    validate_s0_catalog,
)

from tests.faultsrc.fixtures import (
    ambiguous_scenario_at,
    make_spec,
    s0_test_catalog,
    scenario_variant,
)

def _catalog():
    return s0_test_catalog()


def test_valid_s0_catalog_passes_and_reports_groups():
    catalog = _catalog()
    validate_s0_catalog(catalog, make_spec())
    report = catalog_report(catalog)
    assert report["total"] == 16
    assert report["ambiguous"] == 2
    assert set(report["by_family"]) == set(ascend.S0_FAMILIES)
    assert report["by_family"]["execution-sync"] == 4
    assert report["by_domain"] == {"D1": 14, "D5": 2}
    assert report["by_grade"] == {"source-anchored": 16}


def test_budget_boundaries_rejected():
    catalog = _catalog()
    with pytest.raises(ValueError):
        validate_s0_catalog(catalog[:14], make_spec())
    extra = [
        dataclasses.replace(scenario_variant(i), family="build-handshake")
        for i in range(15, 20)
    ]
    with pytest.raises(ValueError):
        validate_s0_catalog(catalog + extra, make_spec())


def test_missing_family_rejected():
    catalog = [
        dataclasses.replace(s, family="build-handshake")
        if s.family == "cluster-attach"
        else s
        for s in _catalog()
    ]
    with pytest.raises(ValueError):
        validate_s0_catalog(catalog, make_spec())


def test_three_ambiguous_rejected():
    catalog = _catalog()
    catalog[0] = ambiguous_scenario_at(5)
    with pytest.raises(ValueError):
        validate_s0_catalog(catalog, make_spec())


def test_ambiguous_outside_execution_sync_rejected():
    catalog = _catalog()
    catalog[-1] = dataclasses.replace(catalog[-1], family="build-handshake")
    with pytest.raises(ValueError):
        validate_s0_catalog(catalog, make_spec())


def test_interactive_track_rejected():
    catalog = _catalog()
    catalog[0] = dataclasses.replace(catalog[0], track="diagnosis-interactive")
    with pytest.raises(ValueError):
        validate_s0_catalog(catalog, make_spec())


def test_zero_ambiguous_rejected():
    catalog = _catalog()[:-2] + [
        scenario_variant(5, code="EI0002", root_type="slow_node",
                         family="execution-sync", asymmetric=True),
        scenario_variant(6, code="EI0002", root_type="slow_node",
                         family="execution-sync", asymmetric=True),
    ]
    with pytest.raises(ValueError):
        validate_s0_catalog(catalog, make_spec())


def test_duplicate_ids_rejected():
    catalog = _catalog()
    catalog[1] = dataclasses.replace(catalog[1], scenario_id=catalog[0].scenario_id)
    with pytest.raises(ValueError):
        validate_s0_catalog(catalog, make_spec())


def test_budget_passing_boundaries_15_and_20():
    catalog = _catalog()
    # Drop one gang instance: every family stays covered and all per-code /
    # asymmetry budgets keep their slack.
    fifteen = catalog[:4] + catalog[5:]
    assert len(fifteen) == 15
    validate_s0_catalog(fifteen, make_spec())
    twenty = catalog + [
        scenario_variant(8, code="EI0006", root_type="peer_process_exit",
                         family="build-handshake", asymmetric=True),
        scenario_variant(9, code="EI0006", root_type="peer_pod_unscheduled",
                         family="gang-partial-start", asymmetric=True),
        scenario_variant(4, code="EI0004", root_type="host_nic_misconfig",
                         family="ranktable-config"),
        scenario_variant(7, code="EI0002", root_type="slow_node",
                         family="execution-sync", asymmetric=True),
    ]
    assert len(twenty) == 20
    validate_s0_catalog(twenty, make_spec())
