"""S0 Coverage gate: per-entry-code budgets and multi-rank asymmetry (§7.2).

Synthetic catalogs here are TEST-ONLY; the real authored catalog is audited
by test_hccl_catalog.py against the same gate.
"""

from __future__ import annotations

import dataclasses

import pytest

from data_designer.pipelines.faultsrc.scenarios.catalog import (
    catalog_report,
    validate_s0_catalog,
)

from tests.faultsrc.fixtures import make_spec, s0_test_catalog, scenario_variant


def _with_symptom(scenario, **updates):
    return dataclasses.replace(scenario, symptom={**scenario.symptom, **updates})


def _with_code(scenario, code):
    """Rewrite symptom entry codes and the chain's entry-step marker together."""
    steps = tuple(
        dataclasses.replace(step, entry_code=code) if step.entry_code else step
        for step in scenario.chain.steps
    )
    return dataclasses.replace(
        scenario,
        symptom={**scenario.symptom, "entry_codes": [code]},
        chain=dataclasses.replace(scenario.chain, steps=steps),
    )


def test_compliant_catalog_passes():
    validate_s0_catalog(s0_test_catalog(), make_spec())


def test_entry_code_with_two_scenarios_rejected():
    catalog = s0_test_catalog()
    dropped = next(
        i for i, s in enumerate(catalog) if s.symptom["entry_codes"] == ["EI0004"]
    )
    catalog.pop(dropped)
    with pytest.raises(ValueError, match="EI0004"):
        validate_s0_catalog(catalog, make_spec())


def test_entry_code_with_single_root_cause_rejected():
    catalog = s0_test_catalog()
    for i, scenario in enumerate(catalog):
        if scenario.symptom["entry_codes"] == ["EI0004"]:
            catalog[i] = scenario_variant(
                i + 1,
                code="EI0004",
                root_type="host_nic_misconfig",
                family="ranktable-config",
            )
    with pytest.raises(ValueError, match="EI0004"):
        validate_s0_catalog(catalog, make_spec())


def test_fewer_than_three_entry_codes_rejected():
    catalog = [
        _with_code(s, "EI0006")
        if s.symptom["entry_codes"] == ["EI0004"]
        else s
        for s in s0_test_catalog()
    ]
    with pytest.raises(ValueError, match="entry codes"):
        validate_s0_catalog(catalog, make_spec())


def test_more_than_five_entry_codes_rejected():
    catalog = s0_test_catalog()
    extra_codes = ("EI0001", "EI0015", "EI0003")
    gang = [i for i, s in enumerate(catalog) if s.family == "gang-partial-start"]
    for i, code in zip(gang, extra_codes):
        catalog[i] = _with_code(catalog[i], code)
    with pytest.raises(ValueError, match="entry codes"):
        validate_s0_catalog(catalog, make_spec())


def test_build_handshake_needs_two_asymmetric():
    catalog = [
        _with_symptom(s, multi_rank_asymmetric=False)
        if s.family == "build-handshake"
        else s
        for s in s0_test_catalog()
    ]
    with pytest.raises(ValueError, match="build-handshake"):
        validate_s0_catalog(catalog, make_spec())


def test_execution_sync_needs_two_asymmetric():
    catalog = [
        _with_symptom(s, multi_rank_asymmetric=False)
        if s.family == "execution-sync"
        else s
        for s in s0_test_catalog()
    ]
    with pytest.raises(ValueError, match="execution-sync"):
        validate_s0_catalog(catalog, make_spec())


def test_report_includes_entry_code_and_asymmetry_stats():
    report = catalog_report(s0_test_catalog())
    assert report["by_entry_code"] == {"EI0002": 4, "EI0004": 3, "EI0006": 7}
    assert report["root_causes_by_entry_code"] == {
        "EI0002": ["network_degradation", "slow_node"],
        "EI0004": ["host_nic_misconfig", "network_degradation"],
        "EI0006": ["host_nic_misconfig", "peer_pod_unscheduled", "peer_process_exit"],
    }
    assert report["asymmetric_by_family"]["build-handshake"] == 2
    assert report["asymmetric_by_family"]["execution-sync"] == 4
    assert report["asymmetric_ratio"] == pytest.approx(9 / 16)
