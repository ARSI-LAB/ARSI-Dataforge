"""Difficulty registration and S0 L1-L3 coverage gate (design §3.7/§6.1)."""

from __future__ import annotations

import dataclasses

import pytest

from data_designer.pipelines.faultsrc.package import project_task
from data_designer.pipelines.faultsrc.scenarios.catalog import (
    catalog_report,
    validate_s0_catalog,
)
from data_designer.pipelines.faultsrc.validators import validate_scenario

from tests.faultsrc.fixtures import (
    identifiable_scenario,
    make_spec,
    s0_test_catalog,
)

def _catalog(l1_count: int = 4):
    """16 scenarios: ``l1_count`` L1, remaining identifiable L2, 2 ambiguous L3."""
    return s0_test_catalog(l1_count=l1_count)


def test_out_of_vocab_difficulty_rejected():
    scenario = dataclasses.replace(identifiable_scenario(), difficulty="L9")
    with pytest.raises(ValueError, match="difficulty"):
        validate_scenario(scenario, make_spec())


def test_difficulty_projected_into_task_metadata():
    task, _anchor = project_task(identifiable_scenario(), make_spec())
    assert task["metadata"]["difficulty"] == "L2"


def test_catalog_without_l1_rejected():
    with pytest.raises(ValueError, match="L1"):
        validate_s0_catalog(_catalog(l1_count=0), make_spec())


def test_catalog_report_groups_by_difficulty():
    catalog = _catalog(l1_count=4)
    validate_s0_catalog(catalog, make_spec())
    report = catalog_report(catalog)
    assert report["by_difficulty"] == {"L1": 4, "L2": 10, "L3": 2}
