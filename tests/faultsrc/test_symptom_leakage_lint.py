"""Deterministic symptom-leakage lint (design §3.6 expert-gate pre-check).

These tests lock the machine pre-check that runs inside ``validate_scenario``:
every published symptom summary must be free of root-cause mechanism phrases,
every catalog root-cause type must have a conscious phrase-coverage decision,
and an injected leak must fail closed before expert review.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import pytest

from data_designer.pipelines.faultsrc.leakage import (
    SYMPTOM_MECHANISM_PHRASES,
    symptom_leakage,
)
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.validators import validate_scenario


@lru_cache(maxsize=1)
def _recipe():
    return load_recipe("full")


@lru_cache(maxsize=1)
def _catalog():
    return tuple(_recipe().catalog_factory())


def test_full_catalog_symptom_summaries_are_leak_free():
    offenders = {
        sc.scenario_id: symptom_leakage(sc)
        for sc in _catalog()
        if symptom_leakage(sc)
    }
    assert offenders == {}


def test_every_catalog_root_type_has_phrase_coverage():
    used = {
        rc_type
        for sc in _catalog()
        for rc_type in sc.root_cause.types
    }
    missing = sorted(used - set(SYMPTOM_MECHANISM_PHRASES))
    assert missing == [], f"root-cause types without a phrase decision: {missing}"


def test_injected_mechanism_phrase_fails_validation():
    scenario = next(
        sc for sc in _catalog() if sc.scenario_id == "fault.mindcluster.opctl.201"
    )
    leaked = replace(
        scenario,
        symptom={
            **scenario.symptom,
            "summary": "ranktable jobinfo build failed on rank-3",
        },
    )
    assert symptom_leakage(leaked)
    with pytest.raises(ValueError, match="symptom summary leaks"):
        validate_scenario(leaked, _recipe().spec_factory())


def test_injected_verbatim_type_name_fails_validation():
    scenario = next(
        sc for sc in _catalog() if sc.scenario_id == "fault.mindcluster.opctl.201"
    )
    leaked = replace(
        scenario,
        symptom={
            **scenario.symptom,
            "summary": "the root cause is ranktable_jobinfo_build_failed",
        },
    )
    hits = symptom_leakage(leaked)
    assert any("verbatim type name" in hit for hit in hits)
    with pytest.raises(ValueError, match="symptom summary leaks"):
        validate_scenario(leaked, _recipe().spec_factory())


def test_observable_error_codes_are_not_flagged():
    scenario = next(
        sc for sc in _catalog() if sc.scenario_id == "fault.ic.ei0016.001"
    )
    assert "EI0001" in scenario.symptom["summary"]
    assert symptom_leakage(scenario) == ()


@pytest.mark.parametrize(
    ("root_type", "phrase", "leaked_summary"),
    [
        (
            "plat_confirm_stale",
            "stale confirm",
            "the platform reported a stale confirm annotation",
        ),
        (
            "plat_result_fault_timeout",
            "result timeout",
            "the platform reported a result timeout",
        ),
        (
            "plat_retry_strategy_mismatch",
            "retry strategy",
            "the platform applied a different retry strategy",
        ),
    ],
)
def test_platform_word_is_not_a_mechanism_leak(
    root_type: str, phrase: str, leaked_summary: str
):
    scenario = next(sc for sc in _catalog() if root_type in sc.root_cause.types)
    safe = replace(
        scenario,
        symptom={
            **scenario.symptom,
            "summary": "the platform reports a delayed execution failure",
        },
    )

    assert "platform" in safe.symptom["summary"]
    assert symptom_leakage(safe) == ()
    validate_scenario(safe, _recipe().spec_factory())

    leaked = replace(
        safe,
        symptom={**safe.symptom, "summary": leaked_summary},
    )
    assert f"{root_type}: {phrase!r}" in symptom_leakage(leaked)
