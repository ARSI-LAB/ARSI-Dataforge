"""Per-rank clock skew model and manifest clock declaration (design §2.1/§2.2).

S1 infrastructure: Clock gains a per_rank_skew mode; the ForwardConsistency
replay normalizes rank-local evidence timestamps by the declared skew; the
identifier-perturbation operator remaps skew-table keys; the package audit
manifest carries a structured clock declaration. S0 scenarios stay
single_reference, so shipped S0 semantics are unchanged.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.envsynth.domains import faultsrc_profile
from data_designer.pipelines.faultsrc import api, consistency
from data_designer.pipelines.faultsrc.chain import Clock
from data_designer.pipelines.faultsrc.variants import perturb_identifiers

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
)


_SKEW_TABLE = (("rank-0", 150), ("rank-1", -100), ("rank-2", 200), ("rank-3", -250))


def _error_line(ts, rank, budget=120):
    return (
        "[ERROR] HCCL(17528,python3):{} [hccl_socket_manager.cc:821] "
        "[17528][Wait][LinkEstablish]"
        "wait socket establish timeout, role[1] rank[{}] timeout[{} s]\n"
    ).format(ts, rank, budget)


def _init_line(ts, rank):
    return (
        "[INFO] HCCL(17528,python3):{} [op_base.cc:1244] [17528]"
        "Entry-HcclCommInitRootInfoInner:ranks[4], rank[{}], rootinfo: "
        "host ip[192.168.1.10] port[60000] nicDeploy[1] "
        "identifier[192.168.1.10%eth0_60000_0_1763610996711234], deviceLogicId[0]\n"
    ).format(ts, rank)


def _scenario_with(files, clock):
    scenario = identifiable_scenario()
    base = "/data/evidence/{}/logs/".format(scenario.scenario_id)
    return dataclasses.replace(
        scenario,
        chain=dataclasses.replace(scenario.chain, clock=clock),
        evidence_files={base + name: text for name, text in files.items()},
    )


def _timeout_check(record):
    return next(c for c in record["checks"] if c["check_id"] == "timeout_budget")


def _with_clock(scenario, clock):
    return dataclasses.replace(
        scenario, chain=dataclasses.replace(scenario.chain, clock=clock)
    )


# --- clock model validation ---


def test_per_rank_skew_clock_validates_and_exposes_map():
    clock = Clock(mode="per_rank_skew", skew_by_rank=_SKEW_TABLE)
    assert clock.validate() is clock
    assert clock.skew_ms_by_rank == {
        "rank-0": 150, "rank-1": -100, "rank-2": 200, "rank-3": -250,
    }


def test_single_reference_rejects_rank_skew_table():
    with pytest.raises(ValueError):
        Clock(skew_by_rank=(("rank-0", 1),)).validate()


@pytest.mark.parametrize("kwargs", [
    {"mode": "per_rank_skew"},
    {"mode": "per_rank_skew", "skew_by_rank": (("rank-0", 1), ("rank-0", 2))},
    {"mode": "per_rank_skew", "skew_by_rank": (("rank-0", True),)},
    {"mode": "per_rank_skew", "skew_by_rank": (("rank-0", 1.5),)},
    {"mode": "per_rank_skew", "skew_by_rank": (("", 1),)},
    {"mode": "per_rank_skew", "skew_ms": 5, "skew_by_rank": _SKEW_TABLE},
    {"mode": "local_clocks"},
])
def test_invalid_clock_declarations_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Clock(**kwargs).validate()


def test_causal_chain_accepts_per_rank_skew_clock():
    scenario = _scenario_with({}, Clock(mode="per_rank_skew", skew_by_rank=_SKEW_TABLE))
    assert scenario.chain.validate() is scenario.chain


# --- skew-normalized timeout replay ---


@pytest.mark.parametrize("error_ts,expected_passed,expected_elapsed", [
    ("2026-03-18-10:33:41.100.000", True, 121000.0),
    ("2026-03-18-10:33:40.000.000", False, 119900.0),
])
def test_same_rank_timeout_check_is_skew_invariant(
    error_ts, expected_passed, expected_elapsed
):
    files = {
        "entry-times.log": _init_line("2026-03-18-10:31:40.100.000", 0),
        "rank-0.plog": _error_line(error_ts, 0),
    }
    plain = consistency.run_scenario(_scenario_with(files, Clock()))
    skewed = consistency.run_scenario(
        _scenario_with(files, Clock(mode="per_rank_skew", skew_by_rank=(("rank-0", 150),)))
    )
    for record in (plain, skewed):
        check = _timeout_check(record)
        assert check["passed"] is expected_passed
        assert check["detail"]["elapsed_ms"] == expected_elapsed


def test_undeclared_rank_skew_is_not_applicable():
    files = {
        "entry-times.log": _init_line("2026-03-18-10:31:40.100.000", 0),
        "rank-0.plog": _error_line("2026-03-18-10:33:41.100.000", 0),
    }
    record = consistency.run_scenario(
        _scenario_with(files, Clock(mode="per_rank_skew", skew_by_rank=(("rank-2", 200),)))
    )
    assert record["checks"] == []
    assert any(
        "clock skew for rank-0" in item["reason"]
        for item in record["not_applicable"]
    )


# --- perturbation remaps skew-table keys ---


def test_perturbation_remaps_rank_skew_keys_and_keeps_values():
    scenario = _scenario_with({}, Clock(mode="per_rank_skew", skew_by_rank=_SKEW_TABLE))
    twin = perturb_identifiers(scenario)
    assert twin.chain.clock.skew_ms_by_rank == {
        "rank-2": 150, "rank-3": -100, "rank-0": 200, "rank-1": -250,
    }
    assert perturb_identifiers(twin) == scenario


# --- structured clock declaration in domain and package manifest ---


def test_domain_declares_single_reference_clock():
    domain = faultsrc_profile.build_domain([identifiable_scenario()], make_spec())
    assert domain["clock"] == {
        "mode": "single_reference", "timezone": "UTC", "skew_ms": 0,
    }


def test_domain_declares_per_rank_skew_table():
    scenario = _with_clock(
        identifiable_scenario(), Clock(mode="per_rank_skew", skew_by_rank=_SKEW_TABLE)
    )
    domain = faultsrc_profile.build_domain([scenario], make_spec())
    assert domain["clock"] == {
        "mode": "per_rank_skew", "timezone": "UTC", "skew_ms": 0,
        "skew_by_rank": {"rank-0": 150, "rank-1": -100, "rank-2": 200, "rank-3": -250},
    }


def test_mixed_clock_models_are_rejected():
    skewed = _with_clock(
        identifiable_scenario(), Clock(mode="per_rank_skew", skew_by_rank=_SKEW_TABLE)
    )
    with pytest.raises(ValueError):
        faultsrc_profile.build_domain([identifiable_scenario(), skewed], make_spec())


def test_single_reference_tasks_may_declare_distinct_timezones():
    other = _with_clock(
        ambiguous_scenario(),
        Clock(mode="single_reference", timezone="UTC+08:00", skew_ms=0),
    )
    domain = faultsrc_profile.build_domain(
        [identifiable_scenario(), other], make_spec()
    )

    assert domain["clock"] == {
        "mode": "single_reference",
        "timezone": "per_scenario",
        "timezones": ["UTC", "UTC+08:00"],
        "skew_ms": 0,
    }


def test_package_audit_manifest_declares_clock():
    bundle = api.build_package(
        [identifiable_scenario(), ambiguous_scenario()],
        make_spec(),
        ref_id="clock-declaration-test",
    )
    manifest = json.loads(bundle.files["audit/manifest.json"])
    assert manifest["clock"] == {
        "mode": "single_reference", "timezone": "UTC", "skew_ms": 0,
    }
