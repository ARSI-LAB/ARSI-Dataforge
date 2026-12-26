"""Quantitative timeout-budget self-consistency (design §6.1 ForwardConsistency).

The checker replays the retained evidence timeline against the recorded
connect-timeout budget: a timeout report must not precede the budget expiry
measured from the reporting rank's recorded wait start. Scenarios without a
recorded budget or wait start stay explicitly not-applicable with a reason.
"""

from __future__ import annotations

import dataclasses

from data_designer.pipelines.faultsrc import consistency, counterfactual, quality
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios

from tests.faultsrc.fixtures import identifiable_scenario, make_spec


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


def _with_evidence(files):
    scenario = identifiable_scenario()
    base = "/data/evidence/{}/logs/".format(scenario.scenario_id)
    return dataclasses.replace(
        scenario, evidence_files={base + name: text for name, text in files.items()}
    )


def _timeout_check(record):
    return next(c for c in record["checks"] if c["check_id"] == "timeout_budget")


# --- per-event quantitative assertion ---


def test_timeout_report_after_budget_passes():
    scenario = _with_evidence({
        "entry-times.log": _init_line("2026-03-18-10:31:40.100.000", 0),
        "rank-0.plog": _error_line("2026-03-18-10:33:41.100.000", 3),
    })
    check = _timeout_check(consistency.run_scenario(scenario))
    assert check["passed"] is True
    assert check["detail"]["budget_s"] == 120
    assert check["detail"]["elapsed_ms"] == 121000.0


def test_timeout_report_before_budget_fails():
    scenario = _with_evidence({
        "entry-times.log": _init_line("2026-03-18-10:31:40.100.000", 0),
        "rank-0.plog": _error_line("2026-03-18-10:33:40.000.000", 3),
    })
    check = _timeout_check(consistency.run_scenario(scenario))
    assert check["passed"] is False
    assert check["detail"]["elapsed_ms"] == 119900.0


def test_timeout_report_exactly_at_budget_passes():
    scenario = _with_evidence({
        "entry-times.log": _init_line("2026-03-18-10:31:40.100.000", 0),
        "rank-0.plog": _error_line("2026-03-18-10:33:40.100.000", 3),
    })
    assert _timeout_check(consistency.run_scenario(scenario))["passed"] is True


def test_simple_entry_time_is_combined_with_the_error_date():
    scenario = _with_evidence({
        "entry-times.log": (
            "rank-0 11:56:37\n"
            "rank-1 11:56:37\n"
            "rank-2 11:56:37\n"
            "rank-3 11:58:52\n"
        ),
        "process_log/debug/plog/plog-17065_1763647268.log": _error_line(
            "2025-11-20-11:58:37.000.000", 0
        ),
    })
    check = _timeout_check(consistency.run_scenario(scenario))
    assert check["passed"] is True
    assert check["detail"]["elapsed_ms"] == 120000.0


def test_simple_entry_time_rolls_back_a_day_when_later_than_error():
    scenario = _with_evidence({
        "entry-times.log": "rank-0 23:50:00\n",
        "process_log/debug/plog/plog-17000_1763647268.log": _error_line(
            "2025-11-20-00:01:00.000.000", 0
        ),
    })
    check = _timeout_check(consistency.run_scenario(scenario))
    assert check["passed"] is True
    assert check["detail"]["elapsed_ms"] == 660000.0


def test_duplicate_not_applicable_reasons_are_deduplicated():
    scenario = _with_evidence({
        "process_log/debug/plog/plog-17100_1763647268.log": (
            _error_line("2026-03-18-10:33:52.113.403", 1)
            + _error_line("2026-03-18-10:33:52.201.110", 2)
            + _error_line("2026-03-18-10:33:52.305.220", 3)
        ),
    })
    record = consistency.run_scenario(scenario)
    assert len(record["not_applicable"]) == 1
    assert "wait start" in record["not_applicable"][0]["reason"]


def test_sub_millisecond_precision_is_preserved():
    scenario = _with_evidence({
        "entry-times.log": _init_line("2026-03-18-10:31:40.100.500", 0),
        "rank-0.plog": _error_line("2026-03-18-10:33:40.100.400", 3),
    })
    check = _timeout_check(consistency.run_scenario(scenario))
    assert check["passed"] is False
    assert check["detail"]["elapsed_ms"] == 119999.9


# --- explicit not-applicable with reason ---


def test_missing_wait_start_is_not_applicable():
    scenario = _with_evidence({
        "rank-0.plog": _error_line("2026-03-18-10:33:52.113.403", 3),
    })
    record = consistency.run_scenario(scenario)
    assert record["checks"] == []
    assert len(record["not_applicable"]) == 1
    assert "wait start" in record["not_applicable"][0]["reason"]


def test_no_timeout_event_is_not_applicable():
    record = consistency.run_scenario(identifiable_scenario())
    assert record["checks"] == []
    assert record["not_applicable"]


def test_init_of_another_rank_does_not_start_the_wait():
    scenario = _with_evidence({
        "entry-times.log": _init_line("2026-03-18-10:31:40.100.000", 2),
        "rank-0.plog": _error_line("2026-03-18-10:33:41.100.000", 3),
    })
    record = consistency.run_scenario(scenario)
    assert record["checks"] == []
    assert record["not_applicable"]


# --- budget agreement between inline text and config ---


def test_budget_disagreement_fails():
    scenario = _with_evidence({
        "entry-times.log": _init_line("2026-03-18-10:31:40.100.000", 0),
        "rank-0.plog": _error_line("2026-03-18-10:33:41.100.000", 3),
        "env.dump": "HCCL_CONNECT_TIMEOUT=60\n",
    })
    record = consistency.run_scenario(scenario)
    agreement = next(
        c for c in record["checks"] if c["check_id"] == "budget_agreement"
    )
    assert agreement["passed"] is False


def test_budget_agreement_passes_when_sources_match():
    scenario = _with_evidence({
        "entry-times.log": _init_line("2026-03-18-10:31:40.100.000", 0),
        "rank-0.plog": _error_line("2026-03-18-10:33:41.100.000", 3),
        "env.dump": "HCCL_CONNECT_TIMEOUT=120\n",
    })
    record = consistency.run_scenario(scenario)
    agreement = next(
        c for c in record["checks"] if c["check_id"] == "budget_agreement"
    )
    assert agreement["passed"] is True


# --- S0 catalog coverage ---


def test_s0_catalog_quantitative_checks_all_pass():
    report = consistency.run_catalog(build_scenarios())
    summary = report["summary"]
    assert summary["failed"] == 0
    assert summary["executed"] >= 3
    executed_ids = {
        record["scenario_id"]
        for record in report["records"]
        if record["checks"]
    }
    assert executed_ids == {
        "fault.hccl.ei0015.003",
        "fault.hccl.ei0015.004",
        "fault.hccl.ei0015.005",
    }
    for record in report["records"]:
        if not record["checks"]:
            assert record["not_applicable"], record["scenario_id"]


# --- full catalog coverage boundary (M8 premise correction) ---


def test_full_catalog_timeout_coverage_boundary():
    """Pin the ForwardConsistency coverage boundary over the full catalog (M8).

    The S1 scenarios are platform-side timeouts (clusterd / device-plugin /
    relation / callback), a different evidence class from the HCCL
    connect-timeout plog this checker replays, so they stay honestly
    not-applicable. Only the three S0 EI0015 connect-timeout scenarios execute
    (4 checks). This guards against future forced or fabricated coverage.
    """
    from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
        all_s1_scenarios,
    )
    from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
        all_s2_scenarios,
    )

    scenarios = (
        tuple(build_scenarios()) + all_s1_scenarios() + all_s2_scenarios()
    )
    report = consistency.run_catalog(scenarios)
    summary = report["summary"]
    # Pin the catalog size so a silently dropped scenario cannot pass the guard.
    assert summary["scenarios"] == 94
    assert len(report["records"]) == 94
    assert summary["executed"] == 4
    assert summary["passed"] == 4
    assert summary["failed"] == 0
    executed = {
        rec['scenario_id']: sorted((c['check_id'] for c in rec['checks']))
        for rec in report['records']
        if rec['checks']
    }
    assert executed == {
        "fault.hccl.ei0015.003": ["timeout_budget"],
        "fault.hccl.ei0015.004": ["budget_agreement", "timeout_budget"],
        "fault.hccl.ei0015.005": ["timeout_budget"],
    }
    by_id = {rec["scenario_id"]: rec for rec in report["records"]}

    # Every scenario that does not execute must carry an explicit reasoned
    # not-applicable entry (no silent skips).
    for rec in report["records"]:
        if not rec["checks"]:
            assert rec["not_applicable"], rec["scenario_id"]

    # Representative S1 platform-timeout scenarios record no HCCL report line,
    # inline budget, or communicator-init wait start, so they must remain
    # not-applicable with the connect-timeout reason.
    connect_timeout_reason = (
        "no connect-timeout report with an inline budget is "
        "recorded in the evidence"
    )
    for sid in (
        "fault.mindcluster.uce1801.004",
        "fault.mindcluster.ld8603.002",
        "fault.mindcluster.taskdflow.002",
        "fault.mindie.flow.002",
        "fault.mindcluster.hccl860b.001",
    ):
        rec = by_id[sid]
        assert rec["checks"] == [], sid
        assert any(
            na["check_id"] == "timeout_budget"
            and na["reason"] == connect_timeout_reason
            for na in rec["not_applicable"]
        ), sid


# --- quality gate wiring (§6.1, fail-closed) ---


def _report(tmp_path, **kwargs):
    from data_designer.pipelines.faultsrc import api

    scenario = identifiable_scenario()
    scenarios = [scenario]
    frozen = api.build_package(
        scenarios, make_spec(), ref_id="faultsrc-consistency-test"
    )
    return quality.build_quality_report(
        scenarios,
        make_spec(),
        frozen,
        None,
        counterfactual_report=counterfactual.run_catalog(scenarios),
        determinism={"builds": 2, "identical": True, "asset_sha256": frozen.asset_sha256},
        **kwargs,
    )


def test_gate_combines_structural_and_quantitative_counts(tmp_path):
    report = consistency.run_catalog([identifiable_scenario()])
    summary = report["summary"]
    public = _report(
        tmp_path, consistency_report=report
    )["public"]
    gate = next(g for g in public["gates"] if g["gate"] == "ForwardConsistency")
    n = 1  # _report builds a single fixture scenario
    assert gate["passed"] == n + summary["passed"]
    assert gate["failed"] == summary["failed"]
    assert gate["not_applicable"] == summary["not_applicable"]
    assert gate["input_total"] == n + summary["executed"] + summary["not_applicable"]


def test_missing_consistency_report_stays_fail_closed(tmp_path):
    public = _report(tmp_path)["public"]
    gate = next(g for g in public["gates"] if g["gate"] == "ForwardConsistency")
    assert gate["skipped_or_unexecuted"] >= 1
    assert gate["pass_rate"] < 1.0
