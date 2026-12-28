"""S1 tenth batch: taskd recovery state-machine event flow."""

from __future__ import annotations

from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

import pytest

from data_designer.pipelines.faultsrc import counterfactual, fd_layout
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_VOCAB,
    S1B9_ENVIRONMENTAL_ROOT_TYPES,
    S1B9_FAMILIES,
    S1B9_REPOS,
    S1B9_VERIFIED_CREDENTIALS,
    S1B9_VOCAB,
    S1B10_ENVIRONMENTAL_ROOT_TYPES,
    S1B10_ERROR_ANCHORS,
    S1B10_FAMILIES,
    S1B10_NEW_ROOT_TYPES,
    S1B10_REPOS,
    S1B10_ROOT_CAUSE_ANCHORS,
    S1B10_STRATEGIES,
    S1B10_VERIFIED_CREDENTIALS,
    S1B10_VOCAB,
    make_s1b10_spec,
)
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import validate_s1_batch
from data_designer.pipelines.faultsrc.scenarios.taskd_recovery import (
    taskd_recovery_scenarios,
)
from data_designer.pipelines.faultsrc.validators import validate_scenario

EVENT_SIGNATURE = "taskd.recovery.flow"
MIND_CLUSTER = pinned_repo("mind-cluster")
EXPECTED_IDS = (
    "fault.mindcluster.taskdflow.001",
    "fault.mindcluster.taskdflow.002",
    "fault.mindcluster.taskdflow.003",
    "fault.mindcluster.taskdflow.004",
    "fault.mindcluster.taskdflow.005",
    "fault.mindcluster.taskdflow.006",
)
EXPECTED_ROOT_TYPES = (
    "taskd_action_dispatch_failed",
    "taskd_ha_switch_timeout",
    "taskd_kill_master_terminal",
    "taskd_process_recover_disabled",
    "taskd_register_retry_exhausted",
    "taskd_worker_terminal_state_routing",
)
EXPECTED_ROUTES = {
    "taskd_process_recover_disabled": {
        "difficulty": "L1",
        "terminal_state": "recovery_not_armed",
        "owner_transition": {
            "from": "taskd",
            "to": "pod-scheduler",
            "decision": "init_status_403",
        },
    },
    "taskd_ha_switch_timeout": {
        "difficulty": "L2",
        "terminal_state": "controller_destroyed",
        "owner_transition": {
            "from": "taskd",
            "to": "pod-scheduler",
            "decision": "readiness_timeout",
        },
    },
    "taskd_register_retry_exhausted": {
        "difficulty": "L3",
        "terminal_state": "ownership_indeterminate",
        "owner_transition": {
            "from": "taskd-init",
            "to": "taskd-subscribe",
            "decision": "retry_exhausted_continue_subscribe",
        },
    },
    "taskd_action_dispatch_failed": {
        "difficulty": "L2",
        "terminal_state": "listener_continues",
        "owner_transition": {
            "from": "taskd-master-agent",
            "to": "taskd-master-agent",
            "decision": "action_error_logged_and_swallowed",
        },
    },
    "taskd_kill_master_terminal": {
        "difficulty": "L3",
        "terminal_state": "master_exit_1",
        "owner_transition": {
            "from": "taskd-master-agent",
            "to": "pod-scheduler",
            "decision": "kill_master_signal",
        },
    },
    "taskd_worker_terminal_state_routing": {
        "difficulty": "L2",
        "terminal_state": "terminal_routes_disambiguated",
        "owner_transition": {
            "from": "framework-agent",
            "to": "taskd-monitor",
            "decision": "failed_unhealthy_reported_not_terminal",
        },
    },
}


def _scenario(root_type: str):
    matches = [
        scenario
        for scenario in taskd_recovery_scenarios()
        if root_type in scenario.root_cause.types
    ]
    assert len(matches) == 1
    return matches[0]


def _file(scenario, basename: str) -> str:
    return next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith(
            "/" + fd_layout.fd_relative_path(scenario.scenario_id, basename)
        )
    )


def test_s1b10_vocab_extends_s1b9_with_six_taskd_roots():
    assert set(S1B10_VOCAB["root_cause_types"]) == (
        set(S1B9_VOCAB["root_cause_types"]) | set(EXPECTED_ROOT_TYPES)
    )
    assert len(S1B10_VOCAB["root_cause_types"]) == 77
    assert S1B10_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1B10_VOCAB["locations"] == S0_VOCAB["locations"]
    assert S1B10_NEW_ROOT_TYPES == EXPECTED_ROOT_TYPES


def test_s1b10_reuses_frozen_family_repo_and_credential_surface():
    assert S1B10_FAMILIES == S1B9_FAMILIES
    assert S1B10_ENVIRONMENTAL_ROOT_TYPES == S1B9_ENVIRONMENTAL_ROOT_TYPES
    assert S1B10_REPOS == S1B9_REPOS
    assert S1B10_VERIFIED_CREDENTIALS == S1B9_VERIFIED_CREDENTIALS
    assert "fault-recovery" in S1B10_FAMILIES
    assert len(make_s1b10_spec().pins) == 13


def test_s1b10_event_signature_has_resolvable_taskd_source_anchors():
    anchors = S1B10_ERROR_ANCHORS[EVENT_SIGNATURE]
    assert len(anchors) == 6
    assert {anchor.kind for anchor in anchors} == {"source_anchor"}
    assert {anchor.repo for anchor in anchors} == {"taskd"}

    if not MIND_CLUSTER.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    for anchor in anchors:
        resolve_source_anchor(anchor, MIND_CLUSTER)


def test_s1b10_root_anchors_cover_six_roots_and_resolve():
    assert set(S1B10_ROOT_CAUSE_ANCHORS) == set(EXPECTED_ROOT_TYPES)

    if not MIND_CLUSTER.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    for root_type, anchor in S1B10_ROOT_CAUSE_ANCHORS.items():
        assert anchor.kind == "source_anchor", root_type
        assert anchor.repo == "taskd", root_type
        resolve_source_anchor(anchor, MIND_CLUSTER)


def test_s1b10_anchors_point_at_the_frozen_decision_branches():
    if not MIND_CLUSTER.is_dir():
        pytest.skip("pinned mind-cluster clone not available")

    worker_anchor = S1B10_ROOT_CAUSE_ANCHORS["taskd_worker_terminal_state_routing"]
    assert worker_anchor.line == 74
    resolve_source_anchor(worker_anchor, MIND_CLUSTER)

    expected = {
        "taskd_process_recover_disabled": "if status.code == 403:",
        "taskd_ha_switch_timeout": "if time_used > constants.HIGH_AVAILABILITY_SWITCH_CHECK_TIMEOUT:",
        "taskd_register_retry_exhausted": "if register_retry_times >= constants.GRPC_REGISTER_RETRY_TIME_LIMIT:",
        "taskd_action_dispatch_failed": "raise Exception(f\"action {action} unregistered\")",
        "taskd_kill_master_terminal": 'if signal.signalType == "killMaster":',
        "taskd_worker_terminal_state_routing": (
            "elif state in {WorkerState.UNHEALTHY, WorkerState.FAILED}:"
        ),
    }
    for root_type, source_text in expected.items():
        anchor = S1B10_ROOT_CAUSE_ANCHORS[root_type]
        lines = (MIND_CLUSTER / anchor.file).read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        line_number = anchor.line
        if root_type == "taskd_worker_terminal_state_routing":
            # Line 74 is the report statement inside the FAILED/UNHEALTHY guard.
            assert "self.report_fault_rank(run_result)" in lines[anchor.line - 1], (
                root_type,
                anchor.file,
                anchor.line,
                lines[anchor.line - 1],
            )
            line_number -= 1
        line = lines[line_number - 1]
        assert source_text in line, (root_type, anchor.file, line_number, line)


def test_s1b10_scenarios_validate_as_one_event_signature_batch():
    scenarios = taskd_recovery_scenarios()
    assert tuple(scenario.scenario_id for scenario in scenarios) == EXPECTED_IDS
    assert {
        root for scenario in scenarios for root in scenario.root_cause.types
    } == set(EXPECTED_ROOT_TYPES)

    for scenario in scenarios:
        assert scenario.family == "fault-recovery"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        assert scenario.symptom["entry_codes"] == [EVENT_SIGNATURE]
        assert scenario.symptom["event_signature"] == EVENT_SIGNATURE
        counterpart_count = len(scenario.removal.retained_clues)
        assert counterpart_count >= 2
        assert len(
            {clue.id for clue in scenario.removal.retained_clues}
        ) == counterpart_count
        validate_scenario(scenario, make_s1b10_spec())

    validate_s1_batch(scenarios, make_s1b10_spec())
    assert {scenario.difficulty for scenario in scenarios} == {"L1", "L2", "L3"}

    first = next(
        scenario
        for scenario in scenarios
        if scenario.scenario_id == "fault.mindcluster.taskdflow.001"
    )
    first_clues = {clue.id: clue for clue in first.removal.retained_clues}
    assert set(first_clues) == {"ev.taskd.init_403", "ev.taskd.owner"}
    assert "controller is never initialized" in first_clues["ev.taskd.init_403"].expected
    assert "subscribe never starts" in first_clues["ev.taskd.init_403"].expected


@pytest.mark.parametrize("root_type", EXPECTED_ROOT_TYPES)
def test_s1b10_routes_distinguish_owner_and_terminal_decision(root_type):
    scenario = _scenario(root_type)
    expected = EXPECTED_ROUTES[root_type]
    assert scenario.difficulty == expected["difficulty"]
    assert scenario.symptom["terminal_state"] == expected["terminal_state"]
    assert scenario.symptom["owner_transition"] == expected["owner_transition"]
    assert scenario.symptom["key_decisions"]


def test_process_recover_disabled_returns_ownership_to_pod_scheduler():
    scenario = _scenario("taskd_process_recover_disabled")
    taskd = _file(scenario, "taskd.log")
    owner = _file(scenario, "owner-state.txt")
    assert "Init status.code=403" in taskd
    assert "recovery initialization did not arm" in taskd
    assert "ProcessRecoverEnable is off" not in taskd
    assert "controller_initialized=false" in taskd
    assert "subscribe_started=false" in taskd
    assert "owner=pod-scheduler" in owner


def test_ha_switch_timeout_destroys_controller_before_register():
    scenario = _scenario("taskd_ha_switch_timeout")
    taskd = _file(scenario, "taskd.log")
    switch = _file(scenario, "ha-switch.txt")
    assert (
        "recovery readiness wait elapsed 605s without satisfying the gate; "
        "destroy controller before register"
    ) in taskd
    assert "high_availability_switch switch is off" not in taskd
    assert "register started" not in taskd
    assert "elapsed_seconds=605" in switch
    assert "timeout_seconds=600" in switch


def test_register_retry_exhaustion_enters_subscribe_with_indeterminate_owner():
    scenario = _scenario("taskd_register_retry_exhausted")
    taskd = _file(scenario, "taskd.log")
    owner = _file(scenario, "owner-state.txt")
    assert "retry times: 1" in taskd
    assert "retry times: 2" in taskd
    assert "retry times: 3" in taskd
    assert "recover_manager.register failed, retried to the limit" in taskd
    assert "call start_subscribe" in taskd
    assert "owner=indeterminate" in owner


def test_action_dispatch_failure_is_logged_and_listener_continues():
    scenario = _scenario("taskd_action_dispatch_failed")
    taskd = _file(scenario, "taskd.log")
    registry = _file(scenario, "action-registry.json")
    assert "do action drain_rank" in taskd
    assert "action drain_rank unregistered" in taskd
    assert "do action drain_rank err" in taskd
    assert "next signal keep-alive" in taskd
    assert "listener=continuing" in taskd
    assert "drain_rank" not in registry


def test_kill_master_destroys_controller_and_master_exits_one():
    scenario = _scenario("taskd_kill_master_terminal")
    taskd = _file(scenario, "taskd-master.log")
    msrun = _file(scenario, "msrun-master.log")
    state = _file(scenario, "process-state.json")
    assert "signalType=killMaster" in taskd
    assert "destroy_controller" in taskd
    assert "kill_flag=True" in taskd
    assert "master agent receive killMaster signal" in msrun
    assert "kill_workers=all" in msrun
    assert '"exit_code":1' in state


def test_worker_terminal_routes_separate_success_fault_and_control_stop():
    scenario = _scenario("taskd_worker_terminal_state_routing")
    trace = _file(scenario, "worker-state.trace")
    mapping = _file(scenario, "state-routing.txt")
    assert "state=FAILED report_fault_rank rank-5 STATUS" in trace
    assert "state=UNHEALTHY no additional fault process" in trace
    assert "message=STOP worker_group.state=STOPPED" in trace
    assert "message=EXIT kill_workers exit(1)" in trace
    assert "state=SUCCEEDED" not in trace
    assert "SUCCEEDED=return_success" in mapping
    assert "FAILED,UNHEALTHY=report_and_continue" in mapping
    assert "STOPPED,EXIT=control_stop" in mapping


def test_s1b10_strategy_defines_event_flow_discriminators():
    text = S1B10_STRATEGIES["fault-recovery"]
    assert EVENT_SIGNATURE in text
    for field in (
        "Init",
        "recovery readiness",
        "register",
        "start_subscribe",
        "action",
        "killMaster",
        "SUCCEEDED",
        "UNHEALTHY",
        "STOPPED",
    ):
        assert field in text
    assert "insufficient_evidence" in text
    for scenario in taskd_recovery_scenarios():
        assert scenario.scenario_id not in text


def test_s1b10_counterfactual_fixtures_all_pass():
    report = counterfactual.run_catalog(taskd_recovery_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_taskdflow_003_removed_owner_record_matches_topology_node():
    scenario = next(
        scenario
        for scenario in taskd_recovery_scenarios()
        if scenario.scenario_id == "fault.mindcluster.taskdflow.003"
    )

    ledger = scenario.removal.removed_content["register-owner-record"]
    assert "rank-2" in ledger
    assert "node-b" in ledger
    assert "node-a" not in ledger
