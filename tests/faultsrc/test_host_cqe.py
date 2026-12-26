"""S1 ninth batch: Host CQE relation and timeout lifecycle."""

from __future__ import annotations

import json
from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

import pytest

from data_designer.pipelines.faultsrc import counterfactual, fd_layout
from data_designer.pipelines.faultsrc.error_sites import grade_for_anchor_kinds
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_VOCAB,
    S1B8_ENVIRONMENTAL_ROOT_TYPES,
    S1B8_FAMILIES,
    S1B8_REPOS,
    S1B8_VERIFIED_CREDENTIALS,
    S1B8_VOCAB,
    S1B9_ENVIRONMENTAL_ROOT_TYPES,
    S1B9_ERROR_ANCHORS,
    S1B9_FAMILIES,
    S1B9_NEW_ROOT_TYPES,
    S1B9_REPOS,
    S1B9_ROOT_CAUSE_ANCHORS,
    S1B9_STRATEGIES,
    S1B9_VERIFIED_CREDENTIALS,
    S1B9_VOCAB,
    make_s1b9_spec,
)
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import validate_s1_batch
from data_designer.pipelines.faultsrc.scenarios.host_cqe import host_cqe_scenarios
from data_designer.pipelines.faultsrc.validators import validate_scenario

HOST_CQE = "4C1F8608"
LINK_DOWN = "81078603"
NEW_ROOT_TYPES = (
    "host_cqe_a3_timeout_trigger_separate",
    "host_cqe_relation_separate",
    "host_cqe_relation_window_expired",
    "host_cqe_standalone_not_handled",
)
MIND_CLUSTER_COMMIT = "97641a5566914158b9c0eb227c05a223d275e68d"
DRIVER_COMMIT = "09d70945ef36111740eb1244083e8bc7c8462998"
MIND_CLUSTER = pinned_repo("mind-cluster")
DRIVER = pinned_repo("driver")


def _scenario(root_type: str):
    matches = [
        scenario
        for scenario in host_cqe_scenarios()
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


def test_s1b9_vocab_extends_s1b8_with_four_host_cqe_roots():
    assert set(S1B9_VOCAB["root_cause_types"]) == (
        set(S1B8_VOCAB["root_cause_types"]) | set(NEW_ROOT_TYPES)
    )
    assert len(S1B9_VOCAB["root_cause_types"]) == 71
    assert S1B9_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1B9_VOCAB["locations"] == S0_VOCAB["locations"]
    assert S1B9_ENVIRONMENTAL_ROOT_TYPES == S1B8_ENVIRONMENTAL_ROOT_TYPES


def test_s1b9_reuses_frozen_family_repo_and_credential_surface():
    assert S1B9_FAMILIES == S1B8_FAMILIES
    assert S1B9_REPOS == S1B8_REPOS
    assert S1B9_VERIFIED_CREDENTIALS == S1B8_VERIFIED_CREDENTIALS
    assert "fault-recovery" in S1B9_FAMILIES
    assert len(make_s1b9_spec().pins) == 13


def test_s1b9_entry_code_has_clusterd_and_driver_source_anchors():
    anchors = S1B9_ERROR_ANCHORS[HOST_CQE]
    kinds = [anchor.validate().kind for anchor in anchors]
    assert "source_anchor" in kinds
    assert "doc_anchor" in kinds
    assert grade_for_anchor_kinds(kinds) == "source-anchored"
    source = [anchor for anchor in anchors if anchor.kind == "source_anchor"]
    assert {(anchor.repo, anchor.line) for anchor in source} == {
        ("cann/driver", 165),
        ("clusterd", 74),
    }


def test_s1b9_root_anchors_cover_four_roots_and_resolve():
    assert set(NEW_ROOT_TYPES) <= set(S1B9_ROOT_CAUSE_ANCHORS)
    for root_type in NEW_ROOT_TYPES:
        anchor = S1B9_ROOT_CAUSE_ANCHORS[root_type]
        anchor.validate()
        assert anchor.kind == "source_anchor", root_type
        assert anchor.line is not None and anchor.line > 0, root_type

    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    for root_type, anchor in S1B9_ROOT_CAUSE_ANCHORS.items():
        if root_type not in NEW_ROOT_TYPES:
            continue
        if anchor.repo == "clusterd":
            root = MIND_CLUSTER
        elif anchor.repo == "cann/driver":
            root = DRIVER
        elif anchor.repo == "ascend-device-plugin":
            root = MIND_CLUSTER
        else:
            raise AssertionError(f"unexpected anchor repo {anchor.repo!r}")
        if not root.is_dir():
            pytest.skip(f"pinned {anchor.repo} clone not available")
        resolve_source_anchor(anchor, root)


def test_s1b9_scenarios_validate_against_s1b9_spec():
    scenarios = host_cqe_scenarios()
    assert len(scenarios) == 4
    for scenario in scenarios:
        assert scenario.family == "fault-recovery"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        assert scenario.symptom["entry_codes"] == [HOST_CQE]
        validate_scenario(scenario, make_s1b9_spec())


def test_s1b9_batch_budget_single_entry_code():
    scenarios = host_cqe_scenarios()
    validate_s1_batch(scenarios, make_s1b9_spec())
    roots = {
        root
        for scenario in scenarios
        for root in scenario.root_cause.types
    }
    assert roots == set(NEW_ROOT_TYPES)
    assert {scenario.difficulty for scenario in scenarios} >= {"L1", "L2", "L3"}


def test_normal_host_cqe_enters_trigger_fault_and_separates():
    scenario = _scenario("host_cqe_relation_separate")
    device = _file(scenario, "host-cqe-device-cm.yaml")
    relation = _file(scenario, "relation-result.txt")
    assert f"FaultCode: {HOST_CQE}" in device
    assert "FaultLevel: NotHandleFault" in device
    assert "CardUnHealthy: []" in device
    assert f"FaultCode: {LINK_DOWN}" in device
    assert "IsA3Job: false" in relation
    assert f"TriggerFault: [{HOST_CQE}]" in relation
    assert "TMOutTriggerFault: []" in relation
    assert f"relation match: {HOST_CQE} -> [{LINK_DOWN}]" in relation
    assert "DeviceStatus: UnHealthy" in relation
    assert "ExecutedStrategy: Separate" in relation
    policy = json.loads(_file(scenario, "relation-fault-customization.json"))
    assert policy == {
        "TriggerFault": HOST_CQE,
        "RelationFaults": [LINK_DOWN],
        "FaultStrategy": "Separate",
    }
    root_anchor = scenario.chain.steps[0].evidence
    assert root_anchor.line == 42
    assert root_anchor.expected_text == '"FaultStrategy": "Separate"'


def test_a3_host_cqe_waits_in_timeout_trigger_until_relation_times_out():
    scenario = _scenario("host_cqe_a3_timeout_trigger_separate")
    device = _file(scenario, "host-cqe-device-cm.yaml")
    relation = _file(scenario, "relation-result.txt")
    timing = _file(scenario, "host-cqe-timing.json")
    assert f"FaultCode: {HOST_CQE}" in device
    assert f"FaultCode: {LINK_DOWN}" in device
    assert "IsA3Job: true" in relation
    assert "TriggerFault: []" in relation
    assert f"TMOutTriggerFault: [{HOST_CQE}]" in relation
    assert "timeout trigger holds host CQE for delayed matching" in relation
    parsed = json.loads(timing)
    assert parsed == {
        "dealMaxTimeSeconds": 300,
        "elapsedSeconds": 45,
        "withinDealMaxTime": True,
    }
    assert "meet <4C1F8608> when time out exec" in relation
    assert "ExecutedStrategy: Separate" in relation


def test_a3_host_cqe_outside_relation_window_does_not_separate():
    scenario = _scenario("host_cqe_relation_window_expired")
    relation = _file(scenario, "relation-result.txt")
    timing = _file(scenario, "host-cqe-timing.json")
    parsed = json.loads(timing)
    assert parsed == {
        "dealMaxTimeSeconds": 300,
        "elapsedSeconds": 375,
        "withinDealMaxTime": False,
    }
    assert "IsA3Job: true" in relation
    assert f"TMOutTriggerFault: [{HOST_CQE}]" in relation
    assert "timed-out host CQE dropped outside relation window" in relation
    assert "ExecutedStrategy: Separate" not in relation
    assert "NodeStrategy: Unchanged" in relation


def test_standalone_host_cqe_keeps_not_handle_default():
    scenario = _scenario("host_cqe_standalone_not_handled")
    device = _file(scenario, "host-cqe-device-cm.yaml")
    relation = _file(scenario, "relation-result.txt")
    default = _file(scenario, "device-plugin-fault-defaults.json")
    assert f"FaultCode: {HOST_CQE}" in device
    assert "FaultLevel: NotHandleFault" in device
    assert LINK_DOWN not in device
    assert f"TriggerFault: [{HOST_CQE}]" in relation
    assert "RelationFaults: []" in relation
    assert "relation match: none" in relation
    assert "ExecutedStrategy: NotHandleFault" in relation
    assert HOST_CQE in json.loads(default)["NotHandleFaultCodes"]


def test_s1b9_strategy_documents_observable_ruling_out_facts():
    text = S1B9_STRATEGIES["fault-recovery"]
    assert HOST_CQE in text
    assert LINK_DOWN in text
    assert "IsA3Job" in text
    assert "TMOutTriggerFault" in text
    assert "DealMaxTime" in text
    assert "NotHandleFault" in text
    assert "insufficient_evidence" in text
    for scenario in host_cqe_scenarios():
        assert scenario.scenario_id not in text


def test_s1b9_counterfactual_fixtures_all_pass():
    report = counterfactual.run_catalog(host_cqe_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_pinned_host_cqe_config_and_defaults_match_batch_semantics():
    if not MIND_CLUSTER.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    relation = json.loads(
        (
            MIND_CLUSTER
            / "component/clusterd/build/relationFaultCustomization.json"
        ).read_text(encoding="utf-8")
    )
    assert {
        (entry["TriggerFault"], tuple(entry["RelationFaults"]), entry["FaultStrategy"])
        for entry in relation
        if entry["TriggerFault"] == HOST_CQE
    } == {(HOST_CQE, (LINK_DOWN,), "Separate")}
    defaults = json.loads(
        (
            MIND_CLUSTER
            / "component/ascend-device-plugin/build/faultCode.json"
        ).read_text(encoding="utf-8")
    )
    assert HOST_CQE in defaults["NotHandleFaultCodes"]


def test_pinned_relation_source_has_a3_cqe_timeout_branch():
    if not MIND_CLUSTER.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    source = (
        MIND_CLUSTER
        / "component/clusterd/pkg/application/faultmanager/jobprocess/relationfault/relation_fault_processor.go"
    ).read_text(encoding="utf-8")
    utils = (
        MIND_CLUSTER / "component/clusterd/pkg/domain/faultdomain/fault_utils.go"
    ).read_text(encoding="utf-8")
    assert (
        "if fJob.IsA3Job && faultdomain.IsCqeFault(faultInfo.FaultCode) {"
        in source
    )
    assert "fJob.TMOutTriggerFault = append(fJob.TMOutTriggerFault, *faultInfo)" in source
    assert (
        "tmOutTriggerFault.FaultTime-fault.FaultTime <= fault.DealMaxTime*constant.Kilo"
        in source
    )
    assert "constant.HostCqeFaultCode" in utils


def test_driver_event_table_enables_host_cqe_for_ascend_910b():
    if not DRIVER.is_dir():
        pytest.skip("pinned driver clone not available")
    events = (
        DRIVER / "scripts/package/driver/ascend910B/conf/dms_events_conf.lst"
    ).read_text(encoding="utf-8")
    assert f"0x{HOST_CQE} 1" in events
    assert "0x81078603 1" in events


def test_host_cqe_entry_anchor_is_clusterd_for_expert_review_cases():
    by_id = {scenario.scenario_id: scenario for scenario in host_cqe_scenarios()}

    expired = by_id["fault.mindcluster.hostcqe4c1f.003"]
    assert [step.evidence.line for step in expired.chain.steps] == [429, 74, 368]
    assert [step.timestamp_ms for step in expired.chain.steps] == [1000, 2000, 3000]
    assert all(
        step.component == "clusterd" and step.domain == "D6"
        for step in expired.chain.steps
    )

    for scenario_id, domain in (
        ("fault.mindcluster.hostcqe4c1f.002", "D3"),
        ("fault.mindcluster.hostcqe4c1f.004", "D3"),
    ):
        entry = next(
            step
            for step in by_id[scenario_id].chain.steps
            if step.node == "host_cqe_entry"
        )
        assert entry.component == "clusterd"
        assert entry.domain == domain
        assert entry.evidence.line == 74
        assert entry.evidence.file.endswith(
            "/clusterd/pkg/common/constant/constants.go"
        )
