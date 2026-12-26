"""S1 eighth batch: switch link-down TTL, relation and clear lifecycle."""

from __future__ import annotations

import json
from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

import pytest

from data_designer.pipelines.faultsrc import counterfactual, fd_layout
from data_designer.pipelines.faultsrc.error_sites import grade_for_anchor_kinds
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_VOCAB,
    S1B7_ENVIRONMENTAL_ROOT_TYPES,
    S1B7_FAMILIES,
    S1B7_REPOS,
    S1B7_VERIFIED_CREDENTIALS,
    S1B7_VOCAB,
    S1B8_ENVIRONMENTAL_ROOT_TYPES,
    S1B8_ERROR_ANCHORS,
    S1B8_FAMILIES,
    S1B8_REPOS,
    S1B8_ROOT_CAUSE_ANCHORS,
    S1B8_STRATEGIES,
    S1B8_VERIFIED_CREDENTIALS,
    S1B8_VOCAB,
    make_s1b8_spec,
)
from data_designer.pipelines.faultsrc.scenarios.catalog import validate_s1_catalog
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.aic_accompany import (
    aic_accompany_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import (
    inner_runtime_scenarios,
    validate_s1_batch,
)
from data_designer.pipelines.faultsrc.scenarios.device_link import (
    device_link_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.fault_recovery import (
    fault_recovery_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.hccl_retry import (
    hccl_retry_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.linkdown import linkdown_scenarios
from data_designer.pipelines.faultsrc.scenarios.switch_linkdown import (
    switch_linkdown_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.uce_retry import uce_retry_scenarios
from data_designer.pipelines.faultsrc.split import build_split_plan
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.batch_manifest_expectations import expected_s1_count_through
from tests.faultsrc.fixtures import assert_logical_split_isolation

ENTRY_CODE = "[0x08520003,na,L2,na]"
NEW_ROOT_TYPES = (
    "switch_link_ttl_expired",
    "switch_link_clear_on_hccl_report",
    "switch_link_relation_subhealth_8609",
    "switch_link_relation_separate_860b",
    "switch_link_timeout_default_subhealth",
)
MIND_CLUSTER_COMMIT = "97641a5566914158b9c0eb227c05a223d275e68d"
CLONE = pinned_repo("mind-cluster")
FROZEN_DIFFICULTY = {
    "fault.mindcluster.swld0852.001": "L2",
    "fault.mindcluster.swld0852.002": "L3",
    "fault.mindcluster.swld0852.003": "L1",
    "fault.mindcluster.swld0852.004": "L2",
    "fault.mindcluster.swld0852.005": "L3",
}


def _combined():
    return (
        list(build_scenarios())
        + list(inner_runtime_scenarios())
        + list(device_link_scenarios())
        + list(fault_recovery_scenarios())
        + list(uce_retry_scenarios())
        + list(hccl_retry_scenarios())
        + list(aic_accompany_scenarios())
        + list(linkdown_scenarios())
        + list(switch_linkdown_scenarios())
    )


def _scenario(root_type: str):
    matches = [
        scenario
        for scenario in switch_linkdown_scenarios()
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


def test_s1b8_vocab_extends_s1b7_with_five_new_root_types():
    assert set(S1B8_VOCAB["root_cause_types"]) == (
        set(S1B7_VOCAB["root_cause_types"]) | set(NEW_ROOT_TYPES)
    )
    assert len(S1B8_VOCAB["root_cause_types"]) == 67
    assert S1B8_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1B8_VOCAB["locations"] == S0_VOCAB["locations"]
    assert S1B8_ENVIRONMENTAL_ROOT_TYPES == S1B7_ENVIRONMENTAL_ROOT_TYPES


def test_s1b8_reuses_frozen_family_repo_and_credential_surface():
    assert S1B8_FAMILIES == S1B7_FAMILIES
    assert S1B8_REPOS == S1B7_REPOS
    assert S1B8_VERIFIED_CREDENTIALS == S1B7_VERIFIED_CREDENTIALS
    assert "fault-recovery" in S1B8_FAMILIES
    assert len(make_s1b8_spec().pins) == 13


def test_s1b8_entry_code_has_source_and_doc_anchors():
    anchors = S1B8_ERROR_ANCHORS[ENTRY_CODE]
    kinds = [anchor.validate().kind for anchor in anchors]
    assert "source_anchor" in kinds
    assert "doc_anchor" in kinds
    assert grade_for_anchor_kinds(kinds) == "source-anchored"
    source = [anchor for anchor in anchors if anchor.kind == "source_anchor"]
    assert all(anchor.repo == "clusterd" for anchor in source)
    assert any(anchor.line == 72 for anchor in source)


def test_s1b8_root_anchors_cover_five_new_types_all_source():
    assert set(NEW_ROOT_TYPES) <= set(S1B8_ROOT_CAUSE_ANCHORS)
    for root_type in NEW_ROOT_TYPES:
        anchor = S1B8_ROOT_CAUSE_ANCHORS[root_type]
        anchor.validate()
        assert anchor.kind == "source_anchor", root_type
        assert anchor.repo == "clusterd", root_type
        assert anchor.line > 0


def test_s1b8_scenarios_validate_against_s1b8_spec():
    scenarios = switch_linkdown_scenarios()
    assert len(scenarios) == 5
    for scenario in scenarios:
        assert scenario.family == "fault-recovery"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        assert scenario.symptom["entry_codes"] == [ENTRY_CODE]
        validate_scenario(scenario, make_s1b8_spec())


def test_s1b8_batch_budget_single_entry_code():
    scenarios = switch_linkdown_scenarios()
    validate_s1_batch(scenarios, make_s1b8_spec())
    by_code: dict[str, list] = {}
    for scenario in scenarios:
        for code in scenario.symptom["entry_codes"]:
            by_code.setdefault(code, []).append(scenario)
    assert {code: len(group) for code, group in by_code.items()} == {ENTRY_CODE: 5}
    roots = {
        root
        for scenario in scenarios
        for root in scenario.root_cause.types
    }
    assert roots == set(NEW_ROOT_TYPES)
    assert {scenario.difficulty for scenario in scenarios} >= {"L1", "L2", "L3"}


def test_s1b8_difficulty_matches_per_task_design_freeze():
    assert {
        scenario.scenario_id: scenario.difficulty
        for scenario in switch_linkdown_scenarios()
    } == FROZEN_DIFFICULTY


def test_combined_catalog_passes_s1_gate_through_b8():
    combined = _combined()
    assert len(combined) == len(build_scenarios()) + expected_s1_count_through("S1-B8")
    validate_s1_catalog(combined, make_s1b8_spec())


def test_s1b8_strategy_documents_source_verifiable_discriminators():
    text = S1B8_STRATEGIES["fault-recovery"]
    assert ENTRY_CODE in text
    assert "180" in text
    assert "300" in text
    assert "8C1F8609" in text
    assert "8C1F860B" in text
    assert "insufficient_evidence" in text
    for scenario in switch_linkdown_scenarios():
        assert scenario.scenario_id not in text
    for section in (
        "## Entry symptom",
        "## Evidence checks (ordered)",
        "## Ruling out competing causes",
        "## Submission",
    ):
        assert section in text


def test_s1b8_counterfactual_fixtures_all_pass():
    report = counterfactual.run_catalog(switch_linkdown_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1b8_anchors_resolve_against_pinned_clone():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    anchors = [
        anchor
        for group in S1B8_ERROR_ANCHORS.values()
        for anchor in group
        if anchor.kind == "source_anchor"
    ]
    anchors.extend(
        anchor
        for anchor in S1B8_ROOT_CAUSE_ANCHORS.values()
        if anchor.kind == "source_anchor"
    )
    for scenario in switch_linkdown_scenarios():
        anchors.extend(
            step.evidence
            for step in scenario.chain.steps
            if step.evidence.kind == "source_anchor"
        )
    for anchor in anchors:
        resolve_source_anchor(anchor, CLONE)


def test_clear_report_scenario_uses_cache_not_current_switch_relation():
    scenario = _scenario("switch_link_clear_on_hccl_report")
    current_switch = _file(scenario, "switch-fault-cm.yaml")
    current_device = _file(scenario, "device-fault-cm.yaml")
    cache = _file(scenario, "retry-cache.txt")
    report = _file(scenario, "recover-report-status.txt")
    assert ENTRY_CODE not in current_switch
    assert "8C1F860B" in current_device
    assert ENTRY_CODE in cache
    assert "previous cycle" in cache
    assert "FaultType: 2" in report
    assert "addRetryFault" in cache
    assert "early-return" in cache
    processed = _file(scenario, "relation-result.txt")
    assert "clearFault" in processed
    assert "no relation match" in processed


def test_switch_ttl_scenario_is_in_180_to_300_second_window():
    scenario = _scenario("switch_link_ttl_expired")
    cache = _file(scenario, "retry-cache.txt")
    result = _file(scenario, "relation-result.txt")
    assert "alarmAgeSeconds: 210" in cache
    assert "180" in cache
    assert "deleted" in result
    assert "not yet timed out" in result


def test_relation_scenarios_select_8609_subhealth_and_860b_separate():
    subhealth = _scenario("switch_link_relation_subhealth_8609")
    separate = _scenario("switch_link_relation_separate_860b")
    for scenario, trigger, strategy in (
        (subhealth, "8C1F8609", "SubHealth"),
        (separate, "8C1F860B", "Separate"),
    ):
        switch_cm = _file(scenario, "switch-fault-cm.yaml")
        device_cm = _file(scenario, "device-fault-cm.yaml")
        relation = _file(scenario, "relation-result.txt")
        assert ENTRY_CODE in switch_cm
        assert "NodeStatus: Healthy" in switch_cm
        assert trigger in device_cm
        assert "CardUnHealthy: []" in device_cm
        assert "ExecutedStrategy: " + strategy in relation


def test_timeout_scenario_has_no_relation_trigger_and_defaults_subhealth():
    scenario = _scenario("switch_link_timeout_default_subhealth")
    switch_cm = _file(scenario, "switch-fault-cm.yaml")
    device_cm = _file(scenario, "device-fault-cm.yaml")
    result = _file(scenario, "relation-result.txt")
    assert ENTRY_CODE in switch_cm
    assert "8C1F8609" not in device_cm
    assert "8C1F860B" not in device_cm
    assert "faultAgeSeconds: 330" in result
    assert "time out" in result
    assert "ExecutedStrategy: SubHealth" in result


def test_pinned_configs_match_switch_relation_and_timeout_facts():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    relation = json.loads(
        (
            CLONE
            / "component/clusterd/build/relationFaultCustomization.json"
        ).read_text(encoding="utf-8")
    )
    switch_relation = [
        entry
        for entry in relation
        if ENTRY_CODE in entry["RelationFaults"]
    ]
    assert {
        (entry["TriggerFault"], entry["FaultStrategy"])
        for entry in switch_relation
    } == {
        ("8C1F8609", "SubHealth"),
        ("8C1F860B", "Separate"),
    }
    durations = json.loads(
        (
            CLONE
            / "component/clusterd/build/faultDuration.json"
        ).read_text(encoding="utf-8")
    )
    switch_duration = next(
        entry for entry in durations if entry["FaultCode"] == ENTRY_CODE
    )
    assert switch_duration["FaultType"] == "faultSwitch"
    assert switch_duration["TimeOutInterval"] == 300


def test_switch_source_constants_match_batch_semantics():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    retry = (
        CLONE
        / "component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go"
    ).read_text(encoding="utf-8")
    relation = (
        CLONE
        / "component/clusterd/pkg/application/faultmanager/jobprocess/relationfault/relation_fault_processor.go"
    ).read_text(encoding="utf-8")
    constants = (
        CLONE / "component/clusterd/pkg/common/constant/constants.go"
    ).read_text(encoding="utf-8")
    assert 'SwitchLinkDownFaultCode = "[0x08520003,na,L2,na]"' in constants
    assert "const linkdownTimeout = 180" in retry
    assert "delete(processor.linkdownSwitchFault, nodeName)" in retry
    assert "preStopTime-fault.FaultTime >= fault.DealMaxTime*constant.Kilo" in relation
    assert "fJob.FaultStrategy.NodeLvList[fault.NodeName] = constant.SubHealthFaultStrategy" in relation
    assert "device.ExecutedStrategy = constant.SubHealthFaultStrategy" in relation
    assert "device.ExecutedStrategy = constant.SeparateFaultStrategy" in relation


def test_intermediate_combined_split_uses_degraded_quota_policy():
    combined = _combined()
    plan = build_split_plan(
        combined,
        holdout_families=("execution-sync",),
        strict_quotas=False,
    )
    assert plan["quota_policy"] == "degraded"
    assert plan["quota_audit"]["status"] == "degraded"
    old = build_split_plan(
        combined[:-5],
        holdout_families=("execution-sync",),
        strict_quotas=False,
    )
    all_ids = set(plan["search_train"]) | set(plan["validation"]) | set(plan["holdout"])
    assert all_ids == {scenario.scenario_id for scenario in combined}
    assert len(all_ids) == sum(
        len(plan[key]) for key in ("search_train", "validation", "holdout")
    )
    new_ids = {scenario.scenario_id for scenario in switch_linkdown_scenarios()}
    assert new_ids <= set(plan["search_train"]) | set(plan["validation"])
    assert old["quota_policy"] == "degraded"
    assert_logical_split_isolation(combined, plan)
