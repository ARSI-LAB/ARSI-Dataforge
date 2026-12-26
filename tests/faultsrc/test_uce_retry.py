"""S1 fourth batch: UCE retry demotion/failure on pinned mind-cluster clusterd.

Six scenarios over one verified clusterd entry code (80E01801 UCE fault,
UceFaultCode) and six new source-anchored root types covering the two faces of
process-retry failure. Retry demoted to normal-fault handling: retry strategy
missing, platform retry-strategy mismatch, mixed retry fault types. Retry path
taken then failed: platform result-fault timeout, platform merged a normal
fault, stale platform confirm-fault annotation. All source anchors must resolve
against the pinned mind-cluster clone; the combined S0+S1 catalog (43
scenarios) must pass the stage-aware budget gate and release entry.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import fd_layout, release
from data_designer.pipelines.faultsrc.error_sites import grade_for_anchor_kinds
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_REPOS,
    S0_VOCAB,
    S1B3_ENVIRONMENTAL_ROOT_TYPES,
    S1B3_FAMILIES,
    S1B3_REPOS,
    S1B3_VOCAB,
    S1B4_ENVIRONMENTAL_ROOT_TYPES,
    S1B4_ERROR_ANCHORS,
    S1B4_FAMILIES,
    S1B4_REPOS,
    S1B4_ROOT_CAUSE_ANCHORS,
    S1B4_STRATEGIES,
    S1B4_VERIFIED_CREDENTIALS,
    S1B4_VOCAB,
    make_s1b4_spec,
)
from data_designer.pipelines.faultsrc.scenarios.catalog import validate_s1_catalog
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import (
    inner_runtime_scenarios,
    validate_s1_batch,
)
from data_designer.pipelines.faultsrc.scenarios.device_link import device_link_scenarios
from data_designer.pipelines.faultsrc.scenarios.fault_recovery import (
    fault_recovery_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.uce_retry import uce_retry_scenarios
from data_designer.pipelines.faultsrc.split import (
    build_split_plan,
    validate_split_plan,
)
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.batch_manifest_expectations import expected_s1_count_through
from tests.faultsrc.fixtures import assert_logical_split_isolation
from tests.faultsrc.pin_roots import configured_pin_root, pinned_repo

NEW_ROOT_TYPES = (
    "retry_strategy_missing",
    "plat_retry_strategy_mismatch",
    "mixed_retry_fault_types",
    "plat_result_fault_timeout",
    "plat_merge_normal_fault",
    "plat_confirm_stale",
)

MIND_CLUSTER_COMMIT = "97641a5566914158b9c0eb227c05a223d275e68d"
CLONE = pinned_repo("mind-cluster")


def _combined():
    return (
        list(build_scenarios())
        + list(inner_runtime_scenarios())
        + list(device_link_scenarios())
        + list(fault_recovery_scenarios())
        + list(uce_retry_scenarios())
    )


def test_s1b4_vocab_extends_s1b3_with_six_new_root_types():
    assert set(S1B4_VOCAB["root_cause_types"]) == set(S1B3_VOCAB["root_cause_types"]) | set(NEW_ROOT_TYPES)
    assert len(S1B4_VOCAB["root_cause_types"]) == 44
    assert S1B4_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1B4_VOCAB["locations"] == S0_VOCAB["locations"]


def test_s1b4_families_reuse_fault_recovery():
    # UCE retry extends the existing fault-recovery family; no new family.
    assert S1B4_FAMILIES == S1B3_FAMILIES
    assert "fault-recovery" in S1B4_FAMILIES


def test_s1b4_entry_code_has_source_and_doc_anchors():
    anchors = S1B4_ERROR_ANCHORS["80E01801"]
    kinds = [anchor.validate().kind for anchor in anchors]
    assert "source_anchor" in kinds
    assert "doc_anchor" in kinds
    assert grade_for_anchor_kinds(kinds) == "source-anchored"


def test_s1b4_source_anchors_reference_verified_mind_cluster_components():
    anchors = [
        a
        for group in S1B4_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B4_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for anchor in anchors:
        assert anchor.repo in ("clusterd", "taskd"), anchor.repo
        assert anchor.repo in S1B4_VERIFIED_CREDENTIALS
        assert S1B4_VERIFIED_CREDENTIALS[anchor.repo]["commit"] == MIND_CLUSTER_COMMIT
        assert isinstance(anchor.line, int) and anchor.line > 0, anchor.file


def test_s1b4_root_cause_anchors_cover_six_new_types_all_source():
    assert set(NEW_ROOT_TYPES) <= set(S1B4_ROOT_CAUSE_ANCHORS)
    for root_type in NEW_ROOT_TYPES:
        anchor = S1B4_ROOT_CAUSE_ANCHORS[root_type]
        anchor.validate()
        assert anchor.kind == "source_anchor", root_type
        assert anchor.repo in ("clusterd", "taskd"), root_type


def test_s1b4_environmental_allowlist_unchanged():
    assert S1B4_ENVIRONMENTAL_ROOT_TYPES == S1B3_ENVIRONMENTAL_ROOT_TYPES


def test_s1b4_repos_reuse_s1b3_scope_without_touching_s0_freeze():
    assert S1B4_REPOS == S1B3_REPOS
    assert {entry["repo"] for entry in S1B4_REPOS} == {"clusterd", "taskd"}
    assert len(make_s1b4_spec().pins) == 13
    assert len(S0_REPOS) == 11


def test_s1b4_scenarios_validate_against_s1b4_spec():
    scenarios = uce_retry_scenarios()
    assert len(scenarios) == 6
    spec = make_s1b4_spec()
    for scenario in scenarios:
        assert scenario.family == "fault-recovery"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        validate_scenario(scenario, spec)


def test_s1b4_batch_budget_single_entry_code():
    scenarios = uce_retry_scenarios()
    validate_s1_batch(scenarios, make_s1b4_spec())
    by_code: dict[str, list] = {}
    for scenario in scenarios:
        for code in scenario.symptom["entry_codes"]:
            by_code.setdefault(code, []).append(scenario)
    # 8C1F860B appears only as evidence in uce003, never as a declared entry code.
    assert {code: len(group) for code, group in by_code.items()} == {"80E01801": 6}
    roots = {
        root
        for scenario in scenarios
        for root in scenario.root_cause.types
    }
    assert roots == set(NEW_ROOT_TYPES)
    assert {s.difficulty for s in scenarios} >= {"L1", "L2", "L3"}


def test_combined_catalog_passes_s1_gate_through_b4():
    combined = _combined()
    assert len(combined) == len(build_scenarios()) + expected_s1_count_through("S1-B4")
    validate_s1_catalog(combined, make_s1b4_spec())


def test_s1b4_strategy_is_method_level():
    text = S1B4_STRATEGIES["fault-recovery"]
    assert "80E01801" in text
    assert "insufficient_evidence" in text
    for section in (
        "## Entry symptom",
        "## Evidence checks (ordered)",
        "## Ruling out competing causes",
        "## Submission",
    ):
        assert section in text
    for scenario in uce_retry_scenarios():
        assert scenario.scenario_id not in text


def test_s1b4_counterfactual_fixtures_all_pass():
    from data_designer.pipelines.faultsrc import counterfactual

    report = counterfactual.run_catalog(uce_retry_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1b4_anchors_resolve_against_pinned_clone():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    if not CLONE.is_dir():
        pytest.skip(
            "pinned mind-cluster clone not available at "
            f"{configured_pin_root()}"
        )
    anchors = [
        a
        for group in S1B4_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B4_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for scenario in uce_retry_scenarios():
        anchors.extend(step.evidence for step in scenario.chain.steps if step.evidence.kind == "source_anchor")
    for anchor in anchors:
        resolve_source_anchor(anchor, CLONE)


def test_intermediate_combined_split_uses_degraded_quota_policy():
    combined = _combined()
    plan = build_split_plan(
        combined,
        holdout_families=("execution-sync",),
        strict_quotas=False,
    )
    assert plan["quota_policy"] == "degraded"
    assert plan["quota_audit"]["status"] == "degraded"
    listed = [
        scenario_id
        for split in ("search_train", "validation", "holdout")
        for scenario_id in plan[split]
    ]
    assert len(listed) == len(set(listed)) == len(combined)
    assert set(listed) == {scenario.scenario_id for scenario in combined}
    assert set(plan["views"]["ood_probe"]) <= set(plan["holdout"])
    assert set(plan["views"]["non_ood_holdout"]) == (
        set(plan["holdout"]) - set(plan["views"]["ood_probe"])
    )
    validate_split_plan(plan, combined)
    assert_logical_split_isolation(combined, plan)


def test_release_accepts_combined_catalog_validator_override(tmp_path):
    combined = _combined()
    spec = make_s1b4_spec()
    plan = build_split_plan(
        combined,
        holdout_families=("execution-sync",),
        strict_quotas=False,
    )
    evidence = {
        "schemaVersion": 1,
        "reviewer": "independent-test-reviewer",
        "reviewedAt": "2026-11-26",
        "sampleRate": 1.0,
        "verdicts": [{"taskId": s.scenario_id, "verdict": "pass"} for s in combined],
    }
    evidence_path = tmp_path / "expert_evidence.json"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    target = tmp_path / "release"
    result = release.write_release(
        str(target),
        combined,
        spec,
        ref_id="faultsrc-s1b4-test",
        version=1,
        strategies=S1B4_STRATEGIES,
        split_plan=plan,
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=str(evidence_path),
        catalog_validator=validate_s1_catalog,
    )
    assert result["determinism"]["identical"] is True
    written = json.loads((target / "quality_report.json").read_text(encoding="utf-8"))
    coverage_gate = next(g for g in written["gates"] if g["gate"] == "Coverage")
    assert coverage_gate["passed"] == 1


# ---------------------------------------------------------------------------
# Reconstruction fidelity (verified log sites and budget arithmetic)
# ---------------------------------------------------------------------------

_LOG_LINE = re.compile(
    r"\[(\w+)\] (clusterd|taskd) (\S+\.(?:go|py)):(\d+) "
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}) (.*)"
)


def _scenario(tid: str):
    return next(s for s in uce_retry_scenarios() if s.scenario_id == tid)


def _file(scenario, basename: str) -> str:
    return next(text for path, text in scenario.evidence_files.items()
                if path.endswith(
                    "/" + fd_layout.fd_relative_path(scenario.scenario_id, basename)
                ))


def _ts(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")


def test_all_six_evidence_carry_verified_entry_code():
    for scenario in uce_retry_scenarios():
        assert "80E01801" in _file(scenario, "fault-cm.yaml"), scenario.scenario_id
        assert scenario.symptom["entry_codes"] == ["80E01801"]


def test_uce001_retry_missing_demote_sequence():
    scenario = _scenario("fault.mindcluster.uce1801.001")
    clusterd = _file(scenario, "clusterd.log")
    assert "controller.go:155" in clusterd
    assert "after append new Fault, normalFaults=, retryFaults=rank-0:0" in clusterd
    assert "controller.go:846" in clusterd
    assert "enter notifyFaultForNormalFaultCase function" in clusterd
    assert "controller.go:1048" in clusterd
    assert "choose strategy:exit" in clusterd
    # Non-platform mode: no plat interaction, no flush skip, no retry case.
    assert "plat confirm strategy" not in clusterd
    assert "occur uce error, will not sleep" not in clusterd
    assert "notifyFaultForRetryFaultCase" not in clusterd


def test_uce002_plat_mismatch_sequence():
    scenario = _scenario("fault.mindcluster.uce1801.002")
    clusterd = _file(scenario, "clusterd.log")
    assert "controller.go:757" in clusterd
    assert "plat confirm strategy=recover, jobId=job-uce-002" in clusterd
    assert "controller.go:846" in clusterd
    assert "choose strategy:exit" in clusterd
    # mindx wanted retry (retained config), plat confirmed recover -> mismatch.
    config = _file(scenario, "mindx-recover-strategy.yaml")
    assert "recover-strategy: retry,exit" in config
    assert "occur uce error, will not sleep" not in clusterd
    assert "uce error case" not in clusterd


def test_uce003_mixed_types_two_codes_single_entry():
    scenario = _scenario("fault.mindcluster.uce1801.003")
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert "80E01801" in fault_cm
    assert "8C1F860B" in fault_cm
    # 8C1F860B is evidence only; the declared entry code stays 80E01801.
    assert scenario.symptom["entry_codes"] == ["80E01801"]
    clusterd = _file(scenario, "clusterd.log")
    assert "after append new Fault, normalFaults=, retryFaults=rank-2:0,rank-3:2" in clusterd
    assert "enter notifyFaultForNormalFaultCase function" in clusterd
    # Retry IS configured and plat agrees -> rules out the other two face-A roots.
    config = _file(scenario, "recover-strategy-config.yaml")
    assert "recover-strategy: retry,exit" in config
    assert "ProcessRecoverStrategy: retry" in config


def test_uce004_result_timeout_arithmetic():
    scenario = _scenario("fault.mindcluster.uce1801.004")
    clusterd = _file(scenario, "clusterd.log")
    assert "fault_recover_platform_plugin.go:133" in clusterd
    assert "check job-uce-004 ProcessResultFault timeout, timeUse=303 > 300 second" in clusterd
    assert "fault_recover_platform_plugin.go:115" in clusterd
    assert "can not find ProcessResultFaultKey, name:job-uce-004" in clusterd
    assert "controller.go:752" in clusterd
    assert "wait process result fault err: processResultFaultKey not exist, name:job-uce-004" in clusterd
    assert "controller.go:807" in clusterd
    assert "interacte with plat error" in clusterd
    # The finish log IS emitted on the timeout path (err non-nil); plat confirm
    # strategy and the uce-error-case branch are never reached.
    assert "finish wait plat result fault" in clusterd
    assert "plat confirm strategy" not in clusterd
    assert "uce error case" not in clusterd


def test_uce004_timeout_wallclock_matches_reported_window():
    scenario = _scenario("fault.mindcluster.uce1801.004")
    clusterd = _file(scenario, "clusterd.log")
    start = next(m for m in _LOG_LINE.finditer(clusterd)
                 if m.group(3) == "controller.go" and m.group(4) == "746")
    timeout = next(m for m in _LOG_LINE.finditer(clusterd)
                   if m.group(3) == "fault_recover_platform_plugin.go" and m.group(4) == "133")
    window = int(re.search(r"timeUse=(\d+) >", timeout.group(6)).group(1))
    delta = (_ts(timeout.group(5)) - _ts(start.group(5))).total_seconds()
    assert window == 303, window
    assert delta == float(window), (delta, window)


def test_uce005_merge_normal_fault_aborts_retry():
    scenario = _scenario("fault.mindcluster.uce1801.005")
    clusterd = _file(scenario, "clusterd.log")
    assert "controller.go:811" in clusterd
    assert "plat merge faults=rank-1:0,rank-5:1" in clusterd
    assert "finish wait plat result fault, jobId=job-uce-005, faults=rank-1:0,rank-5:1" in clusterd
    assert "choose strategy:exit" in clusterd
    # rank-5:1 is a normal fault (type 1) -> IsRetryFault false -> no uce case.
    assert "uce error case" not in clusterd
    steps = scenario.chain.steps
    assert [step.node for step in steps] == [
        "uce_classified",
        "wait_result_finish",
        "platform_merge_normal",
        "rc.merge_normal",
        "uce_retry_aborted",
    ]
    assert [step.evidence.line for step in steps] == [394, 749, 811, 812, 813]
    assert steps[0].entry_code == "80E01801"
    assert scenario.chain.root_step_index == 3
    assert scenario.chain.root_node == "rc.merge_normal"
    assert scenario.chain.root_node in scenario.removal.removed_nodes


def test_uce006_confirm_stale_blocks_wait():
    scenario = _scenario("fault.mindcluster.uce1801.006")
    clusterd = _file(scenario, "clusterd.log")
    assert "controller.go:743" in clusterd
    assert "update process confirm fault err: plat not clear pre confirm fault, pgName=job-uce-006" in clusterd
    assert "controller.go:807" in clusterd
    assert "interacte with plat error" in clusterd
    assert "choose strategy:exit" in clusterd
    # The stale confirm annotation blocks before the result-fault wait starts.
    assert "start wait plat result fault" not in clusterd
    assert "finish wait plat result fault" not in clusterd


def test_uce_component_log_sites_resolve_to_real_log_lines():
    if not CLONE.is_dir():
        pytest.skip(
            "pinned mind-cluster clone not available at "
            f"{configured_pin_root()}"
        )
    index: dict[str, list[Path]] = {}
    for path in CLONE.rglob("*"):
        if path.is_file() and path.suffix in (".go", ".py") and "vendor" not in path.parts:
            index.setdefault(path.name, []).append(path)
    for scenario in uce_retry_scenarios():
        for text in scenario.evidence_files.values():
            for match in _LOG_LINE.finditer(text):
                basename, line = match.group(3), int(match.group(4))
                candidates = index.get(basename, [])
                assert candidates, (scenario.scenario_id, basename)
                ok = False
                for candidate in candidates:
                    lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
                    if 1 <= line <= len(lines) and (
                        "RunLog." in lines[line - 1] or "run_log." in lines[line - 1]
                    ):
                        ok = True
                        break
                assert ok, (scenario.scenario_id, basename, line)


def test_clone_constants_match_uce_budgets():
    if not CLONE.is_dir():
        pytest.skip(
            "pinned mind-cluster clone not available at "
            f"{configured_pin_root()}"
        )
    const = (CLONE / "component/clusterd/pkg/common/constant/const.go").read_text(encoding="utf-8")
    constants = (CLONE / "component/clusterd/pkg/common/constant/constants.go").read_text(encoding="utf-8")
    controller = (CLONE / "component/clusterd/pkg/application/recover/controller.go").read_text(encoding="utf-8")
    assert 'UceFaultCode            = "80E01801"' in constants
    assert 'HcclRetryFaultCode      = "8C1F860B"' in constants
    assert "ProcessControlTimeout = 300" in const
    assert "CheckPeriod = 3" in const
    assert 'UceFaultType = "0"' in const
    assert 'HcclFaultType = "2"' in const
    assert 'NormalFaultType = "1"' in const
    assert "faultFlushSeconds    = 10" in controller


def test_uce003_full_mechanism_targets_and_topology_are_unambiguous():
    scenario = _scenario("fault.mindcluster.uce1801.003")

    mechanism = [
        (step.evidence.line, step.evidence.expected_text)
        for step in scenario.chain.steps
        if step.evidence.file.endswith("/controller.go")
        and step.evidence.function == "hasSameRetryFault"
    ]
    assert mechanism == [
        (1533, "if faultType != fault.FaultType {"),
        (1534, "return false"),
    ]
    anchor = S1B4_ROOT_CAUSE_ANCHORS["mixed_retry_fault_types"]
    assert (anchor.line, anchor.expected_text) == (
        1533,
        "if faultType != fault.FaultType {",
    )

    assert scenario.root_cause.targets == ("rank-2", "rank-3")
    assert scenario.root_cause.locations == (
        "node-b/rank-2/process",
        "node-b/rank-3/process",
    )
    topology = json.loads(
        next(
            text
            for path, text in scenario.evidence_files.items()
            if path.endswith("/topology/deployment-topology.json")
        )
    )
    rank_nodes = {
        device["rank_id"]: server["server_id"]
        for server in topology["server_list"]
        for device in server["device"]
    }
    assert rank_nodes == {"2": "node-b", "3": "node-b"}
