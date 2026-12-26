"""S1 seventh batch: device link-down 81078603 retry lifecycle on pinned mind-cluster.

Six scenarios over one verified entry code (81078603 device link-down,
clusterd LinkDownFaultCode / device-plugin LinkDownFaultCode) and six new
source-anchored root types covering the link-down retry lifecycle: the
default NotHandleFault L1 skip, the FaultDuration customization escalation
(per-code level overlay with FaultTime reset to the escalation moment), the
HCCL-report clearFault cache wipe that silently blocks re-injection, and the
normal-fault 60s in-place-restart window / rank-0 / stale verdicts. Scenarios
are authored under two explicit configs: D (default, NotHandleFault) and C
(FaultDuration entry escalating 81078603 to RestartRequest). All source
anchors must resolve against the pinned mind-cluster clone; the combined
S0+S1 catalog (61 scenarios) must pass the stage-aware budget gate and
release entry.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

import pytest

from data_designer.pipelines.faultsrc import fd_layout, release
from data_designer.pipelines.faultsrc.error_sites import grade_for_anchor_kinds
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_REPOS,
    S0_VERIFIED_CREDENTIALS,
    S0_VOCAB,
    S1B6_ENVIRONMENTAL_ROOT_TYPES,
    S1B6_FAMILIES,
    S1B6_REPOS,
    S1B6_VOCAB,
    S1B7_ENVIRONMENTAL_ROOT_TYPES,
    S1B7_ERROR_ANCHORS,
    S1B7_FAMILIES,
    S1B7_REPOS,
    S1B7_ROOT_CAUSE_ANCHORS,
    S1B7_STRATEGIES,
    S1B7_VERIFIED_CREDENTIALS,
    S1B7_VOCAB,
    make_s1b7_spec,
)
from data_designer.pipelines.faultsrc.scenarios.catalog import (
    validate_combined_scenario,
    validate_s1_catalog,
)
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.aic_accompany import (
    aic_accompany_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import (
    inner_runtime_scenarios,
    validate_s1_batch,
)
from data_designer.pipelines.faultsrc.scenarios.device_link import device_link_scenarios
from data_designer.pipelines.faultsrc.scenarios.fault_recovery import (
    fault_recovery_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.hccl_retry import hccl_retry_scenarios
from data_designer.pipelines.faultsrc.scenarios.linkdown import linkdown_scenarios
from data_designer.pipelines.faultsrc.scenarios.uce_retry import uce_retry_scenarios
from data_designer.pipelines.faultsrc.split import build_split_plan
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.batch_manifest_expectations import expected_s1_count_through
from tests.faultsrc.fixtures import assert_logical_split_isolation

NEW_ROOT_TYPES = (
    "linkdown_l1_default_invisible",
    "linkdown_duration_escalation",
    "linkdown_clear_on_hccl_report",
    "linkdown_normal_window_filtered",
    "linkdown_rank0_blocks_filter",
    "linkdown_stale_normal_retained",
)

MIND_CLUSTER_COMMIT = "97641a5566914158b9c0eb227c05a223d275e68d"
CLONE = pinned_repo("mind-cluster")
REF_TZ = timezone(timedelta(hours=8))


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
    )


def test_s1b7_vocab_extends_s1b6_with_six_new_root_types():
    assert set(S1B7_VOCAB["root_cause_types"]) == set(S1B6_VOCAB["root_cause_types"]) | set(NEW_ROOT_TYPES)
    assert len(S1B7_VOCAB["root_cause_types"]) == 62
    assert S1B7_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1B7_VOCAB["locations"] == S0_VOCAB["locations"]


def test_s1b7_families_reuse_fault_recovery():
    assert S1B7_FAMILIES == S1B6_FAMILIES
    assert "fault-recovery" in S1B7_FAMILIES


def test_s1b7_entry_code_has_source_and_doc_anchors():
    anchors = S1B7_ERROR_ANCHORS["81078603"]
    kinds = [anchor.validate().kind for anchor in anchors]
    assert "source_anchor" in kinds
    assert "doc_anchor" in kinds
    assert grade_for_anchor_kinds(kinds) == "source-anchored"


def test_s1b7_source_anchors_reference_verified_mind_cluster_components():
    anchors = [
        a
        for group in S1B7_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B7_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for anchor in anchors:
        assert anchor.repo in ("clusterd", "ascend-device-plugin"), anchor.repo
        credentials = (
            S1B7_VERIFIED_CREDENTIALS if anchor.repo == "clusterd" else S0_VERIFIED_CREDENTIALS
        )
        assert anchor.repo in credentials
        assert credentials[anchor.repo]["commit"] == MIND_CLUSTER_COMMIT
        assert isinstance(anchor.line, int) and anchor.line > 0, anchor.file


def test_s1b7_root_cause_anchors_cover_six_new_types_all_source():
    assert set(NEW_ROOT_TYPES) <= set(S1B7_ROOT_CAUSE_ANCHORS)
    for root_type in NEW_ROOT_TYPES:
        anchor = S1B7_ROOT_CAUSE_ANCHORS[root_type]
        anchor.validate()
        assert anchor.kind == "source_anchor", root_type
        assert anchor.repo in ("clusterd", "ascend-device-plugin"), root_type


def test_s1b7_environmental_allowlist_unchanged():
    assert S1B7_ENVIRONMENTAL_ROOT_TYPES == S1B6_ENVIRONMENTAL_ROOT_TYPES


def test_s1b7_repos_reuse_s1b6_scope_without_touching_s0_freeze():
    assert S1B7_REPOS == S1B6_REPOS
    assert {entry["repo"] for entry in S1B7_REPOS} == {"clusterd", "taskd"}
    assert len(make_s1b7_spec().pins) == 13
    assert len(S0_REPOS) == 11


def test_s1b7_scenarios_validate_against_s1b7_spec():
    scenarios = linkdown_scenarios()
    assert len(scenarios) == 6
    spec = make_s1b7_spec()
    for scenario in scenarios:
        assert scenario.family == "fault-recovery"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        validate_scenario(scenario, spec)


def test_s1b7_batch_budget_single_entry_code():
    scenarios = linkdown_scenarios()
    validate_s1_batch(scenarios, make_s1b7_spec())
    by_code: dict[str, list] = {}
    for scenario in scenarios:
        for code in scenario.symptom["entry_codes"]:
            by_code.setdefault(code, []).append(scenario)
    # 8C1F860B appears only as accompanying evidence, never as a declared entry.
    assert {code: len(group) for code, group in by_code.items()} == {"81078603": 6}
    roots = {
        root
        for scenario in scenarios
        for root in scenario.root_cause.types
    }
    assert roots == set(NEW_ROOT_TYPES)
    assert {s.difficulty for s in scenarios} >= {"L1", "L2", "L3"}


def test_combined_catalog_passes_s1_gate_through_b7():
    combined = _combined()
    assert len(combined) == len(build_scenarios()) + expected_s1_count_through("S1-B7")
    validate_s1_catalog(combined, make_s1b7_spec())


def test_stage_aware_projection_validates_frozen_s0_under_s0_vocab():
    spec = make_s1b7_spec()
    s0_hccl = next(s for s in build_scenarios()
                 if s.scenario_id.split(".")[1] == "hccl")
    with pytest.raises(ValueError):
        validate_scenario(s0_hccl, spec)
    validate_combined_scenario(s0_hccl, spec)
    for scenario in linkdown_scenarios():
        validate_combined_scenario(scenario, spec)


def test_s1b7_strategy_is_method_level():
    text = S1B7_STRATEGIES["fault-recovery"]
    assert "81078603" in text
    assert "insufficient_evidence" in text
    # Expert N2 extends to the audit-side strategy text: an empty
    # FaultDuration list is a configmap override, not the factory default.
    assert "default config" not in text
    assert "empty FaultDuration customization" in text
    for section in (
        "## Entry symptom",
        "## Evidence checks (ordered)",
        "## Ruling out competing causes",
        "## Submission",
    ):
        assert section in text
    for scenario in linkdown_scenarios():
        assert scenario.scenario_id not in text


def test_s1b7_counterfactual_fixtures_all_pass():
    from data_designer.pipelines.faultsrc import counterfactual

    report = counterfactual.run_catalog(linkdown_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1b7_anchors_resolve_against_pinned_clone():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone is not configured or unavailable")
    anchors = [
        a
        for group in S1B7_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B7_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for scenario in linkdown_scenarios():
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
    ld = {s.scenario_id for s in linkdown_scenarios()}
    assert ld <= set(plan["search_train"]) | set(plan["validation"])
    assert_logical_split_isolation(combined, plan)


def test_release_accepts_combined_catalog_validator_override(tmp_path):
    combined = _combined()
    spec = make_s1b7_spec()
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
        ref_id="faultsrc-s1b7-test",
        version=1,
        strategies=S1B7_STRATEGIES,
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
# Reconstruction fidelity (verified log sites, two-config model, arithmetic)
# ---------------------------------------------------------------------------

_LOG_LINE = re.compile(
    r"\[(\w+)\] (clusterd|taskd|ascend-device-plugin) (\S+\.(?:go|py)):(\d+) "
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}) (.*)"
)


def _scenario(tid: str):
    return next(s for s in linkdown_scenarios() if s.scenario_id == tid)


def _file(scenario, basename: str) -> str:
    return next(text for path, text in scenario.evidence_files.items()
                if path.endswith(
                    "/" + fd_layout.fd_relative_path(scenario.scenario_id, basename)
                ))


def _ts(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")


def _sec(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def _cm_block(text: str, code: str) -> str:
    return text.split('faultCode: "{}"'.format(code))[1].split("- faultCode")[0]


def _cm_fault_time(text: str, code: str) -> datetime:
    return _ts(re.search(r'faultTime: "([^"]+)"', _cm_block(text, code)).group(1))


def _cm_level(text: str, code: str) -> str:
    return re.search(r"level: (\w+)", _cm_block(text, code)).group(1)


def test_all_six_evidence_carry_verified_entry_code():
    for scenario in linkdown_scenarios():
        assert "81078603" in _file(scenario, "fault-cm.yaml"), scenario.scenario_id
        assert scenario.symptom["entry_codes"] == ["81078603"]


def test_two_config_model_is_explicit_in_evidence():
    # Config C (FaultDuration escalation) for every scenario except .001;
    # .001 is config D (empty FaultDuration customization) with NO
    # device-plugin timeout logs.
    for scenario in linkdown_scenarios():
        config = _file(scenario, "fault-duration-config.yaml")
        if scenario.scenario_id.endswith(".001"):
            assert "FaultDuration: []" in config
            assert "81078603" not in config
            # Expert N2: the factory faultCustomization.json ships a legal
            # 81078603 PreSeparateNPU entry, so an empty list is a configmap
            # override, never the "default config".
            assert "default config" not in config
            assert "empty FaultDuration customization" in config
            for text in scenario.evidence_files.values():
                assert "fault timeout status set" not in text, scenario.scenario_id
        else:
            assert 'EventId: ["81078603"]' in config
            assert "FaultHandling: RestartRequest" in config


def test_ld001_l1_default_skip_is_absence_driven():
    scenario = _scenario("fault.mindcluster.ld8603.001")
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert _cm_level(fault_cm, "81078603") == "NotHandleFault"
    policy = _file(scenario, "job-retry-policy.txt")
    assert "RetryTolerate: true" in policy
    assert "recover-in-place" in policy
    # L1 skip (:470-472): the retry plane never sees the fault, so NO
    # retryProcessor verdict and NO addRetryFault log may appear.
    for text in scenario.evidence_files.values():
        assert "retryProcessor" not in text, scenario.scenario_id
        assert "add linkdown error" not in text
        assert "fault upgrade" not in text
    processed = _file(scenario, "device-cm-processed.txt")
    assert "81078603" in processed
    assert "device-3" in processed.split("available devices:")[1]
    absence = {
        entry['id']
        for entry in scenario.evidence_catalog
        if entry['kind'] == 'absence_signal'
    }
    assert len(absence) >= 2


def test_ld002_duration_escalation_resets_fault_time():
    scenario = _scenario("fault.mindcluster.ld8603.002")
    dp = _file(scenario, "device-plugin.log")
    assert "fault_code.go:1515" in dp
    assert "in fault timeout judgment, fault timeout duration is 65.00 seconds > 60 seconds" in dp
    assert "81078603 fault timeout status set true" in dp
    dp_line = next(m for m in _LOG_LINE.finditer(dp) if m.group(4) == "1515")
    escalation = _ts(dp_line.group(5))
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert _cm_level(fault_cm, "81078603") == "RestartRequest"
    # GetTimeoutFaultLevelAndCodes uses time.Now() as FaultTime (:1665):
    # the CM fault time equals the escalation moment, not the alarm.
    assert _cm_fault_time(fault_cm, "81078603") == escalation
    clusterd = _file(scenario, "clusterd.log")
    assert "retry_fault_processor.go:247" in clusterd
    assert "retryProcessor filter normal device: device-1 on node node-a" in clusterd
    line = next(m for m in _LOG_LINE.finditer(clusterd) if m.group(4) == "247")
    current = _sec(re.search(r"currentTime: ([\d\- :]+),", line.group(6)).group(1).strip())
    fault = _sec(re.search(r"faultTime: ([\d\- :]+),", line.group(6)).group(1).strip())
    assert 0 < (current - fault).total_seconds() < 60
    assert "recoverTime: 292278994-08-17 15:12:55 , faultType: 1" in clusterd
    processed = _file(scenario, "device-cm-processed.txt")
    assert "81078603" not in processed


def test_ld003_hccl_report_clear_blocks_reinjection():
    scenario = _scenario("fault.mindcluster.ld8603.003")
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert "8C1F860B" in fault_cm
    assert _cm_level(fault_cm, "81078603") == "RestartRequest"
    status = _file(scenario, "recover-report-status.txt")
    assert "FaultType: 2" in status
    recover = _sec(re.search(r"RecoverTime: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", status).group(1))
    hccl_time = _cm_fault_time(fault_cm, "8C1F860B")
    # canFilterRetryDeviceFaultInfo false: fault older than 10s AND
    # RecoverTime more than 10s after FaultTime (:364-372).
    assert (recover - hccl_time.replace(microsecond=0)).total_seconds() > 10
    clusterd = _file(scenario, "clusterd.log")
    assert "retry_fault_processor.go:233" in clusterd
    assert "retryProcessor cannot filter retry device: device-1 on node node-a" in clusterd
    assert "faultType: 2" in clusterd
    retry_line = next(m for m in _LOG_LINE.finditer(clusterd) if m.group(4) == "233")
    current = _sec(re.search(r"currentTime: ([\d\- :]+),", retry_line.group(6)).group(1).strip())
    assert (current - hccl_time.replace(microsecond=0)).total_seconds() > 10
    # clearFault (:114-121) wiped onceRetryDeviceInfo -> addRetryFault
    # early-returns at :265: none of its logs may appear.
    for text in scenario.evidence_files.values():
        assert "fault upgrade" not in text
        assert "add hccl error" not in text
        assert "add linkdown error" not in text
        assert "processor.linkdownDevice" not in text
    assert "retry_fault_processor.go:251" in clusterd
    processed = _file(scenario, "device-cm-processed.txt")
    assert "81078603" in processed
    assert "8C1F860B" in processed


def test_ld004_normal_window_filter_removes_l2_linkdown():
    scenario = _scenario("fault.mindcluster.ld8603.004")
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert "rank-2" in _cm_block(fault_cm, "81078603")
    assert _cm_level(fault_cm, "81078603") == "RestartRequest"
    clusterd = _file(scenario, "clusterd.log")
    assert "retry_fault_processor.go:247" in clusterd
    assert "retryProcessor filter normal device: device-2 on node node-a" in clusterd
    line = next(m for m in _LOG_LINE.finditer(clusterd) if m.group(4) == "247")
    current = _sec(re.search(r"currentTime: ([\d\- :]+),", line.group(6)).group(1).strip())
    fault = _sec(re.search(r"faultTime: ([\d\- :]+),", line.group(6)).group(1).strip())
    assert (current - fault).total_seconds() == 30
    assert "cannot filter normal" not in clusterd
    # filterNormalDeviceFaultInfo deletes IsL2L3Fault faults (:321):
    # the escalated RestartRequest link-down IS removed.
    processed = _file(scenario, "device-cm-processed.txt")
    assert "81078603" not in processed


def test_ld005_rank0_blocks_filter_on_fresh_fault():
    scenario = _scenario("fault.mindcluster.ld8603.005")
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert "rank-0" in _cm_block(fault_cm, "81078603")
    clusterd = _file(scenario, "clusterd.log")
    assert "retry_fault_processor.go:251" in clusterd
    assert "retryProcessor cannot filter normal device: device-0 on node node-a" in clusterd
    line = next(m for m in _LOG_LINE.finditer(clusterd) if m.group(4) == "251")
    current = _sec(re.search(r"currentTime: ([\d\- :]+),", line.group(6)).group(1).strip())
    fault = _sec(re.search(r"faultTime: ([\d\- :]+),", line.group(6)).group(1).strip())
    # Fresh fault (30s < 60s): the window would pass, only rank-0 blocks.
    assert (current - fault).total_seconds() == 30
    assert "retryProcessor filter normal " not in clusterd
    processed = _file(scenario, "device-cm-processed.txt")
    assert "81078603" in processed


def test_ld006_stale_normal_retained_outside_window():
    scenario = _scenario("fault.mindcluster.ld8603.006")
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert "rank-2" in _cm_block(fault_cm, "81078603")
    clusterd = _file(scenario, "clusterd.log")
    assert "retry_fault_processor.go:251" in clusterd
    assert "retryProcessor cannot filter normal device: device-2 on node node-a" in clusterd
    line = next(m for m in _LOG_LINE.finditer(clusterd) if m.group(4) == "251")
    current = _sec(re.search(r"currentTime: ([\d\- :]+),", line.group(6)).group(1).strip())
    fault = _sec(re.search(r"faultTime: ([\d\- :]+),", line.group(6)).group(1).strip())
    assert (current - fault).total_seconds() == 90
    assert "retryProcessor filter normal " not in clusterd
    processed = _file(scenario, "device-cm-processed.txt")
    assert "81078603" in processed


def test_ld_component_log_sites_resolve_to_real_log_lines():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    index: dict[str, list[Path]] = {}
    for path in CLONE.rglob("*"):
        if path.is_file() and path.suffix in (".go", ".py") and "vendor" not in path.parts:
            index.setdefault(path.name, []).append(path)
    for scenario in linkdown_scenarios():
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


def test_clone_constants_match_linkdown_budgets_and_level_semantics():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    constants = (CLONE / "component/clusterd/pkg/common/constant/constants.go").read_text(encoding="utf-8")
    const = (CLONE / "component/clusterd/pkg/common/constant/const.go").read_text(encoding="utf-8")
    methods = (CLONE / "component/clusterd/pkg/common/constant/methods.go").read_text(encoding="utf-8")
    fault_utils = (CLONE / "component/clusterd/pkg/domain/faultdomain/fault_utils.go").read_text(encoding="utf-8")
    processor = (CLONE / "component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go").read_text(encoding="utf-8")
    dp_fault = (CLONE / "component/ascend-device-plugin/pkg/common/fault_code.go").read_text(encoding="utf-8")
    fault_json = (CLONE / "component/ascend-device-plugin/build/faultCode.json").read_text(encoding="utf-8")
    assert 'LinkDownFaultCode       = "81078603"' in constants
    assert "JobRestartInPlaceTimeout    = 60 * 1000" in constants
    assert "const linkdownTimeout = 180" in processor
    assert 'ProcessRecoverInPlaceStrategyName = "recover-in-place"' in const
    assert 'NormalFaultType = "1"' in const
    # L1 = NotHandleFault ONLY; SubHealthFault is normal but NOT L1.
    assert "return faultLevel == constant.NotHandleFault" in fault_utils
    assert "var normalFaultLevel = []string{NotHandleFault, SubHealthFault, NormalNPU, NormalNetwork}" in methods
    # The L1 skip and the L2L3-only normal filter are the two verdict gates.
    assert "faultdomain.IsL1Fault(fault.FaultLevel) {" in processor
    assert "if faultdomain.IsL2L3Fault(fault.FaultLevel) {" in processor
    assert "delete(processor.linkdownDeviceFault, node)" in processor
    # device-plugin: 81078603 default NotHandleFault, network-mode only,
    # duration escalation level comes from the customization FaultHandling.
    assert "LinkDownFaultCode = 0x81078603" in dp_fault
    assert "NetworkFaultCodes = sets.NewInt64(LinkDownFaultCode)" in dp_fault
    assert "FaultLevel: faultDurationCache.FaultHandling," in dp_fault
    not_handle = fault_json.split('"NotHandleFaultCodes"')[1].split("]")[0]
    assert '"81078603"' in not_handle
    restart_request = fault_json.split('"RestartRequestCodes"')[1].split("]")[0]
    assert '"81078603"' not in restart_request


def test_per_code_level_overlay_is_source_verified():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    fault_utils = (CLONE / "component/clusterd/pkg/domain/faultdomain/fault_utils.go").read_text(encoding="utf-8")
    dp_device = (CLONE / "component/ascend-device-plugin/pkg/device/ascendcommon.go").read_text(encoding="utf-8")
    # clusterd takes the per-code map level, not the aggregate FaultLevel:
    # an escalated link-down is collectable even though the aggregate stays
    # NotHandleFault.
    assert "faultLevel = faultTimeAndLevel.FaultLevel" in fault_utils
    assert "LargeModelFaultLevel: faultLevel," in fault_utils
    # device-plugin overlays timeout/frequency entries over the default
    # per-code level in getFaultTimeAndLevelMap.
    assert "for eventId, timeAndLevel := range allFaults {" in dp_device
    assert "result[hexFaultCode] = timeAndLevel" in dp_device
