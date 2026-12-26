"""S1 sixth batch: AIC bus error accompany filtering on pinned mind-cluster.

Six scenarios over one verified entry code (80C98009 AIC bus error,
clusterd AicFaultCode / device-plugin AicBusFaultCode) and six new
source-anchored root types covering the two-layer accompany decision:
clusterd uce-accompany filter/retain/pending verdicts and the device-plugin
HBM association queue boundary. The data path is serial (device-plugin
writes the DeviceInfo CM that clusterd reads), and device-plugin queuing is
gated on a FaultDuration customization for 80e01801 (fault_code.go:1015), so
scenarios are authored under two explicit configs: pass-through (default,
no queuing logs) and queuing-active (boundary split at exactly 5000ms).
All source anchors must resolve against the pinned mind-cluster clone; the
combined S0+S1 catalog (55 scenarios) must pass the stage-aware budget gate
and release entry.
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
    S1B5_ENVIRONMENTAL_ROOT_TYPES,
    S1B5_FAMILIES,
    S1B5_REPOS,
    S1B5_VOCAB,
    S1B6_ENVIRONMENTAL_ROOT_TYPES,
    S1B6_ERROR_ANCHORS,
    S1B6_FAMILIES,
    S1B6_REPOS,
    S1B6_ROOT_CAUSE_ANCHORS,
    S1B6_STRATEGIES,
    S1B6_VERIFIED_CREDENTIALS,
    S1B6_VOCAB,
    make_s1b6_spec,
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
from data_designer.pipelines.faultsrc.scenarios.uce_retry import uce_retry_scenarios
from data_designer.pipelines.faultsrc.split import build_split_plan
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.batch_manifest_expectations import expected_s1_count_through
from tests.faultsrc.fixtures import assert_logical_split_isolation

NEW_ROOT_TYPES = (
    "aic_accompany_hbm_uce",
    "aic_standalone_bus_error",
    "aic_uce_outside_window",
    "aic_boundary_split_verdict",
    "aic_business_plane_accompany",
    "aic_pending_diagnosis_window",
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
    )


def test_s1b6_vocab_extends_s1b5_with_six_new_root_types():
    assert set(S1B6_VOCAB["root_cause_types"]) == set(S1B5_VOCAB["root_cause_types"]) | set(NEW_ROOT_TYPES)
    assert len(S1B6_VOCAB["root_cause_types"]) == 56
    assert S1B6_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1B6_VOCAB["locations"] == S0_VOCAB["locations"]


def test_s1b6_families_reuse_fault_recovery():
    # AIC accompany filtering extends the existing fault-recovery family.
    assert S1B6_FAMILIES == S1B5_FAMILIES
    assert "fault-recovery" in S1B6_FAMILIES


def test_s1b6_entry_code_has_source_and_doc_anchors():
    anchors = S1B6_ERROR_ANCHORS["80C98009"]
    kinds = [anchor.validate().kind for anchor in anchors]
    assert "source_anchor" in kinds
    assert "doc_anchor" in kinds
    assert grade_for_anchor_kinds(kinds) == "source-anchored"


def test_s1b6_source_anchors_reference_verified_mind_cluster_components():
    anchors = [
        a
        for group in S1B6_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B6_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for anchor in anchors:
        assert anchor.repo in ("clusterd", "ascend-device-plugin"), anchor.repo
        credentials = (
            S1B6_VERIFIED_CREDENTIALS if anchor.repo == "clusterd" else S0_VERIFIED_CREDENTIALS
        )
        assert anchor.repo in credentials
        assert credentials[anchor.repo]["commit"] == MIND_CLUSTER_COMMIT
        assert isinstance(anchor.line, int) and anchor.line > 0, anchor.file


def test_s1b6_root_cause_anchors_cover_six_new_types_all_source():
    assert set(NEW_ROOT_TYPES) <= set(S1B6_ROOT_CAUSE_ANCHORS)
    for root_type in NEW_ROOT_TYPES:
        anchor = S1B6_ROOT_CAUSE_ANCHORS[root_type]
        anchor.validate()
        assert anchor.kind == "source_anchor", root_type
        assert anchor.repo in ("clusterd", "ascend-device-plugin"), root_type


def test_s1b6_environmental_allowlist_unchanged():
    assert S1B6_ENVIRONMENTAL_ROOT_TYPES == S1B5_ENVIRONMENTAL_ROOT_TYPES


def test_s1b6_repos_reuse_s1b5_scope_without_touching_s0_freeze():
    assert S1B6_REPOS == S1B5_REPOS
    assert {entry["repo"] for entry in S1B6_REPOS} == {"clusterd", "taskd"}
    assert len(make_s1b6_spec().pins) == 13
    assert len(S0_REPOS) == 11


def test_s1b6_scenarios_validate_against_s1b6_spec():
    scenarios = aic_accompany_scenarios()
    assert len(scenarios) == 6
    spec = make_s1b6_spec()
    for scenario in scenarios:
        assert scenario.family == "fault-recovery"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        validate_scenario(scenario, spec)


def test_s1b6_batch_budget_single_entry_code():
    scenarios = aic_accompany_scenarios()
    validate_s1_batch(scenarios, make_s1b6_spec())
    by_code: dict[str, list] = {}
    for scenario in scenarios:
        for code in scenario.symptom["entry_codes"]:
            by_code.setdefault(code, []).append(scenario)
    # 80E01801 appears only as accompanying evidence, never as a declared entry.
    assert {code: len(group) for code, group in by_code.items()} == {"80C98009": 6}
    roots = {
        root
        for scenario in scenarios
        for root in scenario.root_cause.types
    }
    assert roots == set(NEW_ROOT_TYPES)
    assert {s.difficulty for s in scenarios} >= {"L1", "L2", "L3"}


def test_combined_catalog_passes_s1_gate_through_b6():
    combined = _combined()
    assert len(combined) == len(build_scenarios()) + expected_s1_count_through("S1-B6")
    validate_s1_catalog(combined, make_s1b6_spec())


def test_stage_aware_projection_validates_frozen_s0_under_s0_vocab():
    spec = make_s1b6_spec()
    s0_hccl = next(s for s in build_scenarios()
                 if s.scenario_id.split(".")[1] == "hccl")
    with pytest.raises(ValueError):
        validate_scenario(s0_hccl, spec)
    validate_combined_scenario(s0_hccl, spec)
    for scenario in aic_accompany_scenarios():
        validate_combined_scenario(scenario, spec)


def test_s1b6_strategy_is_method_level():
    text = S1B6_STRATEGIES["fault-recovery"]
    assert "80C98009" in text
    assert "insufficient_evidence" in text
    for section in (
        "## Entry symptom",
        "## Evidence checks (ordered)",
        "## Ruling out competing causes",
        "## Submission",
    ):
        assert section in text
    for scenario in aic_accompany_scenarios():
        assert scenario.scenario_id not in text


def test_s1b6_counterfactual_fixtures_all_pass():
    from data_designer.pipelines.faultsrc import counterfactual

    report = counterfactual.run_catalog(aic_accompany_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1b6_anchors_resolve_against_pinned_clone():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone is not configured or unavailable")
    anchors = [
        a
        for group in S1B6_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B6_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for scenario in aic_accompany_scenarios():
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
    aic = {s.scenario_id for s in aic_accompany_scenarios()}
    assert aic <= set(plan["search_train"]) | set(plan["validation"])
    assert_logical_split_isolation(combined, plan)


def test_release_accepts_combined_catalog_validator_override(tmp_path):
    combined = _combined()
    spec = make_s1b6_spec()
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
        ref_id="faultsrc-s1b6-test",
        version=1,
        strategies=S1B6_STRATEGIES,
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
    return next(s for s in aic_accompany_scenarios() if s.scenario_id == tid)


def _file(scenario, basename: str) -> str:
    suffix = "/" + fd_layout.fd_relative_path(scenario.scenario_id, basename)
    return next(text for path, text in scenario.evidence_files.items()
                if path.endswith(suffix))


def _ts(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")


def _sec(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def _ms(value: str) -> int:
    return int(_sec(value).replace(tzinfo=REF_TZ).timestamp() * 1000)


def _cm_fault_time(text: str, code: str) -> datetime:
    block = text.split('faultCode: "{}"'.format(code))[1].split("- faultCode")[0]
    return _ts(re.search(r'faultTime: "([^"]+)"', block).group(1))


def test_all_six_evidence_carry_verified_entry_code():
    for scenario in aic_accompany_scenarios():
        assert "80C98009" in _file(scenario, "fault-cm.yaml"), scenario.scenario_id
        assert scenario.symptom["entry_codes"] == ["80C98009"]


def test_two_config_model_is_explicit_in_evidence():
    # Config Q (queuing active) only for the boundary scenario; every other
    # scenario is config P (pass-through) with NO device-plugin queuing logs.
    for scenario in aic_accompany_scenarios():
        config = _file(scenario, "fault-duration-config.yaml")
        if scenario.scenario_id.endswith(".004"):
            assert "80e01801" in config
        else:
            assert "80e01801" not in config
            for text in scenario.evidence_files.values():
                assert "fault event que" not in text, scenario.scenario_id


def test_aic001_accompany_filter_sequence():
    scenario = _scenario("fault.mindcluster.aic8009.001")
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert "80E01801" in fault_cm
    aic_time = _cm_fault_time(fault_cm, "80C98009")
    uce_time = _cm_fault_time(fault_cm, "80E01801")
    assert abs((uce_time - aic_time).total_seconds()) <= 5
    clusterd = _file(scenario, "clusterd.log")
    assert "uce_accompany_fault_processor.go:128" in clusterd
    assert "filter uce accompany fault {CardUnhealthy device-0 RestartRequest " \
           "RestartRequest RestartRequest 80C98009 map[80C98009:" in clusterd
    assert "false} on node node-a, fault time: " in clusterd
    assert "cannot filter uce accompany like fault" not in clusterd
    processed = _file(scenario, "device-cm-processed.txt")
    assert "80E01801" in processed
    assert "80C98009" not in processed


def test_aic001_chain_is_chronological_and_root_points_to_del_fault():
    scenario = _scenario("fault.mindcluster.aic8009.001")
    steps = scenario.chain.steps
    assert [step.node for step in steps] == [
        "uce_time_cached",
        "aic_classified",
        "rc.accompany",
    ]
    assert [step.evidence.line for step in steps] == [62, 447, 130]
    assert steps[1].entry_code == "80C98009"
    assert scenario.chain.root_step_index == 2
    assert scenario.chain.root_node == "rc.accompany"
    assert scenario.removal.removed_nodes == ("rc.accompany",)
    assert scenario.chain.clock.timezone == "UTC+08:00"


def test_aic002_standalone_sentinel_and_window_arithmetic():
    scenario = _scenario("fault.mindcluster.aic8009.002")
    clusterd = _file(scenario, "clusterd.log")
    assert "uce_accompany_fault_processor.go:147" in clusterd
    assert "cannot filter uce accompany like fault {CardUnhealthy device-1 " in clusterd
    # No UCE ever observed -> getDeviceUceFaultTime returns DeviceNotFault
    # (MaxInt64) -> ReadableMsTime renders the far-future sentinel.
    assert "uce fault time: 292278994-08-17 15:12:55" in clusterd
    assert "filter uce accompany fault " not in clusterd
    line = next(m for m in _LOG_LINE.finditer(clusterd)
                if m.group(4) == "147")
    fault_cm = _file(scenario, "fault-cm.yaml")
    aic_time = _cm_fault_time(fault_cm, "80C98009")
    assert (_ts(line.group(5)) - aic_time).total_seconds() > 5
    processed = _file(scenario, "device-cm-processed.txt")
    assert "80C98009" in processed
    assert "80E01801" not in fault_cm


def test_aic003_outside_window_real_uce_time():
    scenario = _scenario("fault.mindcluster.aic8009.003")
    fault_cm = _file(scenario, "fault-cm.yaml")
    aic_time = _cm_fault_time(fault_cm, "80C98009")
    uce_time = _cm_fault_time(fault_cm, "80E01801")
    assert abs((uce_time - aic_time).total_seconds()) > 5
    clusterd = _file(scenario, "clusterd.log")
    assert "uce_accompany_fault_processor.go:147" in clusterd
    assert "uce fault time: {}".format(uce_time.strftime("%Y-%m-%d %H:%M:%S")) in clusterd
    assert "292278994-08-17" not in clusterd
    assert "filter uce accompany fault " not in clusterd
    processed = _file(scenario, "device-cm-processed.txt")
    assert "80C98009" in processed
    assert "80E01801" in processed


def test_aic004_boundary_split_verdict():
    scenario = _scenario("fault.mindcluster.aic8009.004")
    fault_cm = _file(scenario, "fault-cm.yaml")
    aic_time = _cm_fault_time(fault_cm, "80C98009")
    uce_time = _cm_fault_time(fault_cm, "80E01801")
    assert abs((uce_time - aic_time).total_seconds()) == 5.0
    dp = _file(scenario, "device-plugin.log")
    # Source typo "device % delete" -> Go fmt "% d" consumes logicId 3 with
    # the space flag: "device  3elete event ...".
    assert "fault_code.go:350" in dp
    assert "device  3elete event in fault event que, aic event time " in dp
    assert "hbm event time" not in dp  # strict < failed: no :343 delete log
    line = next(m for m in _LOG_LINE.finditer(dp) if m.group(4) == "350")
    aic_ms = int(re.search(r"aic event time (\d+)", line.group(6)).group(1))
    now_ms = int(re.search(r"now time (\d+)", line.group(6)).group(1))
    assert aic_ms == _ms(aic_time.strftime("%Y-%m-%d %H:%M:%S"))
    assert now_ms - aic_ms > 5000
    assert _ms(uce_time.strftime("%Y-%m-%d %H:%M:%S")) - aic_ms == 5000
    clusterd = _file(scenario, "clusterd.log")
    assert "uce_accompany_fault_processor.go:128" in clusterd
    assert "filter uce accompany fault {CardUnhealthy device-3 " in clusterd
    processed = _file(scenario, "device-cm-processed.txt")
    assert "80E01801" in processed
    assert "80C98009" not in processed

    catalog = {entry["id"]: entry for entry in scenario.evidence_catalog}
    dp_entry = catalog["ev.rank3.dp_report"]
    assert "fault_code.go:350" in dp_entry["description"]
    assert "after-window" in dp_entry["description"]

    absence = catalog["ev.absence.dp_delete"]
    for field in ("description", "expected"):
        text = str(absence[field])
        assert "fault_code.go:343" in text
        assert "strict <5000ms" in text
        assert "fault_code.go:350" in text
        assert "exists" in text

    report_clue = next(
        clue
        for clue in scenario.removal.retained_clues
        if clue.id == "ev.rank3.dp_report"
    )
    assert "fault_code.go:350" in report_clue.expected
    assert "after-window" in report_clue.expected

    removed = scenario.removal.removed_content["boundary-split-record"]
    for token in (
        "fault_code.go:343",
        "fault_code.go:350",
        "strict <5000ms",
        "window",
    ):
        assert token in removed


def test_aic005_business_plane_accompany():
    scenario = _scenario("fault.mindcluster.aic8009.005")
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert "80E01801" not in fault_cm
    aic_time = _cm_fault_time(fault_cm, "80C98009")
    status = _file(scenario, "recover-report-status.txt")
    recover = _sec(re.search(r"RecoverTime: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", status).group(1))
    assert abs((recover - aic_time.replace(microsecond=0)).total_seconds()) <= 5
    clusterd = _file(scenario, "clusterd.log")
    assert "uce_accompany_fault_processor.go:128" in clusterd
    assert "filter uce accompany fault {CardUnhealthy device-0 " in clusterd
    processed = _file(scenario, "device-cm-processed.txt")
    assert "80C98009" not in processed


def test_aic006_pending_window_is_absence_driven():
    scenario = _scenario("fault.mindcluster.aic8009.006")
    assert scenario.ambiguous is True
    assert scenario.requested_observations
    assert scenario.confidence < 0.5
    gold = scenario.gold_submission()
    assert gold["status"] == "insufficient_evidence"
    assert gold["root_cause_types"] == []
    assert scenario.negative_submission["status"] == "concluded"
    assert set(scenario.negative_submission["root_cause_types"]) <= set(
        scenario.competing_causes
    )
    assert any(
        "next-cycle" in observation and "verdict" in observation
        for observation in scenario.requested_observations
    )
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert "80E01801" not in fault_cm
    aic_time = _cm_fault_time(fault_cm, "80C98009")
    snapshot = _ts(re.search(r'timestamp: "([^"]+)"', fault_cm).group(1))
    assert (snapshot - aic_time).total_seconds() < 5
    # Pending branch (:136-141) is Debugf: at INFO capture NEITHER Warnf fires.
    for text in scenario.evidence_files.values():
        assert "filter uce accompany fault " not in text
        assert "cannot filter uce accompany like fault" not in text
    processed = _file(scenario, "device-cm-processed.txt")
    assert "80C98009" not in processed
    status = _file(scenario, "recover-report-status.txt")
    assert "9223372036854775807" in status
    absence = {
        entry['id']
        for entry in scenario.evidence_catalog
        if entry['kind'] == 'absence_signal'
    }
    assert len(absence) >= 2


def test_aic_component_log_sites_resolve_to_real_log_lines():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    index: dict[str, list[Path]] = {}
    for path in CLONE.rglob("*"):
        if path.is_file() and path.suffix in (".go", ".py") and "vendor" not in path.parts:
            index.setdefault(path.name, []).append(path)
    for scenario in aic_accompany_scenarios():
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


def test_clone_constants_match_aic_budgets_and_boundary_semantics():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    constants = (CLONE / "component/clusterd/pkg/common/constant/constants.go").read_text(encoding="utf-8")
    processor = (CLONE / "component/clusterd/pkg/application/faultmanager/cmprocess/uceaccompany/uce_accompany_fault_processor.go").read_text(encoding="utf-8")
    dp_constants = (CLONE / "component/ascend-device-plugin/pkg/common/constants.go").read_text(encoding="utf-8")
    dp_fault = (CLONE / "component/ascend-device-plugin/pkg/common/fault_code.go").read_text(encoding="utf-8")
    fault_json = (CLONE / "component/ascend-device-plugin/build/faultCode.json").read_text(encoding="utf-8")
    assert 'AicFaultCode            = "80C98009"' in constants
    assert "DiagnosisAccompanyTimeout   = 5 * 1000" in constants
    assert "DeviceNotFault              = int64(math.MaxInt64)" in constants
    # clusterd: INCLUSIVE accompany, STRICT window-exceeded.
    assert "util.Abs(uceFaultTime-uceAccompanyFaultTime) <= processor.DiagnosisAccompanyTimeout" in processor
    assert "uceAccompanyFaultTime < currentTime-processor.DiagnosisAccompanyTimeout" in processor
    # device-plugin: STRICT both ways, gated on the FaultDuration customization.
    assert "AicBusFaultCode = 2160689161" in dp_constants
    assert "AssociatedFaultDiagnosisTime = 5" in dp_constants
    assert "TimeMilliseconds = 1000" in dp_constants
    assert "Int64Tool.Abs(h.HbmOccurTimeCache[logicId], faultEventQue[i].AlarmRaisedTime) <" in dp_fault
    assert "nowTime-faultEventQue[i].AlarmRaisedTime > AssociatedFaultDiagnosisTime*TimeMilliseconds" in dp_fault
    assert "device % delete event in fault event que, aic event time %d now time %d" in dp_fault
    assert "if _, ok := faultDurationMap[HbmDoubleBitFaultCodeStr]; ok {" in dp_fault
    assert '"80C98009"' in fault_json
    restart_request = fault_json.split('"RestartRequestCodes"')[1].split("]")[0]
    assert '"80C98009"' in restart_request
    restart_business = fault_json.split('"RestartBusinessCodes"')[1].split("]")[0]
    assert '"80E01801"' in restart_business


def test_serial_data_path_gate_is_source_verified():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    collector = (CLONE / "component/clusterd/pkg/domain/faultdomain/collector/cm_collector.go").read_text(encoding="utf-8")
    # clusterd builds its device fault CM from the DeviceInfo CM that
    # ascend-device-plugin writes: a fault deleted inside device-plugin never
    # reaches clusterd, so the two layers cannot both verdict the same event
    # unless device-plugin reported it first.
    assert "GetAdvanceFaultForNode" in collector
