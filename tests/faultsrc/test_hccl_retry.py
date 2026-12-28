"""S1 fifth batch: HCCL retry denial/reinject on pinned mind-cluster clusterd.

Six scenarios over one verified clusterd entry code (8C1F860B HCCL retry fault,
HcclRetryFaultCode) and six new source-anchored root types covering the two
faces of HCCL step-retry failure. Step retry denied -> normal-fault handling:
recover never reported, recover window expired, retry annotation missing.
Retry-processor filter/reinject lifecycle: grace reinject upgraded to
RestartBusiness, recover report TTL-expired, link-down accompaniment. All
source anchors must resolve against the pinned mind-cluster clone; the
combined S0+S1 catalog (49 scenarios) must pass the stage-aware budget gate
and release entry.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import fd_layout, release
from data_designer.pipelines.faultsrc.error_sites import grade_for_anchor_kinds
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_REPOS,
    S0_VOCAB,
    S1B4_ENVIRONMENTAL_ROOT_TYPES,
    S1B4_FAMILIES,
    S1B4_REPOS,
    S1B4_VOCAB,
    S1B5_ENVIRONMENTAL_ROOT_TYPES,
    S1B5_ERROR_ANCHORS,
    S1B5_FAMILIES,
    S1B5_REPOS,
    S1B5_ROOT_CAUSE_ANCHORS,
    S1B5_STRATEGIES,
    S1B5_VERIFIED_CREDENTIALS,
    S1B5_VOCAB,
    make_s1b5_spec,
)
from data_designer.pipelines.faultsrc.scenarios.catalog import (
    validate_combined_scenario,
    validate_s1_catalog,
)
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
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
from data_designer.pipelines.faultsrc.split import (
    build_split_plan,
    validate_split_plan,
)
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.batch_manifest_expectations import expected_s1_count_through
from tests.faultsrc.fixtures import assert_logical_split_isolation
from tests.faultsrc.pin_roots import configured_pin_root, pinned_repo

NEW_ROOT_TYPES = (
    "hccl_recover_not_reported",
    "hccl_recover_window_expired",
    "hccl_retry_annotation_missing",
    "hccl_grace_reinject_restart_business",
    "hccl_recover_report_expired",
    "hccl_link_down_accompany",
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
    )


def test_s1b5_vocab_extends_s1b4_with_six_new_root_types():
    assert set(S1B5_VOCAB["root_cause_types"]) == set(S1B4_VOCAB["root_cause_types"]) | set(NEW_ROOT_TYPES)
    assert len(S1B5_VOCAB["root_cause_types"]) == 50
    assert S1B5_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1B5_VOCAB["locations"] == S0_VOCAB["locations"]


def test_s1b5_families_reuse_fault_recovery():
    # HCCL retry extends the existing fault-recovery family; no new family.
    assert S1B5_FAMILIES == S1B4_FAMILIES
    assert "fault-recovery" in S1B5_FAMILIES


def test_s1b5_entry_code_has_source_and_doc_anchors():
    anchors = S1B5_ERROR_ANCHORS["8C1F860B"]
    kinds = [anchor.validate().kind for anchor in anchors]
    assert "source_anchor" in kinds
    assert "doc_anchor" in kinds
    assert grade_for_anchor_kinds(kinds) == "source-anchored"


def test_s1b5_source_anchors_reference_verified_mind_cluster_components():
    anchors = [
        a
        for group in S1B5_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B5_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for anchor in anchors:
        assert anchor.repo in ("clusterd", "taskd"), anchor.repo
        assert anchor.repo in S1B5_VERIFIED_CREDENTIALS
        assert S1B5_VERIFIED_CREDENTIALS[anchor.repo]["commit"] == MIND_CLUSTER_COMMIT
        assert isinstance(anchor.line, int) and anchor.line > 0, anchor.file


def test_s1b5_root_cause_anchors_cover_six_new_types_all_source():
    assert set(NEW_ROOT_TYPES) <= set(S1B5_ROOT_CAUSE_ANCHORS)
    for root_type in NEW_ROOT_TYPES:
        anchor = S1B5_ROOT_CAUSE_ANCHORS[root_type]
        anchor.validate()
        assert anchor.kind == "source_anchor", root_type
        assert anchor.repo in ("clusterd", "taskd"), root_type


def test_s1b5_environmental_allowlist_unchanged():
    assert S1B5_ENVIRONMENTAL_ROOT_TYPES == S1B4_ENVIRONMENTAL_ROOT_TYPES


def test_s1b5_repos_reuse_s1b4_scope_without_touching_s0_freeze():
    assert S1B5_REPOS == S1B4_REPOS
    assert {entry["repo"] for entry in S1B5_REPOS} == {"clusterd", "taskd"}
    assert len(make_s1b5_spec().pins) == 13
    assert len(S0_REPOS) == 11


def test_s1b5_scenarios_validate_against_s1b5_spec():
    scenarios = hccl_retry_scenarios()
    assert len(scenarios) == 6
    spec = make_s1b5_spec()
    for scenario in scenarios:
        assert scenario.family == "fault-recovery"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        validate_scenario(scenario, spec)


def test_s1b5_batch_budget_single_entry_code():
    scenarios = hccl_retry_scenarios()
    validate_s1_batch(scenarios, make_s1b5_spec())
    by_code: dict[str, list] = {}
    for scenario in scenarios:
        for code in scenario.symptom["entry_codes"]:
            by_code.setdefault(code, []).append(scenario)
    # 81078603 appears only as evidence in hccl006, never as a declared entry.
    assert {code: len(group) for code, group in by_code.items()} == {"8C1F860B": 6}
    roots = {
        root
        for scenario in scenarios
        for root in scenario.root_cause.types
    }
    assert roots == set(NEW_ROOT_TYPES)
    assert {s.difficulty for s in scenarios} >= {"L1", "L2", "L3"}


def test_combined_catalog_passes_s1_gate_through_b5():
    combined = _combined()
    assert len(combined) == len(build_scenarios()) + expected_s1_count_through("S1-B5")
    validate_s1_catalog(combined, make_s1b5_spec())


def test_stage_aware_projection_validates_frozen_s0_under_s0_vocab():
    # The expanded S1B5 vocab adds the token "hccl", which collides with the
    # frozen S0 component namespace in ids like fault.hccl.ei0006.001. The
    # projection path must validate each scenario under its own stage spec
    # (S0 subset under the frozen S0 vocab), mirroring validate_s1_catalog.
    spec = make_s1b5_spec()
    s0_hccl = next(s for s in build_scenarios()
                 if s.scenario_id.split(".")[1] == "hccl")
    with pytest.raises(ValueError):
        validate_scenario(s0_hccl, spec)
    validate_combined_scenario(s0_hccl, spec)
    for scenario in hccl_retry_scenarios():
        validate_combined_scenario(scenario, spec)


def test_s1b5_strategy_is_method_level():
    text = S1B5_STRATEGIES["fault-recovery"]
    assert "8C1F860B" in text
    assert "insufficient_evidence" in text
    for section in (
        "## Entry symptom",
        "## Evidence checks (ordered)",
        "## Ruling out competing causes",
        "## Submission",
    ):
        assert section in text
    for scenario in hccl_retry_scenarios():
        assert scenario.scenario_id not in text


def test_s1b5_counterfactual_fixtures_all_pass():
    from data_designer.pipelines.faultsrc import counterfactual

    report = counterfactual.run_catalog(hccl_retry_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1b5_anchors_resolve_against_pinned_clone():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    if not CLONE.is_dir():
        pytest.skip(
            "pinned mind-cluster clone not available at "
            f"{configured_pin_root()}"
        )
    anchors = [
        a
        for group in S1B5_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B5_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for scenario in hccl_retry_scenarios():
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
    spec = make_s1b5_spec()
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
        ref_id="faultsrc-s1b5-test",
        version=1,
        strategies=S1B5_STRATEGIES,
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
    return next(s for s in hccl_retry_scenarios() if s.scenario_id == tid)


def _file(scenario, basename: str) -> str:
    suffix = "/" + fd_layout.fd_relative_path(scenario.scenario_id, basename)
    return next(text for path, text in scenario.evidence_files.items()
                if path.endswith(suffix))


def _ts(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")


def _sec(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def test_all_six_evidence_carry_verified_entry_code():
    for scenario in hccl_retry_scenarios():
        assert "8C1F860B" in _file(scenario, "fault-cm.yaml"), scenario.scenario_id
        assert scenario.symptom["entry_codes"] == ["8C1F860B"]


def test_hccl001_not_reported_demote_sequence():
    scenario = _scenario("fault.mindcluster.hccl860b.001")
    clusterd = _file(scenario, "clusterd.log")
    assert "fault_recover_service.go:86" in clusterd
    assert "get fault info from fault center=" in clusterd
    assert "fault_recover_service.go:115" in clusterd
    assert "faults=rank-0:1" in clusterd
    assert "controller.go:846" in clusterd
    assert "enter notifyFaultForNormalFaultCase function" in clusterd
    assert "controller.go:1048" in clusterd
    assert "choose strategy:exit" in clusterd
    # Never reported: RecoverTime is the JobNotRecover sentinel, no type 2.
    status = _file(scenario, "recover-report-status.txt")
    assert "9223372036854775807" in status
    # ReadableMsTime(MaxInt64 ms) = 292278994-08-17 07:12:55 UTC; the evidence
    # reference clock is UTC+08:00, so the sentinel renders 15:12:55 same day.
    assert "292278994-08-17 15:12:55" in status
    assert "faults=rank-0:2" not in clusterd
    assert "notifyFaultForRetryFaultCase" not in clusterd


def test_hccl002_window_expired_arithmetic():
    scenario = _scenario("fault.mindcluster.hccl860b.002")
    status = _file(scenario, "recover-report-status.txt")
    fault_time = _sec(re.search(r"FaultTime: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", status).group(1))
    recover_time = _sec(re.search(r"RecoverTime: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", status).group(1))
    current_time = _sec(re.search(r"currentTime: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", status).group(1))
    # Both 10s windows missed: recover late AND evaluation after recover+10s.
    assert (recover_time - fault_time).total_seconds() > 10
    assert (current_time - recover_time).total_seconds() > 10
    clusterd = _file(scenario, "clusterd.log")
    assert "faults=rank-1:1" in clusterd
    assert "choose strategy:exit" in clusterd
    assert "faults=rank-1:2" not in clusterd


def test_hccl003_annotation_missing_blocks_retry():
    scenario = _scenario("fault.mindcluster.hccl860b.003")
    annotation = _file(scenario, "pg-annotation.yaml")
    assert "process-recover-enable: on" in annotation
    assert "retry" not in annotation.split("RecoverStrategies:")[-1]
    # Recover WAS reported promptly, so the denial is the annotation, not timing.
    status = _file(scenario, "recover-report-status.txt")
    assert "9223372036854775807" not in status.split("RecoverTime:")[-1].split("\n")[0]
    clusterd = _file(scenario, "clusterd.log")
    assert "faults=rank-2:1" in clusterd
    assert "choose strategy:exit" in clusterd


def test_hccl004_grace_reinject_dispatch_sequence():
    scenario = _scenario("fault.mindcluster.hccl860b.004")
    clusterd = _file(scenario, "clusterd.log")
    assert "retry_fault_processor.go:229" in clusterd
    assert "retryProcessor filter retry " in clusterd
    assert "retry_fault_processor.go:233" in clusterd
    assert "retryProcessor cannot filter retry " in clusterd
    assert "retry_fault_processor.go:268" in clusterd
    assert "retry_fault_processor.go:269" in clusterd
    assert "retry_fault_processor.go:282" in clusterd
    # The public log exposes the grace transition and recovery dispatch without
    # spelling the internal root-cause label.
    assert "fault upgrade  to restartBusiness" in clusterd
    assert "grace window closed" not in clusterd
    assert "recoverTime: 292278994-08-17 15:12:55 , faultType: 2 " in clusterd
    assert "retry_fault_processor.go:285" in clusterd
    assert "nodeName :node-b deviceName: device-3, add hccl error: " in clusterd
    assert "add hccl error state" not in clusterd
    assert "add linkdown error" not in clusterd
    assert "delete expired report info" not in clusterd

    catalog = {entry["id"]: entry for entry in scenario.evidence_catalog}
    entry = catalog["ev.rank3.filter_then_cannot"]
    clue = next(
        clue
        for clue in scenario.removal.retained_clues
        if clue.id == "ev.rank3.filter_then_cannot"
    )
    for text in (entry["description"], clue.expected):
        assert "fault upgrade  to restartBusiness" in text
        assert "add hccl error:" in text
        assert "grace window closed" not in text

    replay = "\n".join(
        str(view.get("stdout", ""))
        for view in scenario.replay_views
    )
    assert "fault upgrade  to restartBusiness" in replay
    assert "add hccl error:" in replay
    assert "grace window closed" not in replay


def test_hccl004_filter_window_arithmetic():
    scenario = _scenario("fault.mindcluster.hccl860b.004")
    clusterd = _file(scenario, "clusterd.log")
    filt = next(m for m in _LOG_LINE.finditer(clusterd)
                if m.group(3) == "retry_fault_processor.go" and m.group(4) == "229")
    cannot = next(m for m in _LOG_LINE.finditer(clusterd)
                  if m.group(3) == "retry_fault_processor.go" and m.group(4) == "233")
    fault_time = _sec(re.search(r"faultTime: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", filt.group(6)).group(1))
    filter_current = _sec(re.search(r"currentTime: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", filt.group(6)).group(1))
    cannot_current = _sec(re.search(r"currentTime: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", cannot.group(6)).group(1))
    # P1 holds at the filter cycle, fails at the cannot-filter cycle.
    assert (filter_current - fault_time).total_seconds() <= 10
    assert (cannot_current - fault_time).total_seconds() > 10
    assert (_ts(cannot.group(5)) - _ts(filt.group(5))).total_seconds() > 0


def test_hccl005_report_expired_demote_sequence():
    scenario = _scenario("fault.mindcluster.hccl860b.005")
    clusterd = _file(scenario, "clusterd.log")
    assert "faults=rank-0:2" in clusterd
    assert "Job_report_collector.go:57" in clusterd
    assert "delete expired report info(job-hccl-005, node-a, device-0)" in clusterd
    assert "faults=rank-0:1" in clusterd
    assert "controller.go:846" in clusterd
    assert "choose strategy:exit" in clusterd
    # Once maps were wiped while the report was fresh: no reinjection upgrade.
    assert "fault upgrade  to restartBusiness" not in clusterd
    assert "add hccl error" not in clusterd


def test_hccl005_ttl_arithmetic_and_raw_report_info():
    scenario = _scenario("fault.mindcluster.hccl860b.005")
    clusterd = _file(scenario, "clusterd.log")
    status = _file(scenario, "recover-report-status.txt")
    recover_human = re.search(r"RecoverTime: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", status).group(1)
    recover_ms = int(datetime.strptime(recover_human, "%Y-%m-%d %H:%M:%S")
                     .replace(tzinfo=REF_TZ).timestamp() * 1000)
    delete = next(m for m in _LOG_LINE.finditer(clusterd)
                  if m.group(3) == "Job_report_collector.go" and m.group(4) == "57")
    # The delete log renders the raw int64 ReportInfo{RecoverTime CompleteTime FaultType}.
    assert "info: {%d 9223372036854775807 2}" % recover_ms in delete.group(6)
    delta = (_ts(delete.group(5)) - _sec(recover_human).replace(microsecond=0)).total_seconds()
    assert delta == 61.0, delta
    assert delta > 60


def test_hccl006_link_down_accompany_no_upgrade():
    scenario = _scenario("fault.mindcluster.hccl860b.006")
    fault_cm = _file(scenario, "fault-cm.yaml")
    assert "8C1F860B" in fault_cm
    assert "81078603" in fault_cm
    assert scenario.symptom["entry_codes"] == ["8C1F860B"]
    clusterd = _file(scenario, "clusterd.log")
    assert "retryProcessor cannot filter retry " in clusterd
    assert "retry_fault_processor.go:269" in clusterd
    assert "linkdownDevice map[node-a:" in clusterd
    assert "retry_fault_processor.go:285" in clusterd
    assert "add hccl error:" in clusterd
    assert "retry_fault_processor.go:290" in clusterd
    assert "add linkdown error:" in clusterd
    # hasLinkDown=true suppresses the RestartBusiness upgrade.
    assert "fault upgrade  to restartBusiness" not in clusterd
    # :269 prints the stored CM map BEFORE :288 sets ForceAdd on a local copy
    # (Go map index returns a copy; ForceAdd is json:"-" so CM values are
    # false). Only the :290 render of the local copy shows ForceAdd=true.
    line269 = next(m for m in _LOG_LINE.finditer(clusterd)
                   if m.group(3) == "retry_fault_processor.go" and m.group(4) == "269")
    line290 = next(m for m in _LOG_LINE.finditer(clusterd)
                   if m.group(3) == "retry_fault_processor.go" and m.group(4) == "290")
    assert "map[81078603:" in line269.group(6)
    assert line269.group(6).endswith(" false}]]")
    assert "add linkdown error: " in line290.group(6)
    assert line290.group(6).endswith(" true} ")


def test_hccl_component_log_sites_resolve_to_real_log_lines():
    if not CLONE.is_dir():
        pytest.skip(
            "pinned mind-cluster clone not available at "
            f"{configured_pin_root()}"
        )
    index: dict[str, list[Path]] = {}
    for path in CLONE.rglob("*"):
        if path.is_file() and path.suffix in (".go", ".py") and "vendor" not in path.parts:
            index.setdefault(path.name, []).append(path)
    for scenario in hccl_retry_scenarios():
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


def test_clone_constants_match_hccl_budgets():
    if not CLONE.is_dir():
        pytest.skip(
            "pinned mind-cluster clone not available at "
            f"{configured_pin_root()}"
        )
    constants = (CLONE / "component/clusterd/pkg/common/constant/constants.go").read_text(encoding="utf-8")
    const = (CLONE / "component/clusterd/pkg/common/constant/const.go").read_text(encoding="utf-8")
    collector = (CLONE / "component/clusterd/pkg/domain/faultdomain/collector/Job_report_collector.go").read_text(encoding="utf-8")
    assert 'HcclRetryFaultCode      = "8C1F860B"' in constants
    assert 'LinkDownFaultCode       = "81078603"' in constants
    assert "JobNotRecover               = int64(math.MaxInt64)" in constants
    assert "JobReportRecoverTimeout     = 10 * 1000" in constants
    assert "JobReportCompleteTimeout    = 30 * 1000" in constants
    assert "dataExpireTime = 60 * 1000" in collector
    assert 'HcclFaultType = "2"' in const
    assert 'NormalFaultType = "1"' in const
    assert 'RestartBusiness = "RestartBusiness"' in const


def test_hccl002_anchor_includes_ten_second_constant_and_both_windows():
    scenario = _scenario("fault.mindcluster.hccl860b.002")
    anchors = [
        (
            step.evidence.file,
            step.evidence.line,
            step.evidence.expected_text,
        )
        for step in scenario.chain.steps
        if step.evidence.kind == "source_anchor"
    ]

    assert any(
        file.endswith("/constants.go")
        and line == 85
        and expected == "JobReportRecoverTimeout     = 10 * 1000"
        for file, line, expected in anchors
    )
    assert any(
        file.endswith("/fault_utils.go")
        and line == 520
        and expected
        == "if time.Now().UnixMilli()-constant.JobReportRecoverTimeout "
        "<= faultDetail.RecoverTime {"
        for file, line, expected in anchors
    )
    assert any(
        file.endswith("/fault_utils.go")
        and line == 526
        and expected
        == "if faultDetail.FaultTime+constant.JobReportRecoverTimeout "
        ">= faultDetail.RecoverTime {"
        for file, line, expected in anchors
    )
    assert any(
        file.endswith("/fault_utils.go")
        and line == 529
        and expected == "return false"
        for file, line, expected in anchors
    )

    root = S1B5_ROOT_CAUSE_ANCHORS["hccl_recover_window_expired"]
    assert (root.line, root.expected_text) == (
        520,
        "if time.Now().UnixMilli()-constant.JobReportRecoverTimeout "
        "<= faultDetail.RecoverTime {",
    )


def test_hccl003_anchor_proves_annotation_lookup_and_retry_containment():
    scenario = _scenario("fault.mindcluster.hccl860b.003")
    anchors = [
        (step.evidence.line, step.evidence.expected_text)
        for step in scenario.chain.steps
        if step.evidence.file.endswith("/pg_util.go")
    ]

    assert anchors == [
        (
            100,
            "mindXConfig, exit := "
            "podGroup.Annotations[constant.RecoverStrategies]",
        ),
        (107, "if slices.Contains(strategyList, strategy) {"),
        (111, "return false"),
    ]
    root = S1B5_ROOT_CAUSE_ANCHORS["hccl_retry_annotation_missing"]
    assert (root.line, root.expected_text) == (
        100,
        "mindXConfig, exit := "
        "podGroup.Annotations[constant.RecoverStrategies]",
    )
