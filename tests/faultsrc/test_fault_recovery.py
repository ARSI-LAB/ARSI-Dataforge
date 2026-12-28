"""S1 third batch: fault-recovery family on pinned mind-cluster clusterd/taskd.

Six scenarios over one verified clusterd entry code (8C1F8608 device CQE fault,
DevCqeFaultCode) and six new source-anchored root types covering the two faces
of process recovery failure: recovery never armed (label off / HA switch off /
mindio missing) and recovery started but fell back (ranktable not ready / fault
persistent / agent report lost). All source anchors must resolve against the
pinned mind-cluster clone; the combined S0+S1 catalog (37 scenarios) must pass
the stage-aware budget gate and release entry.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

import pytest

from data_designer.pipelines.faultsrc import fd_layout, release
from data_designer.pipelines.faultsrc.error_sites import grade_for_anchor_kinds
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_REPOS,
    S0_VOCAB,
    S1B2_ENVIRONMENTAL_ROOT_TYPES,
    S1B2_FAMILIES,
    S1B2_VOCAB,
    S1B3_ENVIRONMENTAL_ROOT_TYPES,
    S1B3_ERROR_ANCHORS,
    S1B3_FAMILIES,
    S1B3_REPOS,
    S1B3_ROOT_CAUSE_ANCHORS,
    S1B3_STRATEGIES,
    S1B3_VERIFIED_CREDENTIALS,
    S1B3_VOCAB,
    make_s1b3_spec,
    s1b3_pins,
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
from data_designer.pipelines.faultsrc.split import build_split_plan
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.batch_manifest_expectations import expected_s1_count_through
from tests.faultsrc.fixtures import assert_logical_split_isolation

NEW_ROOT_TYPES = (
    "process_recover_label_off",
    "ha_switch_off",
    "mindio_missing",
    "ranktable_not_ready",
    "fault_persistent",
    "agent_report_lost",
)

MIND_CLUSTER_COMMIT = "97641a5566914158b9c0eb227c05a223d275e68d"
CLONE = pinned_repo("mind-cluster")


def _combined():
    return (
        list(build_scenarios())
        + list(inner_runtime_scenarios())
        + list(device_link_scenarios())
        + list(fault_recovery_scenarios())
    )


def test_s1b3_vocab_extends_s1b2_with_six_new_root_types():
    assert set(S1B3_VOCAB["root_cause_types"]) == set(S1B2_VOCAB["root_cause_types"]) | set(NEW_ROOT_TYPES)
    assert len(S1B3_VOCAB["root_cause_types"]) == 38
    assert S1B3_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1B3_VOCAB["locations"] == S0_VOCAB["locations"]


def test_s1b3_families_append_fault_recovery():
    assert S1B3_FAMILIES == S1B2_FAMILIES + ("fault-recovery",)


def test_s1b3_entry_code_has_source_and_doc_anchors():
    anchors = S1B3_ERROR_ANCHORS["8C1F8608"]
    kinds = [anchor.validate().kind for anchor in anchors]
    assert "source_anchor" in kinds
    assert "doc_anchor" in kinds
    assert grade_for_anchor_kinds(kinds) == "source-anchored"


def test_s1b3_source_anchors_reference_verified_mind_cluster_components():
    anchors = [
        a
        for group in S1B3_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B3_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for anchor in anchors:
        assert anchor.repo in ("clusterd", "taskd"), anchor.repo
        assert anchor.repo in S1B3_VERIFIED_CREDENTIALS
        assert S1B3_VERIFIED_CREDENTIALS[anchor.repo]["commit"] == MIND_CLUSTER_COMMIT
        assert isinstance(anchor.line, int) and anchor.line > 0, anchor.file


def test_s1b3_root_cause_anchors_cover_six_new_types_all_source():
    assert set(NEW_ROOT_TYPES) <= set(S1B3_ROOT_CAUSE_ANCHORS)
    for root_type in NEW_ROOT_TYPES:
        anchor = S1B3_ROOT_CAUSE_ANCHORS[root_type]
        anchor.validate()
        assert anchor.kind == "source_anchor", root_type
        assert anchor.repo in ("clusterd", "taskd"), root_type


def test_s1b3_environmental_allowlist_unchanged():
    # Every batch-3 root is source-anchored; no new environmental declaration.
    assert S1B3_ENVIRONMENTAL_ROOT_TYPES == S1B2_ENVIRONMENTAL_ROOT_TYPES


def test_s1b3_repos_extend_scope_without_touching_s0_freeze():
    assert {entry["repo"] for entry in S1B3_REPOS} == {"clusterd", "taskd"}
    for entry in S1B3_REPOS:
        assert entry["url"] == "https://gitee.com/ascend/mind-cluster"
    assert len(s1b3_pins(S1B3_VERIFIED_CREDENTIALS)) == 2
    assert len(make_s1b3_spec().pins) == 13
    assert len(S0_REPOS) == 11


def test_s1b3_scenarios_validate_against_s1b3_spec():
    scenarios = fault_recovery_scenarios()
    assert len(scenarios) == 6
    spec = make_s1b3_spec()
    for scenario in scenarios:
        assert scenario.family == "fault-recovery"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        validate_scenario(scenario, spec)


def test_s1b3_batch_budget_single_entry_code():
    scenarios = fault_recovery_scenarios()
    validate_s1_batch(scenarios, make_s1b3_spec())
    by_code: dict[str, list] = {}
    for scenario in scenarios:
        for code in scenario.symptom["entry_codes"]:
            by_code.setdefault(code, []).append(scenario)
    assert {code: len(group) for code, group in by_code.items()} == {"8C1F8608": 6}
    roots = {
        root
        for scenario in scenarios
        for root in scenario.root_cause.types
    }
    assert roots == set(NEW_ROOT_TYPES)
    assert {s.difficulty for s in scenarios} >= {"L1", "L2", "L3"}


def test_combined_catalog_passes_s1_gate_through_b3():
    combined = _combined()
    assert len(combined) == len(build_scenarios()) + expected_s1_count_through("S1-B3")
    validate_s1_catalog(combined, make_s1b3_spec())


def test_s1b3_strategy_is_method_level():
    text = S1B3_STRATEGIES["fault-recovery"]
    assert "8C1F8608" in text
    assert "insufficient_evidence" in text
    for section in (
        "## Entry symptom",
        "## Evidence checks (ordered)",
        "## Ruling out competing causes",
        "## Submission",
    ):
        assert section in text
    for scenario in fault_recovery_scenarios():
        assert scenario.scenario_id not in text


def test_s1b3_counterfactual_fixtures_all_pass():
    from data_designer.pipelines.faultsrc import counterfactual

    report = counterfactual.run_catalog(fault_recovery_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1b3_anchors_resolve_against_pinned_clone():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone is not configured or unavailable")
    anchors = [
        a
        for group in S1B3_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B3_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for scenario in fault_recovery_scenarios():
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
    recovery = {s.scenario_id for s in fault_recovery_scenarios()}
    assert recovery <= set(plan["search_train"]) | set(plan["validation"])
    assert_logical_split_isolation(combined, plan)


def test_release_accepts_combined_catalog_validator_override(tmp_path):
    combined = _combined()
    spec = make_s1b3_spec()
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
        ref_id="faultsrc-s1b3-test",
        version=1,
        strategies=S1B3_STRATEGIES,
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
    return next(s for s in fault_recovery_scenarios() if s.scenario_id == tid)


def _file(scenario, basename: str) -> str:
    suffix = "/" + fd_layout.fd_relative_path(scenario.scenario_id, basename)
    return next(text for path, text in scenario.evidence_files.items()
                if path.endswith(suffix))


def _ts(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f")


def test_all_six_evidence_carry_verified_entry_code():
    for scenario in fault_recovery_scenarios():
        assert "8C1F8608" in _file(scenario, "fault-cm.yaml"), scenario.scenario_id
        assert scenario.symptom["entry_codes"] == ["8C1F8608"]


def test_fr001_recovery_init_rejection_log_sequence():
    scenario = _scenario("fault.mindcluster.cqe8608.001")
    clusterd = _file(scenario, "clusterd.log")
    taskd = _file(scenario, "taskd.log")
    assert "fault_recover_service.go:223" in clusterd
    assert (
        "process-recovery initialization request rejected, "
        "jobId=job-cqe-001 status.code=403"
    ) in clusterd
    assert "recover_manager.py:133" in taskd
    assert (
        "recover initialization ended before subscription_started, status.code=403"
        in taskd
    )
    assert "ProcessRecoverEnable is off" not in taskd
    assert "process recover enable does not open" not in clusterd
    assert "mindio not found" not in taskd
    assert "high_availability_switch switch is off" not in taskd


def test_fr002_ha_timeout_window_arithmetic():
    scenario = _scenario("fault.mindcluster.cqe8608.002")
    taskd = _file(scenario, "taskd.log")
    match = re.search(
        r"recovery readiness wait elapsed (\d+)s without satisfying the gate; "
        r"destroy controller",
        taskd,
    )
    assert match, taskd
    window = int(match.group(1))
    assert window > 600, window
    assert window % 5 == 0, window
    for site in ("recover_manager.py:347", "recover_manager.py:130",
                 "recover_manager.py:356", "recover_manager.py:364"):
        assert site in taskd, site
    assert "mindio not found" not in taskd
    assert "ProcessRecoverEnable is off" not in taskd


def test_fr003_mindio_missing_early_return():
    scenario = _scenario("fault.mindcluster.cqe8608.003")
    taskd = _file(scenario, "taskd.log")
    assert "recover_manager.py:43" in taskd
    assert "mindio not found, process-rescheduling checkpoint-saving DO NOT work!" in taskd
    # import_flag=False returns at :343 before the :347 init log and init_clusterd.
    assert "init_grpc_process start to init process recover" not in taskd
    assert "init process recover succeed" not in taskd
    assert "ProcessRecoverEnable is off" not in taskd


def test_fr004_ranktable_immediate_failure_not_timeout():
    scenario = _scenario("fault.mindcluster.cqe8608.004")
    clusterd = _file(scenario, "clusterd.log")
    assert "check job-cqe-004 RankTableReady, RankTable ready failed" in clusterd
    assert "controller.go:1028" in clusterd
    assert "controller.go:1048" in clusterd
    assert "choose strategy:exit" in clusterd
    assert "RankTableReady timeout" not in clusterd
    assert "wait fault disappear timeout" not in clusterd
    assert "wait report recover strategy timeout" not in clusterd


def test_fr005_fault_persistence_arithmetic():
    scenario = _scenario("fault.mindcluster.cqe8608.005")
    clusterd = _file(scenario, "clusterd.log")
    assert "wait fault disappear timeout, jobId:job-cqe-005 timeUse=15 > 15 second" in clusterd
    assert "controller.go:1092" in clusterd
    assert "controller.go:915" in clusterd
    assert "wait fault recover timeout" in clusterd
    assert "fault disappear, jobId" not in clusterd
    fault_cm = _file(scenario, "fault-cm.yaml")
    stamps = re.findall(r'timestamp: "([^"]+)"', fault_cm)
    assert len(stamps) == 5, stamps
    deltas = [(_ts(b) - _ts(a)).total_seconds() for a, b in zip(stamps, stamps[1:])]
    assert deltas == [3.0, 3.0, 3.0, 3.0], deltas
    assert fault_cm.count("8C1F8608") >= 5


def test_fr006_report_timeout_window():
    scenario = _scenario("fault.mindcluster.cqe8608.006")
    clusterd = _file(scenario, "clusterd.log")
    taskd = _file(scenario, "taskd.log")
    assert "wait report recover strategy timeout, jobId=job-cqe-006" in clusterd
    assert "controller.go:1316" in clusterd
    assert "connection_check catch exception:" in taskd
    assert "recover_manager.py:179" in taskd
    assert "clear reset configmap success" in clusterd
    assert "kill master signal enqueue" in clusterd
    assert "choose strategy:" not in clusterd
    notify = next(m for m in _LOG_LINE.finditer(clusterd)
                  if m.group(3) == "fault_recover_service.go" and m.group(4) == "115")
    timeout = next(m for m in _LOG_LINE.finditer(clusterd)
                   if m.group(3) == "controller.go" and m.group(4) == "1316")
    delta = (_ts(timeout.group(5)) - _ts(notify.group(5))).total_seconds()
    assert delta == 900.0, delta


def test_fr002_ha_destroy_wallclock_matches_reported_window():
    # Expert N3: the :356 -> :364 wall-clock gap must equal the reported
    # readiness-wait window (605s = first 5s-step trigger past the 600s budget).
    scenario = _scenario("fault.mindcluster.cqe8608.002")
    taskd = _file(scenario, "taskd.log")
    check = next(m for m in _LOG_LINE.finditer(taskd)
                 if m.group(3) == "recover_manager.py" and m.group(4) == "356")
    destroy = next(m for m in _LOG_LINE.finditer(taskd)
                   if m.group(3) == "recover_manager.py" and m.group(4) == "364")
    window = int(
        re.search(r"recovery readiness wait elapsed (\d+)s", destroy.group(6)).group(1)
    )
    delta = (_ts(destroy.group(5)) - _ts(check.group(5))).total_seconds()
    assert delta == float(window), (delta, window)


def test_fr005_controller915_err_separator_matches_source():
    # Expert N2: controller.go:915 logs "err:%v", not "err=%v".
    scenario = _scenario("fault.mindcluster.cqe8608.005")
    clusterd = _file(scenario, "clusterd.log")
    line = next(m for m in _LOG_LINE.finditer(clusterd)
                if m.group(3) == "controller.go" and m.group(4) == "915")
    assert "err:wait fault disappear timeout" in line.group(6), line.group(6)
    assert "err=" not in line.group(6), line.group(6)
    # Expert N5: the err payload is the full wrapped error returned at
    # controller.go:1094-1095, not a truncated prefix.
    assert (
        "err:wait fault disappear timeout, jobId:job-cqe-005 timeUse=15 > 15 second"
        in line.group(6)
    ), line.group(6)


def test_entry_doc_anchor_quotes_readme_verbatim():
    # Expert N4: the doc anchor must quote text that literally exists in the
    # pinned README (line 57 guide title, line 59 entry URL).
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone is not configured or unavailable")
    doc = next(a for a in S1B3_ERROR_ANCHORS["8C1F8608"] if a.kind == "doc_anchor")
    readme = (CLONE / "README.md").read_text(encoding="utf-8").splitlines()
    quote = re.search(r"README\.md:57 (.+?) \(", doc.ref)
    assert quote, doc.ref
    assert quote.group(1) in readme[56], (quote.group(1), readme[56])
    url = re.search(r"https://\S+", doc.ref)
    assert url and url.group(0).rstrip(")") in readme[58], doc.ref


def test_component_log_sites_resolve_to_real_log_lines():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    index: dict[str, list[Path]] = {}
    for path in CLONE.rglob("*"):
        if path.is_file() and path.suffix in (".go", ".py") and "vendor" not in path.parts:
            index.setdefault(path.name, []).append(path)
    for scenario in fault_recovery_scenarios():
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


def test_clone_constants_match_reconstructed_budgets():
    if not CLONE.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    const = (CLONE / "component/clusterd/pkg/common/constant/const.go").read_text(encoding="utf-8")
    constants = (CLONE / "component/clusterd/pkg/common/constant/constants.go").read_text(encoding="utf-8")
    controller = (CLONE / "component/clusterd/pkg/application/recover/controller.go").read_text(encoding="utf-8")
    tconst = (CLONE / "component/taskd/taskd/python/toolkit/constants/constants.py").read_text(encoding="utf-8")
    assert 'DevCqeFaultCode         = "8C1F8608"' in constants
    assert "JobFaultDisappearRetryTimes = 5" in const
    assert "JobFaultCheckPeriod = 3" in const
    assert "reportTimeoutMinutes = 15" in controller
    assert "SLEEP_GAP = 5" in tconst
    assert "HIGH_AVAILABILITY_SWITCH_CHECK_TIMEOUT = 600" in tconst


def test_fr002_public_policy_distinguishes_ha_switch_off_from_readiness_timeout():
    scenario = _scenario("fault.mindcluster.cqe8608.002")
    policy_paths = [
        path
        for path in scenario.evidence_files
        if path.endswith("/configs/recovery-policy.yaml")
    ]
    assert len(policy_paths) == 1

    policy = scenario.evidence_files[policy_paths[0]]
    taskd = _file(scenario, "taskd.log")
    assert "high_availability_switch: off" in policy
    assert "readiness_timeout_seconds: 600" in policy
    assert "init process recover succeed" in taskd
    assert "recovery readiness wait elapsed 605s" in taskd
    assert "recovery policy high availability switch state" in (
        scenario.distinguishing_observables
    )
    assert (
        "explicit high_availability_switch=off state versus generic readiness timeout"
        in scenario.distinguishing_observables
    )


def test_fr004_orders_cqe_trigger_before_ranktable_failure_and_exit():
    scenario = _scenario("fault.mindcluster.cqe8608.004")
    steps = scenario.chain.steps

    assert [step.node for step in steps] == [
        "rc.cqe_fault_recovery_start",
        "rc.ranktable_false",
        "strategy_fallback_exit",
    ]
    assert [step.evidence.line for step in steps] == [431, 164, 958]
    assert [step.timestamp_ms for step in steps] == [1000, 2000, 3000]
    assert scenario.chain.root_step_index == 1
    assert scenario.chain.root_step.evidence.line == 164
    assert scenario.chain.root_node == "rc.ranktable_false"
    assert scenario.chain.root_node in scenario.removal.removed_nodes
