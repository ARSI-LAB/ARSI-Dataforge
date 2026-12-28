"""S1 eleventh batch: ascend-operator ranktable/control-plane branches."""

from __future__ import annotations

from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

import pytest

from data_designer.pipelines.faultsrc import counterfactual, fd_layout
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_VOCAB,
    S1B10_ENVIRONMENTAL_ROOT_TYPES,
    S1B10_FAMILIES,
    S1B10_REPOS,
    S1B10_VERIFIED_CREDENTIALS,
    S1B10_VOCAB,
    S1B11_ENVIRONMENTAL_ROOT_TYPES,
    S1B11_ERROR_ANCHORS,
    S1B11_FAMILIES,
    S1B11_NEW_ROOT_TYPES,
    S1B11_REPOS,
    S1B11_ROOT_CAUSE_ANCHORS,
    S1B11_STRATEGIES,
    S1B11_VERIFIED_CREDENTIALS,
    S1B11_VOCAB,
    make_s1b11_spec,
)
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import validate_s1_batch
from data_designer.pipelines.faultsrc.scenarios.ranktable_control import (
    ranktable_control_scenarios,
)
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor
from data_designer.pipelines.faultsrc.validators import validate_scenario

CONTROL_SIGNATURE = "ascend-operator.ranktable.control"
MIND_CLUSTER = pinned_repo("mind-cluster")
EXPECTED_IDS = (
    "fault.mindcluster.opctl.001",
    "fault.mindcluster.opctl.002",
    "fault.mindcluster.opctl.003",
    "fault.mindcluster.opctl.004",
    "fault.mindcluster.opctl.005",
    "fault.mindcluster.opctl.006",
)
EXPECTED_ROOT_TYPES = (
    "ascendjob_validation_rejected",
    "ranktable_jobinfo_build_failed",
    "ranktable_generator_missing",
    "ranktable_configmap_unavailable",
    "ranktable_spblock_invalid_zero",
    "ranktable_timestamp_not_advanced",
)


def _scenario(root_type: str):
    matches = [
        scenario
        for scenario in ranktable_control_scenarios()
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


def test_s1b11_vocab_extends_s1b10_with_six_control_plane_roots():
    assert set(S1B11_VOCAB["root_cause_types"]) == (
        set(S1B10_VOCAB["root_cause_types"]) | set(EXPECTED_ROOT_TYPES)
    )
    assert len(S1B11_VOCAB["root_cause_types"]) == 83
    assert S1B11_VOCAB["root_cause_targets"] == (
        S1B10_VOCAB["root_cause_targets"] + ("ascendjob/train-job",)
    )
    assert S1B11_VOCAB["locations"] == (
        S1B10_VOCAB["locations"] + ("cluster/control-plane/ascend-operator",)
    )
    assert S1B11_NEW_ROOT_TYPES == EXPECTED_ROOT_TYPES


def test_s1b11_reuses_family_surface_and_adds_only_ascend_operator_pin():
    assert S1B11_FAMILIES == S1B10_FAMILIES
    assert S1B11_ENVIRONMENTAL_ROOT_TYPES == S1B10_ENVIRONMENTAL_ROOT_TYPES
    assert S1B11_REPOS == S1B10_REPOS + (
        {
            "repo": "ascend-operator",
            "url": "https://gitee.com/ascend/mind-cluster",
        },
    )
    assert S1B11_VERIFIED_CREDENTIALS["ascend-operator"] == {
        "commit": "97641a5566914158b9c0eb227c05a223d275e68d",
        "license": "Apache-2.0",
    }
    spec = make_s1b11_spec()
    assert len(spec.pins) == 14
    assert "ascend-operator@97641a5566914158b9c0eb227c05a223d275e68d" in {
        f"{pin.repo}@{pin.commit}" for pin in spec.pins
    }


def test_s1b11_control_signature_and_root_anchors_resolve():
    assert set(S1B11_ERROR_ANCHORS) == {CONTROL_SIGNATURE}
    anchors = S1B11_ERROR_ANCHORS[CONTROL_SIGNATURE]
    assert len(anchors) == 6
    assert {anchor.kind for anchor in anchors} == {"source_anchor"}
    assert {anchor.repo for anchor in anchors} == {"ascend-operator"}
    assert set(S1B11_ROOT_CAUSE_ANCHORS) == set(EXPECTED_ROOT_TYPES)

    if not MIND_CLUSTER.is_dir():
        pytest.skip("pinned mind-cluster clone not available")
    for anchor in anchors:
        resolve_source_anchor(anchor, MIND_CLUSTER)
    for root_type, anchor in S1B11_ROOT_CAUSE_ANCHORS.items():
        assert anchor.kind == "source_anchor", root_type
        assert anchor.repo == "ascend-operator", root_type
        resolve_source_anchor(anchor, MIND_CLUSTER)


def test_s1b11_anchors_point_at_frozen_control_plane_branches():
    if not MIND_CLUSTER.is_dir():
        pytest.skip("pinned mind-cluster clone not available")

    expected = {
        "ascendjob_validation_rejected": (
            "if err := r.validateJob(ascendjob); err != nil {"
        ),
        "ranktable_jobinfo_build_failed": "ji, err := r.newJobInfo(",
        "ranktable_generator_missing": (
            "if frame, err := mindxdlv1.GetJobFramework(ascendJob); err == nil {"
        ),
        "ranktable_configmap_unavailable": (
            "err := r.Get(context.TODO(), namespacedname, cm)"
        ),
        "ranktable_spblock_invalid_zero": (
            "spBlock, err := strconv.Atoi(spBlockStr)"
        ),
        "ranktable_timestamp_not_advanced": (
            "cm.Data[configmapVersion] = strconv.FormatUint(rtg.GetTimeStamp(), decimal)"
        ),
    }
    for root_type, source_text in expected.items():
        anchor = S1B11_ROOT_CAUSE_ANCHORS[root_type]
        line = (MIND_CLUSTER / anchor.file).read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()[anchor.line - 1]
        assert source_text in line, (root_type, anchor.file, anchor.line, line)


def test_s1b11_scenarios_validate_as_explicit_cluster_attach_extension():
    scenarios = ranktable_control_scenarios()
    assert tuple(scenario.scenario_id for scenario in scenarios) == EXPECTED_IDS
    assert {
        root for scenario in scenarios for root in scenario.root_cause.types
    } == set(EXPECTED_ROOT_TYPES)

    spec = make_s1b11_spec()
    for scenario in scenarios:
        assert scenario.family == "cluster-attach"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        assert scenario.symptom["entry_codes"] == [CONTROL_SIGNATURE]
        assert scenario.symptom["control_signature"] == CONTROL_SIGNATURE
        assert len(scenario.removal.retained_clues) >= 3
        validate_scenario(scenario, spec)

    with pytest.raises(ValueError, match="must not contain S0 family"):
        validate_s1_batch(scenarios, spec)
    validate_s1_batch(
        scenarios,
        spec,
        allowed_s0_families=("cluster-attach",),
    )
    assert {scenario.difficulty for scenario in scenarios} == {"L1", "L2", "L3"}


def test_validation_rejection_stops_reconcile_before_ranktable_generation():
    scenario = _scenario("ascendjob_validation_rejected")
    operator = _file(scenario, "ascend-operator.log")
    status = _file(scenario, "ascendjob-status.yaml")
    assert "AscendJob<default/train-job> failed validation" in operator
    assert "spec.replicaSpecs[worker].template.spec.containers[0].image" in operator
    assert "reason: ValidationFailed" in status
    assert "ranktable_generated=false" in status
    assert "create rtGenerator" not in operator


def test_jobinfo_failure_keeps_ranktable_pipeline_from_starting():
    scenario = _scenario("ranktable_jobinfo_build_failed")
    operator = _file(scenario, "ascend-operator.log")
    jobinfo = _file(scenario, "jobinfo.txt")
    assert "failed to generate ranktable for job<train-job> in namespace<default>" in operator
    assert "pod rank 2 has no device assignment" in operator
    assert "newJobInfo=error" in jobinfo
    assert "genRankTable=called" not in jobinfo


def test_missing_generator_distinguishes_framework_registration_from_jobinfo():
    scenario = _scenario("ranktable_generator_missing")
    operator = _file(scenario, "ascend-operator.log")
    trace = _file(scenario, "generator-trace.txt")
    assert "GetJobFramework failed" in operator
    assert "ranktable generaotor not found for job train-job" in operator
    assert "jobinfo_built=true" in trace
    assert "generator_registered=false" in trace
    assert "configmap_get=ok" in trace


def test_configmap_lookup_failure_is_not_a_generator_failure():
    scenario = _scenario("ranktable_configmap_unavailable")
    operator = _file(scenario, "ascend-operator.log")
    configmap = _file(scenario, "configmap-state.txt")
    assert 'configmaps "rings-config-train-job" not found' in operator
    assert "generator_registered=true" in configmap
    assert "jobinfo_built=true" in configmap
    assert "configmap_found=false" in configmap


def test_invalid_spblock_defaults_to_zero_and_collapses_logical_grouping():
    scenario = _scenario("ranktable_spblock_invalid_zero")
    annotations = _file(scenario, "job-annotations.yaml")
    rendering = _file(scenario, "superpod-rendering.txt")
    assert 'sp-block: "two"' in annotations
    assert "strconv.Atoi(\"two\")=error" in rendering
    assert "effective_sp_block=0" in rendering
    assert "rank-0..rank-15 logical_superpod_id=0" in rendering


def test_restart_timestamp_does_not_advance_after_ranktable_content_changes():
    scenario = _scenario("ranktable_timestamp_not_advanced")
    snapshots = _file(scenario, "configmap-snapshots.txt")
    observer = _file(scenario, "task-observer.log")
    assert "before_restart: hccl.json.sha256=1111 version=0" in snapshots
    assert "after_restart: hccl.json.sha256=2222 version=0" in snapshots
    assert "content_changed=true version_changed=false" in snapshots
    assert "version=0 unchanged; defer ranktable reload" in observer


def test_s1b11_strategy_adds_control_plane_branch_order():
    text = S1B11_STRATEGIES["cluster-attach"]
    assert CONTROL_SIGNATURE in text
    for field in (
        "validateJob",
        "newJobInfo",
        "GetJobFramework",
        "ConfigMap",
        "sp-block",
        "version",
    ):
        assert field in text
    assert "insufficient_evidence" in text
    for scenario in ranktable_control_scenarios():
        assert scenario.scenario_id not in text


def test_s1b11_counterfactual_fixtures_all_pass():
    report = counterfactual.run_catalog(ranktable_control_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


@pytest.mark.parametrize(
    "root_type",
    [
        "ascendjob_validation_rejected",
        "ranktable_generator_missing",
        "ranktable_configmap_unavailable",
        "ranktable_spblock_invalid_zero",
    ],
)
def test_job_level_operator_failures_target_job_and_operator_control_plane(root_type):
    scenario = _scenario(root_type)

    assert scenario.root_cause.targets == ("ascendjob/train-job",)
    assert scenario.root_cause.locations == (
        "cluster/control-plane/ascend-operator",
    )
    evidence = "\n".join(scenario.evidence_files.values())
    evidence += "\n" + "\n".join(
        str(entry.get("description", "")) for entry in scenario.evidence_catalog
    )
    assert "ascendjob/train-job" in evidence.lower()
    assert "cluster/control-plane/ascend-operator" in evidence.lower()
