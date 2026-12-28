"""Contract tests for the minimal static S2 ACLNN MatMul/Convolution batch."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

import pytest

from data_designer.pipelines.faultsrc import fd_layout, source_pins, variants
from data_designer.pipelines.faultsrc import counterfactual
from data_designer.pipelines.faultsrc.scenarios import aclnn
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor
from data_designer.pipelines.faultsrc.validators import validate_scenario


MATMUL_ENTRY = "aclnn.matmul.param_invalid"
CONV_ENTRY = "aclnn.convolution.param_invalid"

TASK_IDS = (
    "fault.opaq.m01.001",
    "fault.opaq.m02.002",
    "fault.opaq.m03.003",
    "fault.opaq.c01.004",
    "fault.opaq.c02.005",
    "fault.opaq.c03.006",
)

ROOT_CAUSES = {
    "matmul_shape_contract_mismatch",
    "matmul_dtype_format_soc_capability_mismatch",
    "convolution_shape_attr_contract_mismatch",
    "convolution_dtype_format_soc_capability_mismatch",
}

ROOT_ANCHORS = {
    "fault.opaq.m01.001": (
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        202,
        "CheckShapeValid",
    ),
    "fault.opaq.m02.002": (
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        308,
        "CheckOutputShapeValid",
    ),
    "fault.opaq.m03.003": (
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        394,
        "CheckWeightNzShapeValid",
    ),
    "fault.opaq.c01.004": (
        "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
        1674,
        "CheckChannelAndGroups",
    ),
    "fault.opaq.c02.005": (
        "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
        753,
        "CheckParameterSizes",
    ),
    "fault.opaq.c03.006": (
        "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
        2107,
        "TemporarySoftwareLimitChecker::Check",
    ),
}


def _scenario(task_id: str):
    return next(
        scenario
        for scenario in aclnn.aclnn_scenarios()
        if scenario.scenario_id == task_id
    )


def _evidence(scenario, basename: str):
    suffix = "/" + fd_layout.fd_relative_path(scenario.scenario_id, basename)
    path = next(
        path
        for path in scenario.evidence_files
        if path.endswith(suffix)
    )
    return path, json.loads(scenario.evidence_files[path])


def test_aclnn_factory_returns_four_root_causes_over_six_static_scenarios():
    scenarios = aclnn.aclnn_scenarios()
    assert len(scenarios) == 6
    assert tuple(scenario.scenario_id for scenario in scenarios) == TASK_IDS
    assert set(aclnn.S2_ACLNN_ROOT_CAUSES) == ROOT_CAUSES
    assert {root for scenario in scenarios for root in scenario.root_cause.types} == ROOT_CAUSES

    by_entry = {
        code: [
            scenario
            for scenario in scenarios
            if code in scenario.symptom["entry_codes"]
        ]
        for code in (MATMUL_ENTRY, CONV_ENTRY)
    }
    assert {code: len(group) for code, group in by_entry.items()} == {
        MATMUL_ENTRY: 3,
        CONV_ENTRY: 3,
    }
    assert {scenario.difficulty for scenario in scenarios} == {"L1", "L2", "L3"}
    assert all(scenario.family == "operator-exec" for scenario in scenarios)
    assert all(scenario.track == "diagnosis-static" for scenario in scenarios)


def test_spec_and_batch_gate_accept_all_aclnn_scenarios():
    spec = aclnn.make_s2_aclnn_spec()
    scenarios = aclnn.aclnn_scenarios()
    spec.validate()
    for scenario in scenarios:
        validate_scenario(scenario, spec)
    aclnn.validate_s2_batch(scenarios, spec)


def test_source_pin_records_verified_commit_license_and_empty_build_facts():
    (pin,) = aclnn.make_s2_aclnn_spec().pins
    assert pin.repo == "cann/ops-nn"
    assert pin.url == "https://gitcode.com/cann/ops-nn"
    assert pin.commit == load_pin_entries()["cann/ops-nn"]["commit"]
    assert pin.license == "CANN Open Software License Agreement Version 2.0"
    assert (
        pin.license_sha256
        == "cb282ac2b66d7d6734c3fb354db792b28cf23ab29fbc16d5cfd8bd542bedeb1e"
    )
    assert pin.build_id == ""
    assert pin.version_string == ""


def test_entry_anchor_catalog_contains_exact_verified_entry_points():
    matmul = aclnn.S2_ACLNN_ENTRY_ANCHORS[MATMUL_ENTRY]
    convolution = aclnn.S2_ACLNN_ENTRY_ANCHORS[CONV_ENTRY]

    assert [
        (anchor.repo, anchor.file, anchor.line, anchor.function)
        for anchor in matmul
    ] == [
        (
            "cann/ops-nn",
            "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
            907,
            "aclnnMatmulGetWorkspaceSize",
        ),
        (
            "cann/ops-nn",
            "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
            951,
            "aclnnMatmulWeightNzGetWorkspaceSize",
        ),
    ]
    assert [
        (anchor.repo, anchor.file, anchor.line, anchor.function)
        for anchor in convolution
    ] == [
        (
            "cann/ops-nn",
            "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
            5576,
            "aclnnConvolutionGetWorkspaceSize",
        )
    ]


def test_each_chain_uses_exact_root_and_verified_entry_anchor():
    spec = aclnn.make_s2_aclnn_spec()
    for scenario in aclnn.aclnn_scenarios():
        file, line, function = ROOT_ANCHORS[scenario.scenario_id]
        root = scenario.chain.steps[0].evidence
        assert root.kind == "source_anchor"
        assert (root.repo, root.file, root.line, root.function) == (
            "cann/ops-nn",
            file,
            line,
            function,
        )
        entry_steps = [
            step
            for step in scenario.chain.steps
            if step.entry_code
        ]
        assert len(entry_steps) == 1
        assert entry_steps[0].evidence in spec.entry_anchors[entry_steps[0].entry_code]
        assert all(
            step.evidence.repo == "cann/ops-nn"
            for step in scenario.chain.steps
        )


def test_concluded_gold_and_negative_use_competing_root_families():
    for scenario in aclnn.aclnn_scenarios():
        gold = scenario.gold_submission()
        negative = scenario.negative_submission
        expected_status = (
            "insufficient_evidence" if scenario.ambiguous else "concluded"
        )
        assert gold["status"] == expected_status
        assert negative["status"] == "concluded"
        if not scenario.ambiguous:
            assert negative["root_cause_types"] != gold["root_cause_types"]
        assert set(negative["root_cause_types"]) <= set(scenario.competing_causes)
        assert len(scenario.competing_causes) >= 2


def test_every_scenario_retains_four_parseable_evidence_surfaces():
    expected_names = {
        "absence.json",
        "op_call.json",
        "platform.json",
        "tensor_contract.json",
    }
    for scenario in aclnn.aclnn_scenarios():
        names = {
            path.rsplit("/", 1)[-1]
            for path in scenario.evidence_files
        }
        assert names == expected_names
        catalog_ids = {entry["id"] for entry in scenario.evidence_catalog}
        assert {clue.id for clue in scenario.removal.retained_clues} == catalog_ids
        for basename in expected_names:
            _ = _evidence(scenario, basename)
            _path, payload = _
            assert payload


def test_matmul_shape_scenarios_distinguish_k_axis_from_output_numel():
    m01 = _scenario("fault.opaq.m01.001")
    contract = _evidence(m01, "tensor_contract.json")[1]
    assert contract["roles"]["self"]["shape"] == [64, 80]
    assert contract["roles"]["mat2"]["shape"] == [72, 32]
    assert contract["parameter_observations"]["k_axis"] == {
        "self": 80,
        "mat2": 72,
    }
    assert contract["roles"]["self"]["dtype"] == "float16"
    assert contract["roles"]["mat2"]["format"] == "ND"

    m02 = _scenario("fault.opaq.m02.002")
    contract = _evidence(m02, "tensor_contract.json")[1]
    assert contract["roles"]["self"]["shape"] == [64, 80]
    assert contract["roles"]["mat2"]["shape"] == [80, 32]
    assert contract["parameter_observations"]["k_axis"] == {
        "self": 80,
        "mat2": 80,
    }
    assert contract["parameter_observations"]["out_numel"] == {
        "expected": 2048,
        "actual": 1984,
    }
    assert contract["roles"]["out"]["shape"] == [64, 31]


def test_weight_nz_scenario_is_arch_capability_failure_with_valid_layout_facts():
    scenario = _scenario("fault.opaq.m03.003")
    op_call = _evidence(scenario, "op_call.json")[1]
    contract = _evidence(scenario, "tensor_contract.json")[1]
    platform = _evidence(scenario, "platform.json")[1]

    assert op_call["api"] == "aclnnMatmulWeightNzGetWorkspaceSize"
    assert op_call["stage_progress"]["executor_created"] is False
    assert contract["roles"]["mat2"]["storage_format"] == "FRACTAL_NZ"
    assert contract["roles"]["mat2"]["dtype"] == "float16"
    assert platform["npu_arch"] == "DAV_1001"
    assert platform["weight_nz_supported_arches"] == [
        "DAV_2201",
        "DAV_2002",
        "DAV_3510 series",
    ]
    assert platform["npu_arch"] not in platform["weight_nz_supported_arches"]
    assert scenario.difficulty == "L2"


def test_convolution_channel_group_facts_reject_only_the_equation():
    scenario = _scenario("fault.opaq.c01.004")
    contract = _evidence(scenario, "tensor_contract.json")[1]
    attributes = contract["attributes"]

    assert contract["roles"]["input"]["shape"] == [1, 32, 16, 16]
    assert contract["roles"]["weight"]["shape"] == [32, 8, 3, 3]
    assert attributes["groups"] == 8
    assert attributes["transposed"] is False
    assert contract["parameter_observations"]["channel_groups"] == {
        "input_channels": 32,
        "weight_channels": 8,
        "weight_channels_times_groups": 64,
    }
    assert contract["parameter_observations"]["output_channels"] == {
        "weight_channels": 8,
        "groups": 8,
    }


def test_convolution_stride_length_failure_has_legal_2d_channels_and_attrs():
    scenario = _scenario("fault.opaq.c02.005")
    contract = _evidence(scenario, "tensor_contract.json")[1]
    replay_stdout = "\n".join(view["stdout"] for view in scenario.replay_views)

    assert contract["roles"]["input"]["rank"] == 4
    assert contract["attributes"]["groups"] == 1
    assert contract["attributes"]["transposed"] is False
    assert contract["attributes"]["stride"] == [2]
    assert contract["parameter_observations"]["channel_groups"] == {
        "input_channels": 32,
        "weight_channels": 32,
        "weight_channels_times_groups": 32,
    }
    assert contract["parameter_observations"]["stride_length"] == {
        "actual": 1,
        "expected": 2,
    }
    assert contract["parameter_observations"]["dilation_length"] == {
        "actual": 2,
        "expected": 2,
    }
    assert "stride length 1, expected 2" in replay_stdout


def test_convolution_public_formats_are_nchw_before_root_evidence():
    for task_id in (
        "fault.opaq.c01.004",
        "fault.opaq.c02.005",
        "fault.opaq.c03.006",
    ):
        scenario = _scenario(task_id)
        contract = _evidence(scenario, "tensor_contract.json")[1]
        assert contract["roles"]["input"]["format"] == "NCHW"
        assert contract["roles"]["weight"]["format"] == "NCHW"
        assert contract["roles"]["output"]["format"] == "NCHW"
        assert contract["roles"]["bias"]["format"] == "ND"
        assert scenario.chain.steps[0].evidence.kind == "source_anchor"


def test_dav_3002_transposed_convolution_concludes_capability_mismatch():
    scenario = _scenario("fault.opaq.c03.006")
    contract = _evidence(scenario, "tensor_contract.json")[1]
    platform = _evidence(scenario, "platform.json")[1]
    op_call = _evidence(scenario, "op_call.json")[1]

    assert platform["npu_arch"] == "DAV_3002"
    assert platform["transposed_convolution_supported"] is False
    assert "runtime_capability_snapshot" not in platform
    assert "dav_3002_policy" not in platform
    assert contract["roles"]["input"]["rank"] == 4
    assert contract["attributes"]["transposed"] is True
    assert op_call["stage_progress"]["executor_created"] is False
    assert scenario.difficulty == "L3"
    assert scenario.ambiguous is False

    gold = scenario.gold_submission()
    assert gold["status"] == "concluded"
    assert gold["root_cause_types"] == [
        "convolution_dtype_format_soc_capability_mismatch"
    ]
    assert gold["root_cause_targets"] == ["convolution-op"]
    assert gold["domains"] == ["D4"]
    assert gold["requested_observations"] == []
    assert scenario.chain.steps[0].evidence.line == 2107
    assert scenario.chain.steps[0].evidence.expected_text == (
        "if (engine.params.transposed || inputDim != CONV_2D_DIM_SIZE) {"
    )


def test_valid_convolution_attr_lists_report_unambiguous_list_lengths():
    for task_id in ("fault.opaq.c01.004", "fault.opaq.c03.006"):
        scenario = _scenario(task_id)
        contract = _evidence(scenario, "tensor_contract.json")[1]
        observations = contract["parameter_observations"]

        assert contract["attributes"]["dilation"] == [1, 1]
        assert contract["attributes"]["stride"] == [1, 1]
        assert observations["dilation_length"] == {
            "actual": 2,
            "expected": 2,
        }
        assert observations["stride_length"] == {
            "actual": 2,
            "expected": 2,
        }
        assert "dilation_size" not in observations
        assert "stride_size" not in observations


def test_public_evidence_contains_no_authored_answer_tokens():
    forbidden_text = (
        "checker",
        "rejected_branch",
        "weight_nz_arch_unsupported",
        "dav_3002_transposed",
        "dav_3002_policy",
        "transposed_allowed",
        "first failing checker",
    ) + tuple(aclnn.S2_ACLNN_ROOT_CAUSES)
    forbidden_keys = {"valid", "checker", "rejected_branch", "checks"}

    def key_names(value):
        if isinstance(value, dict):
            for key, child in value.items():
                yield key.lower()
                yield from key_names(child)
        elif isinstance(value, list):
            for child in value:
                yield from key_names(child)

    for scenario in aclnn.aclnn_scenarios():
        public = {
            "evidence_catalog": list(scenario.evidence_catalog),
            "evidence_files": dict(scenario.evidence_files),
        }
        text = json.dumps(public, sort_keys=True).lower()
        for token in forbidden_text:
            assert token not in text, (scenario.scenario_id, token)
        payloads = [
            json.loads(content)
            for content in scenario.evidence_files.values()
        ]
        payloads.extend(scenario.evidence_catalog)
        assert not (set(key_names(payloads)) & forbidden_keys)

        op_call = _evidence(scenario, "op_call.json")[1]
        assert {"api", "phase", "return", "stage_progress"} <= set(op_call)
        assert "roles" in _evidence(scenario, "tensor_contract.json")[1]
        assert "npu_arch" in _evidence(scenario, "platform.json")[1]


def _ambiguous_c03():
    scenario = _scenario("fault.opaq.c03.006")
    return dataclasses.replace(
        scenario,
        ambiguous=True,
        requested_observations=(
            "live DAV_3002 convolution capability snapshot for transposed 2D convolution",
        ),
    )


def test_l3_may_be_concluded_from_source_capability_evidence():
    scenarios = list(aclnn.aclnn_scenarios())
    c03 = next(
        scenario
        for scenario in scenarios
        if scenario.scenario_id == "fault.opaq.c03.006"
    )
    assert c03.difficulty == "L3"
    assert c03.ambiguous is False
    assert c03.gold_submission()["status"] == "concluded"
    aclnn.validate_s2_batch(scenarios, aclnn.make_s2_aclnn_spec())


def test_l3_ambiguous_requires_concrete_competing_causes_and_evidence():
    scenarios = list(aclnn.aclnn_scenarios())
    ambiguous_index = next(
        index
        for index, scenario in enumerate(scenarios)
        if scenario.scenario_id == "fault.opaq.c03.006"
    )
    scenarios[ambiguous_index] = dataclasses.replace(
        _ambiguous_c03(),
        competing_causes=("one-label", "another-label"),
        distinguishing_observables=(),
    )

    with pytest.raises(ValueError, match="competing causes.*evidence"):
        aclnn.validate_s2_batch(
            scenarios,
            aclnn.make_s2_aclnn_spec(),
        )


def test_l3_ambiguous_rejects_request_already_present_in_public_evidence():
    scenarios = list(aclnn.aclnn_scenarios())
    ambiguous_index = next(
        index
        for index, scenario in enumerate(scenarios)
        if scenario.scenario_id == "fault.opaq.c03.006"
    )
    scenarios[ambiguous_index] = dataclasses.replace(
        _ambiguous_c03(),
        requested_observations=("DAV_3002",),
    )

    with pytest.raises(ValueError, match="already present"):
        aclnn.validate_s2_batch(
            scenarios,
            aclnn.make_s2_aclnn_spec(),
        )


def test_l3_ambiguous_rejects_unrelated_requested_observation():
    scenarios = list(aclnn.aclnn_scenarios())
    ambiguous_index = next(
        index
        for index, scenario in enumerate(scenarios)
        if scenario.scenario_id == "fault.opaq.c03.006"
    )
    scenarios[ambiguous_index] = dataclasses.replace(
        _ambiguous_c03(),
        requested_observations=("unrelated kernel event",),
    )

    with pytest.raises(ValueError, match="distinguishing observables"):
        aclnn.validate_s2_batch(
            scenarios,
            aclnn.make_s2_aclnn_spec(),
        )


def test_removed_artifacts_do_not_overlap_retained_clues():
    for scenario in aclnn.aclnn_scenarios():
        assert not (
            set(scenario.removal.removed_artifacts)
            & {clue.id for clue in scenario.removal.retained_clues}
        )
        assert set(scenario.removal.removed_content) <= set(
            scenario.removal.removed_artifacts
        )


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_counterfactual_fixtures_all_pass(task_id):
    scenario = _scenario(task_id)
    report = counterfactual.run_fixtures(scenario)
    assert report["unexecuted"] == []
    executed = {fixture["fixture_id"] for fixture in report["fixtures"]}
    assert {"root_reinsertion", "reference_consistency"} <= executed
    failed = [
        (fixture["fixture_id"], fixture.get("detail"))
        for fixture in report["fixtures"]
        if not fixture["passed"]
    ]
    assert failed == []


def test_exact_anchors_verify_against_pinned_wsl_clone():
    clone = pinned_repo("ops-nn")
    if not clone.is_dir():
        pytest.skip("pinned ops-nn clone is not configured or unavailable")
    scenario_anchors = [
        step.evidence
        for scenario in aclnn.aclnn_scenarios()
        for step in scenario.chain.steps
    ]
    for anchor in scenario_anchors:
        resolve_source_anchor(anchor, clone)
    source_pins.verify_source_pins(
        aclnn.make_s2_aclnn_spec().pins,
        {"cann/ops-nn": clone},
        scenario_anchors,
    )


def test_c02_005_distinguishes_tensor_rank_from_worker_rank():
    scenario = _scenario("fault.opaq.c02.005")

    assert "4D-input 2D convolution" in scenario.symptom["summary"]
    assert "worker rank-0" in scenario.symptom["summary"]
    removed = scenario.removal.removed_content["sealed-conv-stride-checker"]
    assert "input rank 4" in removed

    twin = variants.perturb_identifiers(scenario)
    assert "worker rank-2" in twin.symptom["summary"]
    assert "rank-6" not in twin.symptom["summary"]
    twin_removed = twin.removal.removed_content["sealed-conv-stride-checker"]
    assert "input rank 4" in twin_removed
    assert "input rank 6" not in twin_removed


def test_c03_006_concludes_capability_mismatch_from_public_evidence():
    scenario = _scenario("fault.opaq.c03.006")

    gold = scenario.gold_submission()
    assert gold["status"] == "concluded"
    assert gold["root_cause_types"] == [
        "convolution_dtype_format_soc_capability_mismatch"
    ]
    summary = scenario.causal_summary.lower()
    assert "dav_3002" in summary
    assert "transposed" in summary
    assert "cannot distinguish" not in summary
    assert "missing" not in summary
