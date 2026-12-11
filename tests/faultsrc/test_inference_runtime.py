"""S1-B12: MindIE-LLM request and callback lifecycle scenarios."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import counterfactual
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import validate_s1_batch
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor
from data_designer.pipelines.faultsrc.validators import validate_scenario

ENTRY_CODE = "mindie.request.lifecycle"
NEW_ROOT_TYPES = (
    "prefill_request_json_invalid",
    "prefill_response_callback_timeout",
    "prefill_decode_dispatch_failed",
    "prefill_infer_enqueue_rejected",
)
PRIMARY_ROOT_TYPES = NEW_ROOT_TYPES[:3]
FORBIDDEN_OLD_MECHANISMS = (
    "callback_registered",
    "prefill_schema_revision",
)
EXPECTED_IDS = (
    "fault.mindie.flow.001",
    "fault.mindie.flow.002",
    "fault.mindie.flow.003",
)
MINDIE_REPO = Path("/tmp/ascend-pins/mindie-llm")


def _required(name: str):
    value = getattr(ascend, name, None)
    assert value is not None, f"missing Ascend S1B12 surface {name}"
    return value


def _scenarios():
    module = importlib.import_module(
        "data_designer.pipelines.faultsrc.scenarios.inference_runtime"
    )
    return module.inference_runtime_scenarios()


def test_s1b12_vocab_extends_s1b11_with_three_request_lifecycle_roots():
    previous = _required("S1B11_VOCAB")
    vocab = _required("S1B12_VOCAB")
    assert set(vocab["root_cause_types"]) == (
        set(previous["root_cause_types"]) | set(NEW_ROOT_TYPES)
    )
    assert len(vocab["root_cause_types"]) == 87
    assert _required("S1B12_NEW_ROOT_TYPES") == NEW_ROOT_TYPES
    assert vocab["root_cause_targets"] == ascend.S0_VOCAB["root_cause_targets"]
    assert vocab["locations"] == ascend.S0_VOCAB["locations"]


def test_s1b12_pins_exact_public_mindie_repository():
    repos = _required("S1B12_REPOS")
    credentials = _required("S1B12_VERIFIED_CREDENTIALS")
    entries = [entry for entry in repos if entry["repo"] == "MindIE-LLM"]
    assert entries == [
        {
            "repo": "MindIE-LLM",
            "url": "https://gitcode.com/Ascend/MindIE-LLM",
        }
    ]
    assert credentials["MindIE-LLM"] == {
        "commit": "1c18b4b7b907b07025a79f9868c32a0f98c2a8a4",
        "license": "MulanPSL-2.0",
    }

    spec = _required("make_s1b12_spec")()
    pin = next(item for item in spec.pins if item.repo == "MindIE-LLM")
    assert pin.url == entries[0]["url"]
    assert pin.commit == credentials["MindIE-LLM"]["commit"]
    assert pin.license == "MulanPSL-2.0"


def test_s1b12_entry_and_root_anchors_resolve_against_pinned_clone():
    anchors = _required("S1B12_ERROR_ANCHORS")[ENTRY_CODE]
    roots = _required("S1B12_ROOT_CAUSE_ANCHORS")
    assert len(anchors) == 4
    assert set(roots) == set(NEW_ROOT_TYPES)
    assert {anchor.kind for anchor in anchors} == {"source_anchor"}
    assert {anchor.repo for anchor in anchors} == {"MindIE-LLM"}
    assert {anchor.repo for anchor in roots.values()} == {"MindIE-LLM"}

    if not MINDIE_REPO.is_dir():
        pytest.skip("pinned MindIE-LLM clone not available")
    for anchor in anchors:
        resolve_source_anchor(anchor, MINDIE_REPO)
    for anchor in roots.values():
        resolve_source_anchor(anchor, MINDIE_REPO)


def test_s1b12_anchors_name_the_frozen_public_branches():
    roots = _required("S1B12_ROOT_CAUSE_ANCHORS")
    expected = {
        "prefill_request_json_invalid": (
            "src/server/endpoint/single_llm_req_handler/"
            "single_llm_prefill_req_handler.cpp",
            98,
            "SingleLLMPrefillReqHandler::GetContextJsonBody",
        ),
        "prefill_response_callback_timeout": (
            "src/server/endpoint/single_llm_req_handler/"
            "single_llm_prefill_req_handler.cpp",
            70,
            "SingleLLMPrefillReqHandler::Process",
        ),
        "prefill_decode_dispatch_failed": (
            "src/server/endpoint/grpc_wrapper/dmi_msg_sender.cpp",
            75,
            "DecodeRequestSender::SendDecodeRequestMsg",
        ),
        "prefill_infer_enqueue_rejected": (
            "src/server/endpoint/single_llm_req_handler/"
            "single_llm_prefill_req_handler.cpp",
            52,
            "SingleLLMPrefillReqHandler::Process",
        ),
    }
    assert {
        root_type: (anchor.file, anchor.line, anchor.function)
        for root_type, anchor in roots.items()
    } == expected


def test_s1b12_scenarios_are_source_anchored_and_cover_l1_to_l3():
    scenarios = _scenarios()
    spec = _required("make_s1b12_spec")()
    assert tuple(scenario.scenario_id for scenario in scenarios) == EXPECTED_IDS
    assert {
        root for scenario in scenarios for root in scenario.root_cause.types
    } == set(PRIMARY_ROOT_TYPES)
    assert {scenario.difficulty for scenario in scenarios} == {"L1", "L2", "L3"}

    for scenario in scenarios:
        assert scenario.family == "inference-runtime"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        assert scenario.symptom["entry_codes"] == [ENTRY_CODE]
        assert len(scenario.removal.retained_clues) >= 3
        assert scenario.gold_submission()["root_cause_types"] != scenario.negative_submission[
            "root_cause_types"
        ]
        validate_scenario(scenario, spec)

    validate_s1_batch(scenarios, spec)


def test_s1b12_counterfactual_fixtures_all_pass():
    report = counterfactual.run_catalog(_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1b12_public_surfaces_exclude_unsupported_mechanisms():
    spec = _required("make_s1b12_spec")()
    public_text = []
    for scenario in _scenarios():
        public_text.extend(
            (
                scenario.causal_summary,
                json.dumps(scenario.symptom, ensure_ascii=False, sort_keys=True),
                json.dumps(
                    scenario.evidence_catalog,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                json.dumps(
                    scenario.evidence_files,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                json.dumps(
                    scenario.replay_views,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                json.dumps(
                    scenario.removal.removed_content,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )
        )
    public_text.append(ascend.S1B12_STRATEGIES["inference-runtime"])
    rendered = "\n".join(public_text).lower()
    for mechanism in FORBIDDEN_OLD_MECHANISMS:
        assert mechanism not in rendered


def test_s1b12_public_evidence_uses_pinned_branch_signatures():
    rendered = "\n".join(
        text
        for scenario in _scenarios()
        for text in (
            *scenario.evidence_files.values(),
            *(entry.get("expected", "") for entry in scenario.evidence_catalog),
        )
    )
    assert "JSON_PARSE_ERROR" in rendered
    assert "Call response callback timeout!" in rendered
    assert "Failed to send decode request msg because[" in rendered


def test_s1b12_flow003_places_decode_dispatch_after_callback_wait():
    scenario = next(
        item for item in _scenarios() if item.scenario_id == "fault.mindie.flow.003"
    )
    rendered = json.dumps(
        {
            "evidence": scenario.evidence_files,
            "absence_signals": scenario.removal.absence_signals,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    assert "callback_wait_entered=true" in rendered
    assert "response_callback=delivered_within_timeout" in rendered
    assert "decode_dispatch_after_callback=true" in rendered
    assert "no local response-callback wait is entered" not in rendered
    assert "no-local-callback-timeout" not in rendered


def test_s1b12_flow002_excludes_impossible_pre_wait_dispatch_negative():
    scenario = next(
        item for item in _scenarios() if item.scenario_id == "fault.mindie.flow.002"
    )
    assert "prefill_decode_dispatch_failed" not in scenario.competing_causes
    assert "prefill_infer_enqueue_rejected" in scenario.competing_causes
    assert scenario.negative_submission["root_cause_types"] == [
        "prefill_request_json_invalid"
    ]
