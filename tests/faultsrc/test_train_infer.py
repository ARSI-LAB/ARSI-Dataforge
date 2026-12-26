"""S1-B13: MindSpeed-RL train/inference integration scenarios."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

import pytest

from data_designer.pipelines.faultsrc import counterfactual
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import validate_s1_batch
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor
from data_designer.pipelines.faultsrc.validators import validate_scenario

ENTRY_CODE = "mindspeed.train_infer.sync"
NEW_ROOT_TYPES = (
    "vllm_weight_container_config_invalid",
    "infer_parallel_config_invalid",
    "megatron_weight_adaptor_unsupported_arch",
)
FORBIDDEN_OLD_MECHANISMS = (
    "checkpoint_mode",
    "infer_only",
    "writer_phase",
    "loader_phase",
    "short_write",
    "tensor parallel group split failure",
    "successful peer tensor-parallel split",
    "could not be split",
    "tensor-parallel split rejected",
    "it can be split",
    "actorhybridworker.exit_infer_mode",
    "update=ok",
    "vllm_engine.py",
    "sync_model_weights",
    "megatron_weight_loaders.py",
    "_get_model_weight_loader",
)
EXPECTED_IDS = (
    "fault.mindspeed.flow.001",
    "fault.mindspeed.flow.002",
    "fault.mindspeed.flow.003",
)
MINDSPEED_RL_REPO = pinned_repo("mindspeed-rl")


def _required(name: str):
    value = getattr(ascend, name, None)
    assert value is not None, f"missing Ascend S1B13 surface {name}"
    return value


def _scenarios():
    module = importlib.import_module(
        "data_designer.pipelines.faultsrc.scenarios.train_infer"
    )
    return module.train_infer_scenarios()


def test_s1b13_vocab_extends_s1b12_with_three_train_infer_roots():
    previous = _required("S1B12_VOCAB")
    vocab = _required("S1B13_VOCAB")
    assert set(vocab["root_cause_types"]) == (
        set(previous["root_cause_types"]) | set(NEW_ROOT_TYPES)
    )
    assert len(vocab["root_cause_types"]) == 90
    assert _required("S1B13_NEW_ROOT_TYPES") == NEW_ROOT_TYPES
    assert vocab["root_cause_targets"] == previous["root_cause_targets"]
    assert vocab["locations"] == previous["locations"]


def test_s1b13_pins_exact_public_mindspeed_rl_repository():
    repos = _required("S1B13_REPOS")
    credentials = _required("S1B13_VERIFIED_CREDENTIALS")
    entries = [entry for entry in repos if entry["repo"] == "MindSpeed-RL"]
    assert entries == [
        {
            "repo": "MindSpeed-RL",
            "url": "https://gitcode.com/Ascend/MindSpeed-RL",
        }
    ]
    assert credentials["MindSpeed-RL"] == {
        "commit": load_pin_entries()["MindSpeed-RL"]["commit"],
        "license": "MIT",
    }

    spec = _required("make_s1b13_spec")()
    pin = next(item for item in spec.pins if item.repo == "MindSpeed-RL")
    assert pin.url == entries[0]["url"]
    assert pin.commit == credentials["MindSpeed-RL"]["commit"]
    assert pin.license == "MIT"


def test_s1b13_entry_and_root_anchors_resolve_against_pinned_clone():
    anchors = _required("S1B13_ERROR_ANCHORS")[ENTRY_CODE]
    roots = _required("S1B13_ROOT_CAUSE_ANCHORS")
    assert len(anchors) == 3
    assert set(roots) == set(NEW_ROOT_TYPES)
    assert {anchor.kind for anchor in anchors} == {"source_anchor"}
    assert {anchor.repo for anchor in anchors} == {"MindSpeed-RL"}
    assert {anchor.repo for anchor in roots.values()} == {"MindSpeed-RL"}

    if not MINDSPEED_RL_REPO.is_dir():
        pytest.skip("pinned MindSpeed-RL clone not available")
    for anchor in anchors:
        resolve_source_anchor(anchor, MINDSPEED_RL_REPO)
    for anchor in roots.values():
        resolve_source_anchor(anchor, MINDSPEED_RL_REPO)


def test_s1b13_anchors_name_the_frozen_public_branches():
    roots = _required("S1B13_ROOT_CAUSE_ANCHORS")
    expected = {
        "vllm_weight_container_config_invalid": (
            "mindspeed_rl/workers/resharding/vllm_weight_container.py",
            154,
            "MegatronStyleVllmWeightContainer._validate_parallel_config",
        ),
        "infer_parallel_config_invalid": (
            "mindspeed_rl/models/rollout/vllm_adapter/vllm_parallel_state.py",
            171,
            "get_allgather_tp_group_ranks",
        ),
        "megatron_weight_adaptor_unsupported_arch": (
            "mindspeed_rl/workers/resharding/megatron_sharding_manager.py",
            74,
            "MegatronShardingManager.__init__",
        ),
    }
    assert {
        root_type: (anchor.file, anchor.line, anchor.function)
        for root_type, anchor in roots.items()
    } == expected
    assert roots["infer_parallel_config_invalid"].expected_text == (
        "if train_tensor_model_parallel_size < "
        "infer_tensor_model_parallel_size or "
        "train_tensor_model_parallel_size % "
        "infer_tensor_model_parallel_size != 0:\n"
        "            raise ValueError(\n"
        '                f"Can\'t gather train tp size '
        '{train_tensor_model_parallel_size} to infer tp size '
        '{infer_tensor_model_parallel_size}")'
    )
    assert roots["vllm_weight_container_config_invalid"].expected_text == (
        'raise ValueError("infer_pp_size != 1 not supported yet")'
    )
    assert roots["vllm_weight_container_config_invalid"].expected_guard == (
        "if self._infer_pp_size != 1:"
    )
    assert roots["infer_parallel_config_invalid"].expected_guard == ""
    entry_anchors = _required("S1B13_ERROR_ANCHORS")[ENTRY_CODE]
    entry_anchor = next(
        anchor for anchor in entry_anchors if anchor.line == 172
    )
    assert entry_anchor.file == (
        "mindspeed_rl/models/rollout/vllm_adapter/vllm_parallel_state.py"
    )
    assert entry_anchor.function == "get_allgather_tp_group_ranks"
    assert entry_anchor.expected_text == (
        "raise ValueError(\n"
        '                f"Can\'t gather train tp size '
        '{train_tensor_model_parallel_size} to infer tp size '
        '{infer_tensor_model_parallel_size}")'
    )
    assert entry_anchor.expected_guard == (
        "if train_tensor_model_parallel_size < "
        "infer_tensor_model_parallel_size or "
        "train_tensor_model_parallel_size % "
        "infer_tensor_model_parallel_size != 0:"
    )
    weight_adaptor_anchor = next(
        anchor for anchor in entry_anchors if anchor.line == 730
    )
    assert weight_adaptor_anchor.file == (
        "mindspeed_rl/workers/resharding/weight_adaptor.py"
    )
    assert weight_adaptor_anchor.function == "get_weight_adaptor"
    assert weight_adaptor_anchor.expected_text == (
        'raise ValueError(f"Model architectures {arch} are not supported for now.")'
    )
    assert roots["megatron_weight_adaptor_unsupported_arch"].expected_text == (
        "weight_adaptor = get_weight_adaptor("
        "self.inference_engine.model.__class__.__name__)"
    )


def test_s1b13_scenarios_are_source_anchored_and_cover_l1_to_l3():
    scenarios = _scenarios()
    spec = _required("make_s1b13_spec")()
    assert tuple(scenario.scenario_id for scenario in scenarios) == EXPECTED_IDS
    assert {
        root for scenario in scenarios for root in scenario.root_cause.types
    } == set(NEW_ROOT_TYPES)
    assert {scenario.difficulty for scenario in scenarios} == {"L1", "L2", "L3"}

    for scenario in scenarios:
        assert scenario.family == "train-infer-integration"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        assert scenario.symptom["entry_codes"] == [ENTRY_CODE]
        assert len(scenario.removal.retained_clues) >= 3
        assert scenario.gold_submission()["root_cause_types"] != scenario.negative_submission[
            "root_cause_types"
        ]
        validate_scenario(scenario, spec)

    validate_s1_batch(scenarios, spec)


def test_s1b13_flow002_negative_control_describes_weight_adaptor_failure():
    scenario = next(
        item for item in _scenarios() if item.scenario_id == "fault.mindspeed.flow.002"
    )
    negative = scenario.negative_submission

    assert negative["root_cause_types"] == [
        "megatron_weight_adaptor_unsupported_arch"
    ]
    assert "weight adaptor" in negative["causal_summary"].lower()
    assert "architecture" in negative["causal_summary"].lower()


def test_s1b13_counterfactual_fixtures_all_pass():
    report = counterfactual.run_catalog(_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1b13_public_surfaces_exclude_unsupported_mechanisms():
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
    public_text.append(ascend.S1B13_STRATEGIES["train-infer-integration"])
    rendered = "\n".join(public_text).lower()
    for mechanism in FORBIDDEN_OLD_MECHANISMS:
        assert mechanism not in rendered


def test_s1b13_public_evidence_uses_pinned_branch_signatures():
    rendered = "\n".join(
        text
        for scenario in _scenarios()
        for text in (
            *scenario.evidence_files.values(),
            *(entry.get("expected", "") for entry in scenario.evidence_catalog),
        )
    )
    json_records = [
        json.loads(text)
        for scenario in _scenarios()
        for path, text in scenario.evidence_files.items()
        if path.endswith(".json")
    ]
    assert "ActorHybridWorker._build_sharding_manager" in rendered
    assert "MegatronShardingManager.__init__" in rendered
    assert "MegatronStyleVllmWeightContainer._validate_parallel_config" in rendered
    assert any(record.get("infer_pp_size") == 2 for record in json_records)
    assert "infer_pp_size != 1 not supported yet" in rendered
    assert "get_weight_adaptor" in rendered
    assert any(
        record.get("vllm_model.__class__.__name__") == "MixtralForCausalLM"
        for record in json_records
    )
    assert "WEIGHT_ADAPTOR_REGISTRY" in rendered
    assert "Can't gather train tp size 8 to infer tp size 3" in rendered
    assert "Can't split train tp size 8 to infer tp size 3" not in rendered
    assert (
        "Model architectures MixtralForCausalLM are not supported for now."
        in rendered
    )
    assert "Supported architectures: ['LlamaForCausalLM'" not in rendered


def test_s1b13_flow001_uses_reachable_weight_container_validation():
    scenario = next(
        item for item in _scenarios() if item.scenario_id == "fault.mindspeed.flow.001"
    )
    rendered = "\n".join(
        (
            *scenario.evidence_files.values(),
            *(entry.get("expected", "") for entry in scenario.evidence_catalog),
        )
    )
    config = json.loads(
        next(
            text
            for path, text in scenario.evidence_files.items()
            if path.endswith("weight-container-config.json")
        )
    )
    assert "ActorHybridWorker._build_sharding_manager" in rendered
    assert "MegatronShardingManager.__init__" in rendered
    assert "MegatronStyleVllmWeightContainer._validate_parallel_config" in rendered
    assert config["infer_pp_size"] == 2
    assert "infer_pp_size != 1 not supported yet" in rendered
    assert "exit_infer_mode" not in rendered
    assert "actor.update=ok" not in rendered


def test_s1b13_flow003_fails_during_sharding_manager_construction():
    scenario = next(
        item for item in _scenarios() if item.scenario_id == "fault.mindspeed.flow.003"
    )
    rendered = "\n".join(scenario.evidence_files.values())
    assert "ActorHybridWorker._build_sharding_manager" in rendered
    assert "MegatronShardingManager.__init__" in rendered
    assert "weight_adaptor = get_weight_adaptor(" in rendered
    assert "WEIGHT_ADAPTOR_REGISTRY" in rendered
    assert "vllm_engine.py" not in rendered
    assert "sync_model_weights" not in rendered
    assert "megatron_weight_loaders.py" not in rendered
    assert "_get_model_weight_loader" not in rendered
    rejection_anchor = scenario.chain.steps[1].evidence
    assert rejection_anchor.file == (
        "mindspeed_rl/workers/resharding/weight_adaptor.py"
    )
    assert rejection_anchor.line == 730
    assert rejection_anchor.function == "get_weight_adaptor"
    assert rejection_anchor.expected_text == (
        'raise ValueError(f"Model architectures {arch} are not supported for now.")'
    )
