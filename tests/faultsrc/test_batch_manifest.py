"""S1 manifest: one registry for batch inventory and delta validation."""

from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace

import pytest

from data_designer.pipelines.faultsrc import api, release
from data_designer.pipelines.faultsrc.scenarios import batch_manifest
from data_designer.pipelines.faultsrc.scenarios.ascend import make_s1b13_spec
from data_designer.pipelines.faultsrc.scenarios.catalog import validate_s1_catalog
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
    S1_BATCH_MANIFEST,
    all_s1_scenarios,
    pin_fingerprints,
    validate_batch_delta,
)
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import validate_s1_batch


EXPECTED_IDS = {
    "S1-B1": (
        "fault.cann.mem207001.001",
        "fault.cann.mem207001.002",
        "fault.cann.mem207001.003",
        "fault.cann.ee1023.001",
        "fault.cann.ee1023.002",
        "fault.cann.ee1023.003",
    ),
    "S1-B2": (
        "fault.driver.el0020.001",
        "fault.driver.el0020.002",
        "fault.driver.el0020.003",
        "fault.driver.el0018.001",
        "fault.driver.el0018.002",
        "fault.driver.el0018.003",
    ),
    "S1-B3": (
        "fault.mindcluster.cqe8608.001",
        "fault.mindcluster.cqe8608.002",
        "fault.mindcluster.cqe8608.003",
        "fault.mindcluster.cqe8608.004",
        "fault.mindcluster.cqe8608.005",
        "fault.mindcluster.cqe8608.006",
    ),
    "S1-B4": (
        "fault.mindcluster.uce1801.001",
        "fault.mindcluster.uce1801.002",
        "fault.mindcluster.uce1801.003",
        "fault.mindcluster.uce1801.004",
        "fault.mindcluster.uce1801.005",
        "fault.mindcluster.uce1801.006",
    ),
    "S1-B5": (
        "fault.mindcluster.hccl860b.001",
        "fault.mindcluster.hccl860b.002",
        "fault.mindcluster.hccl860b.003",
        "fault.mindcluster.hccl860b.004",
        "fault.mindcluster.hccl860b.005",
        "fault.mindcluster.hccl860b.006",
    ),
    "S1-B6": (
        "fault.mindcluster.aic8009.001",
        "fault.mindcluster.aic8009.002",
        "fault.mindcluster.aic8009.003",
        "fault.mindcluster.aic8009.004",
        "fault.mindcluster.aic8009.005",
        "fault.mindcluster.aic8009.006",
    ),
    "S1-B7": (
        "fault.mindcluster.ld8603.001",
        "fault.mindcluster.ld8603.002",
        "fault.mindcluster.ld8603.003",
        "fault.mindcluster.ld8603.004",
        "fault.mindcluster.ld8603.005",
        "fault.mindcluster.ld8603.006",
    ),
    "S1-B8": (
        "fault.mindcluster.swld0852.001",
        "fault.mindcluster.swld0852.002",
        "fault.mindcluster.swld0852.003",
        "fault.mindcluster.swld0852.004",
        "fault.mindcluster.swld0852.005",
    ),
    "S1-B9": (
        "fault.mindcluster.hostcqe4c1f.001",
        "fault.mindcluster.hostcqe4c1f.002",
        "fault.mindcluster.hostcqe4c1f.003",
        "fault.mindcluster.hostcqe4c1f.004",
    ),
    "S1-B10": (
        "fault.mindcluster.taskdflow.001",
        "fault.mindcluster.taskdflow.002",
        "fault.mindcluster.taskdflow.003",
        "fault.mindcluster.taskdflow.004",
        "fault.mindcluster.taskdflow.005",
        "fault.mindcluster.taskdflow.006",
    ),
    "S1-B11": (
        "fault.mindcluster.opctl.001",
        "fault.mindcluster.opctl.002",
        "fault.mindcluster.opctl.003",
        "fault.mindcluster.opctl.004",
        "fault.mindcluster.opctl.005",
        "fault.mindcluster.opctl.006",
    ),
    "S1-B12": (
        "fault.mindie.flow.001",
        "fault.mindie.flow.002",
        "fault.mindie.flow.003",
    ),
    "S1-B13": (
        "fault.mindspeed.flow.001",
        "fault.mindspeed.flow.002",
        "fault.mindspeed.flow.003",
    ),
}


def test_manifest_freezes_current_s1_inventory():
    assert [batch.batch_id for batch in S1_BATCH_MANIFEST] == list(EXPECTED_IDS)
    assert [batch.expected_count for batch in S1_BATCH_MANIFEST] == [
        len(EXPECTED_IDS[batch_id]) for batch_id in EXPECTED_IDS
    ]
    for batch in S1_BATCH_MANIFEST:
        assert batch.expected_ids == EXPECTED_IDS[batch.batch_id]
        generated = batch.factory()
        assert tuple(scenario.scenario_id for scenario in generated) == batch.expected_ids
        assert {scenario.family for scenario in generated} == {batch.family}
        assert {
            root for scenario in generated for root in scenario.root_cause.types
        } == set(batch.root_types)
        assert {
            code
            for scenario in generated
            for code in scenario.symptom.get("entry_codes", ())
        } == set(batch.entry_codes)

    scenarios = all_s1_scenarios()
    expected_total = sum(batch.expected_count for batch in S1_BATCH_MANIFEST)
    assert len(scenarios) == expected_total
    assert len({scenario.scenario_id for scenario in scenarios}) == expected_total


def test_manifest_pin_fingerprints_match_each_batch_spec():
    for batch in S1_BATCH_MANIFEST:
        assert pin_fingerprints(batch.spec_factory()) == batch.expected_pins
        assert len(batch.expected_pins) == len(set(batch.expected_pins))
        assert all("@" in fingerprint for fingerprint in batch.expected_pins)


def test_manifest_freezes_b13_root_cause_source_contracts():
    batch = next(item for item in S1_BATCH_MANIFEST if item.batch_id == "S1-B13")
    expected = (
        (
            "vllm_weight_container_config_invalid",
            "mindspeed_rl/workers/resharding/vllm_weight_container.py",
            154,
            "MegatronStyleVllmWeightContainer._validate_parallel_config",
            'raise ValueError("infer_pp_size != 1 not supported yet")',
            "if self._infer_pp_size != 1:",
        ),
        (
            "infer_parallel_config_invalid",
            "mindspeed_rl/models/rollout/vllm_adapter/vllm_parallel_state.py",
            171,
            "get_allgather_tp_group_ranks",
            "if train_tensor_model_parallel_size < "
            "infer_tensor_model_parallel_size or "
            "train_tensor_model_parallel_size % "
            "infer_tensor_model_parallel_size != 0:\n"
            "            raise ValueError(\n"
            '                f"Can\'t gather train tp size '
            '{train_tensor_model_parallel_size} to infer tp size '
            '{infer_tensor_model_parallel_size}")',
            "",
        ),
        (
            "megatron_weight_adaptor_unsupported_arch",
            "mindspeed_rl/workers/resharding/megatron_sharding_manager.py",
                74,
            "MegatronShardingManager.__init__",
            "weight_adaptor = get_weight_adaptor("
            "self.inference_engine.model.__class__.__name__)",
            "",
        ),
    )
    assert batch.root_anchor_contracts == expected
    assert {
        contract[0]: contract[1:]
        for contract in batch.root_anchor_contracts
    }["infer_parallel_config_invalid"] == (
        "mindspeed_rl/models/rollout/vllm_adapter/vllm_parallel_state.py",
        171,
        "get_allgather_tp_group_ranks",
        "if train_tensor_model_parallel_size < "
        "infer_tensor_model_parallel_size or "
        "train_tensor_model_parallel_size % "
        "infer_tensor_model_parallel_size != 0:\n"
        "            raise ValueError(\n"
        '                f"Can\'t gather train tp size '
        '{train_tensor_model_parallel_size} to infer tp size '
        '{infer_tensor_model_parallel_size}")',
        "",
    )


def test_batch_delta_rejects_b13_root_anchor_contract_drift():
    first = tuple(build_scenarios()) + all_s1_scenarios()[:-3]
    batch = S1_BATCH_MANIFEST[-1]
    changed_batch = dataclasses.replace(
        batch,
        root_anchor_contracts=(
            (
                "vllm_weight_container_config_invalid",
                "mindspeed_rl/workers/resharding/vllm_weight_container.py",
                154,
                "MegatronStyleVllmWeightContainer._validate_parallel_config",
                "infer_pp_size != 1 not supported now",
                "if self._infer_pp_size != 1:",
            ),
            *batch.root_anchor_contracts[1:],
        ),
    )
    with pytest.raises(ValueError, match="root anchor contracts"):
        validate_batch_delta(first, first + batch.factory(), changed_batch)


def test_batch_delta_accepts_exact_append_and_root_growth():
    first = S1_BATCH_MANIFEST[0].factory()
    second = S1_BATCH_MANIFEST[1].factory()
    validate_batch_delta(first, first + second, S1_BATCH_MANIFEST[1])


def test_batch_delta_rejects_missing_batch_scenario():
    first = S1_BATCH_MANIFEST[0].factory()
    second = S1_BATCH_MANIFEST[1].factory()
    with pytest.raises(ValueError, match="missing expected scenario"):
        validate_batch_delta(first, first + second[:-1], S1_BATCH_MANIFEST[1])


def test_batch_delta_rejects_duplicate_current_id():
    first = S1_BATCH_MANIFEST[0].factory()
    second = S1_BATCH_MANIFEST[1].factory()
    with pytest.raises(ValueError, match="duplicate scenario id"):
        validate_batch_delta(first, first + second + second[:1], S1_BATCH_MANIFEST[1])


def test_batch_delta_rejects_prior_task_drift():
    first = S1_BATCH_MANIFEST[0].factory()
    second = S1_BATCH_MANIFEST[1].factory()
    changed = first[0].__class__(**{
        **first[0].__dict__,
        "causal_summary": first[0].causal_summary + " changed",
    })
    with pytest.raises(ValueError, match="prior scenario changed"):
        validate_batch_delta(first, (changed,) + first[1:] + second, S1_BATCH_MANIFEST[1])


def test_batch_delta_rejects_unexpected_new_root_but_allows_shared_root():
    first = S1_BATCH_MANIFEST[0].factory()
    second = S1_BATCH_MANIFEST[1].factory()
    assert "host_memory_exhausted" in {
        root for scenario in first for root in scenario.root_cause.types
    }
    assert "host_memory_exhausted" in {
        root for scenario in second for root in scenario.root_cause.types
    }
    changed_batch = S1_BATCH_MANIFEST[1].__class__(
        **{
            **S1_BATCH_MANIFEST[1].__dict__,
            "root_types": S1_BATCH_MANIFEST[1].root_types
            + ("host_memory_exhausted",),
            "expected_new_root_types": S1_BATCH_MANIFEST[1].expected_new_root_types
            + ("host_memory_exhausted",),
        }
    )
    with pytest.raises(ValueError, match="expected new root causes"):
        validate_batch_delta(first, first + second, changed_batch)


def test_batch_delta_rejects_entry_code_drift():
    first = S1_BATCH_MANIFEST[0].factory()
    second = S1_BATCH_MANIFEST[1].factory()
    changed_batch = S1_BATCH_MANIFEST[1].__class__(
        **{
            **S1_BATCH_MANIFEST[1].__dict__,
            "entry_codes": ("EL0021",),
        }
    )
    with pytest.raises(ValueError, match="entry codes"):
        validate_batch_delta(first, first + second, changed_batch)


def test_batch_delta_rejects_pin_drift():
    first = S1_BATCH_MANIFEST[0].factory()
    second = S1_BATCH_MANIFEST[1].factory()
    changed_batch = S1_BATCH_MANIFEST[1].__class__(
        **{
            **S1_BATCH_MANIFEST[1].__dict__,
            "expected_pins": tuple(
                "cann/driver@" + "0" * 40
                if pin.startswith("cann/driver@")
                else pin
                for pin in S1_BATCH_MANIFEST[1].expected_pins
            ),
        }
    )
    with pytest.raises(ValueError, match="pin fingerprints"):
        validate_batch_delta(first, first + second, changed_batch)


def test_manifest_catalog_rejects_latest_batch_drift_after_cumulative_gate():
    validate_manifest_catalog = getattr(
        batch_manifest, "validate_manifest_catalog", None
    )
    assert validate_manifest_catalog is not None

    combined = tuple(build_scenarios()) + all_s1_scenarios()
    spec = make_s1b13_spec()
    validate_s1_catalog(combined, spec)

    latest_batch = S1_BATCH_MANIFEST[-1]
    latest_id = latest_batch.expected_ids[0]
    drift_index = next(
        index
        for index, scenario in enumerate(combined)
        if scenario.scenario_id == latest_id
    )
    drifted = dataclasses.replace(
        combined[drift_index],
        causal_summary=combined[drift_index].causal_summary + " drifted",
    )
    mutated = combined[:drift_index] + (drifted,) + combined[drift_index + 1 :]

    validate_s1_catalog(mutated, spec)
    with pytest.raises(
        ValueError,
        match=f"{latest_batch.batch_id} current scenario differs from factory",
    ):
        validate_manifest_catalog(mutated, spec)


def test_release_runs_manifest_delta_gate_for_wrapped_s1_validator(tmp_path):
    combined = tuple(build_scenarios()) + all_s1_scenarios()
    spec = make_s1b13_spec()
    latest_id = S1_BATCH_MANIFEST[-1].expected_ids[0]
    drift_index = next(
        index
        for index, scenario in enumerate(combined)
        if scenario.scenario_id == latest_id
    )
    drifted = dataclasses.replace(
        combined[drift_index],
        causal_summary=combined[drift_index].causal_summary + " drifted",
    )
    mutated = combined[:drift_index] + (drifted,) + combined[drift_index + 1 :]

    with pytest.raises(api.FaultsrcPackageError, match="manifest"):
        release.write_release(
            str(tmp_path / "release"),
            mutated,
            spec,
            ref_id="faultsrc-manifest-regression",
            catalog_validator=functools.partial(validate_s1_catalog),
        )
    assert not (tmp_path / "release").exists()


def test_final_release_mode_rejects_complete_s1_prefix(tmp_path):
    prefix_count = sum(
        batch.expected_count for batch in S1_BATCH_MANIFEST[:8]
    )
    prefix = (
        tuple(build_scenarios())
        + all_s1_scenarios()[:prefix_count]
    )
    spec = make_s1b13_spec()

    with pytest.raises(api.FaultsrcPackageError, match="complete"):
        release.write_release(
            str(tmp_path / "release"),
            prefix,
            spec,
            ref_id="faultsrc-final-prefix-regression",
            release_mode="final",
            catalog_validator=functools.partial(validate_s1_catalog),
        )
    assert not (tmp_path / "release").exists()


def test_final_release_mode_cannot_mask_canonical_catalog_failure(
    tmp_path, frozen_stage_registry
):
    s0 = tuple(
        dataclasses.replace(
            scenario,
            symptom={
                **scenario.symptom,
                "multi_rank_asymmetric": False,
            },
        )
        for scenario in build_scenarios()
    )
    from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
        all_s2_scenarios,
        make_s2_combined_spec,
    )

    combined = s0 + all_s1_scenarios() + all_s2_scenarios()
    spec = make_s2_combined_spec()

    def accept_catalog(_scenarios, _spec):
        return None

    with pytest.raises(api.FaultsrcPackageError, match="final catalog gate failed"):
        release.write_release(
            str(tmp_path / "release"),
            combined,
            spec,
            ref_id="faultsrc-final-catalog-regression",
            release_mode="final",
            catalog_validator=accept_catalog,
        )
    assert not (tmp_path / "release").exists()


def test_s1_batch_allows_only_explicit_s0_family_extension():
    scenarios = tuple(
        dataclasses.replace(scenario, family="cluster-attach")
        for scenario in S1_BATCH_MANIFEST[-1].factory()
    )
    spec = make_s1b13_spec()

    with pytest.raises(ValueError, match="must not contain S0 family"):
        validate_s1_batch(scenarios, spec)

    validate_s1_batch(
        scenarios,
        spec,
        allowed_s0_families=("cluster-attach",),
    )


def test_stage_registry_exposes_s1_with_manifest_ids_and_validators(
    frozen_stage_registry,
):
    stages = batch_manifest.stage_registry()
    assert [stage.stage_id for stage in stages] == ["S1", "S2"]
    s1_stage = stages[0]
    assert s1_stage.scenario_ids == frozenset(
        scenario_id
        for batch in S1_BATCH_MANIFEST
        for scenario_id in batch.expected_ids
    )
    assert s1_stage.catalog_validator is validate_s1_catalog
    assert s1_stage.manifest_validator is batch_manifest.validate_manifest_catalog


def test_register_stage_rejects_duplicate_stage_ids():
    entry = batch_manifest.stage_registry()[0]
    with pytest.raises(ValueError, match="already registered"):
        batch_manifest.register_stage(entry)


def test_is_s1_stage_scenario_delegates_to_the_registry(monkeypatch):
    entry = batch_manifest.stage_registry()[0]
    monkeypatch.setitem(
        batch_manifest._STAGE_REGISTRY,
        "S1",
        dataclasses.replace(
            entry, scenario_ids=frozenset({"fault.test.synthetic.001"})
        ),
    )
    assert not batch_manifest.is_s1_stage_scenario(all_s1_scenarios()[0])
    stub = SimpleNamespace(scenario_id="fault.test.synthetic.001")
    assert batch_manifest.is_s1_stage_scenario(stub)


def test_resolve_catalog_stage_returns_none_for_s0_and_s1_for_s1_prefix():
    s0 = tuple(build_scenarios())
    assert batch_manifest.resolve_catalog_stage(s0) is None
    combined = s0 + all_s1_scenarios()
    assert (
        batch_manifest.resolve_catalog_stage(combined)
        is batch_manifest.stage_registry()[0]
    )


def _fake_s3_stage(catalog_validator, manifest_validator):
    return batch_manifest.StageManifest(
        stage_id="S3-TEST",
        scenario_ids=frozenset({"fault.test.s3.001"}),
        catalog_validator=catalog_validator,
        manifest_validator=manifest_validator,
    )


def test_release_dispatches_a_newly_registered_stage_without_release_edits(
    monkeypatch, tmp_path
):
    calls = {}

    def fake_manifest_validator(scenarios, spec, *, require_complete=False):
        calls["manifest"] = require_complete
        raise ValueError("synthetic S3 manifest sentinel")

    def fake_catalog_validator(scenarios, spec):
        raise AssertionError("catalog gate reached before the manifest gate")

    monkeypatch.setitem(
        batch_manifest._STAGE_REGISTRY,
        "S3-TEST",
        _fake_s3_stage(fake_catalog_validator, fake_manifest_validator),
    )
    stub = SimpleNamespace(scenario_id="fault.test.s3.001")
    with pytest.raises(
        api.FaultsrcPackageError,
        match="manifest delta gate failed: synthetic S3 manifest sentinel",
    ):
        release.write_release(
            str(tmp_path / "release"),
            (stub,),
            make_s1b13_spec(),
            ref_id="faultsrc-s3-dispatch-regression",
        )
    assert calls == {"manifest": False}
    assert not (tmp_path / "release").exists()


def test_release_selects_catalog_validator_from_registered_stage(
    monkeypatch, tmp_path
):
    def fake_manifest_validator(scenarios, spec, *, require_complete=False):
        return None

    def fake_catalog_validator(scenarios, spec):
        raise RuntimeError("synthetic S3 catalog sentinel")

    monkeypatch.setitem(
        batch_manifest._STAGE_REGISTRY,
        "S3-TEST",
        _fake_s3_stage(fake_catalog_validator, fake_manifest_validator),
    )
    stub = SimpleNamespace(scenario_id="fault.test.s3.001")
    with pytest.raises(RuntimeError, match="synthetic S3 catalog sentinel"):
        release.write_release(
            str(tmp_path / "release"),
            (stub,),
            make_s1b13_spec(),
            ref_id="faultsrc-s3-catalog-regression",
        )
    assert not (tmp_path / "release").exists()


def test_final_release_requires_the_latest_registered_stage(monkeypatch, tmp_path):
    calls = {}

    def fake_manifest_validator(scenarios, spec, *, require_complete=False):
        calls["manifest"] = require_complete
        raise ValueError("synthetic S3 manifest sentinel")

    def fake_catalog_validator(scenarios, spec):
        raise AssertionError("catalog gate reached before the manifest gate")

    monkeypatch.setitem(
        batch_manifest._STAGE_REGISTRY,
        "S3-TEST",
        _fake_s3_stage(fake_catalog_validator, fake_manifest_validator),
    )
    stub = SimpleNamespace(scenario_id="fault.test.s3.001")
    with pytest.raises(
        api.FaultsrcPackageError,
        match="manifest delta gate failed: synthetic S3 manifest sentinel",
    ):
        release.write_release(
            str(tmp_path / "release"),
            (stub,),
            make_s1b13_spec(),
            ref_id="faultsrc-s3-final-regression",
            release_mode="final",
        )
    assert calls == {"manifest": True}
    assert not (tmp_path / "release").exists()


def test_all_s1_scenarios_rejects_factory_order_drift(monkeypatch):
    batches = list(S1_BATCH_MANIFEST)
    first = batches[0]
    reordered = tuple(reversed(first.factory()))
    batches[0] = dataclasses.replace(first, factory=lambda: reordered)
    monkeypatch.setattr(batch_manifest, "S1_BATCH_MANIFEST", tuple(batches))
    with pytest.raises(ValueError, match="frozen scenario IDs"):
        all_s1_scenarios()


def test_all_s1_scenarios_preserves_frozen_batch_order():
    expected = tuple(
        scenario_id
        for batch in S1_BATCH_MANIFEST
        for scenario_id in batch.expected_ids
    )
    assert tuple(s.scenario_id for s in all_s1_scenarios()) == expected
