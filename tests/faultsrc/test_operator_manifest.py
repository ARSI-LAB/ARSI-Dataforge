"""Frozen S2 ACLNN manifest and combined-catalog contract tests."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from data_designer.pipelines.faultsrc import api, release
from data_designer.pipelines.faultsrc.scenarios import batch_manifest, aclnn, operator_manifest
from data_designer.pipelines.faultsrc.scenarios.catalog import (
    validate_combined_scenario,
    validate_s2_catalog,
)
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
    all_s1_scenarios,
    is_s1_stage_scenario,
)
from data_designer.pipelines.faultsrc.split import build_split_plan


S2_IDS = (
    "fault.opaq.m01.001",
    "fault.opaq.m02.002",
    "fault.opaq.m03.003",
    "fault.opaq.c01.004",
    "fault.opaq.c02.005",
    "fault.opaq.c03.006",
)

ROOT_ANCHORS = (
    (
        "fault.opaq.m01.001",
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        202,
        "CheckShapeValid",
        "if (selfKDim != mat2KDim)",
        "",
    ),
    (
        "fault.opaq.m02.002",
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        308,
        "CheckOutputShapeValid",
        "if (outShape.GetShapeSize() != expectNumel)",
        "",
    ),
    (
        "fault.opaq.m03.003",
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        394,
        "CheckWeightNzShapeValid",
        "if (!isSupportNpuArch)",
        "",
    ),
    (
        "fault.opaq.c01.004",
        "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
        1674,
        "CheckChannelAndGroups",
        "if (engine.meta.weight.C() * engine.params.groups != inChannel)",
        "",
    ),
    (
        "fault.opaq.c02.005",
        "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
        753,
        "CheckParameterSizes",
        "if (strideSize != inputDim - CONST_VALUE_TWO)",
        "",
    ),
    (
        "fault.opaq.c03.006",
        "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
        2107,
        "TemporarySoftwareLimitChecker::Check",
        "if (engine.params.transposed || inputDim != CONV_2D_DIM_SIZE)",
        "",
    ),
)


def _full_catalog():
    return (
        tuple(build_scenarios())
        + all_s1_scenarios()
        + operator_manifest.all_s2_scenarios()
    )


def test_s2_manifest_freezes_inventory_roots_entries_pins_and_anchors():
    (batch,) = operator_manifest.S2_BATCH_MANIFEST
    assert batch.batch_id == "S2-B1"
    assert batch.expected_count == 6
    assert batch.expected_ids == S2_IDS
    assert batch.family == aclnn.S2_ACLNN_FAMILY
    assert batch.entry_codes == (
        aclnn.S2_ACLNN_MATMUL_ENTRY,
        aclnn.S2_ACLNN_CONVOLUTION_ENTRY,
    )
    assert batch.root_types == aclnn.S2_ACLNN_ROOT_CAUSES
    assert batch.expected_new_root_types == aclnn.S2_ACLNN_ROOT_CAUSES
    assert batch.expected_pins == operator_manifest.pin_fingerprints(
        operator_manifest.make_s2_combined_spec()
    )
    assert batch.expected_pins[-1] == (
        "cann/ops-nn@d1602d8121a856fe4e534272769043192bf2e75a"
    )
    assert operator_manifest.S2_ROOT_ANCHOR_CONTRACTS == ROOT_ANCHORS


def test_stage_classification_is_explicit_not_family_based():
    s1 = all_s1_scenarios()[0]
    (s2,) = operator_manifest.all_s2_scenarios()[:1]
    assert is_s1_stage_scenario(s1)
    assert not is_s1_stage_scenario(s2)
    assert operator_manifest.is_s2_stage_scenario(s2)
    assert not operator_manifest.is_s2_stage_scenario(s1)

    fabricated = dataclasses.replace(
        s2,
        scenario_id="fault.opaq.fabricated.999",
    )
    assert not operator_manifest.is_s2_stage_scenario(fabricated)
    assert not is_s1_stage_scenario(fabricated)


def test_combined_spec_contains_s0_s1_and_s2_surfaces():
    spec = operator_manifest.make_s2_combined_spec()
    spec.validate()
    assert "operator-exec" in spec.families
    assert set(aclnn.S2_ACLNN_ROOT_CAUSES) <= set(
        spec.vocab["root_cause_types"]
    )
    assert set(aclnn.S2_ACLNN_ENTRY_ANCHORS) <= set(spec.entry_anchors or ())
    assert any(
        pin.repo == "cann/ops-nn"
        and pin.commit == "d1602d8121a856fe4e534272769043192bf2e75a"
        for pin in spec.pins
    )


def test_manifest_catalog_accepts_only_the_exact_s0_s1_s2_union():
    catalog = _full_catalog()
    spec = operator_manifest.make_s2_combined_spec()
    assert len(catalog) == 94
    assert len({scenario.scenario_id for scenario in catalog}) == 94
    operator_manifest.validate_s2_manifest_catalog(
        catalog,
        spec,
        require_complete=True,
    )
    validate_s2_catalog(catalog, spec)


def test_manifest_catalog_rejects_s2_scenario_drift():
    catalog = _full_catalog()
    spec = operator_manifest.make_s2_combined_spec()
    index = next(
        index
        for index, scenario in enumerate(catalog)
        if scenario.scenario_id == S2_IDS[-1]
    )
    drifted = dataclasses.replace(
        catalog[index],
        causal_summary=catalog[index].causal_summary + " drifted",
    )
    mutated = catalog[:index] + (drifted,) + catalog[index + 1 :]

    with pytest.raises(ValueError, match="current scenario differs from factory"):
        operator_manifest.validate_s2_manifest_catalog(mutated, spec)


def test_manifest_catalog_rejects_partial_or_missing_complete_s2_batch():
    complete_s1 = tuple(build_scenarios()) + all_s1_scenarios()
    spec = operator_manifest.make_s2_combined_spec()
    operator_manifest.validate_s2_manifest_catalog(complete_s1, spec)

    with pytest.raises(ValueError, match="complete S2 manifest required"):
        operator_manifest.validate_s2_manifest_catalog(
            complete_s1,
            spec,
            require_complete=True,
        )
    with pytest.raises(ValueError, match="missing expected scenario"):
        operator_manifest.validate_s2_manifest_catalog(
            complete_s1 + operator_manifest.all_s2_scenarios()[:-1],
            spec,
        )


def test_combined_scenario_validator_uses_s2_vocab_not_frozen_s0_vocab():
    spec = operator_manifest.make_s2_combined_spec()
    scenario = operator_manifest.all_s2_scenarios()[0]
    validate_combined_scenario(scenario, spec)


def test_release_runs_the_s2_manifest_gate(tmp_path):
    catalog = _full_catalog()
    index = next(
        index
        for index, scenario in enumerate(catalog)
        if scenario.scenario_id == S2_IDS[0]
    )
    drifted = dataclasses.replace(
        catalog[index],
        causal_summary=catalog[index].causal_summary + " drifted",
    )
    mutated = catalog[:index] + (drifted,) + catalog[index + 1 :]

    with pytest.raises(api.FaultsrcPackageError, match="manifest"):
        release.write_release(
            str(tmp_path / "release"),
            mutated,
            operator_manifest.make_s2_combined_spec(),
            ref_id="faultsrc-s2-manifest-regression",
            catalog_validator=validate_s2_catalog,
        )
    assert not (tmp_path / "release").exists()


def test_final_release_without_s2_is_rejected(tmp_path):
    catalog = tuple(build_scenarios()) + all_s1_scenarios()
    with pytest.raises(api.FaultsrcPackageError, match="complete S2 manifest"):
        release.write_release(
            str(tmp_path / "release"),
            catalog,
            batch_manifest.S1_BATCH_MANIFEST[-1].spec_factory(),
            ref_id="faultsrc-final-missing-s2",
            release_mode="final",
        )
    assert not (tmp_path / "release").exists()


def test_final_release_requires_source_checkout_mapping_before_writes(tmp_path):
    catalog = _full_catalog()
    with pytest.raises(api.FaultsrcPackageError, match="source checkout"):
        release.write_release(
            str(tmp_path / "release"),
            catalog,
            operator_manifest.make_s2_combined_spec(),
            ref_id="faultsrc-final-missing-source-checkouts",
            release_mode="final",
        )
    assert not (tmp_path / "release").exists()


def test_final_release_rejects_incomplete_source_checkout_mapping_before_writes(
    tmp_path,
):
    catalog = _full_catalog()
    with pytest.raises(api.FaultsrcPackageError, match="source checkout"):
        release.write_release(
            str(tmp_path / "release"),
            catalog,
            operator_manifest.make_s2_combined_spec(),
            ref_id="faultsrc-final-incomplete-source-checkouts",
            release_mode="final",
            source_checkout_roots={"cann/ops-nn": tmp_path},
        )
    assert not (tmp_path / "release").exists()


def test_final_release_rejects_unverifiable_source_checkout_before_writes(
    tmp_path,
):
    spec = operator_manifest.make_s2_combined_spec()
    missing = tmp_path / "missing-checkouts"
    catalog = _full_catalog()
    with pytest.raises(api.FaultsrcPackageError, match="source checkout"):
        release.write_release(
            str(tmp_path / "release"),
            catalog,
            spec,
            ref_id="faultsrc-final-unverifiable-source-checkouts",
            release_mode="final",
            source_checkout_roots={pin.repo: missing for pin in spec.pins},
        )
    assert not (tmp_path / "release").exists()


def test_s2_groups_stay_out_of_holdout_and_never_cross_splits():
    catalog = _full_catalog()
    plan = build_split_plan(catalog, holdout_families=["execution-sync"])
    by_id = {scenario.scenario_id: scenario for scenario in catalog}
    listed = [
        scenario_id
        for split in ("search_train", "validation", "holdout")
        for scenario_id in plan[split]
    ]

    assert len(listed) == len(set(listed)) == 94
    assert set(listed) == set(by_id)
    assert set(plan["holdout"]) == {
        scenario.scenario_id
        for scenario in catalog
        if scenario.family == "execution-sync"
    }
    assert set(S2_IDS) <= set(plan["search_train"]) | set(plan["validation"])
    assert not set(S2_IDS) & set(plan["holdout"])

    group_splits: dict[str, set[str]] = {}
    for split in ("search_train", "validation", "holdout"):
        for scenario_id in plan[split]:
            group = by_id[scenario_id].base_scene_group
            group_splits.setdefault(group, set()).add(split)
    assert all(len(splits) == 1 for splits in group_splits.values())


def test_s2_stage_registration_uses_manifest_ids_and_validators():
    stages = batch_manifest.stage_registry()
    s2_stage = stages[-1]
    assert s2_stage.stage_id == "S2"
    assert s2_stage.scenario_ids == frozenset(S2_IDS)
    assert s2_stage.catalog_validator is validate_s2_catalog
    assert s2_stage.manifest_validator is operator_manifest.validate_s2_manifest_catalog


def test_is_s2_stage_scenario_delegates_to_the_registry(monkeypatch):
    entry = batch_manifest.stage_registry()[-1]
    monkeypatch.setitem(
        batch_manifest._STAGE_REGISTRY,
        "S2",
        dataclasses.replace(
            entry, scenario_ids=frozenset({"fault.test.synthetic.002"})
        ),
    )
    assert not operator_manifest.is_s2_stage_scenario(
        operator_manifest.all_s2_scenarios()[0]
    )
    stub = SimpleNamespace(scenario_id="fault.test.synthetic.002")
    assert operator_manifest.is_s2_stage_scenario(stub)


def test_resolve_catalog_stage_prefers_s2_over_s1():
    catalog = _full_catalog()
    assert (
        batch_manifest.resolve_catalog_stage(catalog)
        is batch_manifest.stage_registry()[-1]
    )


def test_index_unique_helper_is_shared_with_s1_manifest():
    assert operator_manifest._index_unique is batch_manifest._index_unique


def test_index_unique_rejects_duplicate_ids_with_label():
    scenario = operator_manifest.all_s2_scenarios()[0]
    with pytest.raises(
        ValueError, match="S2 manifest contains duplicate scenario id"
    ):
        operator_manifest._index_unique((scenario, scenario), "S2 manifest")


def test_combined_spec_is_built_once_and_reused():
    first = operator_manifest.make_s2_combined_spec()
    second = operator_manifest.make_s2_combined_spec()
    assert first is second
    assert operator_manifest.S2_BATCH_MANIFEST[0].spec_factory() is first


def test_combined_spec_cache_preserves_content_and_pins():
    spec = operator_manifest.make_s2_combined_spec()
    assert spec == operator_manifest.make_s2_combined_spec()
    assert (
        operator_manifest.pin_fingerprints(spec)
        == operator_manifest.S2_BATCH_MANIFEST[0].expected_pins
    )
