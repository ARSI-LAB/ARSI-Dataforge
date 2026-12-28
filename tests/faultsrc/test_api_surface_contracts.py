"""Consumer-facing faultsrc API surface contracts."""

from __future__ import annotations

import dataclasses
import json
import re

import pytest

from data_designer.pipelines.faultsrc import api
from data_designer.pipelines.faultsrc.split import build_split_plan
from tests.faultsrc.fixtures import (
    make_spec,
    ambiguous_scenario_at,
    scenario_variant,
)


PUBLIC_PACKAGE_FILES = {
    "manifest.json",
    "tasks.jsonl",
    "fs/snapshot.jsonl",
    "audit/manifest.json",
    "audit/split_plan.json",
    "audit/task_metadata.json",
}
INTERNAL_PACKAGE_FILES = {
    "env_spec.json",
    "replay/replay.jsonl",
    "audit/env_spec.yaml",
    "audit/rules.yaml",
    "audit/event_model.yaml",
    "audit/simulator_prompt.md",
    "audit/grounding/chunks.jsonl",
    "audit/grounding/index.json",
    "audit/anchors/holdout.jsonl",
    "audit/tasks.jsonl",
    "audit/gym_projection.json",
    "audit/replay/trie.json",
    "audit/holdout_perturbation.json",
}
TERMINAL_ONLY_PATHS = {
    "env_spec.json",
    "replay/replay.jsonl",
    "audit/replay/trie.json",
    "audit/gym_projection.json",
}


def _with_root_type(scenario, root_type):
    return dataclasses.replace(
        scenario,
        root_cause=dataclasses.replace(
            scenario.root_cause,
            types=(root_type,),
        ),
    )


def _scenarios():
    bh1 = dataclasses.replace(
        scenario_variant(1),
        base_scene_group="incident.bh1",
    )
    bh2 = dataclasses.replace(
        scenario_variant(
            2,
            code="EI0006",
            root_type="host_nic_misconfig",
            family="build-handshake",
        ),
        base_scene_group="incident.bh2",
    )
    es1 = _with_root_type(
        dataclasses.replace(
            ambiguous_scenario_at(1), base_scene_group="incident.es1"
        ),
        "slow_node",
    )
    es2 = _with_root_type(
        dataclasses.replace(
            ambiguous_scenario_at(2), base_scene_group="incident.es2"
        ),
        "network_degradation",
    )
    ca1 = dataclasses.replace(
        scenario_variant(
            1,
            code=None,
            root_type="peer_pod_unscheduled",
            family="cluster-attach",
        ),
        base_scene_group="incident.ca1",
    )
    ca2 = dataclasses.replace(
        scenario_variant(
            2,
            code=None,
            root_type="host_nic_misconfig",
            family="cluster-attach",
        ),
        base_scene_group="incident.ca2",
    )
    return [bh1, bh2, es1, es2, ca1, ca2]


def _build(**kwargs):
    scenarios = _scenarios()
    kwargs.setdefault(
        "split_plan",
        build_split_plan(scenarios, holdout_families=["cluster-attach"]),
    )
    return api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-surface-contract-test",
        **kwargs,
    )


def test_build_package_defaults_to_surface_neutral_core():
    bundle = _build()

    assert bundle.manifest["profile"] == "neutral"
    assert bundle.manifest["result_contract"] == "faultsrc-diagnosis-v1"
    assert set(bundle.files) == PUBLIC_PACKAGE_FILES
    assert INTERNAL_PACKAGE_FILES.isdisjoint(bundle.files)

    task = json.loads(bundle.files["tasks.jsonl"].decode("utf-8").splitlines()[0])
    payload = task["success_check"]["verifier_spec"]["payload"]
    assert "path" not in payload
    assert "artifact" not in payload


def test_build_package_rejects_degraded_split_quota_when_final_gate_required():
    scenarios = _scenarios()
    split_plan = build_split_plan(
        scenarios,
        holdout_families=["cluster-attach"],
    )
    assert split_plan["quota_policy"] == "degraded"

    with pytest.raises(
        api.FaultsrcPackageError,
        match="final release split plan quota_policy must be 'strict'",
    ):
        api.build_package(
            scenarios,
            make_spec(),
            ref_id="faultsrc-strict-quota-contract-test",
            split_plan=split_plan,
            require_strict_quota=True,
        )


def test_default_internal_build_uses_native_neutral_projection():
    bundle = _build(project_public=False)

    assert bundle.manifest["profile"] == "neutral"
    assert {"env_spec.json", "replay/replay.jsonl", "audit/replay/trie.json"}.isdisjoint(
        bundle.files
    )
    assert "fs/snapshot.jsonl" in bundle.files
    assert set(bundle.sidecars) == {"oracle.jsonl", "oracle.pin.json"}


def test_public_audit_manifest_uses_minimal_field_whitelist():
    bundle = _build()
    audit_manifest = json.loads(bundle.files["audit/manifest.json"])

    assert set(audit_manifest) <= {
        "schema_version",
        "ref_id",
        "generator",
        "clock",
        "task_count",
    }
    assert set(audit_manifest["generator"]) == {"name", "code_hash", "seed"}
    for forbidden in (
        "assumptions",
        "expert_review",
        "gates",
        "grounding",
        "mode",
        "source",
    ):
        assert forbidden not in audit_manifest


def test_public_task_metadata_discloses_evidence_grade():
    bundle = _build()
    metadata = json.loads(bundle.files["audit/task_metadata.json"])

    assert {
        entry["evidence_grade"] for entry in metadata["tasks"].values()
    } == {"source-anchored"}


def test_public_split_audit_omits_answer_bearing_ood_metadata():
    bundle = _build()
    split_plan = json.loads(bundle.files["audit/split_plan.json"])

    assert split_plan["search_train"]
    assert set(split_plan["ood_coverage"]) <= {
        "status",
        "target_size",
        "actual_size",
        "size_status",
    }
    assert "holdout_independence" not in split_plan
    assert "holdout_families" not in split_plan
    assert "unseen_root_cause_types" not in bundle.files["audit/split_plan.json"].decode(
        "utf-8"
    )


def test_explicit_terminal_surface_builds_execution_projection():
    bundle = _build(surface="terminal")

    assert bundle.manifest["profile"] == "terminal"
    assert TERMINAL_ONLY_PATHS <= set(bundle.files)


@pytest.mark.parametrize(
    "options",
    (
        {"surface": "neutral"},
        {"surface_neutral": True},
    ),
)
def test_explicit_neutral_surface_options_build_core_only(options):
    bundle = _build(**options)

    assert bundle.manifest["profile"] == "neutral"
    assert set(bundle.files) == PUBLIC_PACKAGE_FILES
    assert TERMINAL_ONLY_PATHS.isdisjoint(bundle.files)


def test_default_public_build_without_split_plan_is_preview_only():
    bundle = _build(split_plan=None)

    assert set(bundle.files) == PUBLIC_PACKAGE_FILES - {"audit/split_plan.json"}


def test_project_public_surface_defaults_to_preview_without_split_plan():
    bundle = _build(surface="terminal", split_plan=None)

    api.project_public_surface(bundle)

    assert "audit/split_plan.json" not in bundle.files


def test_project_public_false_returns_internal_bundle_with_oracle_sidecars():
    bundle = _build(project_public=False)

    assert bundle.manifest["profile"] == "neutral"
    assert set(bundle.files) <= (
        PUBLIC_PACKAGE_FILES - {"audit/task_metadata.json"}
    ) | INTERNAL_PACKAGE_FILES
    assert "audit/grounding/chunks.jsonl" in bundle.files
    assert "audit/gym_projection.json" in bundle.files
    assert {"env_spec.json", "replay/replay.jsonl"}.isdisjoint(bundle.files)
    assert set(bundle.sidecars) == {"oracle.jsonl", "oracle.pin.json"}
    assert set(bundle.files).isdisjoint(bundle.sidecars)


def test_public_projection_bytes_are_stable_for_explicit_split_builds():
    default = _build()
    explicit = _build(project_public=True)

    assert default.files == explicit.files
    assert default.zip_bytes == explicit.zip_bytes
    assert default.asset_sha256 == explicit.asset_sha256


@pytest.mark.parametrize("project_public", (None, 0, "yes"))
def test_build_package_rejects_non_boolean_project_public(project_public):
    with pytest.raises(api.FaultsrcPackageError, match="project_public must be a boolean"):
        _ = _build(project_public=project_public)


@pytest.mark.parametrize(
    "options",
    (
        {"surface": "terminal", "surface_neutral": True},
        {"surface": "neutral", "surface_neutral": False},
    ),
)
def test_build_package_rejects_contradictory_surface_options(options):
    with pytest.raises(api.FaultsrcPackageError, match="surface"):
        _ = _build(**options)


def test_build_package_rejects_unknown_surface():
    with pytest.raises(api.FaultsrcPackageError, match="surface"):
        _ = _build(surface="native")


def test_project_public_surface_rejects_unknown_files_by_default():
    bundle = _build(surface_neutral=False)
    bundle.files["unexpected.txt"] = b"not part of any package contract\n"

    with pytest.raises(api.FaultsrcPackageError, match="unexpected.txt"):
        api.project_public_surface(bundle)


@pytest.mark.parametrize("path", ("../unexpected.txt", "/unexpected.txt"))
def test_project_public_surface_rejects_paths_outside_package_root(path):
    bundle = _build(surface_neutral=False)
    bundle.files[path] = b"not part of any package contract\n"

    with pytest.raises(api.FaultsrcPackageError, match="unexpected.txt"):
        api.project_public_surface(bundle)


def test_project_public_surface_validates_before_mutating_bundle():
    bundle = _build(surface_neutral=False)
    original_files = dict(bundle.files)
    original_manifest = dict(bundle.manifest)
    original_zip = bundle.zip_bytes
    unexpected = b"not part of any package contract\n"
    bundle.files["unexpected.txt"] = unexpected

    with pytest.raises(api.FaultsrcPackageError, match="unexpected.txt"):
        api.project_public_surface(bundle)

    assert bundle.files == {**original_files, "unexpected.txt": unexpected}
    assert bundle.manifest == original_manifest
    assert bundle.zip_bytes == original_zip


def test_project_public_surface_can_explicitly_ignore_unknown_files():
    bundle = _build(surface_neutral=False)
    bundle.files["unexpected.txt"] = b"not part of any package contract\n"

    api.project_public_surface(bundle, ignore_unknown=True)

    assert "unexpected.txt" not in bundle.files
    assert bundle.manifest["profile"] == "neutral"


def test_public_api_docs_do_not_expose_phase_labels():
    docs = "\n".join(
        doc
        for doc in (
            api.__doc__,
            api.build_package.__doc__,
            api.project_public_surface.__doc__,
        )
        if doc
    )

    assert not re.search(r"\bS[0-3]\b", docs)


def test_public_api_docs_describe_neutral_default_and_optional_terminal_surface():
    module_doc = api.__doc__ or ""
    build_doc = api.build_package.__doc__ or ""
    project_doc = api.project_public_surface.__doc__ or ""

    assert "surface-neutral" in module_doc
    assert "terminal execution projection is optional" in module_doc
    assert "default surface is the surface-neutral public core" in build_doc
    assert 'surface="terminal"' in build_doc
    assert "version" in build_doc
    assert "never selects a package" in build_doc
    assert "surface-neutral public contract" in project_doc
