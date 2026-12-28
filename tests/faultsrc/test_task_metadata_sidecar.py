"""Trusted task-family audit sidecar contract."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from data_designer.integrations.gym import env_publish
from data_designer.pipelines.envsynth.package import EnvPackageError, load_env_package
from data_designer.pipelines.envsynth.package_identity import compute_fingerprint
from data_designer.pipelines.faultsrc import api, release
from data_designer.pipelines.faultsrc.split import build_split_plan

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
    scenario_variant,
)


TASK_METADATA_PATH = "audit/task_metadata.json"


def _release_scenarios_and_plan():
    specs = (
        (1, "EI0006", "peer_process_exit", "build-handshake"),
        (2, "EI0004", "host_nic_misconfig", "build-handshake"),
        (3, "EI0002", "slow_node", "execution-sync"),
        (4, "EI0005", "network_degradation", "execution-sync"),
        (5, "EI0007", "peer_pod_unscheduled", "cluster-attach"),
    )
    scenarios = [
        dataclasses.replace(
            scenario_variant(index, code=code, root_type=root_type, family=family),
            base_scene_group="fault.scene.{}".format(index),
        )
        for index, code, root_type, family in specs
    ]
    plan = build_split_plan(scenarios, holdout_families=["cluster-attach"])
    return scenarios, plan


def _write_publishable_release(target, *, ref_id):
    scenarios, plan = _release_scenarios_and_plan()
    release.write_release(
        str(target),
        scenarios,
        make_spec(),
        ref_id=ref_id,
        split_plan=plan,
        catalog_validator=lambda *_args: None,
    )


def _sync_quality_hash(target):
    quality_bytes = (target / "quality_report.json").read_bytes()
    release_path = target / "release.json"
    release_record = json.loads(release_path.read_text(encoding="utf-8"))
    release_record["quality_report_sha256"] = hashlib.sha256(
        quality_bytes
    ).hexdigest()
    release_path.write_text(
        json.dumps(release_record, indent=2) + "\n",
        encoding="utf-8",
    )


def _surface_neutral_bundle():
    scenarios = [identifiable_scenario(), ambiguous_scenario()]
    bundle = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-task-metadata-test",
    )
    api.project_public_surface(bundle)
    return scenarios, bundle


def test_final_release_requires_split_plan_after_other_final_gates(
    tmp_path, monkeypatch
):
    stage = SimpleNamespace(
        stage_id="TEST",
        scenario_ids=frozenset({"fault.test.final.001"}),
        catalog_validator=lambda *_args: None,
        manifest_validator=lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(release, "resolve_catalog_stage", lambda _scenarios: stage)
    monkeypatch.setattr(release, "stage_registry", lambda: (stage,))
    monkeypatch.setattr(release, "_verify_release_sources", lambda *_args: None)

    with pytest.raises(api.FaultsrcPackageError, match="split_plan"):
        release.write_release(
            str(tmp_path / "release"),
            [identifiable_scenario(), ambiguous_scenario()],
            make_spec(),
            ref_id="faultsrc-final-without-split-test",
            release_mode="final",
        )


def test_final_release_rejects_degraded_split_plan_before_source_mapping(
    tmp_path, monkeypatch
):
    scenarios, plan = _release_scenarios_and_plan()
    assert plan["quota_policy"] == "degraded"
    stage = SimpleNamespace(
        stage_id="TEST",
        scenario_ids=frozenset(scenario.scenario_id for scenario in scenarios),
        catalog_validator=lambda *_args: None,
        manifest_validator=lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(release, "resolve_catalog_stage", lambda _scenarios: stage)
    monkeypatch.setattr(release, "stage_registry", lambda: (stage,))

    with pytest.raises(
        api.FaultsrcPackageError,
        match="final release split plan quota_policy must be 'strict'",
    ):
        release.write_release(
            str(tmp_path / "release"),
            scenarios,
            make_spec(),
            ref_id="faultsrc-final-degraded-quota-test",
            split_plan=plan,
            release_mode="final",
            source_checkout_roots=None,
        )


def _sidecar(bundle):
    return json.loads(bundle.files[TASK_METADATA_PATH].decode("utf-8"))


def test_sidecar_families_come_from_trusted_scenario_metadata():
    scenarios, bundle = _surface_neutral_bundle()

    payload = _sidecar(bundle)
    assert payload["schema_version"] == 2
    assert payload["fingerprint_scope"] == "package-excluding-task-metadata"
    assert payload["tasks"] == {
        scenario.scenario_id: {
            "family": scenario.family,
            "evidence_grade": scenario.evidence_grade,
        }
        for scenario in scenarios
    }


def test_sidecar_is_fingerprinted_but_absent_from_public_task_rows():
    _ = _surface_neutral_bundle()
    scenarios, bundle = _
    payload = _sidecar(bundle)
    files_without_sidecar = {
        path: data
        for path, data in bundle.files.items()
        if path != TASK_METADATA_PATH
    }
    expected_base = compute_fingerprint(
        "faultsrc-task-metadata-test", "1", "neutral", files_without_sidecar
    )
    expected_manifest = compute_fingerprint(
        "faultsrc-task-metadata-test", "1", "neutral", bundle.files
    )

    assert payload["package_fingerprint"] == expected_base
    assert bundle.manifest["fingerprint"] == expected_manifest
    assert expected_manifest != expected_base

    rows = [
        json.loads(line)
        for line in bundle.files["tasks.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    assert {row["task_id"] for row in rows} == set(payload["tasks"])
    for row in rows:
        assert "metadata" not in row
        assert "family" not in row
        assert TASK_METADATA_PATH not in json.dumps(row)


def test_release_keeps_sidecar_in_package_and_zip(tmp_path):
    target = tmp_path / "release"
    _write_publishable_release(
        target,
        ref_id="faultsrc-task-metadata-release-test",
    )

    assert (target / "package" / TASK_METADATA_PATH).is_file()
    with zipfile.ZipFile(target / "package.zip") as archive:
        assert TASK_METADATA_PATH in archive.namelist()


def test_sidecar_tampering_breaks_package_fingerprint(tmp_path):
    target = tmp_path / "release"
    _write_publishable_release(
        target,
        ref_id="faultsrc-task-metadata-tamper-test",
    )
    sidecar_path = target / "package" / TASK_METADATA_PATH
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    first_task = next(iter(payload["tasks"]))
    payload["tasks"][first_task]["family"] = "tampered-family"
    sidecar_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(EnvPackageError, match="fingerprint mismatch"):
        load_env_package(str(target / "package"))


@pytest.mark.parametrize("mutation", ["missing", "blank"])
def test_sidecar_rejects_untrusted_family_values(mutation):
    _ = _surface_neutral_bundle()
    _scenarios, bundle = _
    metadata = bundle.tasks[0]["metadata"]
    if mutation == "missing":
        metadata.pop("family")
    else:
        metadata["family"] = "  "

    with pytest.raises(api.FaultsrcPackageError, match="family"):
        api.project_public_surface(bundle)


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_sidecar_rejects_task_set_mismatch(mutation):
    _ = _surface_neutral_bundle()
    _scenarios, bundle = _
    if mutation == "missing":
        bundle.tasks.pop()
    else:
        extra = copy.deepcopy(bundle.tasks[0])
        extra["task_id"] = "fault.unknown.001"
        bundle.tasks.append(extra)

    with pytest.raises(api.FaultsrcPackageError, match="task set"):
        api.project_public_surface(bundle)


def test_sidecar_rejects_duplicate_trusted_task_ids():
    _ = _surface_neutral_bundle()
    _scenarios, bundle = _
    bundle.tasks.append(copy.deepcopy(bundle.tasks[0]))

    with pytest.raises(api.FaultsrcPackageError, match="duplicate"):
        api.project_public_surface(bundle)


def _fake_gym(tmp_path):
    gym = tmp_path / "gym"
    overlay = gym / "overlay"
    overlay.mkdir(parents=True)
    (overlay / "overlay-manifest.yaml").write_text(
        "components: {}\n", encoding="utf-8"
    )
    tool = gym / "scripts/refactor/update_overlay_manifest.py"
    tool.parent.mkdir(parents=True)
    tool.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "import yaml\n"
        "overlay = Path(sys.argv[sys.argv.index('--overlay') + 1])\n"
        "path = overlay / 'overlay-manifest.yaml'\n"
        "manifest = yaml.safe_load(path.read_text(encoding='utf-8'))\n"
        "for item in (manifest.get('components') or {}).values():\n"
        "    item.setdefault('tree_sha256', 'stub')\n"
        "path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding='utf-8')\n",
        encoding="utf-8",
    )
    return gym


def _publish_faultsrc(tmp_path):
    target = tmp_path / "release"
    _write_publishable_release(
        target,
        ref_id="faultsrc-task-metadata-publish-test",
    )
    env_publish.build_compile_result(str(target))
    gym = _fake_gym(tmp_path)
    result = env_publish.publish_release(
        release_dir=target,
        gym_root=gym,
        name="faultsrc-task-metadata",
    )
    return gym, result


def test_publish_materializes_and_pins_task_metadata_asset(tmp_path):
    gym, result = _publish_faultsrc(tmp_path)
    benchmark = "synth-faultsrc-task-metadata"
    bench_dir = gym / "overlay" / "benchmarks" / benchmark
    sidecar_path = bench_dir / TASK_METADATA_PATH
    sidecar_bytes = sidecar_path.read_bytes()
    record = json.loads((bench_dir / "publish.json").read_text(encoding="utf-8"))

    assert sidecar_path.is_file()
    assert record["assets"]["taskMetadata"] == (
        f"benchmarks/{benchmark}/{TASK_METADATA_PATH}"
    )
    assert record["assets"]["taskMetadataSha256"] == hashlib.sha256(
        sidecar_bytes
    ).hexdigest()
    assert result["assets"] == record["assets"]

    before = {
        str(path.relative_to(gym)): path.read_bytes()
        for path in sorted(gym.rglob("*"))
        if path.is_file()
    }
    env_publish.publish_release(
        release_dir=tmp_path / "release",
        gym_root=gym,
        name="faultsrc-task-metadata",
    )
    after = {
        str(path.relative_to(gym)): path.read_bytes()
        for path in sorted(gym.rglob("*"))
        if path.is_file()
    }
    assert after == before


def test_publish_wraps_task_metadata_sidecar_validation_error(
    tmp_path, monkeypatch
):
    target = tmp_path / "release"
    _write_publishable_release(
        target,
        ref_id="faultsrc-task-metadata-error-test",
    )
    compile_result = env_publish.build_compile_result(str(target))

    def fail_validation(**_kwargs):
        raise env_publish.GymPublishError("sidecar rejected")

    monkeypatch.setattr(env_publish, "validate_task_metadata", fail_validation)

    with pytest.raises(
        env_publish.GymPublishError,
        match=(
            "faultsrc task metadata sidecar validation failed: "
            "sidecar rejected"
        ),
    ):
        env_publish._load_verified_release(
            compile_result["envRelease"],
            metadata_root=Path(compile_result["compileResultPath"]).parent,
        )


def test_faultsrc_publish_status_matches_quality_and_release_grade(tmp_path):
    gym, result = _publish_faultsrc(tmp_path)
    benchmark = "synth-faultsrc-task-metadata"
    bench_dir = gym / "overlay" / "benchmarks" / benchmark
    record = json.loads((bench_dir / "publish.json").read_text(encoding="utf-8"))
    release_record = json.loads(
        (tmp_path / "release" / "release.json").read_text(encoding="utf-8")
    )
    quality = json.loads(
        (tmp_path / "release" / "quality_report.json").read_text(encoding="utf-8")
    )

    assert quality["release_grade"] == "preview-candidate"
    assert release_record["quality"]["release_grade"] == quality["release_grade"]
    assert record["status"] == quality["release_grade"]
    assert record["runnable"] is True
    assert record["quality"] == release_record["quality"] == {
        "release_grade": quality["release_grade"],
        "quality_levels": quality["quality_levels"],
    }
    assert result["status"] == record["status"]


def test_faultsrc_publish_fails_closed_when_quality_report_is_missing(tmp_path):
    target = tmp_path / "release"
    _write_publishable_release(
        target,
        ref_id="faultsrc-missing-quality-test",
    )
    (target / "quality_report.json").unlink()
    env_publish.build_compile_result(str(target))

    with pytest.raises(env_publish.GymPublishError, match="quality_report"):
        env_publish.publish_release(
            release_dir=target,
            gym_root=_fake_gym(tmp_path),
            name="faultsrc-missing-quality",
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("ref_id", "refId"),
        ("version", "version"),
        ("fingerprint", "content_digest"),
        ("asset_sha256", "asset_sha256"),
        ("grade", "release_grade"),
        ("g1", "G1"),
    ],
)
def test_faultsrc_publish_fails_closed_on_quality_mismatch(
    tmp_path, mutation, message
):
    target = tmp_path / "release"
    _write_publishable_release(
        target,
        ref_id="faultsrc-quality-mismatch-test",
    )
    quality = json.loads((target / "quality_report.json").read_text(encoding="utf-8"))
    if mutation == "ref_id":
        quality["refId"] = "different-release"
    elif mutation == "version":
        quality["version"] += 1
    elif mutation == "fingerprint":
        quality["digests"]["content_digest"] = "0" * 16
    elif mutation == "asset_sha256":
        quality["digests"]["asset_sha256"] = "0" * 64
    elif mutation == "grade":
        quality["release_grade"] = "unknown-grade"
    else:
        quality["quality_levels"]["G1"] = "conditional"
    (target / "quality_report.json").write_text(
        json.dumps(quality, indent=2) + "\n",
        encoding="utf-8",
    )
    _sync_quality_hash(target)
    env_publish.build_compile_result(str(target))

    with pytest.raises(env_publish.GymPublishError, match=message):
        env_publish.publish_release(
            release_dir=target,
            gym_root=_fake_gym(tmp_path),
            name="faultsrc-quality-mismatch",
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing", "missing task metadata"),
        ("schema", "schema_version"),
        ("scope", "fingerprint_scope"),
        ("fingerprint", "package_fingerprint"),
        ("tasks", "task set"),
    ],
)
def test_publish_task_metadata_validation_fails_closed(mutation, message):
    _ = _surface_neutral_bundle()
    _scenarios, bundle = _
    package_files = dict(bundle.files)
    rows = [
        json.loads(line)
        for line in package_files["tasks.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    payload = json.loads(package_files[TASK_METADATA_PATH].decode("utf-8"))
    if mutation == "missing":
        package_files.pop(TASK_METADATA_PATH)
    elif mutation == "schema":
        payload["schema_version"] = 3
    elif mutation == "scope":
        payload["fingerprint_scope"] = "final-manifest"
    elif mutation == "fingerprint":
        payload["package_fingerprint"] = "0" * 16
    else:
        payload["tasks"].pop(next(iter(payload["tasks"])))
    if mutation != "missing":
        package_files[TASK_METADATA_PATH] = (
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8")

    with pytest.raises(env_publish.GymPublishError, match=message):
        env_publish.validate_task_metadata(
            package_files=package_files,
            manifest=bundle.manifest,
            package_tasks=rows,
        )
