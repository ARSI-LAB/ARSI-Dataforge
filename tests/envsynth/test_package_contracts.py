"""Result-contract boundaries for neutral environment packages."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path

import pytest
import yaml

from data_designer.integrations.gym import env_publish
from data_designer.pipelines.envsynth import gym_contract, package
from data_designer.pipelines.envsynth.package_identity import compute_fingerprint
from data_designer.pipelines.faultsrc import package as faultsrc_package
from data_designer.pipelines.faultsrc import release
from data_designer.pipelines.faultsrc.package import (
    FAULTSRC_RESULT_CONTRACT,
    TASK_METADATA_FINGERPRINT_SCOPE,
    TASK_METADATA_SCHEMA_VERSION,
)
from data_designer.pipelines.faultsrc.scenarios.strategies import REFERENCE_STRATEGIES
from data_designer.pipelines.faultsrc.split import build_split_plan
from tests.envsynth.env_fixtures import run_template_build
from tests.faultsrc.fixtures import make_spec, scenario_variant


_MISSING = object()
_FINAL_ANSWER_CONTRACT = (
    "Return the complete faultsrc-diagnosis-v1 JSON object as the final response."
)
_FORBIDDEN_TRANSPORT_PHRASES = (
    "submission tool",
    "result channel",
    "brief final response",
)
_FORBIDDEN_GOAL_SURFACE_PHRASES = ("/out", "/data", "write_file", "bash")
_TICKETS = [
    ("GD-2026-0001", "first", "closed"),
    ("GD-2026-0002", "second", "pending"),
    ("GD-2026-0003", "third", "draft"),
]


def _write_neutral_package(
    root: Path, *, result_contract: object = _MISSING
) -> None:
    files = {
        "tasks.jsonl": b'{"task_id":"neutral-task"}\n',
        "fs/snapshot.jsonl": b'{"path":"/README.md","content":"evidence\\n"}\n',
    }
    manifest = {
        "ref_id": "neutral-contract-test",
        "profile": "neutral",
        "fingerprint": compute_fingerprint(
            "neutral-contract-test", "1", "neutral", files
        ),
    }
    if result_contract is not _MISSING:
        manifest["result_contract"] = result_contract
    root.mkdir()
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (root / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("create_system", "external_attr", "name"),
    [
        (3, (stat.S_IFDIR | 0o755) << 16, "gold_solution/"),
        (3, (stat.S_IFDIR | 0o755) << 16, "gold_solution"),
        (0, 0x10, "gold_solution"),
    ],
)
def test_read_env_package_zip_bytes_rejects_directory_members(
    create_system, external_attr, name
):
    directory = zipfile.ZipInfo(name)
    directory.create_system = create_system
    directory.external_attr = external_attr
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(directory, b"")

    with pytest.raises(package.EnvPackageError, match="directory"):
        package.read_env_package_zip_bytes(buffer.getvalue())


@pytest.mark.parametrize("result_contract", [_MISSING, "not-a-faultsrc-contract"])
def test_load_env_package_rejects_missing_or_wrong_expected_contract(
    tmp_path, result_contract
):
    package_dir = tmp_path / "package"
    _write_neutral_package(package_dir, result_contract=result_contract)

    with pytest.raises(package.EnvPackageError, match="result_contract"):
        package.load_env_package(
            str(package_dir),
            expected_profile="neutral",
            expected_result_contract=FAULTSRC_RESULT_CONTRACT,
        )


def test_load_env_package_keeps_ordinary_neutral_packages_available(tmp_path):
    package_dir = tmp_path / "package"
    _write_neutral_package(package_dir)

    manifest, files = package.load_env_package(str(package_dir))

    assert manifest["profile"] == "neutral"
    assert "result_contract" not in manifest
    assert files["tasks.jsonl"] == b'{"task_id":"neutral-task"}\n'


def test_load_env_package_rejects_wrong_expected_profile(tmp_path):
    package_dir = tmp_path / "package"
    _write_neutral_package(package_dir)

    with pytest.raises(package.EnvPackageError, match="profile"):
        package.load_env_package(str(package_dir), expected_profile="office")


def _rewrite_release_as_neutral_with_contract(
    release_dir: Path,
    *,
    result_contract: object = _MISSING,
    include_faultsrc_metadata: bool = False,
    tasks_sha256: object = _MISSING,
) -> None:
    package_dir = release_dir / "package"
    manifest_path = package_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    tasks = [
        json.loads(line)
        for line in (package_dir / "tasks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    projected_members = set(gym_contract.PUBLIC_PACKAGE_BASE_MEMBERS)
    if include_faultsrc_metadata:
        projected_members.add(env_publish.TASK_METADATA_PATH)
    files = {}
    for path in sorted(package_dir.rglob("*")):
        if not path.is_file() or path == manifest_path:
            continue
        relative = str(path.relative_to(package_dir)).replace("\\", "/")
        if relative in projected_members:
            files[relative] = path.read_bytes()
    if "audit/split_plan.json" not in files:
        files["audit/split_plan.json"] = (
            json.dumps(
                {
                    "search_train": [task["task_id"] for task in tasks],
                    "validation": [],
                    "holdout": [],
                    "views": {
                        "ood_probe": [],
                        "non_ood_holdout": [],
                    },
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
    if include_faultsrc_metadata:
        base_fingerprint = compute_fingerprint(
            str(manifest["ref_id"]), "1", "neutral", files
        )
        metadata = {
            "schema_version": TASK_METADATA_SCHEMA_VERSION,
            "fingerprint_scope": TASK_METADATA_FINGERPRINT_SCOPE,
            "package_fingerprint": base_fingerprint,
            "tasks": {
                task["task_id"]: {
                    "family": task.get("metadata", {}).get("family", "faultsrc")
                }
                for task in tasks
            },
        }
        metadata_path = package_dir / env_publish.TASK_METADATA_PATH
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps(metadata, sort_keys=True) + "\n", encoding="utf-8"
        )
        files[str(metadata_path.relative_to(package_dir)).replace("\\", "/")] = (
            metadata_path.read_bytes()
        )
    manifest["profile"] = "neutral"
    if result_contract is _MISSING:
        manifest.pop("result_contract", None)
    else:
        manifest["result_contract"] = result_contract
    fingerprint = compute_fingerprint(
        str(manifest["ref_id"]), "1", "neutral", files
    )
    manifest["fingerprint"] = fingerprint
    for task in tasks:
        task["env_release"]["fingerprint"] = fingerprint
    tasks_bytes = (
        "\n".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True)
            for row in tasks
        )
        + "\n"
    ).encode("utf-8")
    (package_dir / "tasks.jsonl").write_bytes(tasks_bytes)
    if tasks_sha256 is None:
        manifest.pop("tasks_sha256", None)
    elif tasks_sha256 is _MISSING:
        manifest["tasks_sha256"] = hashlib.sha256(tasks_bytes).hexdigest()
    else:
        manifest["tasks_sha256"] = tasks_sha256
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    for relative, content in files.items():
        if relative == "tasks.jsonl":
            continue
        path = package_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    for path in sorted(package_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = str(path.relative_to(package_dir)).replace("\\", "/")
        if relative not in projected_members:
            path.unlink()

    release_files = {
        str(path.relative_to(package_dir)).replace("\\", "/"): path.read_bytes()
        for path in sorted(package_dir.rglob("*"))
        if path.is_file() and path != manifest_path
    }
    release_files["manifest.json"] = manifest_bytes
    zip_bytes = package.deterministic_zip_bytes(release_files)
    asset_sha256 = hashlib.sha256(zip_bytes).hexdigest()
    (release_dir / package.ZIP_NAME).write_bytes(zip_bytes)

    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["manifest"] = manifest
    release["fingerprint"] = fingerprint
    release["assetSha256"] = asset_sha256
    release_path.write_text(
        json.dumps(release, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    for metadata_name in (
        "compile-result.json",
        "env_release.json",
        "tasks.json",
    ):
        (release_dir / metadata_name).unlink(missing_ok=True)


@pytest.mark.parametrize(
    "result_contract", [_MISSING, "not-a-faultsrc-contract"]
)
def test_publish_rejects_invalid_neutral_contract_instead_of_downgrading(
    tmp_path, result_contract
):
    _, _, compile_result_path = run_template_build(
        tmp_path,
        _TICKETS,
        asset_name="contract-tamper-assets",
    )
    release_dir = Path(
        json.loads(compile_result_path.read_text(encoding="utf-8"))["envRelease"][
            "assetDir"
        ]
    ).parent
    _rewrite_release_as_neutral_with_contract(
        release_dir,
        result_contract=result_contract,
        include_faultsrc_metadata=True,
    )

    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    with pytest.raises(env_publish.GymPublishError, match="result_contract"):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="contract-tamper",
        )

    assert not (gym_root / "overlay" / "benchmarks").exists()


def test_publish_keeps_ordinary_neutral_package_without_contract(tmp_path):
    _, _, compile_result_path = run_template_build(
        tmp_path,
        _TICKETS,
        asset_name="generic-neutral-assets",
    )
    release_dir = Path(
        json.loads(compile_result_path.read_text(encoding="utf-8"))["envRelease"][
            "assetDir"
        ]
    ).parent
    _rewrite_release_as_neutral_with_contract(release_dir, tasks_sha256=None)

    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    result = env_publish.publish_release(
        release_dir=release_dir,
        gym_root=gym_root,
        name="generic-neutral",
    )

    assert result["status"] == "published"
    assert (
        gym_root
        / "overlay"
        / "benchmarks"
        / "synth-generic-neutral"
        / "assets"
        / package.ZIP_NAME
    ).is_file()


def _prepare_faultsrc_contract_release(
    tmp_path: Path,
    *,
    asset_name: str,
    tasks_sha256: object = _MISSING,
) -> Path:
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
    release_dir = tmp_path / asset_name
    release.write_release(
        str(release_dir),
        scenarios,
        make_spec(),
        ref_id=asset_name,
        split_plan=build_split_plan(
            scenarios, holdout_families=["cluster-attach"]
        ),
        catalog_validator=lambda *_args: None,
    )
    if tasks_sha256 is not _MISSING:
        package_dir = release_dir / "package"
        manifest_path = package_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if tasks_sha256 is None:
            manifest.pop("tasks_sha256", None)
        else:
            manifest["tasks_sha256"] = tasks_sha256
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)
            + "\n",
            encoding="utf-8",
        )

        package_files = {
            str(path.relative_to(package_dir)).replace("\\", "/"): path.read_bytes()
            for path in sorted(package_dir.rglob("*"))
            if path.is_file()
        }
        zip_bytes = package.deterministic_zip_bytes(package_files)
        asset_sha256 = hashlib.sha256(zip_bytes).hexdigest()
        (release_dir / package.ZIP_NAME).write_bytes(zip_bytes)

        release_path = release_dir / "release.json"
        release_record = json.loads(release_path.read_text(encoding="utf-8"))
        release_record["manifest"] = manifest
        release_record["assetSha256"] = asset_sha256
        release_path.write_text(
            json.dumps(
                release_record, ensure_ascii=False, sort_keys=True, indent=2
            )
            + "\n",
            encoding="utf-8",
        )

        quality_path = release_dir / "quality_report.json"
        quality_report = json.loads(quality_path.read_text(encoding="utf-8"))
        quality_report["digests"]["asset_sha256"] = asset_sha256
        quality_path.write_text(
            json.dumps(
                quality_report, ensure_ascii=False, sort_keys=True, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
    return release_dir


def test_publish_accepts_valid_faultsrc_contract(tmp_path):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="valid-faultsrc-assets"
    )
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    result = env_publish.publish_release(
        release_dir=release_dir,
        gym_root=gym_root,
        name="valid-faultsrc",
    )

    benchmark = "synth-valid-faultsrc"
    metadata_path = (
        gym_root
        / "overlay"
        / "benchmarks"
        / benchmark
        / env_publish.TASK_METADATA_PATH
    )
    expected_relative = "benchmarks/{}/{}".format(
        benchmark, env_publish.TASK_METADATA_PATH
    )
    assert result["assets"]["taskMetadata"] == expected_relative
    assert result["assets"]["taskMetadataSha256"] == hashlib.sha256(
        metadata_path.read_bytes()
    ).hexdigest()
    assert result["sidecars"]["oracle.jsonl"] == {
        "path": "benchmarks/{}/assets/oracle.jsonl".format(benchmark),
        "sha256": hashlib.sha256(
            (release_dir / "oracle.jsonl").read_bytes()
        ).hexdigest(),
    }
    assert result["sidecars"]["oracle.pin.json"] == {
        "path": "benchmarks/{}/assets/oracle.pin.json".format(benchmark),
        "sha256": hashlib.sha256(
            (release_dir / "oracle.pin.json").read_bytes()
        ).hexdigest(),
    }


def test_faultsrc_answer_contract_is_consistent_across_goal_prompt_and_rubric(
    tmp_path,
):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="answer-contract-assets"
    )
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    result = env_publish.publish_release(
        release_dir=release_dir,
        gym_root=gym_root,
        name="faultsrc-answer-contract",
    )
    assert result["status"] in env_publish.FAULTSRC_RELEASE_GRADES

    tasks = [
        json.loads(line)
        for line in (release_dir / "package" / "tasks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    gym_contract.validate_tasks(tasks)
    for task in tasks:
        assert _FINAL_ANSWER_CONTRACT in task["goal"]
        assert "without a wrapper" in task["goal"]
        for phrase in _FORBIDDEN_TRANSPORT_PHRASES:
            assert phrase not in task["goal"]
        for phrase in _FORBIDDEN_GOAL_SURFACE_PHRASES:
            assert phrase not in task["goal"]

        verifier = task["success_check"]["verifier_spec"]
        assert verifier["kind"] == "answer_rubric"
        payload = verifier["payload"]
        assert payload["required"] == {
            "schema_version": "faultsrc-diagnosis-v1",
            "task_id": task["task_id"],
        }
        diagnosis = {
            "schema_version": "faultsrc-diagnosis-v1",
            "task_id": task["task_id"],
            "status": "concluded",
            "root_cause_types": ["peer_process_exit"],
            "root_cause_targets": ["rank-0"],
            "domains": ["D1"],
            "locations": ["node-a/rank-0/process"],
            "evidence_refs": ["evidence-1"],
            "causal_summary": "The peer process exited before the handshake.",
            "competing_causes": [],
            "requested_observations": [],
            "confidence": 0.9,
        }
        wire = faultsrc_package.canonical_submission_text(diagnosis)
        parsed = json.loads(wire)
        assert set(parsed) == set(faultsrc_package.SUBMISSION_FIELDS)
        assert set(payload["fields"]) <= set(parsed)
        for required_name, expected in payload["required"].items():
            assert parsed[required_name] == expected

    prompt_path = (
        gym_root
        / "overlay"
        / "benchmarks"
        / "prompts"
        / "synth-faultsrc-answer-contract"
        / "agent.yaml"
    )
    prompt = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    prompt_text = "{}\n{}".format(prompt["system"], prompt["user"])
    assert _FINAL_ANSWER_CONTRACT in prompt["system"]
    assert "without a wrapper" in prompt["user"]
    for phrase in _FORBIDDEN_TRANSPORT_PHRASES:
        assert phrase not in prompt_text

    for family, strategy in REFERENCE_STRATEGIES.items():
        assert _FINAL_ANSWER_CONTRACT in strategy, family
        for phrase in _FORBIDDEN_TRANSPORT_PHRASES:
            assert phrase not in strategy, (family, phrase)


def test_publish_writes_verified_zip_bytes_after_source_replacement(
    tmp_path, monkeypatch
):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="publish-race-assets"
    )
    source_zip = release_dir / package.ZIP_NAME
    verified_bytes = source_zip.read_bytes()
    real_validate = env_publish.validate_public_zip

    def validate_then_replace(data, **kwargs):
        real_validate(data, **kwargs)
        source_zip.write_bytes(b"replacement after validation")

    monkeypatch.setattr(
        env_publish, "validate_public_zip", validate_then_replace
    )
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    env_publish.publish_release(
        release_dir=release_dir,
        gym_root=gym_root,
        name="publish-race",
    )

    published_zip = (
        gym_root
        / "overlay"
        / "benchmarks"
        / "synth-publish-race"
        / "assets"
        / package.ZIP_NAME
    )
    assert published_zip.read_bytes() == verified_bytes
    assert source_zip.read_bytes() == b"replacement after validation"


@pytest.mark.parametrize(
    "missing",
    [
        ("oracle.jsonl",),
        ("oracle.pin.json",),
        ("oracle.jsonl", "oracle.pin.json"),
    ],
)
def test_faultsrc_publish_requires_both_oracle_sidecars(tmp_path, missing):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="missing-oracle-sidecars"
    )
    for name in missing:
        (release_dir / name).unlink()
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    with pytest.raises(env_publish.GymPublishError, match="oracle sidecars"):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="faultsrc-missing-oracle",
        )

    assert not (
        gym_root / "overlay" / "benchmarks" / "synth-faultsrc-missing-oracle"
    ).exists()


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("oracle.jsonl", "oracle.jsonl"),
        ("oracle.pin.json", "oracle.pin.json"),
    ],
)
def test_faultsrc_publish_rejects_empty_oracle_sidecar(tmp_path, name, message):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="empty-oracle-sidecar"
    )
    (release_dir / name).write_bytes(b"")
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    with pytest.raises(env_publish.GymPublishError, match=message):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="faultsrc-empty-oracle",
        )


@pytest.mark.parametrize(
    "pin",
    [
        b"not-json\n",
        b"[]\n",
        b'{"oracle_sha256":"' + b"0" * 64 + b'"}\n',
        b'{"oracle_sha256":"' + b"0" * 64 + b'","tasks_sha256":"' + b"0" * 64 + b'","extra":1}\n',
    ],
)
def test_faultsrc_publish_rejects_invalid_oracle_pin(tmp_path, pin):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="invalid-oracle-pin"
    )
    (release_dir / "oracle.pin.json").write_bytes(pin)
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    with pytest.raises(env_publish.GymPublishError, match="oracle.pin.json"):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="faultsrc-invalid-oracle-pin",
        )


@pytest.mark.parametrize("field", ["oracle_sha256", "tasks_sha256"])
def test_faultsrc_publish_rejects_oracle_pin_hash_mismatch(tmp_path, field):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="oracle-pin-hash-mismatch"
    )
    pin_path = release_dir / "oracle.pin.json"
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    pin[field] = "0" * 64
    pin_path.write_text(
        json.dumps(pin, sort_keys=True) + "\n", encoding="utf-8"
    )
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    with pytest.raises(env_publish.GymPublishError, match=field):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="faultsrc-oracle-pin-hash",
        )


@pytest.mark.parametrize("oracle_sha256", [_MISSING, "", "0" * 64])
def test_faultsrc_publish_binds_oracle_pin_to_release_metadata(
    tmp_path, oracle_sha256
):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="oracle-release-binding"
    )
    compile_result = env_publish.build_compile_result(release_dir)
    compile_root = Path(compile_result["compileResultPath"]).parent
    env_release_path = compile_root / "env_release.json"
    env_release = json.loads(env_release_path.read_text(encoding="utf-8"))
    if oracle_sha256 is _MISSING:
        env_release.pop("oracle_sha256", None)
    else:
        env_release["oracle_sha256"] = oracle_sha256
    env_release_path.write_text(
        json.dumps(env_release, sort_keys=True) + "\n", encoding="utf-8"
    )
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)
    payload = {
        "compileResultPath": compile_result["compileResultPath"],
        "name": "faultsrc-oracle-binding",
    }
    assert compile_result["envRelease"]["oracle_sha256"]
    assert compile_result["envRelease"]["oracle_path"] == "oracle.jsonl"
    assert (
        compile_result["envRelease"]["oracle_pin_path"] == "oracle.pin.json"
    )
    assert env_release["oracle_path"] == "oracle.jsonl"
    assert env_release["oracle_pin_path"] == "oracle.pin.json"
    taskset = json.loads(
        (compile_root / "tasks.json").read_text(encoding="utf-8")
    )
    assert taskset["envRelease"]["oracle_path"] == "oracle.jsonl"
    assert taskset["envRelease"]["oracle_pin_path"] == "oracle.pin.json"

    with pytest.raises(env_publish.GymPublishError, match="oracle_sha256"):
        env_publish.publish(
            payload,
            gym_root,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("oracle_path", None, "oracle_path"),
        ("oracle_path", "../oracle.jsonl", "oracle_path"),
        ("oracle_path", "/oracle.jsonl", "oracle_path"),
        ("oracle_path", r"..\\oracle.jsonl", "oracle_path"),
        ("oracle_path", "oracle.pin.json", "oracle_path"),
        ("oracle_pin_path", None, "oracle_pin_path"),
        ("oracle_pin_path", "../oracle.pin.json", "oracle_pin_path"),
        ("oracle_pin_path", "/oracle.pin.json", "oracle_pin_path"),
        (
            "oracle_pin_path",
            r"..\\oracle.pin.json",
            "oracle_pin_path",
        ),
        ("oracle_pin_path", "oracle.jsonl", "oracle_pin_path"),
    ],
)
def test_faultsrc_publish_binds_release_metadata_to_oracle_paths(
    tmp_path, field, value, message
):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="oracle-release-path-binding"
    )
    compile_result = env_publish.build_compile_result(release_dir)
    compile_root = Path(compile_result["compileResultPath"]).parent
    env_release_path = compile_root / "env_release.json"
    env_release = json.loads(env_release_path.read_text(encoding="utf-8"))
    if value is None:
        env_release.pop(field, None)
    else:
        env_release[field] = value
    env_release_path.write_text(
        json.dumps(env_release, sort_keys=True) + "\n", encoding="utf-8"
    )
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)
    payload = {
        "compileResultPath": compile_result["compileResultPath"],
        "name": "faultsrc-oracle-path-binding",
    }

    with pytest.raises(env_publish.GymPublishError, match=message):
        env_publish.publish(payload, gym_root)


def test_faultsrc_publish_rejects_oracle_sidecar_symlink_outside_release(
    tmp_path,
):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="symlinked-oracle-sidecar"
    )
    oracle_path = release_dir / "oracle.jsonl"
    outside = tmp_path / "outside-oracle.jsonl"
    outside.write_bytes(oracle_path.read_bytes())
    oracle_path.unlink()
    try:
        oracle_path.symlink_to(outside)
    except OSError as error:
        pytest.skip("symlink creation is unavailable: {}".format(error))
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    with pytest.raises(env_publish.GymPublishError, match="symbolic link|contain"):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="faultsrc-symlink-oracle",
        )


def test_faultsrc_oracle_validation_failure_does_not_delete_existing_assets(
    tmp_path,
):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="oracle-transactional-publish"
    )
    gym_root = tmp_path / "gym"
    assets_dir = (
        gym_root
        / "overlay"
        / "benchmarks"
        / "synth-faultsrc-oracle-transaction"
        / "assets"
    )
    assets_dir.mkdir(parents=True)
    stale = assets_dir / "gym-env-package-old.zip"
    stale.write_bytes(b"existing")
    (release_dir / "oracle.pin.json").unlink()

    with pytest.raises(env_publish.GymPublishError, match="oracle sidecars"):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="faultsrc-oracle-transaction",
        )

    assert stale.read_bytes() == b"existing"


@pytest.mark.parametrize(
    ("tasks_sha256", "message"),
    [
        (None, "tasks_sha256"),
        ("", "tasks_sha256"),
        ("0" * 64, "tasks_sha256"),
    ],
)
def test_faultsrc_publish_rejects_missing_or_wrong_tasks_sha256(
    tmp_path, tasks_sha256, message
):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path,
        asset_name="tasks-sha-contract-assets",
        tasks_sha256=tasks_sha256,
    )
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)

    with pytest.raises(env_publish.GymPublishError, match=message):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="faultsrc-tasks-sha",
        )


def test_faultsrc_publish_rejects_missing_task_metadata_assets(
    tmp_path, monkeypatch
):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="missing-metadata-assets"
    )
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)
    monkeypatch.setattr(
        env_publish,
        "validate_task_metadata",
        lambda **_kwargs: (None, {}),
    )

    with pytest.raises(env_publish.GymPublishError, match="task metadata"):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="faultsrc-missing-metadata",
        )

    assert not (
        gym_root / "overlay" / "benchmarks" / "synth-faultsrc-missing-metadata"
    ).exists()


def test_faultsrc_publish_rejects_task_metadata_bytes_outside_package(
    tmp_path, monkeypatch
):
    release_dir = _prepare_faultsrc_contract_release(
        tmp_path, asset_name="tampered-metadata-assets"
    )
    gym_root = tmp_path / "gym"
    (gym_root / "overlay").mkdir(parents=True)
    monkeypatch.setattr(
        env_publish,
        "validate_task_metadata",
        lambda **_kwargs: (b'{"tampered":true}\n', {}),
    )

    with pytest.raises(
        env_publish.GymPublishError,
        match="does not match the package",
    ):
        env_publish.publish_release(
            release_dir=release_dir,
            gym_root=gym_root,
            name="faultsrc-tampered-metadata",
        )


@pytest.mark.parametrize(
    ("metadata_path", "digest", "message"),
    [
        (
            "benchmarks/synth-faultsrc-contract/audit/task_metadata.json",
            "",
            "SHA-256",
        ),
        (
            "benchmarks/synth-faultsrc-contract/audit/task_metadata.json",
            "0" * 64,
            "SHA-256",
        ),
        (
            "",
            None,
            "path",
        ),
        (
            "../outside/task_metadata.json",
            None,
            "path",
        ),
        (
            "/absolute/task_metadata.json",
            None,
            "path",
        ),
        (
            r"benchmarks\synth-faultsrc-contract\audit\task_metadata.json",
            None,
            "path",
        ),
    ],
)
def test_faultsrc_publish_assets_validate_path_and_hash(
    metadata_path, digest, message
):
    metadata_bytes = b'{"schema_version":3}\n'
    actual_digest = hashlib.sha256(metadata_bytes).hexdigest()
    assets = {
        "taskMetadata": metadata_path,
        "taskMetadataSha256": actual_digest if digest is None else digest,
    }

    with pytest.raises(env_publish.GymPublishError, match=message):
        env_publish._validate_faultsrc_publish_assets(
            manifest={"result_contract": FAULTSRC_RESULT_CONTRACT},
            benchmark="synth-faultsrc-contract",
            assets=assets,
            task_metadata_bytes=metadata_bytes,
        )


def test_faultsrc_publish_assets_reject_both_sidecars_missing():
    with pytest.raises(env_publish.GymPublishError, match="task metadata"):
        env_publish._validate_faultsrc_publish_assets(
            manifest={"result_contract": FAULTSRC_RESULT_CONTRACT},
            benchmark="synth-faultsrc-contract",
            assets={},
            task_metadata_bytes=b'{"schema_version":3}\n',
        )


def _faultsrc_public_audit_manifest() -> bytes:
    return (
        json.dumps(
            {
                "schema_version": "gym-env-package-v1",
                "ref_id": "faultsrc-public-contract",
                "generator": {
                    "name": "faultsrc-test",
                    "code_hash": "a" * 64,
                    "seed": 42,
                },
                "clock": None,
                "task_count": 1,
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def test_validate_public_zip_rejects_faultsrc_tasks_sha256_mismatch():
    buffer = io.BytesIO()
    manifest = {
        "ref_id": "faultsrc-public-contract",
        "profile": "neutral",
        "result_contract": FAULTSRC_RESULT_CONTRACT,
        "tasks_sha256": "0" * 64,
    }
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in env_publish.FAULTSRC_PUBLIC_ZIP_MEMBERS:
            content = b"{}\n"
            if name == "manifest.json":
                content = json.dumps(manifest).encode("utf-8")
            elif name == "tasks.jsonl":
                content = b'{"task_id":"faultsrc-task"}\n'
            elif name == "audit/manifest.json":
                content = _faultsrc_public_audit_manifest()
            archive.writestr(name, content)

    with pytest.raises(env_publish.GymPublishError, match="tasks_sha256"):
        env_publish.validate_public_zip(buffer.getvalue())


def _minimal_public_zip(members=None) -> bytes:
    buffer = io.BytesIO()
    manifest = {"ref_id": "public-contract", "profile": "neutral"}
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in env_publish.PUBLIC_ZIP_BASE_MEMBERS:
            content = b"{}\n"
            if name == "manifest.json":
                content = json.dumps(manifest).encode("utf-8")
            archive.writestr(name, content)
        for name, content in members or []:
            archive.writestr(name, content)
    return buffer.getvalue()


def test_validate_public_zip_rejects_duplicate_members():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in env_publish.PUBLIC_ZIP_BASE_MEMBERS:
            archive.writestr(name, b"{}\n")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("tasks.jsonl", b"{}\n")

    with pytest.raises(env_publish.GymPublishError, match="duplicate"):
        env_publish.validate_public_zip(buffer.getvalue())


def test_validate_public_zip_rejects_symlink_members():
    symlink = zipfile.ZipInfo("audit/linked")
    symlink.create_system = 3
    symlink.external_attr = (stat.S_IFLNK | 0o777) << 16

    with pytest.raises(env_publish.GymPublishError, match="symlink"):
        env_publish.validate_public_zip(
            _minimal_public_zip([(symlink, b"outside")])
        )


def test_validate_public_zip_rejects_case_colliding_members():
    with pytest.raises(env_publish.GymPublishError, match="collision"):
        env_publish.validate_public_zip(
            _minimal_public_zip([("Tasks.jsonl", b"{}\n")])
        )


def test_validate_public_zip_rejects_file_directory_collision():
    with pytest.raises(env_publish.GymPublishError, match="collision"):
        env_publish.validate_public_zip(
            _minimal_public_zip([("audit", b"file")])
        )


def test_validate_public_zip_rejects_compressed_size_over_limit(monkeypatch):
    monkeypatch.setattr(env_publish, "MAX_PACKAGE_COMPRESSED_BYTES", 64)

    with pytest.raises(env_publish.GymPublishError, match="compressed size"):
        env_publish.validate_public_zip(_minimal_public_zip())


def test_validate_public_zip_keeps_faultsrc_hash_check_without_whitelist():
    buffer = io.BytesIO()
    manifest = {
        "ref_id": "faultsrc-public-contract",
        "profile": "neutral",
        "result_contract": FAULTSRC_RESULT_CONTRACT,
        "tasks_sha256": "0" * 64,
    }
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in env_publish.FAULTSRC_PUBLIC_ZIP_MEMBERS:
            content = b"{}\n"
            if name == "manifest.json":
                content = json.dumps(manifest).encode("utf-8")
            elif name == "tasks.jsonl":
                content = b'{"task_id":"faultsrc-task"}\n'
            elif name == "audit/manifest.json":
                content = _faultsrc_public_audit_manifest()
            archive.writestr(name, content)

    with pytest.raises(env_publish.GymPublishError, match="tasks_sha256"):
        env_publish.validate_public_zip(
            buffer.getvalue(),
            enforce_whitelist=False,
        )


def test_validate_public_zip_rejects_wrong_neutral_contract():
    buffer = io.BytesIO()
    manifest = {
        "profile": "neutral",
        "result_contract": "not-a-faultsrc-contract",
    }
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in env_publish.PUBLIC_ZIP_BASE_MEMBERS:
            content = (
                json.dumps(manifest).encode("utf-8")
                if name == "manifest.json"
                else b"{}\n"
            )
            archive.writestr(name, content)

    with pytest.raises(env_publish.GymPublishError, match="result_contract"):
        env_publish.validate_public_zip(buffer.getvalue())


def test_validate_public_zip_rejects_missing_faultsrc_contract_with_metadata():
    buffer = io.BytesIO()
    manifest = {"profile": "neutral"}
    task_metadata = {
        "schema_version": TASK_METADATA_SCHEMA_VERSION,
        "fingerprint_scope": TASK_METADATA_FINGERPRINT_SCOPE,
    }
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in env_publish.FAULTSRC_PUBLIC_ZIP_MEMBERS:
            content = b"{}\n"
            if name == "manifest.json":
                content = json.dumps(manifest).encode("utf-8")
            elif name == env_publish.TASK_METADATA_PATH:
                content = json.dumps(task_metadata).encode("utf-8")
            archive.writestr(name, content)

    with pytest.raises(env_publish.GymPublishError, match="result_contract"):
        env_publish.validate_public_zip(buffer.getvalue())


def test_validate_public_zip_rejects_faultsrc_contract_without_neutral_profile():
    buffer = io.BytesIO()
    tasks_bytes = b'{"task_id":"faultsrc-task"}\n'
    manifest = {
        "ref_id": "faultsrc-public-contract",
        "result_contract": FAULTSRC_RESULT_CONTRACT,
        "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(),
    }
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in env_publish.FAULTSRC_PUBLIC_ZIP_MEMBERS:
            content = b"{}\n"
            if name == "manifest.json":
                content = json.dumps(manifest).encode("utf-8")
            elif name == "tasks.jsonl":
                content = tasks_bytes
            archive.writestr(name, content)

    with pytest.raises(env_publish.GymPublishError, match="result_contract"):
        env_publish.validate_public_zip(buffer.getvalue())


def test_validate_public_zip_rejects_missing_contract_with_malformed_metadata():
    buffer = io.BytesIO()
    manifest = {"profile": "neutral"}
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in env_publish.FAULTSRC_PUBLIC_ZIP_MEMBERS:
            content = (
                json.dumps(manifest).encode("utf-8")
                if name == "manifest.json"
                else b"{}\n"
            )
            archive.writestr(name, content)

    with pytest.raises(env_publish.GymPublishError, match="result_contract"):
        env_publish.validate_public_zip(buffer.getvalue())
