"""Faultsrc-specific Gym package and prompt contract tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from data_designer.integrations.gym import env_publish
from data_designer.pipelines.envsynth import gym_contract
from data_designer.pipelines.envsynth.package_identity import compute_fingerprint


FAULTSRC_CONTRACT = "faultsrc-diagnosis-v1"
_MISSING = object()


def _task(task_id: str, *, faultsrc: bool) -> dict:
    if faultsrc:
        verifier = {
            "kind": "answer_rubric",
            "payload": {
                "required": {"schema_version": FAULTSRC_CONTRACT},
                "fields": {
                    "status": {"weight": 1, "type": "exact"},
                },
                "pass_score": 0.7,
            },
        }
    else:
        verifier = {
            "kind": "state_assert",
            "payload": {
                "checks": [
                    {
                        "collection": "state",
                        "match": {"id": task_id},
                        "expect": {"status": "done"},
                    }
                ]
            },
        }
    return {
        "task_id": task_id,
        "env_release": {"ref_id": "demo", "fingerprint": "0" * 16},
        "goal": "diagnose the fault" if faultsrc else "complete the task",
        "success_check": {"verifier_spec": verifier},
        "max_steps": 8,
        "seed": 42,
    }


def _public_audit_manifest(ref_id: str, task_count: int) -> bytes:
    return (
        json.dumps(
            {
                "schema_version": "gym-env-package-v1",
                "ref_id": ref_id,
                "generator": {
                    "name": "faultsrc-test",
                    "code_hash": "a" * 64,
                    "seed": 42,
                },
                "clock": None,
                "task_count": task_count,
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _write_package(
    benchmark_dir: Path,
    tasks: list[dict],
    *,
    split: dict | None = None,
    manifest: dict | None = None,
    tasks_sha256: object = _MISSING,
) -> None:
    assets = benchmark_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {}
    faultsrc_package = (
        manifest is not None
        and manifest.get("result_contract") == FAULTSRC_CONTRACT
    ) or any(
        row["success_check"]["verifier_spec"]["payload"]
        .get("required", {})
        .get("schema_version")
        == FAULTSRC_CONTRACT
        for row in tasks
    )
    if split is None and not faultsrc_package:
        split = {
            "search_train": [row["task_id"] for row in tasks],
            "validation": [],
            "holdout": [],
            "views": {
                "ood_probe": [],
                "non_ood_holdout": [],
            },
        }
    if split is not None:
        files["audit/split_plan.json"] = json.dumps(split).encode("utf-8")
    ref_id = "demo"
    version = 1
    profile = "neutral"
    if manifest is not None:
        ref_id = str(manifest.get("ref_id", ref_id))
        version = int(manifest.get("version", version))
        profile = str(manifest.get("profile", profile))
    if faultsrc_package:
        files["fs/snapshot.jsonl"] = (
            b'{"path":"evidence.txt","content":"evidence"}\n'
        )
        files["audit/manifest.json"] = _public_audit_manifest(
            ref_id, len(tasks)
        )
        base_fingerprint = compute_fingerprint(
            ref_id, version, profile, files
        )
        files["audit/task_metadata.json"] = (
            json.dumps(
                {
                    "schema_version": 2,
                    "fingerprint_scope": "package-excluding-task-metadata",
                    "package_fingerprint": base_fingerprint,
                    "tasks": {
                        row["task_id"]: {
                            "family": "example-family",
                            "evidence_grade": "source-anchored",
                        }
                        for row in tasks
                    },
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        fingerprint = compute_fingerprint(
            ref_id, version, profile, files
        )
        for row in tasks:
            row["env_release"]["ref_id"] = ref_id
            row["env_release"]["fingerprint"] = fingerprint
    else:
        files["fs/snapshot.jsonl"] = (
            b'{"path":"evidence.txt","content":"evidence"}\n'
        )
        files["audit/manifest.json"] = _public_audit_manifest(
            ref_id, len(tasks)
        )
        base_fingerprint = compute_fingerprint(
            ref_id, version, profile, files
        )
    tasks_bytes = "".join(json.dumps(row) + "\n" for row in tasks).encode("utf-8")
    with zipfile.ZipFile(assets / "demo.zip", "w") as archive:
        archive.writestr("tasks.jsonl", tasks_bytes)
        if manifest is not None or not faultsrc_package:
            manifest_record = dict(manifest or {})
            manifest_record.setdefault("ref_id", ref_id)
            manifest_record.setdefault("version", version)
            manifest_record.setdefault("profile", profile)
            if manifest_record.get("result_contract") == FAULTSRC_CONTRACT:
                if tasks_sha256 is _MISSING:
                    manifest_record["tasks_sha256"] = hashlib.sha256(
                        tasks_bytes
                    ).hexdigest()
                elif tasks_sha256 is None:
                    manifest_record.pop("tasks_sha256", None)
                else:
                    manifest_record["tasks_sha256"] = tasks_sha256
                manifest_record["fingerprint"] = fingerprint
            elif not faultsrc_package:
                manifest_record["fingerprint"] = base_fingerprint
            files["manifest.json"] = json.dumps(manifest_record).encode("utf-8")
        for path, content in files.items():
            archive.writestr(path, content)


def _run_prepare(benchmark_dir: Path) -> subprocess.CompletedProcess[str]:
    prepare_path = benchmark_dir / "prepare.py"
    prepare_path.write_bytes(
        gym_contract.prepare_script(
            "demo", zip_name="demo.zip", data_name="demo.jsonl"
        )
    )
    return subprocess.run(
        [sys.executable, str(prepare_path)],
        capture_output=True,
        text=True,
    )


def _public_faultsrc_files(
    *,
    tasks: list[dict] | None = None,
    split: dict | None = None,
) -> dict[str, bytes]:
    tasks = tasks or [_task("fault-1", faultsrc=True)]
    split = split or {
        "search_train": [tasks[0]["task_id"]],
        "validation": [],
        "holdout": [],
        "views": {
            "ood_probe": [],
            "non_ood_holdout": [],
        },
    }
    ref_id = "public-contract"
    files = {
        "fs/snapshot.jsonl": b'{"path":"evidence.txt","content":"evidence"}\n',
        "audit/split_plan.json": (
            json.dumps(split, sort_keys=True) + "\n"
        ).encode("utf-8"),
    }
    files["audit/manifest.json"] = _public_audit_manifest(
        ref_id, len(tasks)
    )
    base_fingerprint = compute_fingerprint(ref_id, "1", "neutral", files)
    files[env_publish.TASK_METADATA_PATH] = (
        json.dumps(
            {
                "schema_version": env_publish.TASK_METADATA_SCHEMA_VERSION,
                "fingerprint_scope": env_publish.TASK_METADATA_FINGERPRINT_SCOPE,
                "package_fingerprint": base_fingerprint,
                "tasks": {
                    task["task_id"]: {
                        "family": "example-family",
                        "evidence_grade": "source-anchored",
                    }
                    for task in tasks
                },
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    fingerprint = compute_fingerprint(ref_id, "1", "neutral", files)
    for task in tasks:
        task["env_release"]["ref_id"] = ref_id
        task["env_release"]["fingerprint"] = fingerprint
    tasks_bytes = "".join(
        json.dumps(task, sort_keys=True) + "\n" for task in tasks
    ).encode("utf-8")
    files["tasks.jsonl"] = tasks_bytes
    manifest = {
        "ref_id": ref_id,
        "version": 1,
        "profile": "neutral",
        "result_contract": FAULTSRC_CONTRACT,
        "fingerprint": fingerprint,
        "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(),
    }
    files["manifest.json"] = (
        json.dumps(manifest, sort_keys=True) + "\n"
    ).encode("utf-8")
    return files


def _public_zip(files: dict[str, bytes], *, directory: str | None = None) -> bytes:
    import io

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, content in sorted(files.items()):
            archive.writestr(path, content)
        if directory is not None:
            archive.writestr(directory, b"")
    return buffer.getvalue()


def _run_prepare_bytes(
    tmp_path: Path, package_bytes: bytes
) -> subprocess.CompletedProcess[str]:
    benchmark_dir = tmp_path / "benchmark"
    assets = benchmark_dir / "assets"
    assets.mkdir(parents=True)
    (assets / "demo.zip").write_bytes(package_bytes)
    return _run_prepare(benchmark_dir)


def _replace_tasks(files: dict[str, bytes], tasks: list[dict]) -> None:
    tasks_bytes = "".join(
        json.dumps(task, sort_keys=True) + "\n" for task in tasks
    ).encode("utf-8")
    files["tasks.jsonl"] = tasks_bytes
    manifest = json.loads(files["manifest.json"].decode("utf-8"))
    manifest["tasks_sha256"] = hashlib.sha256(tasks_bytes).hexdigest()
    files["manifest.json"] = (
        json.dumps(manifest, sort_keys=True) + "\n"
    ).encode("utf-8")


def _remove_required_member(files: dict[str, bytes]) -> None:
    files.pop("audit/manifest.json")


def _break_manifest_tasks_binding(files: dict[str, bytes]) -> None:
    manifest = json.loads(files["manifest.json"].decode("utf-8"))
    manifest["tasks_sha256"] = "0" * 64
    files["manifest.json"] = (
        json.dumps(manifest, sort_keys=True) + "\n"
    ).encode("utf-8")


def _break_pin_binding(files: dict[str, bytes]) -> None:
    tasks = [
        json.loads(line)
        for line in files["tasks.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    tasks[0]["env_release"]["fingerprint"] = "1" * 16
    _replace_tasks(files, tasks)


def _break_task_metadata(files: dict[str, bytes]) -> None:
    files[env_publish.TASK_METADATA_PATH] = b"{}\n"


def _remove_task_evidence_grade(files: dict[str, bytes]) -> None:
    payload = json.loads(files[env_publish.TASK_METADATA_PATH].decode("utf-8"))
    payload["tasks"]["fault-1"] = {"family": "example-family"}
    files[env_publish.TASK_METADATA_PATH] = (
        json.dumps(payload, sort_keys=True) + "\n"
    ).encode("utf-8")


def _break_verifier_contract(files: dict[str, bytes]) -> None:
    tasks = [
        json.loads(line)
        for line in files["tasks.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    tasks[0]["success_check"]["verifier_spec"]["payload"].pop("pass_score")
    _replace_tasks(files, tasks)


def _break_content_identity(files: dict[str, bytes]) -> None:
    files["fs/snapshot.jsonl"] += b'{"path":"tampered.txt","content":"tampered"}\n'


def _break_public_audit_manifest(files: dict[str, bytes]) -> None:
    payload = json.loads(files["audit/manifest.json"].decode("utf-8"))
    payload["gates"] = {"anchor_replay": "passed"}
    files["audit/manifest.json"] = (
        json.dumps(payload, sort_keys=True) + "\n"
    ).encode("utf-8")


@pytest.mark.parametrize(
    ("mutation", "directory"),
    [
        (_remove_required_member, None),
        (None, "hostile-directory/"),
        (_break_manifest_tasks_binding, None),
        (_break_pin_binding, None),
        (_break_task_metadata, None),
        (_remove_task_evidence_grade, None),
        (_break_verifier_contract, None),
        (_break_content_identity, None),
        (_break_public_audit_manifest, None),
    ],
    ids=[
        "required-member",
        "zip-safety",
        "manifest-tasks-binding",
        "pin-binding",
        "task-metadata",
        "task-evidence-grade",
        "verifier-contract",
        "content-identity",
        "public-audit-manifest",
    ],
)
def test_prepare_and_publish_reject_the_same_public_contract_failures(
    tmp_path, mutation, directory
):
    files = _public_faultsrc_files()
    if mutation is not None:
        mutation(files)
    package_bytes = _public_zip(files, directory=directory)

    with pytest.raises(env_publish.GymPublishError):
        env_publish.validate_public_zip(package_bytes)
    prepared = _run_prepare_bytes(tmp_path, package_bytes)
    assert prepared.returncode != 0


def test_public_faultsrc_package_rejects_pinned_commit_provenance(tmp_path):
    files = _public_faultsrc_files()
    rows = [
        json.loads(line)
        for line in files["fs/snapshot.jsonl"].decode("utf-8").splitlines()
        if line
    ]
    rows[0]["content"] += (
        '\n{"pinned_commit":"d07537b8c8b9ec16c34a89ae5e122bda34e1e212"}\n'
    )
    files["fs/snapshot.jsonl"] = "".join(
        json.dumps(row, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")

    with pytest.raises(
        gym_contract.GymContractError, match="pinned_commit"
    ):
        gym_contract.validate_public_package(files)

    prepared = _run_prepare_bytes(tmp_path, _public_zip(files))
    assert prepared.returncode != 0
    assert "pinned_commit" in prepared.stderr


@pytest.mark.parametrize(
    "split",
    [
        {
            "search_train": ["fault-1"],
            "validation": [],
            "holdout": [],
        },
        {
            "search_train": ["fault-1"],
            "validation": ["fault-1"],
            "holdout": ["fault-2"],
        },
        {
            "search_train": ["fault-1"],
            "validation": ["fault-2"],
            "holdout": [],
            "unexpected_split": [],
        },
        {
            "search_train": ["fault-1"],
            "validation": ["fault-2"],
            "holdout": [],
            "holdout_families": ["secret-family"],
        },
        {
            "search_train": ["fault-1"],
            "validation": ["fault-2"],
            "holdout": [],
            "quota_audit": {
                "status": "passed",
                "family": {"secret-family": {"status": "passed"}},
            },
        },
    ],
    ids=[
        "missing-task",
        "duplicate-task",
        "unknown-key",
        "answer-bearing-key",
        "answer-bearing-quota-audit",
    ],
)
def test_publish_rejects_invalid_split_plan_content(split):
    files = _public_faultsrc_files(
        tasks=[
            _task("fault-1", faultsrc=True),
            _task("fault-2", faultsrc=True),
        ],
        split=split,
    )

    with pytest.raises(env_publish.GymPublishError):
        env_publish.validate_public_zip(_public_zip(files))


def test_public_split_plan_accepts_derived_holdout_views():
    tasks = [
        _task("fault-1", faultsrc=True),
        _task("fault-2", faultsrc=True),
    ]
    split_plan = {
        "search_train": ["fault-1"],
        "validation": [],
        "holdout": ["fault-2"],
        "views": {
            "ood_probe": ["fault-2"],
            "non_ood_holdout": [],
        },
    }

    gym_contract.validate_public_split_plan(tasks, split_plan)


@pytest.mark.parametrize(
    "views",
    [
        {
            "ood_probe": ["fault-1"],
            "non_ood_holdout": ["fault-2"],
        },
        {
            "ood_probe": ["fault-2"],
            "non_ood_holdout": [],
            "unseen_families": ["secret-family"],
        },
        {
            "ood_probe": ["fault-2", "fault-2"],
            "non_ood_holdout": [],
        },
        {
            "ood_probe": ["fault-2"],
            "non_ood_holdout": ["fault-2"],
        },
        {
            "ood_probe": ["fault-unknown"],
            "non_ood_holdout": [],
        },
    ],
    ids=[
        "ood-not-in-holdout",
        "public-unsafe-novelty-label",
        "duplicate-view-id",
        "incorrect-holdout-complement",
        "unknown-view-id",
    ],
)
def test_public_split_plan_rejects_invalid_derived_holdout_views(views):
    tasks = [
        _task("fault-1", faultsrc=True),
        _task("fault-2", faultsrc=True),
    ]
    split_plan = {
        "search_train": ["fault-1"],
        "validation": [],
        "holdout": ["fault-2"],
        "views": views,
    }

    with pytest.raises(gym_contract.GymContractError):
        gym_contract.validate_public_split_plan(tasks, split_plan)


@pytest.mark.parametrize("retired_key", ["promotion_holdout", "ood_probe"])
def test_public_split_plan_rejects_retired_top_level_holdout_views(
    retired_key,
):
    tasks = [
        _task("fault-1", faultsrc=True),
        _task("fault-2", faultsrc=True),
    ]
    split_plan = {
        "search_train": ["fault-1"],
        "validation": [],
        "holdout": ["fault-2"],
        "views": {
            "ood_probe": ["fault-2"],
            "non_ood_holdout": [],
        },
        retired_key: [],
    }

    with pytest.raises(gym_contract.GymContractError):
        gym_contract.validate_public_split_plan(tasks, split_plan)


def test_generated_prepare_rejects_faultsrc_without_split_plan(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=True)],
        manifest={"profile": "neutral", "result_contract": FAULTSRC_CONTRACT},
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "audit/split_plan.json is required for faultsrc packages" in result.stderr
    assert str(tmp_path) not in result.stderr


def test_generated_prepare_uses_manifest_identity_for_faultsrc_split_gate(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=False)],
        manifest={"profile": "neutral", "result_contract": FAULTSRC_CONTRACT},
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "audit/split_plan.json is required for faultsrc packages" in result.stderr


def test_generated_prepare_accepts_faultsrc_with_tasks_hash(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=True)],
        split={
            "search_train": [],
            "validation": [],
            "holdout": ["fault-1"],
            "views": {
                "ood_probe": [],
                "non_ood_holdout": ["fault-1"],
            },
        },
        manifest={"profile": "neutral", "result_contract": FAULTSRC_CONTRACT},
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode == 0, result.stderr
    assert (
        benchmark_dir / "data" / "demo-holdout.jsonl"
    ).read_text(encoding="utf-8").strip()


def test_generated_prepare_rejects_faultsrc_without_tasks_hash(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=True)],
        split={
            "search_train": [],
            "validation": [],
            "holdout": ["fault-1"],
        },
        manifest={"profile": "neutral", "result_contract": FAULTSRC_CONTRACT},
        tasks_sha256=None,
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "manifest.tasks_sha256" in result.stderr
    assert str(tmp_path) not in result.stderr


def test_generated_prepare_rejects_faultsrc_tasks_hash_mismatch(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=True)],
        split={
            "search_train": [],
            "validation": [],
            "holdout": ["fault-1"],
        },
        manifest={"profile": "neutral", "result_contract": FAULTSRC_CONTRACT},
        tasks_sha256="0" * 64,
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "manifest.tasks_sha256 does not match tasks.jsonl" in result.stderr
    assert str(tmp_path) not in result.stderr


def test_generated_prepare_rejects_faultsrc_without_manifest(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=True)],
        split={
            "search_train": [],
            "validation": [],
            "holdout": ["fault-1"],
        },
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "manifest.json must be an object for faultsrc packages" in result.stderr
    assert str(tmp_path) not in result.stderr


def test_generated_prepare_rejects_faultsrc_wrong_profile(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=True)],
        split={
            "search_train": [],
            "validation": [],
            "holdout": ["fault-1"],
        },
        manifest={
            "profile": "terminal",
            "result_contract": FAULTSRC_CONTRACT,
        },
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "manifest.profile must be 'neutral'" in result.stderr
    assert str(tmp_path) not in result.stderr


def test_generated_prepare_rejects_malformed_manifest(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=True)],
        split={
            "search_train": [],
            "validation": [],
            "holdout": ["fault-1"],
        },
        manifest={"profile": "neutral", "result_contract": FAULTSRC_CONTRACT},
    )
    zip_path = benchmark_dir / "assets" / "demo.zip"
    with zipfile.ZipFile(zip_path) as archive:
        members = {
            info.filename: archive.read(info.filename)
            for info in archive.infolist()
        }
    members["manifest.json"] = b"[]\n"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "manifest.json must be an object" in result.stderr
    assert str(tmp_path) not in result.stderr


def test_generated_prepare_rejects_split_id_in_multiple_partitions(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=True)],
        split={
            "search_train": ["fault-1"],
            "validation": ["fault-1"],
            "holdout": [],
        },
        manifest={"profile": "neutral", "result_contract": FAULTSRC_CONTRACT},
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "split_plan assigns task ids to multiple partitions" in result.stderr


def test_generated_prepare_rejects_duplicate_split_id(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(
        benchmark_dir,
        [_task("fault-1", faultsrc=True)],
        split={
            "search_train": ["fault-1", "fault-1"],
            "validation": [],
            "holdout": [],
        },
        manifest={"profile": "neutral", "result_contract": FAULTSRC_CONTRACT},
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "split_plan contains duplicate task ids" in result.stderr


def test_generated_prepare_keeps_optional_split_for_non_faultsrc(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_package(benchmark_dir, [_task("train-1", faultsrc=False)])

    result = _run_prepare(benchmark_dir)

    assert result.returncode == 0, result.stderr
    public_rows = (
        benchmark_dir / "data" / "demo.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["task_id"] for line in public_rows] == ["train-1"]
