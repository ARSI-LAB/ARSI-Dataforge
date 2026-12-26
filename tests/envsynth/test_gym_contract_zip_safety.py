"""Safety contract for the standalone Gym prepare.py ZIP reader."""

from __future__ import annotations

import hashlib
import json
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from data_designer.pipelines.envsynth import gym_contract
from data_designer.pipelines.envsynth.package_identity import compute_fingerprint
from data_designer.pipelines.faultsrc.package import (
    TASK_METADATA_FINGERPRINT_SCOPE,
    TASK_METADATA_SCHEMA_VERSION,
)


FAULTSRC_CONTRACT = "faultsrc-diagnosis-v1"


def _public_audit_manifest() -> bytes:
    return (
        json.dumps(
            {
                "schema_version": "gym-env-package-v1",
                "ref_id": "demo",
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


def _task(task_id: str, *, faultsrc: bool) -> dict:
    if faultsrc:
        verifier = {
            "kind": "answer_rubric",
            "payload": {
                "required": {"schema_version": FAULTSRC_CONTRACT},
                "fields": {"status": {"weight": 1, "type": "exact"}},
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


def _tasks_bytes(task_id: str, *, faultsrc: bool = False) -> bytes:
    return (json.dumps(_task(task_id, faultsrc=faultsrc)) + "\n").encode("utf-8")


def _prepare_script(*, enforce_whitelist: bool = True) -> bytes:
    return gym_contract.prepare_script(
        "demo",
        zip_name="demo.zip",
        data_name="demo.jsonl",
        enforce_whitelist=enforce_whitelist,
    )


def _write_prepare(
    benchmark_dir: Path, *, enforce_whitelist: bool = True
) -> Path:
    prepare_path = benchmark_dir / "prepare.py"
    prepare_path.parent.mkdir(parents=True, exist_ok=True)
    prepare_path.write_bytes(
        _prepare_script(enforce_whitelist=enforce_whitelist)
    )
    return prepare_path


def _run_prepare(
    benchmark_dir: Path, *, enforce_whitelist: bool = True
) -> subprocess.CompletedProcess[str]:
    prepare_path = _write_prepare(
        benchmark_dir, enforce_whitelist=enforce_whitelist
    )
    return subprocess.run(
        [sys.executable, str(prepare_path)],
        capture_output=True,
        text=True,
    )


def _script_namespace(
    tmp_path: Path, *, enforce_whitelist: bool = True
) -> dict:
    benchmark_dir = tmp_path / "benchmark"
    prepare_path = _write_prepare(
        benchmark_dir, enforce_whitelist=enforce_whitelist
    )
    namespace = {
        "__name__": "prepare_under_test",
        "__file__": str(prepare_path),
    }
    exec(
        compile(
            _prepare_script(enforce_whitelist=enforce_whitelist),
            str(prepare_path),
            "exec",
        ),
        namespace,
    )
    return namespace


def _write_zip(path: Path, members: list[tuple[str | zipfile.ZipInfo, bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in members:
            archive.writestr(name, content)


def _mark_encrypted(path: Path) -> None:
    data = bytearray(path.read_bytes())
    for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        cursor = 0
        while True:
            index = data.find(signature, cursor)
            if index < 0:
                break
            start = index + offset
            flags = int.from_bytes(data[start : start + 2], "little") | 0x1
            data[start : start + 2] = flags.to_bytes(2, "little")
            cursor = index + 4
    path.write_bytes(data)


def test_generated_prepare_rejects_duplicate_members(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    zip_path = benchmark_dir / "assets" / "demo.zip"
    with pytest.warns(UserWarning, match="Duplicate name"):
        _write_zip(
            zip_path,
            [
                ("tasks.jsonl", _tasks_bytes("neutral-1")),
                ("tasks.jsonl", _tasks_bytes("neutral-1")),
            ],
        )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "duplicate member" in result.stderr
    assert str(tmp_path) not in result.stderr


def test_generated_prepare_rejects_symlink_members(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    symlink = zipfile.ZipInfo("linked")
    symlink.create_system = 3
    symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
    _write_zip(
        benchmark_dir / "assets" / "demo.zip",
        [("tasks.jsonl", _tasks_bytes("neutral-1")), (symlink, b"outside")],
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "symlink" in result.stderr
    assert str(tmp_path) not in result.stderr


@pytest.mark.parametrize(
    ("create_system", "external_attr", "name"),
    [
        (3, (stat.S_IFDIR | 0o755) << 16, "gold_solution/"),
        (3, (stat.S_IFDIR | 0o755) << 16, "gold_solution"),
        (0, 0x10, "gold_solution"),
    ],
)
def test_generated_reader_rejects_directory_members(
    tmp_path, create_system, external_attr, name
):
    namespace = _script_namespace(tmp_path)
    zip_path = tmp_path / "directory-member.zip"
    directory = zipfile.ZipInfo(name)
    directory.create_system = create_system
    directory.external_attr = external_attr
    _write_zip(
        zip_path,
        [("tasks.jsonl", _tasks_bytes("neutral-1")), (directory, b"")],
    )

    with pytest.raises(ValueError, match="directory"):
        namespace["_read_package_members"](zip_path)


def test_generated_prepare_rejects_encrypted_members(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    zip_path = benchmark_dir / "assets" / "demo.zip"
    _write_zip(zip_path, [("tasks.jsonl", _tasks_bytes("neutral-1"))])
    _mark_encrypted(zip_path)

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "encrypted" in result.stderr
    assert str(tmp_path) not in result.stderr


@pytest.mark.parametrize(
    "member",
    [
        "../escape.txt",
        "/absolute.txt",
        "C:/escape.txt",
        r"nested\escape.txt",
        "./dot.txt",
        "a/../escape.txt",
        "a//empty-segment.txt",
    ],
)
def test_generated_prepare_rejects_unsafe_member_paths(tmp_path, member):
    benchmark_dir = tmp_path / "benchmark"
    _write_zip(
        benchmark_dir / "assets" / "demo.zip",
        [("tasks.jsonl", _tasks_bytes("neutral-1")), (member, b"escape")],
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode != 0
    assert "zip member path" in result.stderr
    assert str(tmp_path) not in result.stderr


def test_generated_reader_enforces_member_count_limit(tmp_path):
    namespace = _script_namespace(tmp_path)
    zip_path = tmp_path / "members.zip"
    _write_zip(zip_path, [("one", b"1"), ("two", b"2")])

    with pytest.raises(ValueError, match="member count"):
        namespace["_read_package_members"](zip_path, max_members=1)


def test_generated_reader_enforces_member_size_limit(tmp_path):
    namespace = _script_namespace(tmp_path)
    zip_path = tmp_path / "member-size.zip"
    _write_zip(zip_path, [("one", b"0" * 4096)])

    with pytest.raises(ValueError, match="size .* exceeds limit"):
        namespace["_read_package_members"](zip_path, max_member_bytes=1024)


def test_generated_reader_enforces_total_uncompressed_limit(tmp_path):
    namespace = _script_namespace(tmp_path)
    zip_path = tmp_path / "total-size.zip"
    _write_zip(zip_path, [("one", b"0" * 1024), ("two", b"1" * 1024)])

    with pytest.raises(ValueError, match="uncompressed size"):
        namespace["_read_package_members"](zip_path, max_uncompressed_bytes=1024)


def test_generated_reader_enforces_compressed_size_limit(tmp_path):
    namespace = _script_namespace(tmp_path)
    zip_path = tmp_path / "compressed-size.zip"
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_STORED
    ) as archive:
        archive.writestr("large.bin", b"0" * 4096)

    with pytest.raises(ValueError, match="compressed size"):
        namespace["_read_package_members"](zip_path, max_compressed_bytes=64)


def test_generated_reader_rejects_case_insensitive_collision(tmp_path):
    namespace = _script_namespace(tmp_path)
    zip_path = tmp_path / "case-collision.zip"
    _write_zip(
        zip_path,
        [("Evidence/README.txt", b"one"), ("evidence/readme.txt", b"two")],
    )

    with pytest.raises(ValueError, match="collision"):
        namespace["_read_package_members"](zip_path)


def test_generated_reader_rejects_reverse_file_directory_collision(tmp_path):
    namespace = _script_namespace(tmp_path)
    zip_path = tmp_path / "reverse-file-directory-collision.zip"
    _write_zip(
        zip_path,
        [("evidence/log.txt", b"nested"), ("evidence", b"file")],
    )

    with pytest.raises(ValueError, match="collision"):
        namespace["_read_package_members"](zip_path)


def test_generated_prepare_keeps_valid_neutral_package(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_zip(
        benchmark_dir / "assets" / "demo.zip",
        [("tasks.jsonl", _tasks_bytes("neutral-1"))],
    )

    result = _run_prepare(benchmark_dir, enforce_whitelist=False)

    assert result.returncode == 0, result.stderr
    rows = [
        json.loads(line)
        for line in (benchmark_dir / "data" / "demo.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    assert [row["task_id"] for row in rows] == ["neutral-1"]


def test_generated_prepare_keeps_valid_faultsrc_package(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    split = {
        "search_train": [],
        "validation": [],
        "holdout": ["fault-1"],
        "views": {
            "ood_probe": [],
            "non_ood_holdout": ["fault-1"],
        },
    }
    files = {
        "audit/manifest.json": _public_audit_manifest(),
        "audit/split_plan.json": json.dumps(split).encode("utf-8"),
        "fs/snapshot.jsonl": b'{"path":"evidence.txt","content":"evidence"}\n',
    }
    task = _task("fault-1", faultsrc=True)
    tasks_bytes = (json.dumps(task) + "\n").encode("utf-8")
    files["tasks.jsonl"] = tasks_bytes
    manifest = {
        "ref_id": "demo",
        "version": 1,
        "profile": "neutral",
        "result_contract": FAULTSRC_CONTRACT,
        "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(),
    }
    base_fingerprint = compute_fingerprint("demo", 1, "neutral", files)
    files["audit/task_metadata.json"] = (
        json.dumps(
            {
                "schema_version": TASK_METADATA_SCHEMA_VERSION,
                "fingerprint_scope": TASK_METADATA_FINGERPRINT_SCOPE,
                "package_fingerprint": base_fingerprint,
                "tasks": {
                    "fault-1": {
                        "family": "example-family",
                        "evidence_grade": "source-anchored",
                    }
                },
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    fingerprint = compute_fingerprint("demo", 1, "neutral", files)
    task["env_release"]["fingerprint"] = fingerprint
    tasks_bytes = (json.dumps(task) + "\n").encode("utf-8")
    files["tasks.jsonl"] = tasks_bytes
    manifest["fingerprint"] = fingerprint
    manifest["tasks_sha256"] = hashlib.sha256(tasks_bytes).hexdigest()
    files["manifest.json"] = json.dumps(manifest, sort_keys=True).encode("utf-8")
    _write_zip(
        benchmark_dir / "assets" / "demo.zip",
        list(files.items()),
    )

    result = _run_prepare(benchmark_dir)

    assert result.returncode == 0, result.stderr
    assert (benchmark_dir / "data" / "demo.jsonl").read_text(
        encoding="utf-8"
    ) == ""
    holdout = [
        json.loads(line)
        for line in (benchmark_dir / "data" / "demo-holdout.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    assert [row["task_id"] for row in holdout] == ["fault-1"]


def test_generated_prepare_direct_call_loads_synchronously(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    _write_zip(
        benchmark_dir / "assets" / "demo.zip",
        [("tasks.jsonl", _tasks_bytes("neutral-1"))],
    )
    namespace = _script_namespace(tmp_path, enforce_whitelist=False)

    public_path, holdout_path = namespace["prepare"]()

    assert public_path.is_file()
    assert holdout_path.is_file()
    assert public_path.read_text(encoding="utf-8").strip()
    assert not holdout_path.read_text(encoding="utf-8").strip()
