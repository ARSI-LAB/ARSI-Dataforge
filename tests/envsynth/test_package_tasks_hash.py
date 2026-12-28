"""M7: manifest ``tasks_sha256`` pins the exact public tasks.jsonl bytes.

The hash source is the public Gym projection written to ``tasks.jsonl``,
never the richer draft view under ``audit/tasks.jsonl``. Manifests without
the field keep legacy loading behavior (existing v2 packages).
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import zipfile

import pytest

from data_designer.pipelines.envsynth import package
from data_designer.pipelines.envsynth.package_identity import project_manifest

_REPORT = "release checklist\n"
_COMMAND = "cat README.md > report.md"


def _terminal_domain():
    return {
        "family": "terminal",
        "schemaVersion": "domain-terminal-v1",
        "glossary": ["report"],
        "chunks": [
            {
                "chunk_id": "chunk-terminal-1",
                "text": "Create the report file from README with cat.",
                "role": "seed",
            }
        ],
        "terminal": {
            "workspace": {"/README.md": _REPORT},
            "replay": {
                "entries": [
                    {
                        "cwd": "/",
                        "cmd": _COMMAND,
                        "stdout": "",
                        "fs_writes": {"/report.md": _REPORT},
                        "done": True,
                    }
                ]
            },
            "danger_patterns": ["rm -rf /"],
            "command_max_length": 2000,
            "dynamics": "replay",
        },
    }


def _terminal_draft():
    verifier = {
        "kind": "artifact_compare",
        "payload": {
            "artifact": {"path": "/report.md", "format": "text"},
            "gold": {"report": _REPORT},
        },
        "generator_ref": "envsynth@test#seed=42",
    }
    task = {
        "task_id": "terminal-task-1",
        "anchor_id": "terminal-anchor-1",
        "instruction": "Create /report.md from /README.md using cat.",
        "initial_state": {"env": {"cwd": "/"}},
        "gold_solution": {"report": _REPORT},
        "negative_solution": {"report": "wrong content\n"},
        "verifier_spec": verifier,
        "expected_files": {"/report.md": _REPORT},
    }
    anchor = {
        "anchor_id": "terminal-anchor-1",
        "text": "Create the report file from README with cat.",
        "gold_solution": dict(task["gold_solution"]),
        "negative_solution": dict(task["negative_solution"]),
    }
    return {"tasks": [task], "anchors": [anchor], "rules": []}


def _build():
    return package.build_env_package(
        _terminal_domain(),
        _terminal_draft(),
        ref_id="tasks-hash-test",
        version=1,
        profile="terminal",
    )


def test_project_manifest_projects_optional_tasks_sha256():
    digest = hashlib.sha256(b"public tasks bytes").hexdigest()
    manifest = project_manifest(
        ref_id="tasks-hash-test",
        profile="terminal",
        fingerprint="0123456789abcdef",
        tasks_sha256=digest,
    )
    assert manifest["tasks_sha256"] == digest


def test_project_manifest_without_field_keeps_legacy_shape():
    manifest = project_manifest(
        ref_id="tasks-hash-test",
        profile="terminal",
        fingerprint="0123456789abcdef",
    )
    assert "tasks_sha256" not in manifest
    assert set(manifest) == {"ref_id", "fingerprint", "profile"}


def test_build_pins_public_tasks_bytes_not_audit_view():
    bundle = _build()
    expected = hashlib.sha256(bundle.files["tasks.jsonl"]).hexdigest()
    audit_digest = hashlib.sha256(bundle.files["audit/tasks.jsonl"]).hexdigest()
    # Fixture sanity: the audit draft view and the public projection differ.
    assert audit_digest != expected
    assert bundle.manifest.get("tasks_sha256") == expected
    written = json.loads(bundle.files["manifest.json"])
    assert written.get("tasks_sha256") == expected


def test_release_roundtrip_keeps_tasks_hash(tmp_path):
    final = package.finalize_bundle(_build(), {"passed": True})
    package.write_release(str(tmp_path / "release"), final)
    manifest, files = package.load_env_package(str(tmp_path / "release" / "package"))
    expected = hashlib.sha256(files["tasks.jsonl"]).hexdigest()
    assert manifest.get("tasks_sha256") == expected


def test_legacy_manifest_without_field_still_loads(tmp_path):
    final = package.finalize_bundle(_build(), {"passed": True})
    package.write_release(str(tmp_path / "release"), final)
    package_dir = tmp_path / "release" / "package"
    manifest_path = package_dir / "manifest.json"
    legacy = json.loads(manifest_path.read_text(encoding="utf-8"))
    legacy.pop("tasks_sha256", None)
    manifest_path.write_text(
        json.dumps(legacy, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    manifest, _ = package.load_env_package(str(package_dir))
    assert "tasks_sha256" not in manifest
    assert manifest["fingerprint"] == final.content_fingerprint


def test_load_env_package_zip_roundtrip(tmp_path):
    final = package.finalize_bundle(_build(), {"passed": True})
    zip_path = tmp_path / "package.zip"
    zip_path.write_bytes(final.zip_bytes)

    manifest, files = package.load_env_package_zip(zip_path)

    assert manifest["fingerprint"] == final.content_fingerprint
    assert files["tasks.jsonl"] == final.files["tasks.jsonl"]
    assert "manifest.json" not in files


def test_load_env_package_zip_rejects_duplicate_members(tmp_path):
    final = package.finalize_bundle(_build(), {"passed": True})
    zip_path = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, data in final.files.items():
            archive.writestr(name, data)
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("tasks.jsonl", final.files["tasks.jsonl"])

    with pytest.raises(package.EnvPackageError, match="duplicate"):
        package.load_env_package_zip(zip_path)


def test_load_env_package_zip_rejects_case_colliding_members(tmp_path):
    zip_path = tmp_path / "case-collision.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("Evidence/README.txt", b"one")
        archive.writestr("evidence/readme.txt", b"two")

    with pytest.raises(package.EnvPackageError, match="collision"):
        package.load_env_package_zip(zip_path)


def test_load_env_package_zip_rejects_file_directory_collision(tmp_path):
    zip_path = tmp_path / "file-directory-collision.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("evidence", b"file")
        archive.writestr("evidence/log.txt", b"nested")

    with pytest.raises(package.EnvPackageError, match="collision"):
        package.load_env_package_zip(zip_path)


def test_load_env_package_zip_rejects_reverse_file_directory_collision(tmp_path):
    zip_path = tmp_path / "reverse-file-directory-collision.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("evidence/log.txt", b"nested")
        archive.writestr("evidence", b"file")

    with pytest.raises(package.EnvPackageError, match="collision"):
        package.load_env_package_zip(zip_path)


@pytest.mark.parametrize(
    "member",
    ["../escape.txt", "/absolute.txt", r"..\escape.txt", "C:/escape.txt"],
)
def test_load_env_package_zip_rejects_escaping_member_paths(tmp_path, member):
    zip_path = tmp_path / "escaping.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(member, b"escape")

    with pytest.raises(package.EnvPackageError, match="member path"):
        package.load_env_package_zip(zip_path)


def test_load_env_package_zip_rejects_symlink_member(tmp_path):
    zip_path = tmp_path / "symlink.zip"
    member = zipfile.ZipInfo("linked")
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(member, "outside")

    with pytest.raises(package.EnvPackageError, match="symlink"):
        package.load_env_package_zip(zip_path)


def test_load_env_package_zip_rejects_uncompressed_size_over_limit(tmp_path):
    zip_path = tmp_path / "oversized.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("large.bin", b"0" * 4096)

    with pytest.raises(package.EnvPackageError, match="uncompressed size"):
        package.load_env_package_zip(zip_path, max_uncompressed_bytes=1024)


def test_load_env_package_zip_rejects_compressed_size_over_limit(tmp_path):
    zip_path = tmp_path / "compressed-oversized.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("payload.bin", b"0" * 4096)

    with pytest.raises(package.EnvPackageError, match="compressed size"):
        package.load_env_package_zip(zip_path, max_compressed_bytes=1024)


def test_load_env_package_zip_rejects_member_count_over_limit(tmp_path):
    zip_path = tmp_path / "too-many.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("one", b"1")
        archive.writestr("two", b"2")

    with pytest.raises(package.EnvPackageError, match="member count"):
        package.load_env_package_zip(zip_path, max_members=1)


def test_load_env_package_rejects_symlink_escape(tmp_path):
    final = package.finalize_bundle(_build(), {"passed": True})
    package.write_release(str(tmp_path / "release"), final)
    package_dir = tmp_path / "release" / "package"
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("secret", encoding="utf-8")
    target = package_dir / "tasks.jsonl"
    target.unlink()
    try:
        os.symlink(outside, target)
    except OSError as error:
        pytest.skip("symlink creation is unavailable: {}".format(error))

    with pytest.raises(package.EnvPackageError, match="symlink"):
        package.load_env_package(str(package_dir))
