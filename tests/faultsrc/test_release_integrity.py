"""Focused release transaction and artifact integrity contracts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest

from data_designer.pipelines.envsynth import package as env_package
from data_designer.pipelines.faultsrc import api, readiness, release
from tests.faultsrc.fixtures import (
    ambiguous_scenario_at,
    make_spec,
    scenario_variant,
)


REF_ID = "faultsrc-release-integrity-test"


def _catalog():
    return [scenario_variant(1), ambiguous_scenario_at(3)]


def _build(target: Path, *, private_audit_dir: Path | str | None = None):
    return release.write_release(
        str(target),
        _catalog(),
        make_spec(),
        ref_id=REF_ID,
        private_audit_dir=(
            str(private_audit_dir)
            if private_audit_dir is not None
            else str(target / "private-audit")
        ),
    )


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _transaction_marker(target: Path) -> Path:
    return target.parent / f".{target.name}.transaction.json"


def _write_transaction_marker(
    target: Path,
    *,
    phase: str,
    staging: Path | None = None,
    backup: Path | None = None,
) -> None:
    _transaction_marker(target).write_text(
        json.dumps(
            {
                "schemaVersion": "faultsrc-release-transaction-v1",
                "target": str(target.absolute()),
                "staging": str(staging.absolute()) if staging else None,
                "backup": str(backup.absolute()) if backup else None,
                "audit": None,
                "auditStaging": None,
                "auditBackup": None,
                "phase": phase,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _zip_files(release_dir: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(release_dir / "package.zip") as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _refresh_zip_identity(release_dir: Path, files: dict[str, bytes]) -> None:
    zip_bytes = env_package.deterministic_zip_bytes(files)
    (release_dir / "package.zip").write_bytes(zip_bytes)
    asset_sha256 = hashlib.sha256(zip_bytes).hexdigest()
    record_path = release_dir / "release.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["assetSha256"] = asset_sha256
    record_path.write_text(
        json.dumps(record, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    quality_path = release_dir / "quality_report.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    quality["digests"]["asset_sha256"] = asset_sha256
    quality_path.write_text(
        json.dumps(quality, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    _sync_quality_hash(release_dir)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sync_quality_hash(release_dir: Path) -> None:
    quality_bytes = (release_dir / "quality_report.json").read_bytes()
    record_path = release_dir / "release.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["quality_report_sha256"] = hashlib.sha256(quality_bytes).hexdigest()
    record_path.write_text(
        json.dumps(record, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    if path.name == "quality_report.json":
        _sync_quality_hash(path.parent)


def test_candidate_release_records_buildable_but_not_publishable(tmp_path):
    target = tmp_path / "release"

    result = _build(target)
    release_record = result["release"]
    quality = _read_json(target / "quality_report.json")

    assert result["release_mode"] == "candidate"
    assert release_record["release_mode"] == "candidate"
    assert release_record["publishable"] is False
    assert release_record["publication_readiness"]["buildable"] is True
    assert (
        release_record["publication_readiness"]
        == quality["publication_readiness"]
    )


def test_release_records_quality_report_sha256(tmp_path):
    target = tmp_path / "release"

    result = _build(target)

    quality_bytes = (target / "quality_report.json").read_bytes()
    assert result["release"]["quality_report_sha256"] == hashlib.sha256(
        quality_bytes
    ).hexdigest()
    assert (
        _read_json(target / "release.json")["quality_report_sha256"]
        == hashlib.sha256(quality_bytes).hexdigest()
    )


def test_final_release_forces_expert_digest_binding():
    final_review = release._effective_expert_review(
        "final",
        {
            "mode": "required",
            "sampleRate": 1.0,
            "requireContentDigest": False,
        },
    )
    candidate_review = release._effective_expert_review(
        "candidate",
        {
            "mode": "required",
            "sampleRate": 1.0,
            "requireContentDigest": False,
        },
    )

    assert final_review["requireContentDigest"] is True
    assert candidate_review["requireContentDigest"] is False


def test_release_validation_rejects_quality_byte_tamper(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    quality_path = target / "quality_report.json"
    quality_path.write_bytes(quality_path.read_bytes() + b" ")

    with pytest.raises(
        api.FaultsrcPackageError,
        match="quality_report_sha256",
    ):
        release._validate_release_content(target)


@pytest.mark.parametrize("value", [None, "not-a-sha256"])
def test_release_validation_rejects_missing_or_invalid_quality_hash(
    tmp_path,
    value,
):
    target = tmp_path / "release"
    _ = _build(target)
    record = _read_json(target / "release.json")
    if value is None:
        record.pop("quality_report_sha256")
    else:
        record["quality_report_sha256"] = value
    _write_json(target / "release.json", record)

    with pytest.raises(
        api.FaultsrcPackageError,
        match="quality_report_sha256",
    ):
        release._validate_release_content(target)


def test_final_release_rejects_waived_expert_review(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    release_record = _read_json(target / "release.json")
    quality = _read_json(target / "quality_report.json")
    assert quality["expert_review"]["status"] == "waived"
    release_record["release_mode"] = "final"
    release_record["publishable"] = True
    _write_json(target / "release.json", release_record)

    with pytest.raises(
        api.FaultsrcPackageError,
        match="final release readiness",
    ):
        release._validate_release_content(target)


def test_final_reproduction_validation_allows_unpublishable_rebuild(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    release_record = _read_json(target / "release.json")
    quality = _read_json(target / "quality_report.json")
    final_readiness = readiness.evaluate_publication_readiness(
        quality,
        release_mode="final",
    )
    assert final_readiness["publishable"] is False

    release_record["release_mode"] = "final"
    release_record["publishable"] = False
    release_record["publication_readiness"] = final_readiness
    quality["publication_readiness"] = final_readiness
    _write_json(target / "release.json", release_record)
    _write_json(target / "quality_report.json", quality)
    _sync_quality_hash(target)

    release._validate_release_content(
        target,
        require_publishable=False,
    )


def test_reproduction_only_build_cannot_be_published(tmp_path):
    with pytest.raises(
        api.FaultsrcPackageError,
        match="reproduction-only builds cannot be published",
    ):
        release.write_release(
            str(tmp_path / "release"),
            _catalog(),
            make_spec(),
            ref_id=REF_ID,
            release_mode="final",
            publish=True,
            reproduction_only=True,
        )


def test_release_validation_rejects_tampered_gate_data_basis(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    quality = _read_json(target / "quality_report.json")
    quality["gates"][0]["data_basis"] = "caller-asserted"
    _write_json(target / "quality_report.json", quality)

    with pytest.raises(
        api.FaultsrcPackageError,
        match="data_basis",
    ):
        release._validate_release_content(target)


def test_release_validation_rejects_tampered_publication_readiness(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    quality = _read_json(target / "quality_report.json")
    quality["publication_readiness"]["publishable"] = True
    _write_json(target / "quality_report.json", quality)

    with pytest.raises(
        api.FaultsrcPackageError,
        match="publication readiness",
    ):
        release._validate_release_content(target)


def test_private_audit_lexical_alias_is_canonicalized(tmp_path):
    target = tmp_path / "release"
    private_audit = target / "missing" / ".." / "private-audit"

    _ = _build(target, private_audit_dir=private_audit)

    assert (target / "private-audit" / "dedup_report.json").is_file()
    assert not (target / "missing").exists()


def test_private_audit_must_not_equal_release_target(tmp_path):
    target = tmp_path / "release"

    with pytest.raises(
        api.FaultsrcPackageError,
        match=r"private audit.*(?:release target|overlap)",
    ):
        _ = _build(target, private_audit_dir=target)

    assert not target.exists()


def test_private_audit_must_not_overlap_reserved_release_member(tmp_path):
    target = tmp_path / "release"
    private_audit = target / "package" / "audit"

    with pytest.raises(
        api.FaultsrcPackageError,
        match=r"private audit.*reserved release member",
    ):
        _ = _build(target, private_audit_dir=private_audit)

    assert not target.exists()


def test_private_audit_must_not_be_release_ancestor(tmp_path):
    target = tmp_path / "release"

    with pytest.raises(
        api.FaultsrcPackageError,
        match=r"private audit.*release target",
    ):
        _ = _build(target, private_audit_dir=target.parent)

    assert not target.exists()


def test_recovery_rolls_back_corrupt_staged_release(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    before = _snapshot(target)
    backup = target.parent / f".{target.name}.backup-recovery"
    staging = target.parent / f".{target.name}.staging-recovery" / "release"
    os.replace(target, backup)
    shutil.copytree(backup, staging)
    (staging / "data_card.md").write_text(
        "corrupt-candidate-should-not-promote\n",
        encoding="utf-8",
    )
    (staging / "package.zip").write_bytes(b"truncated")
    _write_transaction_marker(
        target,
        phase="release_backed_up",
        staging=staging,
        backup=backup,
    )

    release._recover_release_transaction(target)

    assert _snapshot(target) == before
    assert not backup.exists()
    assert not staging.exists()
    assert not _transaction_marker(target).exists()


def test_recover_release_directory_is_safe_on_clean_target(tmp_path):
    target = tmp_path / "release"

    result = release.recover_release_directory(target)

    assert result == {
        "recovered": False,
        "action": "nothing_to_recover",
    }
    assert not target.exists()


def test_recover_release_directory_reports_nothing_for_clean_existing_target(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "release"
    target.mkdir()
    monkeypatch.setattr(
        release,
        "_is_valid_release_directory",
        lambda path: path == target,
    )

    result = release.recover_release_directory(target, lock=False)

    assert result == {
        "recovered": False,
        "action": "nothing_to_recover",
    }


def test_recover_release_directory_takes_release_lock(tmp_path, monkeypatch):
    target = tmp_path / "release"
    seen = []

    class FakeLock:
        def __enter__(self):
            seen.append(("enter", target.parent / f".{target.name}.release"))

        def __exit__(self, exc_type, exc, tb):
            seen.append(("exit", None))

    def fake_lock(lock_target, **kwargs):
        return FakeLock()

    monkeypatch.setattr(release, "ledger_lock", fake_lock)

    result = release.recover_release_directory(target)

    assert result == {
        "recovered": False,
        "action": "nothing_to_recover",
    }
    assert seen == [
        ("enter", target.parent / f".{target.name}.release"),
        ("exit", None),
    ]


def test_recover_release_directory_lock_false_bypasses_release_lock(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "release"

    def unexpected_lock(*args, **kwargs):
        raise AssertionError("ledger_lock must be bypassed when lock=False")

    monkeypatch.setattr(release, "ledger_lock", unexpected_lock)

    result = release.recover_release_directory(target, lock=False)

    assert result == {
        "recovered": False,
        "action": "nothing_to_recover",
    }


@pytest.mark.parametrize(
    "action",
    ["rolled_back", "rolled_forward"],
)
def test_recover_release_directory_reports_private_recovery_action(
    tmp_path,
    monkeypatch,
    action,
):
    target = tmp_path / "release"
    seen = []

    def fake_recovery(recovery_target):
        seen.append(recovery_target)
        return action

    monkeypatch.setattr(release, "_recover_release_transaction", fake_recovery)

    result = release.recover_release_directory(target, lock=False)

    assert result == {
        "recovered": True,
        "action": action,
    }
    assert seen == [target]


def test_candidate_publish_request_is_rejected_before_staging(tmp_path):
    target = tmp_path / "release"

    with pytest.raises(api.FaultsrcPackageError, match="publish.*candidate"):
        release.write_release(
            str(target),
            _catalog(),
            make_spec(),
            ref_id=REF_ID,
            publish=True,
        )

    assert not target.exists()
    assert list(tmp_path.glob(".release.staging-*")) == []


def test_candidate_release_records_not_publishable(tmp_path):
    target = tmp_path / "release"

    _ = _build(target)

    record = json.loads((target / "release.json").read_text(encoding="utf-8"))
    assert record["publishable"] is False


def test_release_content_rejects_unexpected_zip_member(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    files = _zip_files(target)
    files["audit/unexpected.json"] = b"{}\n"
    _refresh_zip_identity(target, files)

    with pytest.raises(api.FaultsrcPackageError, match="unexpected"):
        release._validate_release_content(
            target,
            expected_ref_id=REF_ID,
            expected_version=1,
        )


def test_release_content_rejects_manifest_tasks_hash_mismatch(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    files = _zip_files(target)
    files["tasks.jsonl"] += b"\n"
    (target / "package" / "tasks.jsonl").write_bytes(files["tasks.jsonl"])
    _refresh_zip_identity(target, files)

    with pytest.raises(api.FaultsrcPackageError, match="tasks_sha256"):
        release._validate_release_content(
            target,
            expected_ref_id=REF_ID,
            expected_version=1,
        )


def test_release_content_rejects_quality_task_count_mismatch(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    quality_path = target / "quality_report.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    quality["coverage"]["total"] += 1
    _write_json(quality_path, quality)

    with pytest.raises(api.FaultsrcPackageError, match="task count"):
        release._validate_release_content(
            target,
            expected_ref_id=REF_ID,
            expected_version=1,
        )


def test_release_content_rejects_oracle_pin_mismatch(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    pin_path = target / "oracle.pin.json"
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    pin["oracle_sha256"] = "0" * 64
    pin_path.write_text(
        json.dumps(pin, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(api.FaultsrcPackageError, match="oracle"):
        release._validate_release_content(
            target,
            expected_ref_id=REF_ID,
            expected_version=1,
        )


@pytest.mark.parametrize(
    ("artifact", "field", "value", "message"),
    [
        ("release", "refId", "different-ref", "refId"),
        ("release", "version", 99, "version"),
        ("release", "fingerprint", "0000000000000000", "fingerprint"),
        ("quality", "refId", "different-ref", "refId"),
        ("quality", "version", 99, "version"),
    ],
)
def test_release_content_rejects_identity_mismatch(
    tmp_path,
    artifact,
    field,
    value,
    message,
):
    target = tmp_path / "release"
    _ = _build(target)
    filename = "quality_report.json" if artifact == "quality" else "release.json"
    path = target / filename
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    _write_json(path, payload)

    with pytest.raises(api.FaultsrcPackageError, match=message):
        release._validate_release_content(
            target,
            expected_ref_id=REF_ID,
            expected_version=1,
        )


def test_release_content_rejects_split_presence_mismatch(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)
    files = _zip_files(target)
    files["audit/split_plan.json"] = b"{}\n"
    split_path = target / "package" / "audit" / "split_plan.json"
    split_path.write_bytes(files["audit/split_plan.json"])
    _refresh_zip_identity(target, files)

    with pytest.raises(api.FaultsrcPackageError, match="split_plan"):
        release._validate_release_content(
            target,
            expected_ref_id=REF_ID,
            expected_version=1,
        )


def test_release_content_accepts_unsplit_release_without_split_counts(tmp_path):
    target = tmp_path / "release"
    _ = _build(target)

    validated = release._validate_release_content(
        target,
        expected_ref_id=REF_ID,
        expected_version=1,
    )

    assert validated["ref_id"] == REF_ID
    assert validated["version"] == 1


def test_write_release_validates_staged_release_before_promotion(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "release"
    _ = _build(target)
    before = _snapshot(target)
    original_validate = release._validate_release_content

    def fail_for_staging(path, **kwargs):
        if path.parent.name.startswith(".release.staging-"):
            raise api.FaultsrcPackageError("injected staged validation failure")
        return original_validate(path, **kwargs)

    monkeypatch.setattr(
        release,
        "_validate_release_content",
        fail_for_staging,
    )

    with pytest.raises(
        api.FaultsrcPackageError,
        match="injected staged validation failure",
    ):
        _ = _build(target)

    assert _snapshot(target) == before
    assert list(tmp_path.glob(".release.staging-*")) == []
    assert list(tmp_path.glob(".release.backup-*")) == []
    assert not _transaction_marker(target).exists()
