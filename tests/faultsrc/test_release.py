"""Release publication must expose only complete, consumable directories."""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import api, release
from tests.faultsrc.fixtures import (
    ambiguous_scenario_at,
    make_spec,
    scenario_variant,
)


REF_ID = "faultsrc-release-atomicity-test"


def _catalog(generation: int):
    if generation == 1:
        return [scenario_variant(1), ambiguous_scenario_at(3)]
    return [scenario_variant(2), ambiguous_scenario_at(4)]


def _snapshot(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _build(target, generation, *, private_audit_dir=None):
    return release.write_release(
        str(target),
        _catalog(generation),
        make_spec(),
        ref_id=REF_ID,
        private_audit_dir=str(
            private_audit_dir
            if private_audit_dir is not None
            else target / "private-audit"
        ),
    )


def _transaction_marker(target):
    return target.parent / f".{target.name}.transaction.json"


def _write_transaction_marker(
    target,
    *,
    phase,
    staging=None,
    backup=None,
    audit=None,
    audit_staging=None,
    audit_backup=None,
):
    _transaction_marker(target).write_text(
        json.dumps(
            {
                "schemaVersion": "faultsrc-release-transaction-v1",
                "target": str(target.absolute()),
                "staging": (
                    str(staging.absolute()) if staging is not None else None
                ),
                "backup": (
                    str(backup.absolute()) if backup is not None else None
                ),
                "audit": str(audit.absolute()) if audit is not None else None,
                "auditStaging": (
                    str(audit_staging.absolute())
                    if audit_staging is not None
                    else None
                ),
                "auditBackup": (
                    str(audit_backup.absolute())
                    if audit_backup is not None
                    else None
                ),
                "phase": phase,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _prepare_recovery_paths(target):
    backup = target.parent / f".{target.name}.backup-recovery"
    os.replace(target, backup)
    staging = target.parent / f".{target.name}.staging-recovery" / "release"
    shutil.copytree(backup, staging)
    (staging / "data_card.md").write_text("recovered-new-package\n", encoding="utf-8")
    return backup, staging


def test_staging_failure_does_not_publish_a_partial_release(
    tmp_path, monkeypatch
):
    target = tmp_path / "release"

    def fail_data_card(*args, **kwargs):
        raise OSError("injected data-card write failure")

    monkeypatch.setattr(release.quality, "build_data_card", fail_data_card)

    with pytest.raises(
        api.FaultsrcPackageError,
        match="release staging failed.*injected data-card write failure",
    ):
        _ = _build(target, generation=1)

    assert not target.exists()
    assert list(tmp_path.glob(".release.staging-*")) == []


def test_failed_replacement_preserves_the_previous_release(
    tmp_path, monkeypatch
):
    target = tmp_path / "release"
    _ = _build(target, generation=1)
    before = _snapshot(target)

    def fail_data_card(*args, **kwargs):
        raise OSError("injected replacement failure")

    monkeypatch.setattr(release.quality, "build_data_card", fail_data_card)

    with pytest.raises(
        api.FaultsrcPackageError,
        match="release staging failed.*injected replacement failure",
    ):
        _ = _build(target, generation=2)

    assert _snapshot(target) == before
    assert list(tmp_path.glob(".release.staging-*")) == []


def test_fixed_ref_replaces_previous_release_only_after_staging_succeeds(
    tmp_path,
):
    target = tmp_path / "release"
    first = _build(target, generation=1)
    first_asset = first["release"]["assetSha256"]
    first_package = (target / "package" / "tasks.jsonl").read_bytes()

    second = _build(target, generation=2)
    second_asset = second["release"]["assetSha256"]

    assert second_asset != first_asset
    assert (target / "package" / "tasks.jsonl").read_bytes() != first_package
    assert second["release"]["assetDir"] == str(target / "package")
    assert (target / "quality_report.json").is_file()
    assert (target / "data_card.md").is_file()
    assert (target / "private-audit" / "dedup_report.json").is_file()
    assert list(tmp_path.glob(".release.staging-*")) == []
    assert list(tmp_path.glob(".release.backup-*")) == []


def test_commit_failure_rolls_back_to_the_previous_release(
    tmp_path, monkeypatch
):
    target = tmp_path / "release"
    _ = _build(target, generation=1)
    before = _snapshot(target)
    real_publish = release._publish_staged_release

    def fail_new_release_install(**kwargs):
        real_replace = release.os.replace

        def replace_with_injected_failure(source, destination):
            source_path = Path(source)
            if (
                Path(destination) == target
                and source_path.parent.name.startswith(".release.staging-")
            ):
                raise OSError("injected commit failure")
            return real_replace(source, destination)

        with monkeypatch.context() as patcher:
            patcher.setattr(release.os, "replace", replace_with_injected_failure)
            return real_publish(**kwargs)

    monkeypatch.setattr(release, "_publish_staged_release", fail_new_release_install)

    with pytest.raises(
        api.FaultsrcPackageError,
        match="release commit failed.*injected commit failure",
    ):
        _ = _build(target, generation=2)

    assert _snapshot(target) == before
    assert list(tmp_path.glob(".release.staging-*")) == []
    assert list(tmp_path.glob(".release.backup-*")) == []


@pytest.mark.parametrize("link_kind", ["file", "directory"])
def test_private_audit_symlinks_are_rejected_without_replacing_release(
    tmp_path,
    link_kind,
):
    target = tmp_path / "release"
    private_audit = tmp_path / "external-private-audit"
    _ = _build(target, generation=1, private_audit_dir=private_audit)
    before = _snapshot(target)

    outside = tmp_path / f"outside-{link_kind}"
    if link_kind == "file":
        outside.write_text("outside\n", encoding="utf-8")
    else:
        outside.mkdir()
    link = private_audit / f"escape-{link_kind}"
    try:
        link.symlink_to(outside, target_is_directory=link_kind == "directory")
    except OSError as error:
        pytest.skip(f"symlink creation is unavailable: {error}")

    with pytest.raises(
        api.FaultsrcPackageError,
        match="release staging failed.*symlink",
    ):
        _ = _build(target, generation=2, private_audit_dir=private_audit)

    assert _snapshot(target) == before
    assert list(tmp_path.glob(".release.staging-*")) == []


def test_recovery_promotes_complete_staged_release(tmp_path):
    target = tmp_path / "release"
    _ = _build(target, generation=1)
    backup, staging = _prepare_recovery_paths(target)
    _write_transaction_marker(
        target,
        phase="release_backed_up",
        staging=staging,
        backup=backup,
    )

    release._recover_release_transaction(target)

    assert target.is_dir()
    assert (target / "data_card.md").read_text(encoding="utf-8") == (
        "recovered-new-package\n"
    )
    assert not backup.exists()
    assert not staging.exists()
    assert not _transaction_marker(target).exists()


def test_recovery_accepts_relative_release_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = Path("release")
    _ = _build(target, generation=1)
    backup, staging = _prepare_recovery_paths(target)
    _write_transaction_marker(
        target,
        phase="release_backed_up",
        staging=staging,
        backup=backup,
    )

    release._recover_release_transaction(target)

    assert target.is_dir()
    assert (target / "data_card.md").read_text(encoding="utf-8") == (
        "recovered-new-package\n"
    )
    assert not backup.exists()
    assert not staging.exists()
    assert not _transaction_marker(target).exists()


@pytest.mark.parametrize("target_kind", ["file", "fifo"])
def test_publish_rejects_existing_non_directory_target(tmp_path, target_kind):
    target = tmp_path / "release"
    if target_kind == "file":
        target.write_text("not a release directory\n", encoding="utf-8")
    else:
        try:
            os.mkfifo(target)
        except (AttributeError, OSError) as error:
            pytest.skip(f"FIFO creation is unavailable: {error}")
    before = os.lstat(target)
    staging = tmp_path / "staged-release"
    _ = _build(staging, generation=1)

    with pytest.raises(api.FaultsrcPackageError, match="release target.*directory"):
        release._publish_staged_release(
            staging_release=staging,
            target=target,
            staging_audit=None,
            audit=None,
        )

    after = os.lstat(target)
    assert after.st_ino == before.st_ino
    assert after.st_mode == before.st_mode
    if target_kind == "file":
        assert target.read_text(encoding="utf-8") == "not a release directory\n"
    else:
        assert stat.S_ISFIFO(after.st_mode)
    assert staging.is_dir()
    assert not _transaction_marker(target).exists()


def test_recovery_rolls_back_when_only_previous_release_exists(tmp_path):
    target = tmp_path / "release"
    _ = _build(target, generation=1)
    before = _snapshot(target)
    backup = target.parent / f".{target.name}.backup-recovery"
    os.replace(target, backup)
    _write_transaction_marker(
        target,
        phase="release_backed_up",
        backup=backup,
    )

    release._recover_release_transaction(target)

    assert _snapshot(target) == before
    assert not backup.exists()
    assert not _transaction_marker(target).exists()


def test_recovery_rejects_ambiguous_state_without_removing_evidence(tmp_path):
    target = tmp_path / "release"
    _ = _build(target, generation=1)
    backup = target.parent / f".{target.name}.backup-recovery"
    shutil.copytree(target, backup)
    staging = target.parent / f".{target.name}.staging-recovery" / "release"
    shutil.copytree(target, staging)
    _write_transaction_marker(
        target,
        phase="prepared",
        staging=staging,
        backup=backup,
    )

    with pytest.raises(
        api.FaultsrcPackageError,
        match="ambiguous interrupted release transaction",
    ):
        release._recover_release_transaction(target)

    assert target.is_dir()
    assert backup.is_dir()
    assert staging.is_dir()
    assert _transaction_marker(target).is_file()


def test_recovery_rolls_back_interrupted_private_audit_swap(tmp_path):
    target = tmp_path / "release"
    private_audit = tmp_path / "external-private-audit"
    _ = _build(target, generation=1, private_audit_dir=private_audit)
    before_release = _snapshot(target)
    before_audit = _snapshot(private_audit)

    release_backup = tmp_path / f".{target.name}.backup-recovery"
    audit_backup = tmp_path / f".{private_audit.name}.backup-recovery"
    os.replace(private_audit, audit_backup)
    release_staging = (
        tmp_path / f".{target.name}.staging-recovery" / "release"
    )
    shutil.copytree(target, release_staging)
    (release_staging / "data_card.md").write_text(
        "recovered-new-package\n",
        encoding="utf-8",
    )
    audit_staging = tmp_path / f".{private_audit.name}.staging-recovery"
    shutil.copytree(audit_backup, audit_staging)
    (audit_staging / "dedup_report.json").write_text(
        '{"generation": 2}\n',
        encoding="utf-8",
    )
    _write_transaction_marker(
        target,
        phase="prepared",
        staging=release_staging,
        backup=release_backup,
        audit=private_audit,
        audit_staging=audit_staging,
        audit_backup=audit_backup,
    )

    release._recover_release_transaction(target)

    assert _snapshot(target) == before_release
    assert _snapshot(private_audit) == before_audit
    assert not release_backup.exists()
    assert not release_staging.exists()
    assert not audit_backup.exists()
    assert not audit_staging.exists()
    assert not _transaction_marker(target).exists()


def test_recovery_cleans_private_audit_backup_after_promotion(tmp_path):
    target = tmp_path / "release"
    private_audit = tmp_path / "external-private-audit"
    _ = _build(target, generation=1, private_audit_dir=private_audit)

    release_backup = tmp_path / f".{target.name}.backup-recovery"
    audit_backup = tmp_path / f".{private_audit.name}.backup-recovery"
    release_staging = (
        tmp_path / f".{target.name}.staging-recovery" / "release"
    )
    audit_staging = tmp_path / f".{private_audit.name}.staging-recovery"
    shutil.copytree(target, release_staging)
    shutil.copytree(private_audit, audit_staging)
    (release_staging / "data_card.md").write_text(
        "recovered-new-package\n",
        encoding="utf-8",
    )
    (audit_staging / "dedup_report.json").write_text(
        '{"generation": 2}\n',
        encoding="utf-8",
    )
    os.replace(target, release_backup)
    os.replace(private_audit, audit_backup)
    os.replace(release_staging, target)
    os.replace(audit_staging, private_audit)
    _write_transaction_marker(
        target,
        phase="release_installing",
        staging=release_staging,
        backup=release_backup,
        audit=private_audit,
        audit_staging=audit_staging,
        audit_backup=audit_backup,
    )

    release._recover_release_transaction(target)

    assert (target / "data_card.md").read_text(encoding="utf-8") == (
        "recovered-new-package\n"
    )
    assert (private_audit / "dedup_report.json").read_text(
        encoding="utf-8"
    ) == '{"generation": 2}\n'
    assert not release_backup.exists()
    assert not audit_backup.exists()
    assert not _transaction_marker(target).exists()


def test_recovery_fails_closed_on_conflicting_unmarked_leftovers(tmp_path):
    target = tmp_path / "release"
    _ = _build(target, generation=1)
    backup = tmp_path / f".{target.name}.backup-recovery"
    shutil.copytree(target, backup)
    staging = tmp_path / f".{target.name}.staging-recovery" / "release"
    shutil.copytree(target, staging)

    with pytest.raises(
        api.FaultsrcPackageError,
        match="ambiguous interrupted release transaction",
    ):
        release._recover_release_transaction(target)

    assert target.is_dir()
    assert backup.is_dir()
    assert staging.is_dir()


def test_unmarked_recovery_rejects_symlinked_staging_parent(tmp_path):
    target = tmp_path / "release"
    outside = tmp_path / "outside"
    outside_release = outside / "release"
    _ = _build(outside_release, generation=1)
    staging_parent = tmp_path / f".{target.name}.staging-evil"
    try:
        staging_parent.symlink_to(outside, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"symlink creation is unavailable: {error}")

    with pytest.raises(
        api.FaultsrcPackageError,
        match="staging.*(directory|symlink)",
    ):
        release._recover_release_transaction(target)

    assert not target.exists()
    assert outside_release.is_dir()
    assert (outside_release / "data_card.md").is_file()
    assert staging_parent.is_symlink()


def test_recovery_keeps_marker_when_staging_cleanup_fails(tmp_path, monkeypatch):
    target = tmp_path / "release"
    _ = _build(target, generation=1)
    backup = target.parent / f".{target.name}.backup-recovery"
    staging = target.parent / f".{target.name}.staging-recovery" / "release"
    shutil.copytree(target, backup)
    shutil.copytree(target, staging)
    _write_transaction_marker(
        target,
        phase="release_installed",
        staging=staging,
        backup=backup,
    )
    real_remove_path = release._remove_path
    fail_cleanup = True

    def fail_staging_cleanup(path):
        if fail_cleanup and Path(path) == staging:
            raise OSError("injected staging cleanup failure")
        return real_remove_path(path)

    monkeypatch.setattr(release, "_remove_path", fail_staging_cleanup)

    with pytest.raises(OSError, match="injected staging cleanup failure"):
        release._recover_release_transaction(target)

    assert _transaction_marker(target).is_file()
    assert staging.is_dir()

    fail_cleanup = False
    release._recover_release_transaction(target)

    assert not staging.exists()
    assert not backup.exists()
    assert not _transaction_marker(target).exists()


def test_recovery_keeps_marker_when_marker_cleanup_fails(tmp_path, monkeypatch):
    target = tmp_path / "release"
    _ = _build(target, generation=1)
    marker = _transaction_marker(target)
    _write_transaction_marker(target, phase="release_installed")
    real_remove_path = release._remove_path
    fail_cleanup = True

    def fail_marker_cleanup(path):
        if fail_cleanup and Path(path) == marker:
            raise OSError("injected marker cleanup failure")
        return real_remove_path(path)

    monkeypatch.setattr(release, "_remove_path", fail_marker_cleanup)

    with pytest.raises(OSError, match="injected marker cleanup failure"):
        release._recover_release_transaction(target)

    assert marker.is_file()

    fail_cleanup = False
    release._recover_release_transaction(target)

    assert not marker.exists()


@pytest.mark.parametrize("unsafe_kind", ["symlink", "fifo"])
def test_recovery_rejects_unsafe_entries_inside_staged_package(
    tmp_path,
    unsafe_kind,
):
    target = tmp_path / "release"
    _ = _build(target, generation=1)
    staging = tmp_path / f".{target.name}.staging-recovery" / "release"
    staging.parent.mkdir()
    os.replace(target, staging)
    unsafe = staging / "package" / "unsafe-entry"
    if unsafe_kind == "symlink":
        outside = tmp_path / "outside"
        outside.write_text("outside\n", encoding="utf-8")
        try:
            unsafe.symlink_to(outside)
        except OSError as error:
            pytest.skip(f"symlink creation is unavailable: {error}")
    else:
        try:
            os.mkfifo(unsafe)
        except (AttributeError, OSError) as error:
            pytest.skip(f"FIFO creation is unavailable: {error}")
    _write_transaction_marker(
        target,
        phase="release_installing",
        staging=staging,
    )

    with pytest.raises(
        api.FaultsrcPackageError,
        match="ambiguous interrupted release transaction",
    ):
        release._recover_release_transaction(target)

    assert not target.exists()
    assert staging.is_dir()
    assert _transaction_marker(target).is_file()
