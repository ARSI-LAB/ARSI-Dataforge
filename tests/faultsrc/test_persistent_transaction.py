"""Crash recovery for multi-file faultsrc transactions."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import persistent_transaction as transaction


def _crash_before_replace(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_on_call: int,
    replace_first: bool = False,
) -> None:
    real_replace = transaction._replace_file
    calls = 0

    def crash(source: Path, target: Path) -> None:
        nonlocal calls
        if ".faultsrc-transactions" in source.parts:
            real_replace(source, target)
            return
        calls += 1
        if calls == fail_on_call:
            if replace_first:
                real_replace(source, target)
            raise KeyboardInterrupt("simulated process death")
        real_replace(source, target)

    monkeypatch.setattr(transaction, "_replace_file", crash)


def _journal_files(root: Path) -> list[Path]:
    return sorted(transaction.transaction_journal_dir(root).glob("*.json"))


def test_recover_mid_transaction_rolls_back_all_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")

    _crash_before_replace(monkeypatch, fail_on_call=2)
    with pytest.raises(KeyboardInterrupt, match="simulated"):
        transaction.commit_file_updates(
            {first: b"new-first", second: b"new-second"},
            journal_root=tmp_path,
        )

    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"old-second"
    assert len(_journal_files(tmp_path)) == 1

    monkeypatch.setattr(transaction, "_replace_file", transaction.os.replace)
    transaction.recover_pending_transactions(tmp_path)

    assert first.read_bytes() == b"old-first"
    assert second.read_bytes() == b"old-second"
    assert not _journal_files(tmp_path)
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("*.bak"))


def test_recover_completed_transaction_cleans_without_replacing_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    third = tmp_path / "third.json"
    first.write_bytes(b"old-first")

    _crash_before_replace(monkeypatch, fail_on_call=3, replace_first=True)
    with pytest.raises(KeyboardInterrupt, match="simulated"):
        transaction.commit_file_updates(
            {
                first: b"new-first",
                second: b"new-second",
                third: b"new-third",
            },
            journal_root=tmp_path,
        )

    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"new-second"
    assert third.read_bytes() == b"new-third"

    def unexpected_replace(source: Path, target: Path) -> None:
        raise AssertionError(f"completed transaction replaced {target}")

    monkeypatch.setattr(transaction, "_replace_file", unexpected_replace)
    transaction.recover_pending_transactions(tmp_path)

    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"new-second"
    assert third.read_bytes() == b"new-third"
    assert not _journal_files(tmp_path)
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("*.bak"))


def test_recover_ambiguous_target_state_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")

    _crash_before_replace(monkeypatch, fail_on_call=2)
    with pytest.raises(KeyboardInterrupt, match="simulated"):
        transaction.commit_file_updates(
            {first: b"new-first", second: b"new-second"},
            journal_root=tmp_path,
        )
    first.write_bytes(b"unexpected")

    with pytest.raises(transaction.PersistentTransactionError, match="ambiguous"):
        transaction.recover_pending_transactions(tmp_path)

    assert first.read_bytes() == b"unexpected"
    assert len(_journal_files(tmp_path)) == 1
    assert list(tmp_path.rglob("*.bak"))


def test_recover_missing_backup_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")

    _crash_before_replace(monkeypatch, fail_on_call=2)
    with pytest.raises(KeyboardInterrupt, match="simulated"):
        transaction.commit_file_updates(
            {first: b"new-first", second: b"new-second"},
            journal_root=tmp_path,
        )

    next(tmp_path.rglob("first.json.*.bak")).unlink()

    with pytest.raises(transaction.PersistentTransactionError, match="backup"):
        transaction.recover_pending_transactions(tmp_path)

    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"old-second"
    assert len(_journal_files(tmp_path)) == 1


def test_recover_rejects_artifact_path_equal_to_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")

    _crash_before_replace(monkeypatch, fail_on_call=2)
    with pytest.raises(KeyboardInterrupt, match="simulated"):
        transaction.commit_file_updates(
            {first: b"new-first", second: b"new-second"},
            journal_root=tmp_path,
        )

    journal_path = _journal_files(tmp_path)[0]
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    journal["targets"][0]["temp"] = journal["targets"][0]["path"]
    journal_path.write_text(json.dumps(journal), encoding="utf-8")

    with pytest.raises(transaction.PersistentTransactionError, match="artifact"):
        transaction.recover_pending_transactions(tmp_path)

    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"old-second"
    assert journal_path.exists()


def test_noop_transaction_writes_no_journal_or_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "same.json"
    target.write_bytes(b"same")

    def unexpected_stage(*args, **kwargs):
        raise AssertionError("unchanged transaction must not stage files")

    monkeypatch.setattr(transaction, "_stage_bytes", unexpected_stage)
    transaction.commit_file_updates({target: b"same"}, journal_root=tmp_path)

    assert target.read_bytes() == b"same"
    assert not transaction.transaction_journal_dir(tmp_path).exists()


def test_single_target_defaults_journal_to_its_parent(tmp_path: Path) -> None:
    target = tmp_path / "single.json"
    target.write_bytes(b"old")

    transaction.commit_file_updates({target: b"new"})

    assert target.read_bytes() == b"new"
    assert not transaction.transaction_journal_dir(tmp_path).exists()


def test_journal_records_original_existence_and_artifact_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = tmp_path / "existing.json"
    new_file = tmp_path / "new.json"
    existing.write_bytes(b"old")

    _crash_before_replace(monkeypatch, fail_on_call=1)
    with pytest.raises(KeyboardInterrupt, match="simulated"):
        transaction.commit_file_updates(
            {existing: b"new-existing", new_file: b"new-file"},
            journal_root=tmp_path,
        )

    journal = json.loads(_journal_files(tmp_path)[0].read_text(encoding="utf-8"))
    entries = {entry["path"]: entry for entry in journal["targets"]}
    assert entries["existing.json"]["oldExists"] is True
    assert entries["existing.json"]["backup"]
    assert entries["new.json"]["oldExists"] is False
    assert entries["new.json"]["backup"] is None
    assert entries["existing.json"]["temp"]
    assert entries["new.json"]["temp"]


def test_commit_rejects_symlink_target_without_modifying_linkee(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.json"
    outside.write_bytes(b"outside")
    state_root = tmp_path / "state"
    state_root.mkdir()
    target = state_root / "target.json"
    try:
        target.symlink_to(outside)
    except OSError as error:
        pytest.skip(f"symlink creation is unavailable: {error}")

    with pytest.raises(transaction.PersistentTransactionError, match="symlink|regular"):
        transaction.commit_file_updates(
            {target: b"replacement"},
            journal_root=state_root,
        )

    assert target.is_symlink()
    assert outside.read_bytes() == b"outside"
    assert not list(state_root.rglob("*.tmp"))
    assert not list(state_root.rglob("*.bak"))


def test_recovery_rejects_symlink_journal_without_touching_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")

    _crash_before_replace(monkeypatch, fail_on_call=2)
    with pytest.raises(KeyboardInterrupt, match="simulated"):
        transaction.commit_file_updates(
            {first: b"new-first", second: b"new-second"},
            journal_root=tmp_path,
        )

    journal_path = _journal_files(tmp_path)[0]
    real_journal = tmp_path / "real-journal.json"
    journal_path.replace(real_journal)
    try:
        journal_path.symlink_to(real_journal)
    except OSError as error:
        real_journal.replace(journal_path)
        pytest.skip(f"symlink creation is unavailable: {error}")

    with pytest.raises(transaction.PersistentTransactionError, match="symlink|regular"):
        transaction.recover_pending_transactions(tmp_path)

    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"old-second"
    assert journal_path.is_symlink()


def test_recovery_rejects_symlink_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")

    _crash_before_replace(monkeypatch, fail_on_call=2)
    with pytest.raises(KeyboardInterrupt, match="simulated"):
        transaction.commit_file_updates(
            {first: b"new-first", second: b"new-second"},
            journal_root=tmp_path,
        )

    backup = next(tmp_path.rglob("first.json.*.bak"))
    real_backup = tmp_path / "real-backup"
    backup.replace(real_backup)
    try:
        backup.symlink_to(real_backup)
    except OSError as error:
        real_backup.replace(backup)
        pytest.skip(f"symlink creation is unavailable: {error}")

    with pytest.raises(transaction.PersistentTransactionError, match="backup|symlink|regular"):
        transaction.recover_pending_transactions(tmp_path)

    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"old-second"
    assert backup.is_symlink()


def test_concurrent_journal_creation_is_serialized_under_root_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_bytes(b"old-first")
    second.write_bytes(b"old-second")
    real_write_journal = transaction._write_journal
    entered = threading.Event()
    release = threading.Event()
    guard = threading.Lock()
    active = 0
    max_active = 0
    errors: list[BaseException] = []

    def observed_write_journal(path: Path, journal) -> None:
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
            if active == 1:
                entered.set()
        try:
            release.wait(timeout=3)
            real_write_journal(path, journal)
        finally:
            with guard:
                active -= 1

    def commit(target: Path, payload: bytes) -> None:
        try:
            transaction.commit_file_updates(
                {target: payload},
                journal_root=tmp_path,
            )
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(transaction, "_write_journal", observed_write_journal)
    first_thread = threading.Thread(
        target=commit,
        args=(first, b"new-first"),
    )
    second_thread = threading.Thread(
        target=commit,
        args=(second, b"new-second"),
    )

    first_thread.start()
    assert entered.wait(timeout=3)
    second_thread.start()
    try:
        time.sleep(0.2)
        assert max_active == 1
    finally:
        release.set()
        first_thread.join(timeout=5)
        second_thread.join(timeout=5)

    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert errors == []
    assert first.read_bytes() == b"new-first"
    assert second.read_bytes() == b"new-second"


def test_concurrent_recovery_is_serialized_under_root_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal_dir = transaction.transaction_journal_dir(tmp_path)
    journal_dir.mkdir(parents=True)
    journal_path = journal_dir / "txn-observe.json"
    journal_path.write_text("{}", encoding="utf-8")
    entered = threading.Event()
    release = threading.Event()
    guard = threading.Lock()
    active = 0
    max_active = 0

    def observed_recover_one(path: Path) -> None:
        nonlocal active, max_active
        assert path == journal_path
        with guard:
            active += 1
            max_active = max(max_active, active)
            if active == 1:
                entered.set()
        try:
            release.wait(timeout=3)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(transaction, "_recover_one", observed_recover_one)
    first_thread = threading.Thread(
        target=transaction.recover_pending_transactions,
        args=(tmp_path,),
    )
    second_thread = threading.Thread(
        target=transaction.recover_pending_transactions,
        args=(tmp_path,),
    )

    first_thread.start()
    assert entered.wait(timeout=3)
    second_thread.start()
    try:
        time.sleep(0.2)
        assert max_active == 1
    finally:
        release.set()
        first_thread.join(timeout=5)
        second_thread.join(timeout=5)

    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
