"""Crash-recoverable multi-file transactions for faultsrc state."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from .ledger_lock import ledger_lock

_JOURNAL_DIRECTORY = ".faultsrc-transactions"
_TRANSACTION_LOCK_NAME = ".faultsrc-transactions-root"
_JOURNAL_SCHEMA_VERSION = 1


class PersistentTransactionError(RuntimeError):
    """A multi-file transaction is ambiguous or cannot be recovered safely."""


def transaction_journal_dir(root: str | Path) -> Path:
    """Return the transaction journal directory for one state root."""
    return Path(root).expanduser().resolve() / _JOURNAL_DIRECTORY


def common_transaction_root(paths: Sequence[str | Path]) -> Path:
    """Return the common root needed to address all supplied state paths."""
    if not paths:
        raise ValueError("at least one transaction path is required")
    resolved = [Path(path).expanduser().resolve() for path in paths]
    if len(resolved) == 1:
        return resolved[0] if resolved[0].is_dir() else resolved[0].parent
    common = Path(os.path.commonpath([str(path) for path in resolved]))
    if common in resolved and not common.is_dir():
        return common.parent
    return common


def commit_file_updates(
    updates: Mapping[Path, bytes],
    *,
    journal_root: str | Path | None = None,
) -> None:
    """Commit file bytes using a durable journal and recoverable backups."""
    resolved: dict[Path, bytes] = {}
    for raw_target, payload in updates.items():
        target = Path(raw_target).expanduser()
        _require_regular_file_or_absent(target, "transaction target")
        resolved[target.resolve()] = bytes(payload)
    root = (
        Path(journal_root).expanduser().resolve()
        if journal_root is not None
        else common_transaction_root(tuple(resolved))
    )
    _ensure_contained(root, root)
    recover_pending_transactions(root)

    changed: dict[Path, tuple[bytes | None, bytes]] = {}
    for target, payload in resolved.items():
        _ensure_contained(root, target)
        old = _read_regular_file(target, "transaction target")
        if old != payload:
            changed[target] = (old, payload)
    if not changed:
        return

    transaction_id = uuid.uuid4().hex
    journal_dir = transaction_journal_dir(root)
    journal_path = journal_dir / f"txn-{transaction_id}.json"
    staged: list[Path] = []
    entries: list[dict[str, Any]] = []
    journal_written = False
    try:
        for target, (old, payload) in changed.items():
            relative_target = target.relative_to(root).as_posix()
            temp = target.with_name(f"{target.name}.{transaction_id}.tmp")
            staged.append(_stage_bytes(temp, payload))
            backup: Path | None = None
            if old is not None:
                backup = target.with_name(f"{target.name}.{transaction_id}.bak")
                staged.append(_stage_bytes(backup, old))
            entries.append(
                {
                    "path": relative_target,
                    "oldExists": old is not None,
                    "oldSha256": _sha256(old) if old is not None else None,
                    "newSha256": _sha256(payload),
                    "temp": temp.relative_to(root).as_posix(),
                    "backup": (
                        backup.relative_to(root).as_posix()
                        if backup is not None
                        else None
                    ),
                }
            )

        journal = {
            "schemaVersion": _JOURNAL_SCHEMA_VERSION,
            "transactionId": transaction_id,
            "targets": entries,
        }
        with ledger_lock(_transaction_lock_target(root)):
            _recover_pending_transactions_unlocked(root)
            journal_dir.mkdir(parents=True, exist_ok=True)
            if journal_dir.is_symlink() or not journal_dir.is_dir():
                raise PersistentTransactionError(
                    "transaction journal directory must be a real directory: "
                    f"{journal_dir}"
                )
            _write_journal(journal_path, journal)
            journal_written = True
            for entry in entries:
                target = root / entry["path"]
                temp = root / entry["temp"]
                _replace_file(temp, target)
            _recover_one(journal_path)
    except Exception as error:
        if journal_written:
            try:
                with ledger_lock(_transaction_lock_target(root)):
                    _recover_one(journal_path)
            except Exception as recovery_error:
                raise PersistentTransactionError(
                    "file transaction failed and automatic rollback was "
                    f"incomplete; journal retained at {journal_path}: "
                    f"{recovery_error}"
                ) from error
        else:
            _cleanup_paths(staged)
        raise


def recover_pending_transactions(root: str | Path) -> None:
    """Recover or clean every durable transaction under ``root``."""
    resolved_root = Path(root).expanduser().resolve()
    with ledger_lock(_transaction_lock_target(resolved_root)):
        _recover_pending_transactions_unlocked(resolved_root)


def _recover_pending_transactions_unlocked(root: Path) -> None:
    journal_dir = transaction_journal_dir(root)
    if journal_dir.is_symlink():
        raise PersistentTransactionError(
            f"transaction journal directory must not be a symlink: {journal_dir}"
        )
    if not journal_dir.is_dir():
        return
    for journal_path in sorted(journal_dir.glob("*.json")):
        _recover_one(journal_path)
    try:
        journal_dir.rmdir()
    except OSError:
        pass


def _transaction_lock_target(root: Path) -> Path:
    return root / _TRANSACTION_LOCK_NAME


def _recover_one(journal_path: Path) -> None:
    if not _path_exists(journal_path):
        return
    _require_regular_file_or_absent(journal_path, "transaction journal")
    try:
        journal = json.loads(
            _read_regular_file(journal_path, "transaction journal").decode("utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise PersistentTransactionError(
            f"cannot read transaction journal {journal_path}: {error}"
        ) from error
    root = journal_path.parent.parent.resolve()
    entries = _validate_journal(root, journal, journal_path)

    states: list[str] = []
    for entry in entries:
        states.append(_entry_state(root, entry))
    ambiguous = [
        entry["path"]
        for entry, state in zip(entries, states)
        if state == "ambiguous"
    ]
    if ambiguous:
        raise PersistentTransactionError(
            f"transaction journal {journal_path} has ambiguous target state: "
            + ", ".join(ambiguous)
        )

    if all(state == "new" for state in states):
        _cleanup_recovered_transaction(journal_path, root, entries)
        return

    rollback_errors = _validate_rollback_inputs(root, entries)
    if rollback_errors:
        raise PersistentTransactionError(
            f"transaction journal {journal_path} cannot roll back safely: "
            + "; ".join(rollback_errors)
        )

    for entry in reversed(entries):
        target = root / entry["path"]
        if entry["oldExists"]:
            if _sha256_file(target) == entry["oldSha256"]:
                continue
            backup = root / entry["backup"]
            try:
                _replace_file(backup, target)
            except Exception as error:
                raise PersistentTransactionError(
                    f"rollback failed for {target}; journal retained at "
                    f"{journal_path}: {error}"
                ) from error
        elif target.exists():
            try:
                target.unlink()
                _fsync_directory(target.parent)
            except OSError as error:
                raise PersistentTransactionError(
                    f"rollback failed to remove {target}; journal retained at "
                    f"{journal_path}: {error}"
                ) from error

    for entry in entries:
        target = root / entry["path"]
        actual = _sha256_file(target)
        expected = entry["oldSha256"] if entry["oldExists"] else None
        if actual != expected:
            raise PersistentTransactionError(
                f"rollback verification failed for {target}; journal retained "
                f"at {journal_path}"
            )
    _cleanup_recovered_transaction(journal_path, root, entries)


def _entry_state(root: Path, entry: Mapping[str, Any]) -> str:
    target = root / entry["path"]
    current = _sha256_file(target)
    if current == entry["newSha256"]:
        return "new"
    if entry["oldExists"]:
        if current == entry["oldSha256"]:
            return "old"
        if current is None:
            return "missing"
    elif current is None:
        return "old"
    return "ambiguous"


def _validate_rollback_inputs(
    root: Path, entries: Sequence[Mapping[str, Any]]
) -> list[str]:
    errors: list[str] = []
    for entry in entries:
        state = _entry_state(root, entry)
        if not entry["oldExists"]:
            continue
        if state in {"old"}:
            continue
        backup = root / entry["backup"]
        try:
            backup_hash = _sha256_file(backup, label="transaction backup")
        except PersistentTransactionError as error:
            errors.append(f"{error} for {root / entry['path']}")
            continue
        if backup_hash is None:
            errors.append(f"backup is missing for {root / entry['path']}")
        elif backup_hash != entry["oldSha256"]:
            errors.append(f"backup hash mismatch for {root / entry['path']}")
    return errors


def _cleanup_recovered_transaction(
    journal_path: Path,
    root: Path,
    entries: Sequence[Mapping[str, Any]],
) -> None:
    artifacts = [
        root / path
        for entry in entries
        for path in (entry["temp"], entry["backup"])
        if path
    ]
    errors = _cleanup_paths(artifacts)
    if errors:
        raise PersistentTransactionError(
            f"cannot clean transaction artifacts for {journal_path}: "
            + "; ".join(errors)
        )
    try:
        journal_path.unlink()
        _fsync_directory(journal_path.parent)
    except OSError as error:
        raise PersistentTransactionError(
            f"cannot remove transaction journal {journal_path}: {error}"
        ) from error
    try:
        journal_path.parent.rmdir()
        _fsync_directory(root)
    except OSError:
        pass


def _validate_journal(
    root: Path,
    journal: Any,
    journal_path: Path,
) -> list[dict[str, Any]]:
    if not isinstance(journal, dict):
        raise PersistentTransactionError(f"invalid journal object: {journal_path}")
    if journal.get("schemaVersion") != _JOURNAL_SCHEMA_VERSION:
        raise PersistentTransactionError(
            f"unsupported transaction journal schema: {journal_path}"
        )
    if not isinstance(journal.get("transactionId"), str):
        raise PersistentTransactionError(
            f"transaction journal identity is missing: {journal_path}"
        )
    raw_entries = journal.get("targets")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise PersistentTransactionError(
            f"transaction journal has no targets: {journal_path}"
        )

    entries: list[dict[str, Any]] = []
    seen: set[Path] = set()
    artifacts_seen: set[Path] = set()
    for raw in raw_entries:
        if not isinstance(raw, dict):
            raise PersistentTransactionError(
                f"transaction journal target is invalid: {journal_path}"
            )
        target = _journal_path(root, raw.get("path"), "target", journal_path)
        if target in seen:
            raise PersistentTransactionError(
                f"transaction journal repeats target {target}: {journal_path}"
            )
        seen.add(target)
        old_exists = raw.get("oldExists")
        if not isinstance(old_exists, bool):
            raise PersistentTransactionError(
                f"transaction journal oldExists is invalid for {target}"
            )
        old_sha = raw.get("oldSha256")
        if old_exists:
            _validate_sha256(old_sha, target, journal_path)
        elif old_sha is not None:
            raise PersistentTransactionError(
                f"new target unexpectedly has an old hash: {target}"
            )
        new_sha = raw.get("newSha256")
        _validate_sha256(new_sha, target, journal_path)
        temp = _journal_path(root, raw.get("temp"), "temp", journal_path)
        _validate_artifact_path(target, temp, artifacts_seen, journal_path)
        backup_raw = raw.get("backup")
        if old_exists:
            if backup_raw is None:
                raise PersistentTransactionError(
                    f"existing target has no backup: {target}"
                )
            backup = _journal_path(root, backup_raw, "backup", journal_path)
            _validate_artifact_path(
                target, backup, artifacts_seen, journal_path
            )
        else:
            if backup_raw is not None:
                raise PersistentTransactionError(
                    f"new target unexpectedly has a backup: {target}"
                )
            backup = None
        entries.append(
            {
                "path": target.relative_to(root).as_posix(),
                "oldExists": old_exists,
                "oldSha256": old_sha,
                "newSha256": new_sha,
                "temp": temp.relative_to(root).as_posix(),
                "backup": (
                    backup.relative_to(root).as_posix()
                    if backup is not None
                    else None
                ),
            }
        )
    return entries


def _validate_artifact_path(
    target: Path,
    artifact: Path,
    seen: set[Path],
    journal_path: Path,
) -> None:
    if artifact == target or artifact in seen:
        raise PersistentTransactionError(
            f"transaction journal artifact path conflicts with state: "
            f"{journal_path}"
        )
    seen.add(artifact)


def _validate_sha256(value: Any, target: Path, journal_path: Path) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise PersistentTransactionError(
            f"transaction journal hash is invalid for {target}: {journal_path}"
        )


def _journal_path(
    root: Path,
    raw: Any,
    field: str,
    journal_path: Path,
) -> Path:
    if not isinstance(raw, str) or not raw:
        raise PersistentTransactionError(
            f"transaction journal {field} is invalid: {journal_path}"
        )
    relative = Path(raw)
    if relative.is_absolute() or ".." in relative.parts:
        raise PersistentTransactionError(
            f"transaction journal {field} escapes its root: {journal_path}"
        )
    candidate = root / relative
    try:
        resolved = candidate.resolve(strict=False)
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise PersistentTransactionError(
            f"transaction journal {field} escapes its root: {journal_path}"
        ) from error
    _require_regular_file_or_absent(
        candidate,
        f"transaction journal {field}",
    )
    return candidate


def _write_journal(path: Path, journal: Mapping[str, Any]) -> None:
    payload = (
        json.dumps(journal, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        _stage_bytes(temp, payload)
        _replace_file(temp, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _stage_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        written = handle.write(payload)
        if written != len(payload):
            raise OSError(
                f"short write for {path}: wrote {written} of {len(payload)} bytes"
            )
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)
    return path


def _replace_file(source: Path, target: Path) -> None:
    """Replace one path while preserving the caller's transaction journal."""
    os.replace(source, target)
    _fsync_directory(target.parent)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path, *, label: str = "transaction file") -> str | None:
    payload = _read_regular_file(path, label)
    return None if payload is None else _sha256(payload)


def _cleanup_paths(paths: Sequence[Path]) -> list[str]:
    errors: list[str] = []
    directories: set[Path] = set()
    for path in paths:
        try:
            state = _regular_file_state(path, "transaction artifact")
            if state is None:
                continue
            path.unlink()
            directories.add(path.parent)
        except OSError as error:
            errors.append(f"{path}: {error}")
        except PersistentTransactionError as error:
            errors.append(str(error))
    for directory in directories:
        _fsync_directory(directory)
    return errors


def _ensure_contained(root: Path, path: Path) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise PersistentTransactionError(
            f"transaction path escapes journal root: {path}"
        ) from error


def _path_exists(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError as error:
        raise PersistentTransactionError(
            f"cannot inspect transaction path {path}: {error}"
        ) from error
    return True


def _regular_file_state(path: Path, label: str) -> str | None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    except OSError as error:
        raise PersistentTransactionError(
            f"{label} cannot be inspected: {path}"
        ) from error
    if stat.S_ISLNK(mode):
        raise PersistentTransactionError(f"{label} must not be a symlink: {path}")
    if not stat.S_ISREG(mode):
        raise PersistentTransactionError(
            f"{label} must be a regular file: {path}"
        )
    return "file"


def _require_regular_file_or_absent(path: Path, label: str) -> None:
    _ = _regular_file_state(path, label)


def _read_regular_file(path: Path, label: str) -> bytes | None:
    if _regular_file_state(path, label) is None:
        return None
    flags = os.O_RDONLY
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as error:
        raise PersistentTransactionError(
            f"{label} must be an openable regular file: {path}: {error}"
        ) from error
    try:
        mode = os.fstat(descriptor).st_mode
        if not stat.S_ISREG(mode):
            raise PersistentTransactionError(
                f"{label} must be a regular file: {path}"
            )
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            payload = handle.read()
    finally:
        os.close(descriptor)
    return payload


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


__all__ = [
    "PersistentTransactionError",
    "commit_file_updates",
    "common_transaction_root",
    "recover_pending_transactions",
    "transaction_journal_dir",
]
