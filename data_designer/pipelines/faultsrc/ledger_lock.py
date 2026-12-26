"""Cross-process locking primitives for registry-side ledgers."""

from __future__ import annotations

import json
import os
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS = 30.0
_LOCK_POLL_INTERVAL_SECONDS = 0.05


class LedgerLockTimeoutError(TimeoutError):
    """A ledger lock could not be acquired before its deadline."""


def ledger_lock_path(target: str | Path) -> Path:
    """Return the canonical lock path associated with one ledger file."""
    ledger = Path(target).expanduser().resolve(strict=False)
    return ledger.parent / ".locks" / f"{ledger.name}.lock"


@contextmanager
def ledger_lock(
    target: str | Path,
    *,
    timeout_seconds: float = DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS,
) -> Iterator[None]:
    """Hold an exclusive cross-process lock for one ledger file."""
    if timeout_seconds < 0:
        raise ValueError("ledger lock timeout must be non-negative")

    lock_path = ledger_lock_path(target)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.parent.is_symlink() or not lock_path.parent.is_dir():
        raise OSError(f"ledger lock directory must be a real directory: {lock_path.parent}")
    require_regular_file_or_absent(lock_path, "ledger lock")
    deadline = time.monotonic() + timeout_seconds
    with lock_path.open("a+b") as handle:
        _acquire_lock(handle, lock_path, deadline)
        try:
            yield
        finally:
            _release_lock(handle)


def append_jsonl_batch(
    target: str | Path,
    entries: Sequence[Mapping[str, Any]],
    *,
    timeout_seconds: float = DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS,
) -> None:
    """Append one pre-serialized JSONL payload under the ledger lock."""
    if not entries:
        raise ValueError("ledger append batch must be non-empty")
    ledger = Path(target)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger_lock(ledger, timeout_seconds=timeout_seconds):
        append_jsonl_batch_unlocked(ledger, entries)


def append_jsonl_batch_unlocked(
    target: str | Path,
    entries: Sequence[Mapping[str, Any]],
) -> None:
    """Write one JSONL batch while the caller already owns the ledger lock."""
    if not entries:
        raise ValueError("ledger append batch must be non-empty")
    payload = "".join(
        json.dumps(dict(entry), sort_keys=True, ensure_ascii=False) + "\n"
        for entry in entries
    ).encode("utf-8")
    ledger = Path(target)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    require_regular_file_or_absent(ledger, "ledger")
    created = not _path_exists(ledger)
    with ledger.open("ab") as handle:
        written = handle.write(payload)
        if written != len(payload):
            raise OSError(
                f"short ledger append for {ledger}: "
                f"wrote {written} of {len(payload)} bytes"
            )
        handle.flush()
        os.fsync(handle.fileno())
    if created:
        fsync_directory(ledger.parent)


def _acquire_lock(handle, lock_path: Path, deadline: float) -> None:
    import fcntl

    while True:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            _wait_for_retry(lock_path, deadline)


def _release_lock(handle) -> None:
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _wait_for_retry(lock_path: Path, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise LedgerLockTimeoutError(f"timed out waiting for ledger lock: {lock_path}")
    time.sleep(min(_LOCK_POLL_INTERVAL_SECONDS, remaining))


def _path_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def require_regular_file_or_absent(path: Path, label: str) -> None:
    if not _path_exists(path):
        return
    try:
        mode = path.lstat().st_mode
    except OSError as error:
        raise OSError(f"{label} cannot be inspected: {path}") from error
    if stat.S_ISLNK(mode):
        raise OSError(f"{label} must not be a symlink: {path}")
    if not stat.S_ISREG(mode):
        raise OSError(f"{label} must be a regular file: {path}")


def fsync_directory(path: Path) -> None:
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
    "DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS",
    "LedgerLockTimeoutError",
    "append_jsonl_batch",
    "append_jsonl_batch_unlocked",
    "fsync_directory",
    "ledger_lock",
    "ledger_lock_path",
    "require_regular_file_or_absent",
]
