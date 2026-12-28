"""Cross-process safety for registry-side JSONL ledgers."""

from __future__ import annotations

import multiprocessing
import json
import os
import time
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import provenance, release_ledger
from data_designer.pipelines.faultsrc.ledger_lock import (
    LedgerLockTimeoutError,
    ledger_lock,
    ledger_lock_path,
)


def _hold_ledger_lock(
    path: str,
    acquired: multiprocessing.synchronize.Event,
    release: multiprocessing.synchronize.Event,
) -> None:
    with ledger_lock(path, timeout_seconds=10):
        acquired.set()
        if not release.wait(timeout=10):
            raise RuntimeError("test did not release ledger lock")


def _enter_ledger_lock(
    path: str,
    acquired: multiprocessing.synchronize.Event,
) -> None:
    with ledger_lock(path, timeout_seconds=10):
        acquired.set()


def _append_pin_history(
    path: str,
    started: multiprocessing.synchronize.Event,
) -> None:
    started.set()
    provenance.append_pin_history(
        path,
        [
            {
                "repo": "cann/hccl",
                "old_sha": "a" * 40,
                "new_sha": "b" * 40,
                "version": 1,
                "refreshedAt": "2026-12-14T00:00:00Z",
            }
        ],
    )


def _append_release_history(
    path: str,
    started: multiprocessing.synchronize.Event,
) -> None:
    started.set()
    release_ledger.append_release_history(
        path,
        [
            {
                "version": 1,
                "refId": "ascend-faultsrc",
                "contentKey": "k1",
                "fingerprint": "0123456789abcdef",
                "releasedAt": "2026-12-14T00:00:00Z",
            }
        ],
    )


def _reserve_and_append_release(
    path: str,
    content_key: str,
    barrier,
    versions,
) -> None:
    barrier.wait(timeout=10)
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key=content_key,
    )
    time.sleep(0.05)
    reservation.finalize(
        [
            {
                "version": reservation.version,
                "refId": "ascend-faultsrc",
                "contentKey": content_key,
                "fingerprint": f"fingerprint-{reservation.version}",
                "releasedAt": "2026-12-14T00:00:00Z",
            }
        ]
    )
    versions.put(reservation.version)


def _reserve_then_crash(path: str, content_key: str, pending) -> None:
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key=content_key,
    )
    pending.send((reservation.reservation_id, reservation.version))
    pending.close()
    os._exit(0)


def _append_pin_batches(path: str, worker_index: int, barrier) -> None:
    barrier.wait(timeout=10)
    provenance.append_pin_history(
        path,
        [
            {
                "repo": f"repo/{worker_index}",
                "old_sha": "a" * 40,
                "new_sha": "b" * 40,
                "version": worker_index * 10 + offset,
                "refreshedAt": "2026-12-14T00:00:00Z",
            }
            for offset in range(3)
        ],
    )


def test_ledger_lock_serializes_critical_sections_across_processes(tmp_path):
    target = tmp_path / "ledger" / "records.jsonl"
    context = multiprocessing.get_context("spawn")
    holder_acquired = context.Event()
    contender_acquired = context.Event()
    release_holder = context.Event()
    holder = context.Process(
        target=_hold_ledger_lock,
        args=(str(target), holder_acquired, release_holder),
    )
    contender = context.Process(
        target=_enter_ledger_lock,
        args=(str(target), contender_acquired),
    )

    holder.start()
    assert holder_acquired.wait(timeout=10)
    contender.start()
    try:
        assert not contender_acquired.wait(timeout=0.3)
    finally:
        release_holder.set()

    for process in (holder, contender):
        process.join(timeout=10)
        assert process.exitcode == 0
    assert contender_acquired.is_set()
    assert (Path(target).parent / ".locks" / "records.jsonl.lock").is_file()


def test_ledger_lock_path_canonicalizes_parent_segments(tmp_path):
    real = tmp_path / "ledger"
    real.mkdir()

    aliased = tmp_path / "sub" / ".." / "ledger" / "records.jsonl"

    assert ledger_lock_path(aliased) == (
        real.resolve() / ".locks" / "records.jsonl.lock"
    )


def test_ledger_lock_path_resolves_symlinked_parent_alias(tmp_path):
    real = tmp_path / "ledger"
    real.mkdir()
    alias = tmp_path / "ledger-alias"
    try:
        alias.symlink_to(real, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"symlink creation is unavailable: {error}")

    assert ledger_lock_path(alias / "records.jsonl") == ledger_lock_path(
        real / "records.jsonl"
    )
def test_append_pin_history_honors_cross_process_lock(tmp_path):
    target = tmp_path / "ledger" / "pin-history.jsonl"
    context = multiprocessing.get_context("spawn")
    holder_acquired = context.Event()
    release_holder = context.Event()
    appender_started = context.Event()
    holder = context.Process(
        target=_hold_ledger_lock,
        args=(str(target), holder_acquired, release_holder),
    )
    appender = context.Process(
        target=_append_pin_history,
        args=(str(target), appender_started),
    )

    holder.start()
    assert holder_acquired.wait(timeout=10)
    appender.start()
    assert appender_started.wait(timeout=10)
    try:
        appender.join(timeout=0.3)
        assert appender.is_alive()
    finally:
        release_holder.set()

    for process in (holder, appender):
        process.join(timeout=10)
        assert process.exitcode == 0
    assert len(target.read_text(encoding="utf-8").splitlines()) == 1


def test_append_release_history_honors_cross_process_lock(tmp_path):
    target = tmp_path / "ledger" / "release-history.jsonl"
    context = multiprocessing.get_context("spawn")
    holder_acquired = context.Event()
    release_holder = context.Event()
    appender_started = context.Event()
    holder = context.Process(
        target=_hold_ledger_lock,
        args=(str(target), holder_acquired, release_holder),
    )
    appender = context.Process(
        target=_append_release_history,
        args=(str(target), appender_started),
    )

    holder.start()
    assert holder_acquired.wait(timeout=10)
    appender.start()
    assert appender_started.wait(timeout=10)
    try:
        appender.join(timeout=0.3)
        assert appender.is_alive()
    finally:
        release_holder.set()

    for process in (holder, appender):
        process.join(timeout=10)
        assert process.exitcode == 0
    assert len(target.read_text(encoding="utf-8").splitlines()) == 1


def test_release_version_reservation_prevents_duplicate_versions(tmp_path):
    target = tmp_path / "ledger" / "release-history.jsonl"
    worker_count = 6
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(worker_count)
    versions = context.Queue()
    processes = [
        context.Process(
            target=_reserve_and_append_release,
            args=(str(target), f"content-{index}", barrier, versions),
        )
        for index in range(worker_count)
    ]

    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0

    allocated = sorted(versions.get(timeout=2) for _ in range(worker_count))
    history = release_ledger.load_release_history(target)
    assert allocated == list(range(1, worker_count + 1))
    assert [entry["version"] for entry in history] == list(
        range(1, worker_count + 1)
    )
    assert release_ledger.load_pending_release_reservations(target) == []


def test_process_crash_leaves_a_resumable_pending_reservation(tmp_path):
    target = tmp_path / "ledger" / "release-history.jsonl"
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_reserve_then_crash,
        args=(str(target), "crashed-content", sender),
    )

    process.start()
    sender.close()
    reservation_id, version = receiver.recv()
    process.join(timeout=15)
    assert process.exitcode == 0

    pending = release_ledger.load_pending_release_reservations(target)
    assert [
        (item.reservation_id, item.version, item.state) for item in pending
    ] == [
        (reservation_id, version, "reserved")
    ]
    reservation = release_ledger.resume_release_version(target, reservation_id)
    reservation.finalize(
        [
            {
                "version": version,
                "refId": "ascend-faultsrc",
                "contentKey": "crashed-content",
                "fingerprint": "fingerprint-after-crash",
                "releasedAt": "2026-12-14T00:00:00Z",
            }
        ]
    )

    assert release_ledger.load_pending_release_reservations(target) == []
    assert [entry["version"] for entry in release_ledger.load_release_history(target)] == [
        version
    ]


def test_ledger_lock_times_out_without_deadlocking(tmp_path):
    target = tmp_path / "ledger" / "records.jsonl"
    context = multiprocessing.get_context("spawn")
    holder_acquired = context.Event()
    release_holder = context.Event()
    holder = context.Process(
        target=_hold_ledger_lock,
        args=(str(target), holder_acquired, release_holder),
    )

    holder.start()
    assert holder_acquired.wait(timeout=10)
    try:
        started = time.monotonic()
        with pytest.raises(LedgerLockTimeoutError):
            with ledger_lock(target, timeout_seconds=0.1):
                raise AssertionError("contender acquired a held ledger lock")
        assert time.monotonic() - started < 2
    finally:
        release_holder.set()

    holder.join(timeout=10)
    assert holder.exitcode == 0
    with ledger_lock(target, timeout_seconds=0.1):
        pass


def test_concurrent_pin_history_batches_are_complete(tmp_path):
    target = tmp_path / "ledger" / "pin-history.jsonl"
    worker_count = 4
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(worker_count)
    processes = [
        context.Process(
            target=_append_pin_batches,
            args=(str(target), index, barrier),
        )
        for index in range(worker_count)
    ]

    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0

    lines = target.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == worker_count * 3
    assert sorted(row["version"] for row in rows) == sorted(
        index * 10 + offset
        for index in range(worker_count)
        for offset in range(3)
    )
