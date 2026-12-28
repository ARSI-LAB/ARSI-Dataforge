"""Release ledger epochs and restart-safe two-phase reservations.

The release ledger is internal registry metadata. A consumer always resolves
``ref_id`` to the latest release; the integer epoch is never an external
package selector.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping, Sequence
import uuid

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.ledger_lock import (
    DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS,
    append_jsonl_batch_unlocked,
    fsync_directory,
    ledger_lock,
    require_regular_file_or_absent,
)
from data_designer.pipelines.faultsrc.provenance import (
    canonical_sha256,
    scenario_data_digest,
)

_RELEASE_HISTORY_FIELDS = (
    "version",
    "refId",
    "contentKey",
    "fingerprint",
    "releasedAt",
)
_RESERVATION_STATE_FIELDS = (
    "schemaVersion",
    "reservationId",
    "status",
    "refId",
    "contentKey",
    "version",
    "reused",
    "createdAt",
)
_PENDING_SCHEMA_VERSION = 1
_RESERVATION_ID_FIELD = "_reservationId"
_ACTIVE_RESERVATION_STATUSES = frozenset({"reserved", "finalized"})
_RESERVATION_STATUSES = _ACTIVE_RESERVATION_STATUSES | {"committed", "aborted"}
_RESERVATION_WAIT_INTERVAL_SECONDS = 0.05


class ReleaseReservationBlockedError(RuntimeError):
    """A finalize could not pass earlier active reservations before its deadline."""


class ReleaseHistoryConflictError(ValueError):
    """Two records claim one release epoch with different payload identities."""


def content_key(
    scenarios: Sequence[FaultScenario],
    split_plan: Mapping[str, Any],
    *,
    strategies: Mapping[str, str] | None,
    seed: int,
    perturbation_operator_version: str,
    pass_score: float | None = None,
    build_inputs: Mapping[str, Any] | None = None,
    expert_review: Mapping[str, Any] | None = None,
    expert_evidence_digest: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> str:
    """Version-independent digest of everything that shapes release content.

    The digest includes scenario bytes, split assignment, strategies, seed,
    perturbation version, pass score, release build inputs, expert review
    configuration, expert evidence digest, and the provenance record.
    """
    if pass_score is not None:
        if (
            isinstance(pass_score, bool)
            or not isinstance(pass_score, (int, float))
            or not math.isfinite(float(pass_score))
            or not 0 <= float(pass_score) <= 1
        ):
            raise ValueError("pass_score must be a finite number in [0, 1]")
    if build_inputs is not None and not isinstance(build_inputs, Mapping):
        raise ValueError("build_inputs must be a mapping or None")
    if expert_review is not None and not isinstance(expert_review, Mapping):
        raise ValueError("expert_review must be a mapping or None")
    if expert_evidence_digest is not None and (
        not isinstance(expert_evidence_digest, str)
        or not expert_evidence_digest.strip()
    ):
        raise ValueError("expert_evidence_digest must be a non-empty string or None")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise ValueError("provenance must be a mapping or None")
    payload = {
        "scenario_data_digest": scenario_data_digest(scenarios),
        "split_plan": dict(split_plan),
        "strategies_digest": (
            canonical_sha256(dict(strategies)) if strategies else None
        ),
        "seed": int(seed),
        "perturbation_operator_version": perturbation_operator_version,
        "pass_score": None if pass_score is None else float(pass_score),
        "build_inputs": None if build_inputs is None else dict(build_inputs),
        "expert_review": (
            None if expert_review is None else dict(expert_review)
        ),
        "expert_evidence_digest": expert_evidence_digest,
        "provenance": None if provenance is None else dict(provenance),
    }
    return canonical_sha256(payload)


def load_release_history(path: str | Path) -> list[dict[str, Any]]:
    """Read the ledger; repair only an incomplete JSONL tail under lock."""
    target = Path(path)
    with ledger_lock(target):
        entries = _load_release_history_unlocked(target, include_internal=True)
    return [_public_release_entry(entry) for entry in entries]


def _load_release_history_unlocked(
    target: Path,
    *,
    include_internal: bool = False,
) -> list[dict[str, Any]]:
    require_regular_file_or_absent(target, "release history ledger")
    if not _path_exists(target):
        return []
    data = target.read_bytes()
    data = _repair_incomplete_final_line_unlocked(target, data)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"release history is not UTF-8: {target}") from error
    entries: list[dict[str, Any]] = []
    line_numbers: list[int] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError as error:
            raise ValueError(
                f"release history line {lineno} is not valid JSON"
            ) from error
        _validate_release_entry(entry, context=f"release history line {lineno}")
        entries.append(
            dict(entry) if include_internal else _public_release_entry(entry)
        )
        line_numbers.append(lineno)
    _validate_release_history_identity(
        entries,
        line_numbers=line_numbers,
        context="release history",
    )
    return entries


def _repair_incomplete_final_line_unlocked(target: Path, data: bytes) -> bytes:
    """Truncate a partial final write; never repair corruption in the middle."""
    if not data or data.endswith(b"\n"):
        return data
    final_start = data.rfind(b"\n") + 1
    final_fragment = data[final_start:]
    try:
        json.loads(final_fragment.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        repaired = data[:final_start]
        with target.open("r+b") as handle:
            handle.truncate(len(repaired))
            handle.flush()
            os.fsync(handle.fileno())
        return repaired
    return data


def _public_release_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if not key.startswith("_")}


def _release_identity(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return payload identity for one epoch, excluding retry-only fields."""
    return {
        key: value
        for key, value in _public_release_entry(entry).items()
        if key != "releasedAt"
    }


def _release_entries_identity_equal(
    left: Sequence[Mapping[str, Any]],
    right: Sequence[Mapping[str, Any]],
) -> bool:
    return [_release_identity(entry) for entry in left] == [
        _release_identity(entry) for entry in right
    ]


def _validate_release_history_identity(
    entries: Sequence[Mapping[str, Any]],
    *,
    line_numbers: Sequence[int] | None = None,
    context: str = "release history",
) -> None:
    seen: dict[tuple[str, int], tuple[dict[str, Any], int]] = {}
    for index, entry in enumerate(entries):
        line_number = (
            int(line_numbers[index]) if line_numbers is not None else index + 1
        )
        epoch = (str(entry["refId"]), int(entry["version"]))
        previous = seen.get(epoch)
        if previous is None:
            seen[epoch] = (dict(entry), line_number)
            continue
        previous_entry, previous_line = previous
        if _release_identity(previous_entry) == _release_identity(entry):
            continue
        raise ReleaseHistoryConflictError(
            f"{context} conflict for refId={entry['refId']!r} "
            f"version={entry['version']}: line {previous_line} "
            f"{json.dumps(_public_release_entry(previous_entry), sort_keys=True)} "
            f"conflicts with line {line_number} "
            f"{json.dumps(_public_release_entry(entry), sort_keys=True)}"
        )


def _validate_release_entry(entry: Any, *, context: str) -> None:
    if not isinstance(entry, dict) or any(
        field not in entry for field in _RELEASE_HISTORY_FIELDS
    ):
        raise ValueError(
            f"{context} requires fields {_RELEASE_HISTORY_FIELDS}"
        )
    if not isinstance(entry["version"], int) or isinstance(entry["version"], bool):
        raise ValueError("release history version must be an integer")
    for field in ("refId", "contentKey", "fingerprint", "releasedAt"):
        if not isinstance(entry[field], str) or not entry[field].strip():
            raise ValueError(
                f"release history {field!r} must be a non-empty string"
            )


def _validate_release_entries(
    entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not entries:
        raise ValueError("release history entries must be non-empty")
    validated_entries = []
    for entry in entries:
        _validate_release_entry(entry, context="release history entries")
        validated_entries.append(dict(entry))
    return validated_entries


def append_release_history(
    path: str | Path, entries: Sequence[Mapping[str, Any]]
) -> None:
    """Append new release identities to the registry-side ledger.

    A replay with the same ``(refId, version)`` and the same identity is a
    no-op, even if ``releasedAt`` changed. Any other duplicate epoch is rejected
    without modifying the existing ledger.
    """
    validated_entries = _validate_release_entries(entries)
    target = Path(path)
    with ledger_lock(target):
        history = _load_release_history_unlocked(target, include_internal=True)
        _validate_release_history_identity(
            [*history, *validated_entries],
            context="release history",
        )
        pending_batch: list[dict[str, Any]] = []
        for entry in validated_entries:
            existing = [*history, *pending_batch]
            if any(
                candidate["refId"] == entry["refId"]
                and candidate["version"] == entry["version"]
                and _release_identity(candidate) == _release_identity(entry)
                for candidate in existing
            ):
                continue
            pending_batch.append(entry)
        if not pending_batch:
            return
        _ensure_trailing_newline_unlocked(target)
        append_jsonl_batch_unlocked(target, pending_batch)


def allocate_version(
    history: Sequence[Mapping[str, Any]],
    *,
    ref_id: str,
    content_key: str,
) -> tuple[int, bool]:
    """Return ``(epoch, reused)`` for one build."""
    ref_entries = [e for e in history if e.get("refId") == ref_id]
    if ref_entries:
        latest = max(ref_entries, key=lambda e: int(e["version"]))
        if latest["contentKey"] == content_key:
            return int(latest["version"]), True
    highest = max((int(e["version"]) for e in history), default=0)
    return highest + 1, False


@dataclass
class ReleaseVersionReservation:
    """A persisted ledger-epoch reservation that outlives the allocation lock."""

    path: Path
    reservation_id: str
    ref_id: str
    content_key: str
    version: int
    reused: bool
    createdAt: str
    _state: str = "reserved"

    @property
    def state(self) -> str:
        return self._state

    def __enter__(self) -> "ReleaseVersionReservation":
        # Context syntax is supported, but exit is deliberately not an
        # implicit finalize or abort. Build ownership remains explicit.
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        return False

    def finalize(
        self,
        entries: Sequence[Mapping[str, Any]],
        *,
        timeout_seconds: float = DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS,
    ) -> None:
        """Persist completion intent and wait for ordered ledger commit."""
        if self._state == "aborted":
            raise RuntimeError("release version reservation was aborted")
        if timeout_seconds < 0:
            raise ValueError("release reservation timeout must be non-negative")
        validated_entries = _validate_release_entries(entries)
        for entry in validated_entries:
            if entry["version"] != self.version:
                raise ValueError(
                    "release history version does not match reserved epoch"
                )
            if entry["refId"] != self.ref_id:
                raise ValueError(
                    "release history refId does not match reserved ref_id"
                )
            if entry["contentKey"] != self.content_key:
                raise ValueError(
                    "release history contentKey does not match reserved content_key"
                )

        target = self.path
        deadline = time.monotonic() + timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            with ledger_lock(target, timeout_seconds=max(remaining, 0.0)):
                history = _load_release_history_unlocked(
                    target, include_internal=True
                )
                _validate_release_history_identity(
                    [*history, *validated_entries],
                    context="release history finalize",
                )
                records = _load_reservation_records_unlocked(target)
                current = _find_reservation_record(records, self.reservation_id)
                if current is None:
                    if _entries_committed(
                        history,
                        validated_entries,
                        reservation_id=self.reservation_id,
                    ):
                        self._state = "committed"
                        return
                    raise RuntimeError(
                        "pending release reservation is missing: "
                        f"{self.reservation_id}"
                    )
                _validate_pending_matches_reservation(current, self)
                current_status = current["status"]
                if current_status == "aborted":
                    self._state = "aborted"
                    raise RuntimeError("release version reservation was aborted")
                if current_status in {"finalized", "committed"}:
                    current_entries = _validate_release_entries(
                        current.get("entries", ())
                    )
                    if not _release_entries_identity_equal(
                        current_entries,
                        validated_entries,
                    ):
                        raise ValueError(
                            "finalize entries differ from the persisted reservation"
                        )
                if current_status == "committed":
                    if not _entries_committed(
                        history,
                        validated_entries,
                        reservation_id=self.reservation_id,
                    ):
                        raise RuntimeError(
                            "committed release reservation is missing history entries"
                        )
                    self._state = "committed"
                    return
                if current_status == "reserved":
                    current["status"] = "finalized"
                    current["entries"] = validated_entries
                    current["finalizedAt"] = _utc_timestamp()
                    _write_pending_record_unlocked(target, current)
                records = [
                    current
                    if record["reservationId"] == self.reservation_id
                    else record
                    for record in records
                ]
                _flush_finalized_records_unlocked(
                    target,
                    history,
                    _active_reservation_records(records),
                )
                committed_history = _load_release_history_unlocked(
                    target, include_internal=True
                )
                if _entries_committed(
                    committed_history,
                    validated_entries,
                    reservation_id=self.reservation_id,
                ):
                    self._state = "committed"
                    return
                self._state = "finalized"

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ReleaseReservationBlockedError(
                    "release reservation is waiting behind an earlier pending "
                    f"reservation: {self.reservation_id}"
                )
            time.sleep(min(_RESERVATION_WAIT_INTERVAL_SECONDS, remaining))

    def roll_forward(
        self,
        *,
        timeout_seconds: float = DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS,
    ) -> None:
        """Commit a finalized reservation; a bare reservation needs a rebuild."""
        if self._state == "aborted":
            raise RuntimeError("release version reservation was aborted")
        if self._state == "committed":
            return
        if timeout_seconds < 0:
            raise ValueError("release reservation timeout must be non-negative")

        target = self.path
        deadline = time.monotonic() + timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            with ledger_lock(target, timeout_seconds=max(remaining, 0.0)):
                history = _load_release_history_unlocked(
                    target, include_internal=True
                )
                records = _load_reservation_records_unlocked(target)
                current = _find_reservation_record(records, self.reservation_id)
                if current is None:
                    raise RuntimeError(
                        "pending release reservation is missing: "
                        f"{self.reservation_id}"
                    )
                _validate_pending_matches_reservation(current, self)
                status = current["status"]
                if status == "aborted":
                    self._state = "aborted"
                    raise RuntimeError("release version reservation was aborted")
                if status == "committed":
                    self._state = "committed"
                    return
                if status == "reserved":
                    raise RuntimeError(
                        "release reservation has no completion intent; rebuild "
                        "the release or abort the reservation"
                    )
                entries = _validate_release_entries(current["entries"])
                _validate_release_history_identity(
                    [*history, *entries],
                    context="release history roll-forward",
                )
                _flush_finalized_records_unlocked(
                    target,
                    history,
                    _active_reservation_records(records),
                )
                committed_history = _load_release_history_unlocked(
                    target, include_internal=True
                )
                if _entries_committed(
                    committed_history,
                    entries,
                    reservation_id=self.reservation_id,
                ):
                    self._state = "committed"
                    return
                self._state = "finalized"

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ReleaseReservationBlockedError(
                    "release reservation cannot roll forward ahead of an "
                    f"earlier pending reservation: {self.reservation_id}"
                )
            time.sleep(min(_RESERVATION_WAIT_INTERVAL_SECONDS, remaining))

    def abort(self) -> None:
        """Explicitly discard an uncommitted pending reservation."""
        if self._state == "aborted":
            return
        target = self.path
        with ledger_lock(target):
            history = _load_release_history_unlocked(
                target, include_internal=True
            )
            records = _load_reservation_records_unlocked(target)
            current = _find_reservation_record(records, self.reservation_id)
            if current is None:
                raise RuntimeError(
                    "pending release reservation is missing: "
                    f"{self.reservation_id}"
                )
            _validate_pending_matches_reservation(current, self)
            if current["status"] == "aborted":
                self._state = "aborted"
                return
            entries = current.get("entries", ())
            if current["status"] == "committed" or (
                entries
                and _entries_committed(
                    history,
                    _validate_release_entries(entries),
                    reservation_id=self.reservation_id,
                )
            ):
                if current["status"] != "committed":
                    current["status"] = "committed"
                    current["committedAt"] = _utc_timestamp()
                    _write_pending_record_unlocked(target, current)
                raise RuntimeError(
                    "release reservation is already committed and cannot be aborted"
                )
            current["status"] = "aborted"
            current["abortedAt"] = _utc_timestamp()
            _write_pending_record_unlocked(target, current)
        self._state = "aborted"


def reserve_release_version(
    path: str | Path,
    *,
    ref_id: str,
    content_key: str,
    timeout_seconds: float = DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS,
) -> ReleaseVersionReservation:
    """Reserve one ledger epoch under a short lock; never hold it for a build."""
    if not isinstance(ref_id, str) or not ref_id.strip():
        raise ValueError("release ref_id must be a non-empty string")
    if not isinstance(content_key, str) or not content_key.strip():
        raise ValueError("release content_key must be a non-empty string")
    target = Path(path)
    with ledger_lock(target, timeout_seconds=timeout_seconds):
        history = _load_release_history_unlocked(target)
        records = _load_reservation_records_unlocked(target)
        active_records = _active_reservation_records(records)
        version, reused = allocate_version(
            history,
            ref_id=ref_id,
            content_key=content_key,
        )
        highest_pending = max(
            (int(record["version"]) for record in active_records), default=0
        )
        if version <= highest_pending:
            highest = max(
                highest_pending,
                max((int(entry["version"]) for entry in history), default=0),
            )
            version = highest + 1
            reused = False

        existing_ids = {record["reservationId"] for record in records}
        while True:
            reservation_id = uuid.uuid4().hex
            if reservation_id not in existing_ids:
                break
        record = {
            "schemaVersion": _PENDING_SCHEMA_VERSION,
            "reservationId": reservation_id,
            "status": "reserved",
            "refId": ref_id,
            "contentKey": content_key,
            "version": version,
            "reused": reused,
            "createdAt": _utc_timestamp(),
        }
        _write_pending_record_unlocked(target, record)
    return ReleaseVersionReservation(
        path=target,
        reservation_id=reservation_id,
        ref_id=ref_id,
        content_key=content_key,
        version=version,
        reused=reused,
        createdAt=record["createdAt"],
    )


def load_pending_release_reservations(
    path: str | Path,
) -> list[ReleaseVersionReservation]:
    """Return pending reservations ordered by epoch and creation time."""
    target = Path(path)
    with ledger_lock(target):
        records = _load_pending_records_unlocked(target)
    return [_reservation_from_record(target, record) for record in records]


def resume_release_version(
    path: str | Path,
    reservation_id: str,
    *,
    expected_version: int | None = None,
) -> ReleaseVersionReservation:
    """Restore a reservation by ID, optionally validating its internal epoch."""
    if not isinstance(reservation_id, str) or not reservation_id.strip():
        raise ValueError("release reservation ID must be a non-empty string")
    target = Path(path)
    with ledger_lock(target):
        record = _find_reservation_record(
            _load_reservation_records_unlocked(target),
            reservation_id,
        )
        if record is None:
            raise ValueError(
                f"pending release reservation not found: {reservation_id}"
            )
        _validate_expected_version(record, expected_version)
        if record["status"] == "aborted":
            raise RuntimeError("release reservation was aborted")
    return _reservation_from_record(target, record)


def abort_release_version(
    path: str | Path,
    reservation_id: str,
    *,
    expected_version: int | None = None,
) -> ReleaseVersionReservation:
    """Abort one reservation by ID; repeated calls are idempotent."""
    if not isinstance(reservation_id, str) or not reservation_id.strip():
        raise ValueError("release reservation ID must be a non-empty string")
    target = Path(path)
    with ledger_lock(target):
        history = _load_release_history_unlocked(target, include_internal=True)
        record = _find_reservation_record(
            _load_reservation_records_unlocked(target),
            reservation_id,
        )
        if record is None:
            raise ValueError(
                f"pending release reservation not found: {reservation_id}"
            )
        _validate_expected_version(record, expected_version)
        if record["status"] == "aborted":
            return _reservation_from_record(target, record)
        entries = record.get("entries", ())
        if record["status"] == "committed" or (
            entries
            and _entries_committed(
                history,
                _validate_release_entries(entries),
                reservation_id=reservation_id,
            )
        ):
            if record["status"] != "committed":
                record["status"] = "committed"
                record["committedAt"] = _utc_timestamp()
                _write_pending_record_unlocked(target, record)
            raise RuntimeError(
                "release reservation is already committed and cannot be aborted"
            )
        record["status"] = "aborted"
        record["abortedAt"] = _utc_timestamp()
        _write_pending_record_unlocked(target, record)
        return _reservation_from_record(target, record)


def _reservation_from_record(
    target: Path,
    record: Mapping[str, Any],
) -> ReleaseVersionReservation:
    return ReleaseVersionReservation(
        path=target,
        reservation_id=record["reservationId"],
        ref_id=record["refId"],
        content_key=record["contentKey"],
        version=int(record["version"]),
        reused=bool(record["reused"]),
        createdAt=record["createdAt"],
        _state=record["status"],
    )


def _pending_directory(target: Path) -> Path:
    return target.parent / ".pending" / target.name


def _pending_record_path(target: Path, reservation_id: str) -> Path:
    return _pending_directory(target) / f"{reservation_id}.json"


def _load_reservation_records_unlocked(target: Path) -> list[dict[str, Any]]:
    directory = _pending_directory(target)
    if not _path_exists(directory):
        return []
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(
            f"pending release reservation path must be a real directory: {directory}"
        )
    records: list[dict[str, Any]] = []
    for record_path in sorted(directory.glob("*.json")):
        try:
            require_regular_file_or_absent(
                record_path,
                "pending release reservation",
            )
        except OSError as error:
            raise ValueError(str(error)) from error
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(
                f"pending release reservation is unreadable: {record_path}"
            ) from error
        _validate_pending_record(record, record_path)
        if record_path.stem != record["reservationId"]:
            raise ValueError(
                "pending release reservation filename does not match its ID: "
                f"{record_path.name} != {record['reservationId']}"
            )
        records.append(dict(record))
    records.sort(
        key=lambda record: (
            int(record["version"]),
            record["createdAt"],
            record["reservationId"],
        )
    )
    return records


def _active_reservation_records(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        dict(record)
        for record in records
        if record["status"] in _ACTIVE_RESERVATION_STATUSES
    ]


def _load_pending_records_unlocked(target: Path) -> list[dict[str, Any]]:
    return _active_reservation_records(
        _load_reservation_records_unlocked(target)
    )


def _validate_pending_record(record: Any, path: Path) -> None:
    if not isinstance(record, dict) or any(
        field not in record for field in _RESERVATION_STATE_FIELDS
    ):
        raise ValueError(
            f"pending release reservation {path} requires fields "
            f"{_RESERVATION_STATE_FIELDS}"
        )
    if record["schemaVersion"] != _PENDING_SCHEMA_VERSION:
        raise ValueError(
            f"pending release reservation {path} has unsupported schemaVersion"
        )
    if record["status"] not in _RESERVATION_STATUSES:
        raise ValueError(
            f"pending release reservation {path} has invalid status"
        )
    for field in ("reservationId", "refId", "contentKey", "createdAt"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise ValueError(
                f"pending release reservation {field!r} must be a non-empty string"
            )
    if Path(record["reservationId"]).name != record["reservationId"]:
        raise ValueError(
            "pending release reservation ID must be a filename component"
        )
    if not isinstance(record["version"], int) or isinstance(
        record["version"], bool
    ):
        raise ValueError("pending release reservation version must be an integer")
    if not isinstance(record["reused"], bool):
        raise ValueError("pending release reservation reused must be a boolean")
    if record["status"] in {"finalized", "committed"}:
        entries = record.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError(
                f"{record['status']} release reservation must contain "
                "release entries"
            )
        _validate_pending_entries(record, entries)
    elif "entries" in record:
        entries = record["entries"]
        if not isinstance(entries, list):
            raise ValueError("release reservation entries must be a list")
        _validate_pending_entries(record, entries)


def _validate_pending_entries(
    record: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
) -> None:
    if entries:
        validated_entries = _validate_release_entries(entries)
        for entry in validated_entries:
            if entry["version"] != record["version"]:
                raise ValueError(
                    "pending reservation entries version does not match the epoch"
                )
            if entry["refId"] != record["refId"]:
                raise ValueError(
                    "pending reservation entries refId does not match the reservation"
                )
            if entry["contentKey"] != record["contentKey"]:
                raise ValueError(
                    "pending reservation entries contentKey does not match"
                )


def _write_pending_record_unlocked(
    target: Path,
    record: Mapping[str, Any],
) -> None:
    _validate_pending_record(
        record,
        _pending_record_path(target, record["reservationId"]),
    )
    directory = _pending_directory(target)
    created_directory = not _path_exists(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(
            f"pending release reservation path must be a real directory: {directory}"
        )
    if created_directory:
        fsync_directory(directory.parent)
    destination = _pending_record_path(target, record["reservationId"])
    require_regular_file_or_absent(
        destination,
        "pending release reservation",
    )
    payload = (
        json.dumps(dict(record), sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    temporary_handle = tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=f".{record['reservationId']}.",
        suffix=".tmp",
        dir=directory,
        delete=False,
    )
    temporary = Path(temporary_handle.name)
    try:
        with temporary_handle as handle:
            written = handle.write(payload)
            if written != len(payload):
                raise OSError(
                    f"short pending reservation write: wrote {written} of "
                    f"{len(payload)} bytes"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        fsync_directory(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _find_reservation_record(
    records: Sequence[Mapping[str, Any]],
    reservation_id: str,
) -> dict[str, Any] | None:
    for record in records:
        if record["reservationId"] == reservation_id:
            return dict(record)
    return None


def _validate_expected_version(
    record: Mapping[str, Any],
    expected_version: int | None,
) -> None:
    if expected_version is None:
        return
    if not isinstance(expected_version, int) or isinstance(expected_version, bool):
        raise ValueError("expected release reservation epoch must be an integer")
    if record["version"] != expected_version:
        raise ValueError(
            "release reservation epoch mismatch: "
            f"expected {expected_version}, found {record['version']}"
        )


def _validate_pending_matches_reservation(
    record: Mapping[str, Any],
    reservation: ReleaseVersionReservation,
) -> None:
    expected = {
        "reservationId": reservation.reservation_id,
        "refId": reservation.ref_id,
        "contentKey": reservation.content_key,
        "version": reservation.version,
    }
    for field, value in expected.items():
        if record[field] != value:
            raise ValueError(
                f"pending reservation {field!r} does not match the reservation"
            )


def _flush_finalized_records_unlocked(
    target: Path,
    history: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> None:
    """Append finalized epochs in order, stopping at the first active build."""
    eligible: list[dict[str, Any]] = []
    for record in records:
        if record["status"] != "finalized":
            break
        eligible.append(dict(record))
    if not eligible:
        return

    batch: list[dict[str, Any]] = []
    for record in eligible:
        entries = _validate_release_entries(record["entries"])
        if not _entries_committed(
            history + batch,
            entries,
            reservation_id=record["reservationId"],
        ):
            batch.extend(
                {
                    **entry,
                    _RESERVATION_ID_FIELD: record["reservationId"],
                }
                for entry in entries
            )

    if batch:
        _validate_release_history_identity(
            [*history, *batch],
            context="release history finalize",
        )
        _ensure_trailing_newline_unlocked(target)
        append_jsonl_batch_unlocked(target, batch)
    for record in eligible:
        committed = dict(record)
        committed["status"] = "committed"
        committed["committedAt"] = _utc_timestamp()
        _write_pending_record_unlocked(target, committed)


def _entries_committed(
    history: Sequence[Mapping[str, Any]],
    entries: Sequence[Mapping[str, Any]],
    *,
    reservation_id: str,
) -> bool:
    id_committed = all(
        any(
            candidate.get(_RESERVATION_ID_FIELD) == reservation_id
            and _release_identity(candidate) == _release_identity(entry)
            for candidate in history
        )
        for entry in entries
    )
    if id_committed:
        return True
    return all(
        any(
            _release_identity(candidate) == _release_identity(entry)
            for candidate in history
        )
        for entry in entries
    )


def _ensure_trailing_newline_unlocked(target: Path) -> None:
    require_regular_file_or_absent(target, "release history ledger")
    if not _path_exists(target) or target.stat().st_size == 0:
        return
    with target.open("r+b") as handle:
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return
        handle.seek(0, os.SEEK_END)
        handle.write(b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _path_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


__all__ = [
    "ReleaseHistoryConflictError",
    "ReleaseReservationBlockedError",
    "ReleaseVersionReservation",
    "abort_release_version",
    "append_release_history",
    "allocate_version",
    "content_key",
    "load_pending_release_reservations",
    "load_release_history",
    "reserve_release_version",
    "resume_release_version",
]
