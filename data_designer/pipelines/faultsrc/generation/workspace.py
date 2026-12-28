"""Persistent, append-only workspace for agent-native generation."""

from __future__ import annotations

import json
import os
import stat
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import GenerationRequest, canonical_digest

_GENERATION_ROOT = ".faultsrc-generation"
_OWNERSHIP_LOCK = ".workspace-owner.json"


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _preflight_directory(path: Path, workspace: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"workspace directory must not be a symlink: {path}")
    try:
        path.resolve(strict=False).relative_to(workspace.resolve())
    except ValueError as error:
        raise ValueError(f"workspace path escapes its root: {path}") from error
    if path.exists() and not path.is_dir():
        raise ValueError(f"workspace path must be a real directory: {path}")


def _ensure_directory(path: Path, workspace: Path) -> None:
    _preflight_directory(path, workspace)
    path.mkdir(exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"workspace path must be a real directory: {path}")


def _regular_file_state(path: Path) -> str | None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(mode):
        raise ValueError(f"workspace file must not be a symlink: {path}")
    if not stat.S_ISREG(mode):
        raise ValueError(f"workspace file must be regular: {path}")
    return "file"


def _ensure_existing_matches(path: Path, expected: bytes) -> None:
    if _regular_file_state(path) is None:
        return
    if path.read_bytes() != expected:
        raise ValueError(f"workspace file conflicts with existing state: {path}")


def _ownership_record(
    request: GenerationRequest,
    request_digest: str,
    ruleset_digest: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "request_id": request.request_id,
        "request_digest": request_digest,
        "ruleset_digest": ruleset_digest,
        "created_at": _utc_now(),
    }


def _claim_workspace(
    workspace: Path,
    request: GenerationRequest,
    request_digest: str,
    ruleset_digest: str,
) -> None:
    ownership_path = workspace / _OWNERSHIP_LOCK
    expected = _ownership_record(
        request, request_digest, ruleset_digest
    )
    payload = _json_bytes(expected)
    try:
        descriptor = os.open(
            ownership_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        if _regular_file_state(ownership_path) is None:
            raise ValueError(
                "workspace ownership changed during initialization"
            )
        try:
            existing = json.loads(ownership_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"workspace ownership record is invalid: {ownership_path}"
            ) from error
        if (
            not isinstance(existing, Mapping)
            or set(existing) != set(expected)
            or not isinstance(existing.get("created_at"), str)
            or not existing["created_at"].strip()
        ):
            raise ValueError(
                f"workspace ownership record is invalid: {ownership_path}"
            )
        existing_identity = {
            key: value
            for (key, value) in existing.items()
            if key != 'created_at'
        }
        expected_identity = {
            key: value
            for (key, value) in expected.items()
            if key != 'created_at'
        }
        if existing_identity != expected_identity:
            raise ValueError(
                "workspace ownership conflict for request "
                f"{request.request_id!r}"
            )
        return

    try:
        with os.fdopen(descriptor, "wb") as handle:
            written = handle.write(payload)
            if written != len(payload):
                raise OSError(
                    f"short workspace ownership write: {written} of "
                    f"{len(payload)} bytes"
                )
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        ownership_path.unlink(missing_ok=True)
        raise


def _atomic_write(path: Path, payload: bytes, workspace: Path) -> None:
    try:
        path.resolve(strict=False).relative_to(workspace.resolve())
    except ValueError as error:
        raise ValueError(f"workspace file escapes its root: {path}") from error
    if _regular_file_state(path) is not None:
        _ensure_existing_matches(path, payload)
        return

    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def create_workspace(
    root: Path,
    request: GenerationRequest,
    ruleset: Mapping[str, Any],
    ruleset_digest: str,
) -> Path:
    """Create or recover a generation workspace without writing outside it."""
    if not isinstance(request, GenerationRequest):
        raise ValueError("request must be a GenerationRequest")
    if not isinstance(ruleset, Mapping):
        raise ValueError("ruleset must be an object")
    request = GenerationRequest.from_mapping(request.to_mapping())

    actual_digest = canonical_digest(ruleset)
    if ruleset_digest != actual_digest:
        raise ValueError("ruleset digest does not match the supplied content")
    request.validate_against_ruleset(ruleset)

    root = Path(root).expanduser()
    generation_root = root / _GENERATION_ROOT
    if generation_root.is_symlink():
        raise ValueError(
            f"generation root must not be a symlink: {generation_root}"
        )
    root.mkdir(parents=True, exist_ok=True)
    generation_root.mkdir(exist_ok=True)
    if generation_root.is_symlink() or not generation_root.is_dir():
        raise ValueError(
            f"generation root must be a real directory: {generation_root}"
        )

    workspace = generation_root / request.request_id
    if workspace.is_symlink():
        raise ValueError(f"workspace must not be a symlink: {workspace}")
    workspace.mkdir(exist_ok=True)
    workspace = workspace.resolve()
    try:
        workspace.relative_to(generation_root.resolve())
    except ValueError as error:
        raise ValueError(f"workspace escapes generation root: {workspace}") from error
    if not workspace.is_dir():
        raise ValueError(f"workspace must be a real directory: {workspace}")

    request_payload = _json_bytes(request.to_mapping())
    lock_payload = _json_bytes(
        {
            "schema_version": 1,
            "ruleset": {
                "id": request.ruleset["id"],
                "version": request.ruleset["version"],
            },
            "digest": ruleset_digest,
        }
    )
    request_path = workspace / "request.json"
    lock_path = workspace / "ruleset.lock.json"
    candidates_path = workspace / "candidates.jsonl"
    request_digest = canonical_digest(request.to_mapping())
    directory_paths = tuple(
        workspace / relative
        for relative in ("drafts", "validation", "bundle", "bundle/packs")
    )

    for directory_path in directory_paths:
        _preflight_directory(directory_path, workspace)
    _ensure_existing_matches(request_path, request_payload)
    _ensure_existing_matches(lock_path, lock_payload)
    _ = _regular_file_state(candidates_path)

    _claim_workspace(
        workspace,
        request,
        request_digest,
        ruleset_digest,
    )
    _ensure_existing_matches(request_path, request_payload)
    _ensure_existing_matches(lock_path, lock_payload)
    _ = _regular_file_state(candidates_path)

    for directory_path in directory_paths:
        _ensure_directory(directory_path, workspace)
    _atomic_write(request_path, request_payload, workspace)
    _atomic_write(lock_path, lock_payload, workspace)
    if _regular_file_state(candidates_path) is None:
        try:
            with candidates_path.open("xb"):
                pass
        except FileExistsError:
            _regular_file_state(candidates_path)
    return workspace


__all__ = ["create_workspace"]
