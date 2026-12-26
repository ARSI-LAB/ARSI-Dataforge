"""Publish one frozen DataForge environment package into a Gym overlay."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from data_designer.pipelines.envsynth import artifacts, gym_contract
from data_designer.pipelines.envsynth.artifacts import release_lock
from data_designer.pipelines.envsynth.package import (
    EnvPackageError,
    MAX_PACKAGE_COMPRESSED_BYTES,
    ZIP_NAME,
    load_env_package,
    read_env_package_zip_bytes,
    zip_sha256,
)
from data_designer.pipelines.envsynth.package_identity import compute_content_digest
from data_designer.pipelines.envsynth.profile_compilers import get_profile_compiler
from data_designer.pipelines.faultsrc.package import (
    FAULTSRC_FINAL_RESPONSE_CONTRACT,
    FAULTSRC_FINAL_RESPONSE_RULE,
    FAULTSRC_RESULT_CONTRACT,
    TASK_METADATA_FINGERPRINT_SCOPE,
    TASK_METADATA_SCHEMA_VERSION,
)
from data_designer.pipelines.faultsrc.quality import QUALITY_REPORT_SCHEMA_VERSION
from data_designer.pipelines.faultsrc.readiness import (
    GATE_DATA_BASIS,
    FaultsrcReadinessError,
    evaluate_publication_readiness,
    validate_readiness_record,
)
from data_designer.pipelines.envsynth.serialization import (
    json_bytes as _json_bytes,
    yaml_bytes as _yaml_bytes,
)


class GymPublishError(RuntimeError):
    """The release is invalid or cannot be published into Gym."""


ORACLE_SIDECAR_NAMES = ("oracle.jsonl", "oracle.pin.json")
ORACLE_PATH = ORACLE_SIDECAR_NAMES[0]
ORACLE_PIN_PATH = ORACLE_SIDECAR_NAMES[1]
TASK_METADATA_PATH = gym_contract.TASK_METADATA_PATH
TASK_METADATA_ROOT_KEYS = gym_contract.TASK_METADATA_ROOT_KEYS
PUBLIC_ZIP_BASE_MEMBERS = gym_contract.PUBLIC_PACKAGE_BASE_MEMBERS
PUBLIC_ZIP_MEMBERS = gym_contract.PUBLIC_PACKAGE_MEMBERS
FAULTSRC_PUBLIC_ZIP_MEMBERS = gym_contract.FAULTSRC_PUBLIC_PACKAGE_MEMBERS
FAULTSRC_RELEASE_GRADES = frozenset({"dataset-preview", "preview-candidate"})
FAULTSRC_QUALITY_LEVELS = ("G1", "G2", "G3")
FAULTSRC_G1_GATES = (
    "SourcePin",
    "Schema/Completeness",
    "Provenance/License",
    "Determinism",
    "Leakage",
)
FORBIDDEN_PACKAGE_BYTES = gym_contract.FORBIDDEN_PACKAGE_BYTES
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")
_COMPILE_RESULT_FILE = "compile-result.json"
_PUBLISH_TRANSACTION_SCHEMA = "env-gym-publish-transaction-v1"


def _overlay_relative_path(path: Path, overlay_root: Path) -> str:
    return "overlay/{}".format(
        str(path.relative_to(overlay_root)).replace(os.sep, "/")
    )


def _snapshot_file_bytes(root: Path) -> Dict[str, bytes]:
    return {
        str(path.relative_to(root)).replace(os.sep, "/"): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _remove_path(path: Path, label: str) -> None:
    try:
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
    except OSError as error:
        raise GymPublishError("failed to remove {}: {}".format(label, path)) from error


def _publish_transaction_marker(overlay_root: Path) -> Path:
    return overlay_root.parent / ".{}.publish-transaction.json".format(
        overlay_root.name
    )


def _publish_state_paths(overlay_root: Path, state: str) -> List[Path]:
    prefix = ".{}.publish-{}-".format(overlay_root.name, state)
    return sorted(
        path
        for path in overlay_root.parent.iterdir()
        if path.name.startswith(prefix)
    )


def _write_publish_transaction_marker(
    overlay_root: Path, payload: Dict[str, Any]
) -> None:
    marker = _publish_transaction_marker(overlay_root)
    temp_path = marker.with_name(marker.name + ".tmp")
    temp_path.write_bytes(_json_bytes(payload))
    os.replace(str(temp_path), str(marker))


def _set_publish_transaction_phase(
    overlay_root: Path, payload: Dict[str, Any], phase: str
) -> Dict[str, Any]:
    updated = dict(payload)
    updated["phase"] = phase
    _write_publish_transaction_marker(overlay_root, updated)
    return updated


def _read_publish_transaction(
    overlay_root: Path,
) -> Optional[tuple[Dict[str, Any], Optional[Path], Optional[Path]]]:
    marker = _publish_transaction_marker(overlay_root)
    if not marker.exists():
        return None
    if marker.is_symlink() or not marker.is_file():
        raise GymPublishError(
            "publish transaction marker is not a regular file: {}".format(marker)
        )
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GymPublishError(
            "publish transaction marker is unreadable: {}".format(marker)
        ) from error
    required = {"schemaVersion", "phase", "target", "staging", "backup"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise GymPublishError(
            "publish transaction marker must contain exactly {} fields".format(
                ", ".join(sorted(required))
            )
        )
    if payload.get("schemaVersion") != _PUBLISH_TRANSACTION_SCHEMA:
        raise GymPublishError("publish transaction schemaVersion is unsupported")

    target = Path(str(payload.get("target") or "")).expanduser()
    if not target.is_absolute() or target.resolve(strict=False) != overlay_root:
        raise GymPublishError("publish transaction target does not match overlay")

    def sibling_path(value: Any, prefix: str, label: str) -> Optional[Path]:
        if value is None:
            return None
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            raise GymPublishError(
                "publish transaction {} must be absolute".format(label)
            )
        resolved = path.resolve(strict=False)
        if (
            resolved.parent != overlay_root.parent
            or not resolved.name.startswith(prefix)
        ):
            raise GymPublishError(
                "publish transaction {} is outside the overlay sibling state".format(
                    label
                )
            )
        return resolved

    staging = sibling_path(
        payload.get("staging"),
        ".{}.publish-stage-".format(overlay_root.name),
        "staging path",
    )
    backup = sibling_path(
        payload.get("backup"),
        ".{}.publish-backup-".format(overlay_root.name),
        "backup path",
    )
    if staging is None:
        raise GymPublishError("publish transaction staging path is required")
    return payload, staging, backup


def _recover_publish_transaction(overlay_root: Path) -> None:
    stages = _publish_state_paths(overlay_root, "stage")
    backups = _publish_state_paths(overlay_root, "backup")
    transaction = _read_publish_transaction(overlay_root)
    marker = _publish_transaction_marker(overlay_root)
    if transaction is None:
        if backups:
            raise GymPublishError(
                "ambiguous interrupted publish: backup state has no transaction marker"
            )
        for stage in stages:
            _remove_path(stage, "abandoned publish stage")
        return

    payload, staging, backup = transaction
    if len(stages) > 1 or len(backups) > 1:
        raise GymPublishError(
            "ambiguous interrupted publish: multiple staging or backup directories"
        )
    if stages and stages[0] != staging:
        raise GymPublishError(
            "ambiguous interrupted publish: unrecorded staging directory exists"
        )
    if backups and backups[0] != backup:
        raise GymPublishError(
            "ambiguous interrupted publish: unrecorded backup directory exists"
        )

    phase = payload.get("phase")
    target_exists = overlay_root.exists()
    staging_exists = staging.exists()
    backup_exists = backup is not None and backup.exists()

    def remove_marker() -> None:
        if marker.exists():
            _remove_path(marker, "publish transaction marker")

    def restore_backup() -> None:
        if backup is None or not backup_exists:
            raise GymPublishError(
                "ambiguous interrupted publish: backup is missing"
            )
        if overlay_root.exists():
            raise GymPublishError(
                "ambiguous interrupted publish: target and backup both exist"
            )
        try:
            os.replace(str(backup), str(overlay_root))
        except OSError as error:
            raise GymPublishError(
                "failed to restore interrupted overlay backup: {}".format(backup)
            ) from error
        if staging_exists:
            _remove_path(staging, "abandoned publish stage")
        remove_marker()

    if phase == "prepared":
        if backup_exists:
            raise GymPublishError(
                "ambiguous interrupted publish: prepared transaction has a backup"
            )
        if not target_exists:
            raise GymPublishError(
                "ambiguous interrupted publish: target is missing before backup"
            )
        if staging_exists:
            _remove_path(staging, "abandoned publish stage")
        remove_marker()
        return

    if phase == "backing_up":
        if target_exists and backup_exists:
            raise GymPublishError(
                "ambiguous interrupted publish: target and backup both exist"
            )
        if backup_exists:
            restore_backup()
            return
        if target_exists:
            if staging_exists:
                _remove_path(staging, "abandoned publish stage")
            remove_marker()
            return
        raise GymPublishError(
            "ambiguous interrupted publish: target and backup are both missing"
        )

    if phase in {"backed_up", "installing"}:
        if target_exists:
            if backup_exists and staging_exists:
                raise GymPublishError(
                    "ambiguous interrupted publish: target, backup, and staging all exist"
                )
            if staging_exists:
                raise GymPublishError(
                    "ambiguous interrupted publish: installed target has staging"
                )
            if backup_exists:
                _remove_path(backup, "publish backup")
            remove_marker()
            return
        restore_backup()
        return

    if phase == "installed":
        if not target_exists or staging_exists:
            raise GymPublishError(
                "ambiguous interrupted publish: installed transaction is incomplete"
            )
        if backup_exists:
            _remove_path(backup, "publish backup")
        remove_marker()
        return

    raise GymPublishError(
        "ambiguous interrupted publish: unsupported phase {!r}".format(phase)
    )


def _promote_staged_overlay(
    *, overlay_root: Path, staged_overlay: Path
) -> None:
    backup = overlay_root.parent / ".{}.publish-backup-{}".format(
        overlay_root.name, uuid.uuid4().hex
    )
    payload = {
        "schemaVersion": _PUBLISH_TRANSACTION_SCHEMA,
        "phase": "prepared",
        "target": str(overlay_root),
        "staging": str(staged_overlay),
        "backup": str(backup),
    }
    _write_publish_transaction_marker(overlay_root, payload)
    installed = False
    try:
        payload = _set_publish_transaction_phase(
            overlay_root, payload, "backing_up"
        )
        os.replace(str(overlay_root), str(backup))
        payload = _set_publish_transaction_phase(
            overlay_root, payload, "backed_up"
        )
        payload = _set_publish_transaction_phase(
            overlay_root, payload, "installing"
        )
        os.replace(str(staged_overlay), str(overlay_root))
        installed = True
        payload = _set_publish_transaction_phase(
            overlay_root, payload, "installed"
        )
    except Exception as error:
        try:
            _recover_publish_transaction(overlay_root)
        except Exception as recovery_error:
            raise GymPublishError(
                "overlay promotion failed and recovery was incomplete: {}; {}".format(
                    error, recovery_error
                )
            ) from recovery_error
        if installed and overlay_root.is_dir():
            return
        raise GymPublishError("overlay promotion failed") from error

    if backup.exists():
        _remove_path(backup, "publish backup")
    marker = _publish_transaction_marker(overlay_root)
    if marker.exists():
        _remove_path(marker, "publish transaction marker")


def _safe_name(name: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-").lower()
    if not sanitized:
        raise GymPublishError("name {!r} is empty after sanitization".format(name))
    return sanitized


def _write_replace(
    path: Path, data: bytes, written: List[str], overlay_root: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == data:
        written.append(_overlay_relative_path(path, overlay_root))
        return
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_bytes(data)
    os.replace(str(temp_path), str(path))
    written.append(_overlay_relative_path(path, overlay_root))


def _has_faultsrc_contract_claim(
    manifest: Dict[str, Any], package_files: Dict[str, bytes]
) -> bool:
    """Return whether a package claims the registered faultsrc contract."""
    return gym_contract.is_faultsrc_package(manifest, package_files)


def _validate_faultsrc_contract_shape(
    manifest: Optional[Dict[str, Any]],
) -> bool:
    """Validate a faultsrc claim without interpreting sidecar content."""
    try:
        return gym_contract.validate_faultsrc_contract_shape(manifest)
    except gym_contract.GymContractError as error:
        raise GymPublishError(
            str(error)
        ) from error


def _validate_tasks_sha256(
    manifest: Dict[str, Any], package_files: Dict[str, bytes]
) -> None:
    """Require faultsrc manifests to pin the exact tasks.jsonl bytes."""
    try:
        gym_contract.validate_tasks_sha256(manifest, package_files)
    except gym_contract.GymContractError as error:
        raise GymPublishError(str(error)) from error


def _validate_faultsrc_oracle_sidecars(
    *,
    release_root: Path,
    manifest: Dict[str, Any],
    package_files: Dict[str, bytes],
    release_meta: Dict[str, Any],
) -> Dict[str, bytes]:
    """Validate and load the two required faultsrc oracle sidecars."""
    if manifest.get("result_contract") != FAULTSRC_RESULT_CONTRACT:
        return {}

    root = release_root.resolve()
    paths = {
        ORACLE_PATH: root / ORACLE_PATH,
        ORACLE_PIN_PATH: root / ORACLE_PIN_PATH,
    }
    missing = [
        name
        for name, path in paths.items()
        if not path.exists() and not path.is_symlink()
    ]
    if missing:
        raise GymPublishError(
            "faultsrc oracle sidecars must be published together; missing: {}".format(
                ", ".join(missing)
            )
        )

    sidecars: Dict[str, bytes] = {}
    for name, path in paths.items():
        if path.is_symlink():
            raise GymPublishError(
                "faultsrc {} must not be a symbolic link".format(name)
            )
        if not path.is_file():
            raise GymPublishError(
                "faultsrc {} must be a regular file".format(name)
            )
        resolved = path.resolve(strict=True)
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise GymPublishError(
                "faultsrc {} must be contained in the release root".format(name)
            ) from error
        data = resolved.read_bytes()
        if not data:
            raise GymPublishError(
                "faultsrc {} must be non-empty".format(name)
            )
        sidecars[name] = data

    try:
        pin = json.loads(sidecars[ORACLE_PIN_PATH].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise GymPublishError(
            "oracle.pin.json must be valid UTF-8 JSON: {}".format(error)
        ) from error
    if not isinstance(pin, dict) or set(pin) != {
        "tasks_sha256",
        "oracle_sha256",
    }:
        raise GymPublishError(
            "oracle.pin.json must contain exactly tasks_sha256 and oracle_sha256"
        )
    for key in ("tasks_sha256", "oracle_sha256"):
        value = pin.get(key)
        if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
            raise GymPublishError(
                "oracle.pin.json {} must be a 64-character SHA-256 digest".format(
                    key
                )
            )

    oracle_sha256 = hashlib.sha256(sidecars[ORACLE_PATH]).hexdigest()
    if pin["oracle_sha256"].lower() != oracle_sha256:
        raise GymPublishError(
            "oracle.pin.json oracle_sha256 does not match oracle.jsonl"
        )

    tasks_bytes = package_files.get("tasks.jsonl")
    if not isinstance(tasks_bytes, bytes):
        raise GymPublishError("faultsrc package is missing tasks.jsonl")
    tasks_sha256 = hashlib.sha256(tasks_bytes).hexdigest()
    if pin["tasks_sha256"].lower() != tasks_sha256:
        raise GymPublishError(
            "oracle.pin.json tasks_sha256 does not match tasks.jsonl"
        )
    if manifest.get("tasks_sha256") != tasks_sha256:
        raise GymPublishError(
            "oracle.pin.json tasks_sha256 does not match manifest.tasks_sha256"
        )

    metadata_oracle_sha256 = release_meta.get("oracle_sha256")
    if (
        not isinstance(metadata_oracle_sha256, str)
        or _SHA256_PATTERN.fullmatch(metadata_oracle_sha256) is None
        or metadata_oracle_sha256.lower() != oracle_sha256
    ):
        raise GymPublishError(
            "env_release.json oracle_sha256 does not match oracle.jsonl"
        )
    for key, expected in (
        ("oracle_path", ORACLE_PATH),
        ("oracle_pin_path", ORACLE_PIN_PATH),
    ):
        if release_meta.get(key) != expected:
            raise GymPublishError(
                "env_release.json {} must bind to {}".format(key, expected)
            )
    return sidecars


def _validate_faultsrc_publish_assets(
    *,
    manifest: Dict[str, Any],
    benchmark: str,
    assets: Dict[str, str],
    task_metadata_bytes: Optional[bytes],
) -> None:
    """Validate the published task-metadata sidecar contract before writes."""
    if manifest.get("result_contract") != FAULTSRC_RESULT_CONTRACT:
        return
    if not isinstance(task_metadata_bytes, bytes) or not task_metadata_bytes:
        raise GymPublishError("faultsrc package task metadata is missing")

    expected_path = "benchmarks/{}/{}".format(benchmark, TASK_METADATA_PATH)
    metadata_path = assets.get("taskMetadata")
    if (
        not isinstance(metadata_path, str)
        or not metadata_path
        or "\x00" in metadata_path
        or "\\" in metadata_path
        or metadata_path.startswith("/")
        or (len(metadata_path) >= 2 and metadata_path[1] == ":")
        or any(part in ("", ".", "..") for part in metadata_path.split("/"))
        or metadata_path != expected_path
    ):
        raise GymPublishError(
            "faultsrc package task metadata path is missing or outside the "
            "benchmark asset root"
        )

    expected_sha256 = hashlib.sha256(task_metadata_bytes).hexdigest()
    metadata_sha256 = assets.get("taskMetadataSha256")
    if (
        not isinstance(metadata_sha256, str)
        or _SHA256_PATTERN.fullmatch(metadata_sha256) is None
        or metadata_sha256.lower() != expected_sha256
    ):
        raise GymPublishError(
            "faultsrc package task metadata SHA-256 is missing or does not "
            "match the package sidecar"
        )


def validate_public_zip(data: bytes, *, enforce_whitelist: bool = True) -> None:
    """Fail closed unless the zip is the public, surface-neutral package."""
    try:
        package_files = read_env_package_zip_bytes(
            data,
            max_compressed_bytes=MAX_PACKAGE_COMPRESSED_BYTES,
        )
    except EnvPackageError as error:
        raise GymPublishError(str(error)) from error
    try:
        gym_contract.validate_public_package(
            package_files,
            enforce_whitelist=enforce_whitelist,
        )
    except gym_contract.GymContractError as error:
        raise GymPublishError(str(error)) from error


def validate_task_metadata(
    *,
    package_files: Dict[str, bytes],
    manifest: Dict[str, Any],
    package_tasks: List[Dict[str, Any]],
) -> tuple[bytes, Dict[str, str]]:
    """Validate the trusted task-family sidecar against one frozen package."""
    try:
        return gym_contract.validate_task_metadata(
            package_files=package_files,
            manifest=manifest,
            package_tasks=package_tasks,
        )
    except gym_contract.GymContractError as error:
        raise GymPublishError(str(error)) from error


def _load_compile_result_from_store(payload: Dict[str, Any]) -> Dict[str, Any]:
    store_path = payload.get("storePath")
    if not isinstance(store_path, str) or not store_path:
        raise GymPublishError("payload.storePath must be a non-empty string")
    store_file = Path(store_path)
    if not store_file.is_absolute():
        raise GymPublishError("payload.storePath must be absolute")
    ref_id = payload.get("refId")
    if not isinstance(ref_id, str) or not ref_id:
        raise GymPublishError("payload.refId must be a non-empty string")
    if payload.get("version") is not None:
        raise GymPublishError(
            "payload.version is an unsupported version selector; external "
            "consumers resolve the latest published artifact only"
        )

    from data_designer.storage.catalog import ArtifactCatalog

    store = ArtifactCatalog(str(store_file))
    try:
        release_artifact = store.get_artifact("env_release", ref_id, None)
        if release_artifact is None:
            raise GymPublishError(
                "artifact store has no latest env_release/{}".format(ref_id)
            )
        release_payload = release_artifact["payload"]
        if release_payload.get("fingerprint") != release_artifact["fingerprint"]:
            raise GymPublishError("env_release fingerprint does not match payload")
        taskset_ref = release_payload.get("taskset")
        if not isinstance(taskset_ref, dict):
            raise GymPublishError("env_release.payload.taskset is missing")
        taskset_artifact = store.get_artifact(
            "taskset", str(taskset_ref.get("refId")), int(taskset_ref.get("version"))
        )
        if taskset_artifact is None:
            raise GymPublishError("artifact store has no matching taskset")
        if taskset_artifact["fingerprint"] != taskset_ref.get("fingerprint"):
            raise GymPublishError("taskset fingerprint does not match env_release")
        release_info = {
            "refId": release_payload["refId"],
            "version": int(release_payload["version"]),
            "fingerprint": release_payload["fingerprint"],
            "assetDir": release_payload["assetDir"],
            "assetSha256": release_payload["assetSha256"],
        }
        for key in ("oracle_sha256", "oracle_path", "oracle_pin_path"):
            if key in release_payload:
                release_info[key] = release_payload[key]
        return {
            "schemaVersion": artifacts.COMPILE_RESULT_SCHEMA,
            "envRelease": release_info,
            "taskset": {
                "refId": taskset_ref["refId"],
                "version": int(taskset_ref["version"]),
                "fingerprint": taskset_ref["fingerprint"],
                "itemCount": int(taskset_ref["itemCount"]),
            },
            "buildReport": release_payload.get("buildReport") or {},
        }
    finally:
        store.close()


def load_compile_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Load the compile result from ``storePath`` or ``compileResultPath``."""
    allowed = {"storePath", "compileResultPath", "refId", "version", "name"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise GymPublishError("payload contains unknown fields: {}".format(unknown))
    if payload.get("version") is not None:
        raise GymPublishError(
            "payload.version is an unsupported version selector; external "
            "consumers resolve the latest published artifact only"
        )
    has_store = payload.get("storePath") is not None
    has_file = payload.get("compileResultPath") is not None
    if has_store and has_file:
        raise GymPublishError("storePath and compileResultPath are mutually exclusive")
    if has_store:
        return _load_compile_result_from_store(payload)
    path = payload.get("compileResultPath")
    if not isinstance(path, str) or not path:
        raise GymPublishError("payload needs storePath or compileResultPath")
    if not Path(path).is_absolute():
        raise GymPublishError("payload.compileResultPath must be absolute")
    try:
        return artifacts.load_compile_result(path)
    except ValueError as error:
        raise GymPublishError(str(error)) from error


def _load_verified_release(
    release: Dict[str, Any],
    *,
    metadata_root: Optional[Path] = None,
) -> tuple[
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Path,
    bytes,
    List[Dict[str, Any]],
    Optional[bytes],
    Optional[Dict[str, Any]],
    Dict[str, bytes],
]:
    if not isinstance(release, dict):
        raise GymPublishError("compile result envRelease must be an object")
    for key in ("refId", "fingerprint", "assetDir", "assetSha256"):
        value = release.get(key)
        if not isinstance(value, str) or not value:
            raise GymPublishError(
                "compile result envRelease.{} must be a non-empty string".format(key)
            )
    try:
        version = int(release.get("version"))
    except (TypeError, ValueError) as error:
        raise GymPublishError(
            "compile result envRelease.version must be an integer"
        ) from error
    if version < 1:
        raise GymPublishError("compile result envRelease.version must be >= 1")

    raw_asset_dir = Path(release["assetDir"])
    if not raw_asset_dir.is_absolute():
        raise GymPublishError("compile result envRelease.assetDir must be absolute")
    asset_dir = raw_asset_dir.resolve()
    if not asset_dir.is_dir():
        raise GymPublishError("env release assetDir does not exist: {}".format(asset_dir))
    release_root = asset_dir.parent
    if asset_dir != (release_root / "package").resolve():
        raise GymPublishError("env release assetDir must be release/package")

    metadata_root = metadata_root or release_root
    try:
        release_record, taskset_payload = artifacts.load_release_metadata(metadata_root)
    except artifacts.ArtifactConflictError as error:
        raise GymPublishError(
            "env release metadata is incomplete: {}".format(error)
        ) from error
    if release_record.get("schemaVersion") != artifacts.ENV_RELEASE_SCHEMA:
        raise GymPublishError(
            "env_release.json schemaVersion must be {}".format(
                artifacts.ENV_RELEASE_SCHEMA
            )
        )
    for key in ("refId", "version", "fingerprint", "assetSha256"):
        if release_record.get(key) != release.get(key):
            raise GymPublishError(
                "env_release.json.{} does not match compile result".format(key)
            )
    if not isinstance(release_record.get("buildFingerprint"), str) or not release_record[
        "buildFingerprint"
    ]:
        raise GymPublishError("env_release.json.buildFingerprint must be non-empty")

    try:
        manifest, package_files = load_env_package(str(asset_dir))
    except EnvPackageError as error:
        raise GymPublishError("package validation failed: {}".format(error)) from error
    if _has_faultsrc_contract_claim(manifest, package_files):
        if not _validate_faultsrc_contract_shape(manifest):
            raise GymPublishError(
                "faultsrc package with a task metadata sidecar must declare "
                "result_contract {!r}".format(FAULTSRC_RESULT_CONTRACT)
            )
        try:
            manifest, package_files = load_env_package(
                str(asset_dir),
                expected_profile="neutral",
                expected_result_contract=FAULTSRC_RESULT_CONTRACT,
            )
        except EnvPackageError as error:
            raise GymPublishError(
                "faultsrc package contract validation failed: {}".format(error)
            ) from error
    _validate_tasks_sha256(manifest, package_files)
    if manifest.get("fingerprint") != release["fingerprint"]:
        raise GymPublishError("package manifest fingerprint does not match release")
    if manifest.get("ref_id") != release["refId"]:
        raise GymPublishError("package manifest ref_id does not match release")
    if release_record.get("manifest") != manifest:
        raise GymPublishError("env_release.json.manifest does not match package")
    is_public_faultsrc = _binding_surface_for(manifest) == "native"
    oracle_sidecars: Dict[str, bytes] = {}
    if is_public_faultsrc:
        for key in ("oracle_sha256", "oracle_path", "oracle_pin_path"):
            if release.get(key) != release_record.get(key):
                raise GymPublishError(
                    "env_release.json.{} does not match compile result".format(key)
                )
        oracle_sidecars = _validate_faultsrc_oracle_sidecars(
            release_root=release_root,
            manifest=manifest,
            package_files=package_files,
            release_meta=release_record,
        )

    try:
        actual_zip_sha = zip_sha256(str(asset_dir))
    except EnvPackageError as error:
        raise GymPublishError("zip rebuild failed: {}".format(error)) from error
    if actual_zip_sha != release["assetSha256"]:
        raise GymPublishError(
            "package zip SHA-256 does not match assetSha256: {}".format(actual_zip_sha)
        )
    zip_path = release_root / ZIP_NAME
    if not zip_path.is_file():
        raise GymPublishError("release is missing {}: {}".format(ZIP_NAME, zip_path))
    try:
        with zip_path.open("rb") as source:
            package_bytes = source.read(MAX_PACKAGE_COMPRESSED_BYTES + 1)
    except OSError as error:
        raise GymPublishError("release zip is unreadable") from error
    if len(package_bytes) > MAX_PACKAGE_COMPRESSED_BYTES:
        raise GymPublishError(
            "release zip compressed size exceeds limit {}".format(
                MAX_PACKAGE_COMPRESSED_BYTES
            )
        )
    if hashlib.sha256(package_bytes).hexdigest() != release["assetSha256"]:
        raise GymPublishError("release zip SHA-256 does not match assetSha256")
    try:
        package_tasks = [
            json.loads(line)
            for line in package_files["tasks.jsonl"].decode("utf-8").splitlines()
            if line.strip()
        ]
    except (KeyError, ValueError) as error:
        raise GymPublishError("package tasks.jsonl is unreadable: {}".format(error)) from error
    task_metadata_bytes: Optional[bytes] = None
    quality: Optional[Dict[str, Any]] = None
    if is_public_faultsrc:
        try:
            _ = validate_task_metadata(
                package_files=package_files,
                manifest=manifest,
                package_tasks=package_tasks,
            )
            task_metadata_bytes, _families = _
        except GymPublishError as error:
            raise GymPublishError(
                "faultsrc task metadata sidecar validation failed: "
                f"{error}"
            ) from error
        package_metadata_bytes = package_files.get(TASK_METADATA_PATH)
        if (
            not isinstance(task_metadata_bytes, bytes)
            or not task_metadata_bytes
            or task_metadata_bytes != package_metadata_bytes
        ):
            raise GymPublishError(
                "faultsrc package task metadata does not match the package"
            )
        quality = _load_verified_quality(
            release_root,
            release_record,
            release,
            manifest=manifest,
            package_files=package_files,
        )
    return (
        release_record,
        taskset_payload,
        manifest,
        zip_path,
        package_bytes,
        package_tasks,
        task_metadata_bytes,
        quality,
        oracle_sidecars,
    )


def _validate_quality_gate_record(gate: Any, index: int) -> None:
    if not isinstance(gate, dict):
        raise GymPublishError(
            "quality_report.json gate {} must be an object".format(index)
        )
    gate_name = gate.get("gate")
    if (
        not isinstance(gate_name, str)
        or not gate_name
        or gate_name not in GATE_DATA_BASIS
    ):
        raise GymPublishError(
            "quality_report.json gate {} must name a supported gate".format(
                index
            )
        )
    if gate.get("data_basis") != GATE_DATA_BASIS[gate_name]:
        raise GymPublishError(
            "quality_report.json gate {!r} has invalid data_basis".format(
                gate_name
            )
        )
    for field in (
        "input_total",
        "not_applicable",
        "applicable_total",
        "passed",
        "failed",
        "skipped_or_unexecuted",
    ):
        value = gate.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise GymPublishError(
                "quality_report.json gate {!r} has invalid {}".format(
                    gate_name, field
                )
            )
    applicable = (
        gate["passed"]
        + gate["failed"]
        + gate["skipped_or_unexecuted"]
    )
    if gate["applicable_total"] != applicable:
        raise GymPublishError(
            "quality_report.json gate {!r} applicable_total is inconsistent".format(
                gate_name
            )
        )
    if gate["input_total"] != applicable + gate["not_applicable"]:
        raise GymPublishError(
            "quality_report.json gate {!r} input_total is inconsistent".format(
                gate_name
            )
        )
    expected_rate = (gate["passed"] / applicable) if applicable else None
    if gate.get("pass_rate") != expected_rate:
        raise GymPublishError(
            "quality_report.json gate {!r} pass_rate is inconsistent".format(
                gate_name
            )
        )


def _load_verified_quality(
    release_root: Path,
    release_record: Dict[str, Any],
    release: Dict[str, Any],
    *,
    manifest: Dict[str, Any],
    package_files: Dict[str, bytes],
) -> Dict[str, Any]:
    quality_path = release_root / "quality_report.json"
    raw_release_path = release_root / "release.json"
    try:
        quality_bytes = quality_path.read_bytes()
        raw_release_bytes = raw_release_path.read_bytes()
    except OSError as error:
        raise GymPublishError(
            "release quality_report.json or release.json is missing or unreadable: {}".format(
                error
            )
        ) from error
    try:
        quality = json.loads(quality_bytes.decode("utf-8"))
        raw_release = json.loads(raw_release_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise GymPublishError(
            "release quality_report.json or release.json is not valid JSON: {}".format(
                error
            )
        ) from error
    if not isinstance(quality, dict) or not isinstance(raw_release, dict):
        raise GymPublishError(
            "release quality_report.json and release.json must be JSON objects"
        )
    quality_report_sha256 = raw_release.get("quality_report_sha256")
    if (
        not isinstance(quality_report_sha256, str)
        or len(quality_report_sha256) != 64
        or any(
            character not in "0123456789abcdefABCDEF"
            for character in quality_report_sha256
        )
    ):
        raise GymPublishError(
            "release.json quality_report_sha256 must be a 64-character "
            "SHA-256 digest"
        )
    actual_quality_report_sha256 = hashlib.sha256(quality_bytes).hexdigest()
    if quality_report_sha256.lower() != actual_quality_report_sha256:
        raise GymPublishError(
            "release.json quality_report_sha256 does not match "
            "quality_report.json bytes"
        )
    if quality.get("schemaVersion") != QUALITY_REPORT_SCHEMA_VERSION:
        raise GymPublishError(
            "quality_report.json schemaVersion must be {}".format(
                QUALITY_REPORT_SCHEMA_VERSION
            )
        )
    if (
        quality.get("refId") != release["refId"]
        or release_record.get("refId") != quality.get("refId")
    ):
        raise GymPublishError(
            "quality_report.json refId does not match env_release.json and compile result"
        )
    try:
        quality_version = int(quality.get("version"))
    except (TypeError, ValueError) as error:
        raise GymPublishError(
            "quality_report.json version must be an integer"
        ) from error
    if quality_version != int(release["version"]):
        raise GymPublishError(
            "quality_report.json version does not match compile result"
        )

    digests = quality.get("digests")
    if not isinstance(digests, dict):
        raise GymPublishError(
            "quality_report.json digests must include content_digest and asset_sha256"
        )
    actual_content_digest = compute_content_digest(
        str(manifest["ref_id"]),
        str(manifest["profile"]),
        package_files,
    )
    if digests.get("content_digest") != actual_content_digest:
        raise GymPublishError(
            "quality_report.json content_digest does not match package content"
        )
    if digests.get("asset_sha256") != release["assetSha256"]:
        raise GymPublishError(
            "quality_report.json asset_sha256 does not match release"
        )

    release_grade = quality.get("release_grade")
    if release_grade not in FAULTSRC_RELEASE_GRADES:
        raise GymPublishError(
            "quality_report.json release_grade is not a supported value: {!r}".format(
                release_grade
            )
        )
    quality_levels = quality.get("quality_levels")
    if not isinstance(quality_levels, dict):
        raise GymPublishError("quality_report.json quality_levels must be an object")
    unexpected_levels = sorted(set(quality_levels) - set(FAULTSRC_QUALITY_LEVELS))
    missing_levels = sorted(set(FAULTSRC_QUALITY_LEVELS) - set(quality_levels))
    if unexpected_levels or missing_levels:
        raise GymPublishError(
            "quality_report.json quality_levels must contain exactly G1, G2, G3"
        )
    if any(
        quality_levels.get(level) not in {"passed", "conditional", "not_claimed"}
        for level in FAULTSRC_QUALITY_LEVELS
    ):
        raise GymPublishError(
            "quality_report.json quality_levels contains an unsupported value"
        )
    if quality_levels.get("G1") != "passed":
        raise GymPublishError(
            "quality_report.json G1 must be passed before publishing"
        )

    gates = quality.get("gates")
    if not isinstance(gates, list):
        raise GymPublishError(
            "quality_report.json gates must be present to verify G1"
        )
    gates_by_name = {}
    for index, gate in enumerate(gates):
        _validate_quality_gate_record(gate, index)
        gate_name = gate["gate"]
        if gate_name in gates_by_name:
            raise GymPublishError(
                "quality_report.json contains duplicate gate {!r}".format(
                    gate_name
                )
            )
        gates_by_name[gate_name] = gate
    for gate_name in FAULTSRC_G1_GATES:
        gate = gates_by_name.get(gate_name)
        if (
            not isinstance(gate, dict)
            or gate["applicable_total"] < 1
            or gate["failed"] != 0
            or gate["skipped_or_unexecuted"] != 0
            or gate.get("pass_rate") != 1.0
        ):
            raise GymPublishError(
                "quality_report.json G1 gate {!r} did not pass".format(gate_name)
            )
    task_count = sum(
        1
        for line in package_files["tasks.jsonl"].splitlines()
        if line.strip()
    )
    if gates_by_name["Leakage"]["applicable_total"] != task_count:
        raise GymPublishError(
            "quality_report.json Leakage applicable_total does not match tasks"
        )
    release_mode = raw_release.get("release_mode")
    if release_mode not in {"candidate", "final"}:
        raise GymPublishError(
            "release.json release_mode must be 'candidate' or 'final'"
        )
    try:
        recomputed_readiness = evaluate_publication_readiness(
            quality,
            release_mode=release_mode,
        )
    except FaultsrcReadinessError as error:
        raise GymPublishError(
            "quality_report.json publication readiness cannot be recomputed: "
            "{}".format(error)
        ) from error
    if release_mode == "final" and not recomputed_readiness["publishable"]:
        blockers = "; ".join(recomputed_readiness["blockers"])
        raise GymPublishError(
            "quality_report.json final release readiness is not satisfied: "
            "{}".format(blockers)
        )
    try:
        validate_readiness_record(
            quality.get("publication_readiness"),
            quality,
            release_mode,
        )
    except FaultsrcReadinessError as error:
        raise GymPublishError(
            "quality_report.json publication readiness is invalid: {}".format(
                error
            )
        ) from error
    if raw_release.get("publication_readiness") != recomputed_readiness:
        raise GymPublishError(
            "release.json publication readiness does not match quality report"
        )
    if raw_release.get("publishable") is not recomputed_readiness["publishable"]:
        raise GymPublishError(
            "release.json publishable does not match recomputed publication readiness"
        )

    summary = {
        "release_grade": release_grade,
        "quality_levels": dict(quality_levels),
    }
    if raw_release.get("quality") != summary:
        raise GymPublishError(
            "release.json quality does not match quality_report.json"
        )
    return summary


def _validate_taskset(
    taskset_payload: Dict[str, Any],
    taskset_ref: Dict[str, Any],
    release: Dict[str, Any],
    release_record: Dict[str, Any],
    package_tasks: List[Dict[str, Any]],
) -> None:
    if not isinstance(taskset_ref, dict):
        raise GymPublishError("compile result taskset must be an object")
    for key in ("refId", "version", "fingerprint", "itemCount"):
        if taskset_ref.get(key) in (None, ""):
            raise GymPublishError("compile result taskset.{} is missing".format(key))
    if release_record.get("taskset") != taskset_ref:
        raise GymPublishError("env_release.json.taskset does not match compile result")
    if taskset_payload.get("schemaVersion") != artifacts.ENV_TASKSET_SCHEMA:
        raise GymPublishError(
            "taskset schemaVersion must be {}".format(artifacts.ENV_TASKSET_SCHEMA)
        )
    if taskset_payload.get("refId") != taskset_ref["refId"]:
        raise GymPublishError("taskset.refId does not match compile result")
    try:
        taskset_version = int(taskset_ref["version"])
        taskset_item_count = int(taskset_ref["itemCount"])
        payload_item_count = int(taskset_payload.get("itemCount"))
    except (TypeError, ValueError) as error:
        raise GymPublishError("taskset version/itemCount must be integers") from error
    if taskset_version != int(release["version"]):
        raise GymPublishError("taskset.version does not match env release version")
    actual_fingerprint = artifacts.fingerprint_of(taskset_payload)
    if actual_fingerprint != taskset_ref["fingerprint"]:
        raise GymPublishError(
            "taskset recomputed fingerprint does not match compile result: {}".format(
                actual_fingerprint
            )
        )
    tasks = taskset_payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise GymPublishError("taskset.tasks is empty")
    if payload_item_count != len(tasks):
        raise GymPublishError("taskset.itemCount does not match tasks")
    if taskset_item_count != len(tasks):
        raise GymPublishError("compile result taskset.itemCount does not match tasks")
    if tasks != package_tasks:
        raise GymPublishError(
            "taskset.tasks does not match the frozen package tasks.jsonl"
        )
    taskset_release = taskset_payload.get("envRelease")
    if not isinstance(taskset_release, dict) or any(
        taskset_release.get(key) != release[key]
        for key in ("refId", "version", "fingerprint", "assetSha256")
    ):
        raise GymPublishError("taskset does not point at the same env release")
    contract = taskset_payload.get("gymContract") or {}
    if contract.get("taskSchema") != gym_contract.GYM_TASK_SCHEMA:
        raise GymPublishError(
            "taskset.gymContract.taskSchema must be {}".format(
                gym_contract.GYM_TASK_SCHEMA
            )
        )
    try:
        gym_contract.validate_tasks(tasks)
    except gym_contract.GymContractError as error:
        raise GymPublishError("taskset violates Gym task contract: {}".format(error)) from error
    for task in tasks:
        task_release = task["env_release"]
        if task_release["ref_id"] != release["refId"]:
            raise GymPublishError("task {} env_release.ref_id mismatch".format(task["task_id"]))
        if task_release["fingerprint"] != release["fingerprint"]:
            raise GymPublishError(
                "task {} env_release.fingerprint mismatch".format(task["task_id"])
            )


def _gym_tool_python(gym_root: Path) -> Path:
    configured = os.environ.get("GYM_PYTHON")
    if configured:
        python = Path(configured).expanduser()
        if not python.is_file():
            raise GymPublishError("GYM_PYTHON does not point to a Python executable: {}".format(python))
        return python
    for relative in (
        ".venv-wsl314/bin/python",
        ".venv/bin/python",
    ):
        candidate = gym_root / relative
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


def _recompute_overlay_hashes(gym_root: Path, overlay_root: Path) -> None:
    tool = gym_root / "scripts/refactor/update_overlay_manifest.py"
    if not tool.is_file():
        raise GymPublishError(
            "Gym overlay is missing scripts/refactor/update_overlay_manifest.py"
        )
    subprocess.run(
        [str(_gym_tool_python(gym_root)), str(tool), "--overlay", str(overlay_root)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _register_overlay(
    gym_root: Path,
    overlay_root: Path,
    name: str,
    zip_name: str,
    *,
    recompute: bool = True,
) -> Dict[str, Any]:
    manifest_path = overlay_root / "overlay-manifest.yaml"
    config_path = overlay_root / "resources_servers/synth_env/configs/synth_env.yaml"
    if not manifest_path.is_file() or not config_path.is_file():
        raise GymPublishError(
            "Gym overlay is missing overlay-manifest.yaml or synth_env config"
        )
    import yaml

    overlay_manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(overlay_manifest, dict):
        raise GymPublishError("overlay-manifest.yaml must be an object")
    components = overlay_manifest.setdefault("components", {})
    components["benchmarks/{}".format(name)] = {
        "kind": "component",
        "complete": True,
        "wheel_backed": False,
        "tree_sha256": "",
        "depends_on": [
            {"component": "benchmarks/prompts", "backend": "overlay"},
            {"component": "resources_servers/synth_env", "backend": "overlay"},
            {"component": "responses_api_agents/synth_env_agent", "backend": "overlay"},
            {"component": "responses_api_models/openai_model", "backend": "overlay"},
        ],
        "reviewed_by": "dataforge-publish",
    }
    manifest_path.write_text(
        yaml.safe_dump(overlay_manifest, sort_keys=False, allow_unicode=True, width=1000),
        encoding="utf-8",
    )

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    node = (
        config.get("synth_env", {})
        .get("resources_servers", {})
        .get("synth_env", {})
    )
    if not isinstance(node, dict):
        raise GymPublishError("synth_env.yaml is missing synth_env.resources_servers.synth_env")
    paths = node.setdefault("package_paths", [])
    package_path = "benchmarks/{}/assets/{}".format(name, zip_name)
    prefix = "benchmarks/{}/assets/".format(name)
    paths[:] = [path for path in paths if not str(path).startswith(prefix)]
    if package_path not in paths:
        paths.append(package_path)
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=1000),
        encoding="utf-8",
    )

    if recompute:
        _recompute_overlay_hashes(gym_root, overlay_root)
    return {
        "status": "registered",
        "component": "benchmarks/{}".format(name),
        "packagePath": package_path,
    }


def _binding_surface_for(manifest: Dict[str, Any]) -> Optional[str]:
    """Surface-neutral faultsrc packages execute only the native answer path;
    scope the Gym binding pin accordingly so office/dynamics edits cannot flag
    the package as changed. Other packages keep the full-surface default."""
    if (
        manifest.get("profile") == "neutral"
        and manifest.get("result_contract") == FAULTSRC_RESULT_CONTRACT
    ):
        return "native"
    return None


def _agent_prompt_for_manifest(
    manifest: Dict[str, Any], name: str
) -> Dict[str, str]:
    """Render the prompt without coupling neutral packages to a transport."""
    if manifest.get("result_contract") == FAULTSRC_RESULT_CONTRACT:
        return {
            "system": (
                "You are an Ascend fault-diagnosis agent. Analyze the evidence "
                "provided for the current task and produce a diagnosis that "
                "follows the goal and result contract exactly. Use only tools "
                "exposed by the active agent runtime. Treat evidence as "
                "read-only. "
                + FAULTSRC_FINAL_RESPONSE_CONTRACT
            ),
            "user": (
                "The user goal defines the fault presentation, available "
                "evidence, output schema, and serialization rules. Use the "
                "active runtime's evidence capabilities. Do not assume a "
                "specific shell or transport, and do not invent evidence. "
                + FAULTSRC_FINAL_RESPONSE_RULE
            ),
        }
    if manifest.get("profile") == "neutral":
        return {
            "system": (
                "You are an Ascend fault-diagnosis agent. Analyze the evidence "
                "provided for the current task and produce a diagnosis that "
                "follows the goal and result contract exactly. Use only tools "
                "exposed by the active agent runtime. Treat evidence as "
                "read-only. After submitting the diagnosis through the "
                "runtime's result channel, give a brief final response."
            ),
            "user": (
                "The user goal defines the fault presentation, available "
                "evidence, output schema, and serialization rules. Use the "
                "active runtime's evidence and diagnosis capabilities. Do not "
                "assume a specific shell or transport, and do not invent "
                "evidence."
            ),
        }
    profile = str(manifest["profile"])
    return get_profile_compiler(profile).agent_prompt(name)


def _validate_staged_publish_assets(
    overlay_root: Path, publish_record: Dict[str, Any]
) -> None:
    assets = publish_record.get("assets")
    if not isinstance(assets, dict) or not assets:
        raise GymPublishError("publish record assets must be a non-empty object")
    root = overlay_root.resolve()
    for label, value in assets.items():
        if label == "taskMetadataSha256":
            if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
                raise GymPublishError(
                    "publish asset taskMetadataSha256 must be a SHA-256 digest"
                )
            continue
        if (
            not isinstance(value, str)
            or not value
            or "\x00" in value
            or "\\" in value
            or value.startswith("/")
            or (len(value) >= 2 and value[1] == ":")
            or any(part in ("", ".", "..") for part in value.split("/"))
        ):
            raise GymPublishError(
                "publish asset {} is not a safe relative path".format(label)
            )
        try:
            path = (root / value).resolve(strict=True)
            path.relative_to(root)
        except (OSError, ValueError) as error:
            raise GymPublishError(
                "publish asset {} escapes or is missing from the staged overlay".format(
                    label
                )
            ) from error
        if not path.is_file():
            raise GymPublishError(
                "publish asset {} is not a regular file".format(label)
            )


def _publish_locked(
    payload: Dict[str, Any], gym_root: Path, *, register: bool = False
) -> Dict[str, Any]:
    compile_result = load_compile_result(payload)
    release = compile_result["envRelease"]
    taskset_ref = compile_result["taskset"]
    metadata_root = None
    compile_result_path = payload.get("compileResultPath")
    if isinstance(compile_result_path, str) and compile_result_path:
        candidate = Path(compile_result_path).expanduser().resolve().parent
        if (
            (candidate / artifacts.ENV_RELEASE_FILE).exists()
            or (candidate / artifacts.ENV_TASKS_FILE).exists()
        ):
            metadata_root = candidate
    (
        release_meta,
        taskset_payload,
        manifest,
        zip_path,
        package_bytes,
        package_tasks,
        task_metadata_bytes,
        quality,
        faultsrc_oracle_sidecars,
    ) = _load_verified_release(release, metadata_root=metadata_root)
    is_public_faultsrc = _binding_surface_for(manifest) == "native"
    if is_public_faultsrc:
        validate_public_zip(package_bytes)
    _validate_taskset(
        taskset_payload, taskset_ref, release, release_meta, package_tasks
    )
    raw_name = payload.get("name") or release["refId"]
    name = _safe_name(str(raw_name))
    if not name.startswith("synth-"):
        name = "synth-" + name
    overlay_root = gym_root / "overlay"
    _recover_publish_transaction(overlay_root)
    if not overlay_root.is_dir():
        raise GymPublishError(
            "Gym root is missing overlay/; point at the Gym checkout root"
        )
    staged_overlay = Path(
        tempfile.mkdtemp(
            prefix=".{}.publish-stage-".format(overlay_root.name),
            dir=str(overlay_root.parent),
        )
    )
    shutil.copytree(overlay_root, staged_overlay, dirs_exist_ok=True)
    bench_dir = staged_overlay / "benchmarks" / name
    prompt_dir = staged_overlay / "benchmarks" / "prompts" / name
    task_metadata_assets: Dict[str, str] = {}
    if is_public_faultsrc:
        task_metadata_relative = "benchmarks/{}/{}".format(
            name, TASK_METADATA_PATH
        )
        task_metadata_assets = {
            "taskMetadata": task_metadata_relative,
            "taskMetadataSha256": (
                hashlib.sha256(task_metadata_bytes).hexdigest()
                if isinstance(task_metadata_bytes, bytes)
                else ""
            ),
        }
        _validate_faultsrc_publish_assets(
            manifest=manifest,
            benchmark=name,
            assets=task_metadata_assets,
            task_metadata_bytes=task_metadata_bytes,
        )
    # prepare.py is generated from gym_contract.prepare_script (single source).
    # Fail closed on hand edits before any asset is touched; regenerate stale
    # generated copies that still carry the marker.
    prepare_path = bench_dir / "prepare.py"
    rendered_prepare = gym_contract.prepare_script(
        name,
        zip_name=ZIP_NAME,
        data_name="{}.jsonl".format(name),
        enforce_whitelist=is_public_faultsrc,
    )
    if prepare_path.is_file():
        existing_prepare = prepare_path.read_bytes()
        if (
            existing_prepare != rendered_prepare
            and gym_contract.PREPARE_GENERATED_MARKER.encode("utf-8")
            not in existing_prepare
        ):
            raise GymPublishError(
                "prepare.py at {} was hand-edited (missing GENERATED marker); "
                "it is generated from gym_contract.prepare_script -- move the "
                "change into the template or delete the file to regenerate".format(
                    prepare_path
                )
            )
    agent_prompt = _agent_prompt_for_manifest(manifest, name)
    written: List[str] = []

    asset_zip_name = ZIP_NAME
    assets_dir = bench_dir / "assets"
    if assets_dir.is_dir():
        for stale in sorted(assets_dir.glob("gym-env-package*.zip")):
            if stale.name != asset_zip_name:
                stale.unlink()
    sidecar_data = faultsrc_oracle_sidecars
    if not is_public_faultsrc:
        sidecar_data = {
            name: (zip_path.parent / name).read_bytes()
            for name in ORACLE_SIDECAR_NAMES
            if (zip_path.parent / name).is_file()
        }
        if 0 < len(sidecar_data) < len(ORACLE_SIDECAR_NAMES):
            missing = [
                name
                for name in ORACLE_SIDECAR_NAMES
                if name not in sidecar_data
            ]
            raise GymPublishError(
                "env release oracle sidecars must be published together; missing: {}".format(
                    ", ".join(missing)
                )
            )
        if (
            len(sidecar_data) == len(ORACLE_SIDECAR_NAMES)
            and release_meta.get("oracle_sha256") is not None
        ):
            pin = json.loads(sidecar_data["oracle.pin.json"])
            oracle_sha256 = hashlib.sha256(
                sidecar_data["oracle.jsonl"]
            ).hexdigest()
            if pin.get("oracle_sha256") != oracle_sha256:
                raise GymPublishError(
                    "oracle.pin.json oracle_sha256 does not match oracle.jsonl"
                )
            if release_meta.get("oracle_sha256") != oracle_sha256:
                raise GymPublishError(
                    "env_release.json oracle_sha256 does not match oracle.jsonl"
                )
    _write_replace(
        bench_dir / "assets" / asset_zip_name,
        package_bytes,
        written,
        staged_overlay,
    )
    task_metadata_path = bench_dir / TASK_METADATA_PATH
    if not is_public_faultsrc:
        if task_metadata_path.is_file():
            task_metadata_path.unlink()
    else:
        _write_replace(
            task_metadata_path,
            task_metadata_bytes,
            written,
            staged_overlay,
        )
    for sidecar_name, sidecar_bytes in sidecar_data.items():
        _write_replace(
            bench_dir / "assets" / sidecar_name,
            sidecar_bytes,
            written,
            staged_overlay,
        )
    data_name = "{}.jsonl".format(name)
    _write_replace(
        prepare_path,
        rendered_prepare,
        written,
        staged_overlay,
    )
    prepared = subprocess.run(
        [sys.executable, str(bench_dir / "prepare.py")],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if prepared.returncode != 0:
        raise GymPublishError(
            "prepare.py failed: {}".format(
                prepared.stderr.strip() or prepared.stdout.strip()
            )
        )
    data_path = bench_dir / "data" / data_name
    if not data_path.is_file():
        raise GymPublishError("prepare.py did not materialize {}".format(data_path))
    written.append(_overlay_relative_path(data_path, staged_overlay))
    holdout_data_name = "{}-holdout.jsonl".format(data_name.removesuffix(".jsonl"))
    holdout_data_path = bench_dir / "data" / holdout_data_name
    if not holdout_data_path.is_file():
        raise GymPublishError(
            "prepare.py did not materialize {}".format(holdout_data_path)
        )
    written.append(
        _overlay_relative_path(holdout_data_path, staged_overlay)
    )
    _write_replace(
        bench_dir / "config.yaml",
        _yaml_bytes(
            gym_contract.benchmark_config(
                name,
                data_name=data_name,
                prompt_name=name,
                binding_surface=_binding_surface_for(manifest),
            )
        ),
        written,
        staged_overlay,
    )
    _write_replace(
        bench_dir / "manifest.yaml",
        _yaml_bytes(
            gym_contract.benchmark_manifest(
                name,
                data_name=data_name,
                description="DataForge Gym-native environment package {}".format(
                    release["refId"]
                ),
            )
        ),
        written,
        staged_overlay,
    )
    _write_replace(
        prompt_dir / "agent.yaml",
        _yaml_bytes(agent_prompt),
        written,
        staged_overlay,
    )

    tasks = list(taskset_payload.get("tasks") or [])
    publish_status = (
        quality["release_grade"]
        if is_public_faultsrc and quality is not None
        else "published"
    )
    publish_record = {
        "schemaVersion": "env-gym-publish-v1",
        "benchmark": name,
        "status": publish_status,
        "runnable": True,
        "release": {
            "refId": release["refId"],
            "version": int(release["version"]),
            "fingerprint": release["fingerprint"],
            "assetSha256": release["assetSha256"],
            "buildFingerprint": release_meta.get("buildFingerprint"),
        },
        "taskset": {
            "refId": taskset_ref["refId"],
            "version": int(taskset_ref["version"]),
            "fingerprint": taskset_ref["fingerprint"],
            "itemCount": len(tasks),
        },
        "assets": {
            "packageZip": "benchmarks/{}/assets/{}".format(name, asset_zip_name),
            "config": "benchmarks/{}/config.yaml".format(name),
            "manifest": "benchmarks/{}/manifest.yaml".format(name),
            "prepareScript": "benchmarks/{}/prepare.py".format(name),
            **task_metadata_assets,
            "prompt": "benchmarks/prompts/{}/agent.yaml".format(name),
            "generatedData": "benchmarks/{}/data/{}".format(name, data_name),
            "generatedHoldoutData": "benchmarks/{}/data/{}".format(
                name, holdout_data_name
            ),
        },
        "gymContract": {
            "design": gym_contract.GYM_CONTRACT_DESIGN,
            "sections": list(gym_contract.GYM_CONTRACT_SECTIONS),
            "taskSchema": gym_contract.GYM_TASK_SCHEMA,
            "taskFields": list(gym_contract.TASK_FIELDS),
        },
        "registration": {"status": "not-requested"},
    }
    if quality is not None:
        publish_record["quality"] = quality
    if sidecar_data:
        publish_record["sidecars"] = {
            asset_name: {
                "path": "benchmarks/{}/assets/{}".format(name, asset_name),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            for asset_name, data in sidecar_data.items()
        }
    if register:
        publish_record["registration"] = _register_overlay(
            gym_root, staged_overlay, name, asset_zip_name, recompute=False
        )
        publish_record["registration"]["refId"] = release["refId"]
        publish_record["registration"]["fingerprint"] = release["fingerprint"]
    _write_replace(
        bench_dir / "publish.json",
        _json_bytes(publish_record),
        written,
        staged_overlay,
    )
    if register:
        _recompute_overlay_hashes(gym_root, staged_overlay)

    result = dict(publish_record)
    result["written"] = written
    result["item_count"] = len(tasks)
    _validate_staged_publish_assets(staged_overlay, publish_record)
    _promote_staged_overlay(
        overlay_root=overlay_root, staged_overlay=staged_overlay
    )
    return result


def publish(
    payload: Dict[str, Any], gym_root: Path, *, register: bool = False
) -> Dict[str, Any]:
    """Copy a verified release into Gym and optionally register it."""
    gym = Path(gym_root).expanduser().resolve()
    with release_lock(gym, "overlay"):
        return _publish_locked(payload, gym, register=register)


def build_compile_result(
    release_dir: str | Path,
    *,
    build_fingerprint: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an immutable compile-result bundle beside the promoted release."""
    root = Path(release_dir).expanduser().resolve()
    release_path = root / "release.json"
    try:
        release = json.loads(release_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GymPublishError("release.json is unreadable: {}".format(error)) from error
    tasks_path = root / "package" / "tasks.jsonl"
    try:
        tasks = [
            json.loads(line)
            for line in tasks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError) as error:
        raise GymPublishError("package tasks.jsonl is unreadable: {}".format(error)) from error
    release_manifest = release.get("manifest")
    is_faultsrc = (
        isinstance(release_manifest, dict)
        and release_manifest.get("result_contract") == FAULTSRC_RESULT_CONTRACT
    )
    oracle_sha256 = release.get("oracle_sha256")
    oracle_binding: Dict[str, str] = {}
    if is_faultsrc:
        oracle_paths = {
            ORACLE_PATH: root / ORACLE_PATH,
            ORACLE_PIN_PATH: root / ORACLE_PIN_PATH,
        }
        missing = [
            name
            for name, path in oracle_paths.items()
            if not path.exists() and not path.is_symlink()
        ]
        if missing:
            raise GymPublishError(
                "faultsrc oracle sidecars must be published together; missing: {}".format(
                    ", ".join(missing)
                )
            )
        for name, path in oracle_paths.items():
            if path.is_symlink() or not path.is_file():
                raise GymPublishError(
                    "faultsrc {} must be a regular file and not a symbolic link".format(
                        name
                    )
                )
        oracle_bytes = oracle_paths[ORACLE_PATH].read_bytes()
        if not oracle_bytes:
            raise GymPublishError("faultsrc oracle.jsonl must be non-empty")
        oracle_sha256 = hashlib.sha256(oracle_bytes).hexdigest()
        recorded_oracle_sha256 = release.get("oracle_sha256")
        if (
            recorded_oracle_sha256 is not None
            and recorded_oracle_sha256 != oracle_sha256
        ):
            raise GymPublishError(
                "release.json oracle_sha256 does not match oracle.jsonl"
            )
        oracle_binding = {
            "oracle_path": ORACLE_PATH,
            "oracle_pin_path": ORACLE_PIN_PATH,
        }
    existing_build_fingerprint = None
    existing_metadata = root / artifacts.ENV_RELEASE_FILE
    if existing_metadata.is_file():
        try:
            existing = json.loads(existing_metadata.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                existing_build_fingerprint = existing.get("buildFingerprint")
        except (OSError, ValueError):
            existing_build_fingerprint = None
    env_release = {
        "refId": release["refId"],
        "version": int(release["version"]),
        "fingerprint": release["fingerprint"],
        "assetSha256": release["assetSha256"],
        "oracle_sha256": oracle_sha256,
        **oracle_binding,
    }
    taskset = {
        "schemaVersion": artifacts.ENV_TASKSET_SCHEMA,
        "refId": "{}-env".format(release["refId"]),
        "version": int(release["version"]),
        "itemCount": len(tasks),
        "envRelease": env_release,
        "tasks": tasks,
        "gymContract": {
            "design": gym_contract.GYM_CONTRACT_DESIGN,
            "sections": list(gym_contract.GYM_CONTRACT_SECTIONS),
            "taskSchema": gym_contract.GYM_TASK_SCHEMA,
            "taskFields": list(gym_contract.TASK_FIELDS),
        },
    }
    taskset_ref = {
        "refId": taskset["refId"],
        "version": taskset["version"],
        "fingerprint": artifacts.fingerprint_of(taskset),
        "itemCount": len(tasks),
    }
    release_record = {
        "schemaVersion": artifacts.ENV_RELEASE_SCHEMA,
        "refId": release["refId"],
        "version": int(release["version"]),
        "fingerprint": release["fingerprint"],
        "assetSha256": release["assetSha256"],
        "oracle_sha256": oracle_sha256,
        **oracle_binding,
        "buildFingerprint": build_fingerprint
        or existing_build_fingerprint
        or "dataforge-{}".format(release["fingerprint"]),
        "manifest": release["manifest"],
        "auditManifest": release.get("auditManifest"),
        "gates": release.get("gates"),
        "taskset": taskset_ref,
        "assetDir": "package",
    }
    compile_result = {
        "schemaVersion": artifacts.COMPILE_RESULT_SCHEMA,
        "envRelease": {**env_release, "assetDir": str(root / "package")},
        "taskset": taskset_ref,
        "buildReport": release.get("gates", {}),
    }
    output_key = artifacts.fingerprint_of(compile_result)
    output_root = root.parent / ".{}.compile-{}".format(root.name, output_key)
    staging_root = Path(
        tempfile.mkdtemp(
            prefix=".{}.staging-".format(output_root.name),
            dir=str(root.parent),
        )
    )
    try:
        artifacts.write_release_metadata(staging_root, release_record, taskset)
        (staging_root / _COMPILE_RESULT_FILE).write_bytes(
            _json_bytes(compile_result)
        )
        staged_bytes = _snapshot_file_bytes(staging_root)
        if output_root.exists():
            if output_root.is_symlink() or not output_root.is_dir():
                raise GymPublishError(
                    "compile result output must be a real directory: {}".format(
                        output_root
                    )
                )
            if _snapshot_file_bytes(output_root) != staged_bytes:
                raise GymPublishError(
                    "compile result output already exists with different immutable "
                    "content: {}".format(output_root)
                )
        else:
            try:
                os.replace(str(staging_root), str(output_root))
            except OSError as error:
                if (
                    not output_root.is_dir()
                    or _snapshot_file_bytes(output_root) != staged_bytes
                ):
                    raise GymPublishError(
                        "failed to promote compile result output: {}".format(
                            output_root
                        )
                    ) from error
        compile_result["compileResultPath"] = str(
            output_root / _COMPILE_RESULT_FILE
        )
    except GymPublishError:
        raise
    except artifacts.ArtifactConflictError as error:
        raise GymPublishError(str(error)) from error
    except OSError as error:
        raise GymPublishError(
            "compile result creation failed: {}".format(error)
        ) from error
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
    return compile_result


def publish_release(
    *,
    release_dir: str | Path,
    gym_root: str | Path,
    name: Optional[str] = None,
    register: bool = False,
    build_fingerprint: Optional[str] = None,
) -> Dict[str, Any]:
    """Prepare release metadata and publish it to a Gym overlay."""
    compile_result = build_compile_result(
        release_dir, build_fingerprint=build_fingerprint
    )
    payload = {
        "compileResultPath": compile_result["compileResultPath"],
        "name": name or compile_result["envRelease"]["refId"],
    }
    result = publish(
        payload, Path(gym_root).expanduser().resolve(), register=register
    )
    result["compileResultPath"] = payload["compileResultPath"]
    return result


__all__ = [
    "GymPublishError",
    "build_compile_result",
    "load_compile_result",
    "publish",
    "publish_release",
]
