"""Deterministic release publication with durable filesystem recovery.

Publication builds every artifact in staging before touching the fixed
release path. A release transaction records the swap, so an interrupted
writer can either promote a complete staged package or restore the previous
package without exposing a partial release.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import stat as stat_module
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from data_designer.pipelines.envsynth import package as env_package
from data_designer.pipelines.envsynth.package_identity import compute_content_digest
from data_designer.pipelines.faultsrc import (
    api,
    consistency,
    counterfactual,
    dedup,
    provenance as provenance_builder,
    quality,
    trace,
    variants,
)
from data_designer.pipelines.faultsrc.ledger_lock import ledger_lock
from data_designer.pipelines.faultsrc.package import PASS_SCORE
from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.readiness import (
    FaultsrcReadinessError,
    GATE_DATA_BASIS,
    evaluate_publication_readiness,
    validate_readiness_record,
)
from data_designer.pipelines.faultsrc.scenarios.catalog import (
    validate_combined_scenario,
    validate_s0_catalog,
)

# Importing operator_manifest registers its manifest validators.
from data_designer.pipelines.faultsrc.scenarios import operator_manifest  # noqa: F401
from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
    resolve_catalog_stage,
    stage_registry,
)
from data_designer.pipelines.faultsrc.source_pins import verify_source_pins
from data_designer.pipelines.faultsrc.split import validate_split_plan


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def _path_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _canonical_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _normalized_path_text(path: str | Path) -> str:
    return os.fspath(_canonical_path(path))


def _same_path(left: str | Path, right: str | Path) -> bool:
    return _normalized_path_text(left) == _normalized_path_text(right)


def _is_path_ancestor(ancestor: str | Path, descendant: str | Path) -> bool:
    ancestor_path = _canonical_path(ancestor)
    descendant_path = _canonical_path(descendant)
    return any(
        _same_path(parent, ancestor_path)
        for parent in descendant_path.parents
    )


def _path_relative_to(path: Path, root: Path) -> Optional[Path]:
    try:
        return path.relative_to(root)
    except ValueError:
        return None


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
        _fsync_directory(path.parent)
    elif path.is_dir():
        shutil.rmtree(path)
        _fsync_directory(path.parent)


def _remove_path_quiet(path: Path) -> None:
    try:
        _remove_path(path)
    except OSError:
        pass


def _new_sibling_path(path: Path, label: str) -> Path:
    return path.parent / f".{path.name}.{label}-{uuid.uuid4().hex}"


_RELEASE_TRANSACTION_SCHEMA = "faultsrc-release-transaction-v1"
_RELEASE_TRANSACTION_PHASES = {
    "prepared",
    "release_backing_up",
    "release_backed_up",
    "release_installing",
    "release_installed",
    "promoted",
}


def _recovery_result(action: str) -> dict[str, Any]:
    return {
        "recovered": action != "nothing_to_recover",
        "action": action,
    }


def _transaction_marker_path(target: Path) -> Path:
    return target.parent / f".{target.name}.transaction.json"


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _replace_path(source: Path, destination: Path) -> None:
    os.replace(str(source), str(destination))
    _fsync_directory(destination.parent)
    if source.parent != destination.parent:
        _fsync_directory(source.parent)


def _write_transaction_marker(target: Path, payload: Mapping[str, Any]) -> None:
    marker = _transaction_marker_path(target)
    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary = marker.parent / f".{marker.name}.tmp-{uuid.uuid4().hex}"
    try:
        with temporary.open("wb") as handle:
            handle.write(_json_bytes(payload))
            handle.flush()
            os.fsync(handle.fileno())
        _replace_path(temporary, marker)
        _fsync_directory(marker.parent)
    finally:
        _remove_path_quiet(temporary)


def _set_transaction_phase(
    target: Path,
    payload: Mapping[str, Any],
    phase: str,
) -> dict[str, Any]:
    updated = dict(payload)
    updated["phase"] = phase
    _write_transaction_marker(target, updated)
    return updated


def _read_transaction_marker(target: Path) -> Optional[dict[str, Any]]:
    marker = _transaction_marker_path(target)
    if not _path_exists(marker):
        return None
    if marker.is_symlink() or not marker.is_file():
        raise api.FaultsrcPackageError(
            f"interrupted release transaction marker is not a regular file: {marker}"
        )
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise api.FaultsrcPackageError(
            f"interrupted release transaction marker is unreadable: {marker}"
        ) from error
    if not isinstance(payload, dict):
        raise api.FaultsrcPackageError(
            f"interrupted release transaction marker must be an object: {marker}"
        )
    return payload


def _marker_path(
    payload: Mapping[str, Any],
    key: str,
) -> Optional[Path]:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise api.FaultsrcPackageError(
            f"invalid {key!r} in interrupted release transaction"
        )
    return Path(value).expanduser().absolute()


def _validate_transaction_marker(
    target: Path,
    payload: Mapping[str, Any],
) -> tuple[
    Optional[Path],
    Optional[Path],
    Optional[Path],
    Optional[Path],
    Optional[Path],
]:
    if payload.get("schemaVersion") != _RELEASE_TRANSACTION_SCHEMA:
        raise api.FaultsrcPackageError(
            "unsupported interrupted release transaction schema"
        )
    target_absolute = target.absolute()
    target_parent = target_absolute.parent
    recorded_target = _marker_path(payload, "target")
    if recorded_target is None or recorded_target != target_absolute:
        raise api.FaultsrcPackageError(
            "interrupted release transaction does not belong to this release path"
        )
    phase = payload.get("phase")
    if phase not in _RELEASE_TRANSACTION_PHASES:
        raise api.FaultsrcPackageError(
            f"invalid interrupted release transaction phase: {phase!r}"
        )

    staging = _marker_path(payload, "staging")
    backup = _marker_path(payload, "backup")
    audit = _marker_path(payload, "audit")
    audit_staging = _marker_path(payload, "auditStaging")
    audit_backup = _marker_path(payload, "auditBackup")
    if staging is not None:
        if (
            staging.name != "release"
            or staging.parent.parent != target_parent
            or not staging.parent.name.startswith(f".{target.name}.staging-")
        ):
            raise api.FaultsrcPackageError(
                "interrupted release staging path is outside the release parent"
            )
        _require_staging_parent(staging.parent)
    if backup is not None:
        if (
            backup.parent != target_parent
            or not backup.name.startswith(f".{target.name}.backup-")
        ):
            raise api.FaultsrcPackageError(
                "interrupted release backup path is outside the release parent"
            )
    if audit is None:
        if audit_staging is not None or audit_backup is not None:
            raise api.FaultsrcPackageError(
                "interrupted release transaction has audit artifacts without an audit path"
            )
    else:
        for label, path in (
            ("staging", audit_staging),
            ("backup", audit_backup),
        ):
            if path is None:
                continue
            if (
                path.parent != audit.parent
                or not path.name.startswith(f".{audit.name}.{label}-")
            ):
                raise api.FaultsrcPackageError(
                    f"interrupted private audit {label} path is outside the audit parent"
                )
    return staging, backup, audit, audit_staging, audit_backup


def _is_complete_release_directory(path: Optional[Path]) -> bool:
    if path is None or not _path_exists(path):
        return False
    try:
        root_mode = path.lstat().st_mode
    except OSError:
        return False
    if not stat_module.S_ISDIR(root_mode):
        return False
    required = (
        "package",
        "package.zip",
        "release.json",
        "quality_report.json",
        "data_card.md",
    )
    for relative in required:
        candidate = path / relative
        try:
            mode = candidate.lstat().st_mode
        except OSError:
            return False
        if stat_module.S_ISLNK(mode):
            return False
        if relative == "package":
            if not stat_module.S_ISDIR(mode):
                return False
        elif not stat_module.S_ISREG(mode):
            return False

    def raise_walk_error(error: OSError) -> None:
        raise error

    try:
        for current, directories, files in os.walk(
            str(path),
            topdown=True,
            followlinks=False,
            onerror=raise_walk_error,
        ):
            current_path = Path(current)
            for name in list(directories) + list(files):
                candidate = current_path / name
                mode = candidate.lstat().st_mode
                if stat_module.S_ISLNK(mode):
                    return False
                if name in directories and not stat_module.S_ISDIR(mode):
                    return False
                if name in files and not stat_module.S_ISREG(mode):
                    return False
    except OSError:
        return False
    return True


_RELEASE_PUBLIC_MEMBERS = api.FAULTSRC_PUBLIC_PACKAGE_FILES - {
    api.FAULTSRC_SPLIT_PLAN_PATH
}
_RELEASE_SPLIT_MEMBER = api.FAULTSRC_SPLIT_PLAN_PATH


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise api.FaultsrcPackageError(
            f"{label} is not readable: {path}"
        ) from error
    if not isinstance(payload, dict):
        raise api.FaultsrcPackageError(f"{label} must be a JSON object: {path}")
    return payload


def _jsonl_rows(data: bytes, label: str) -> list[dict[str, Any]]:
    try:
        rows = [
            json.loads(line)
            for line in data.decode("utf-8").splitlines()
            if line.strip()
        ]
    except (UnicodeDecodeError, ValueError) as error:
        raise api.FaultsrcPackageError(f"{label} is not valid JSONL") from error
    if any(not isinstance(row, dict) for row in rows):
        raise api.FaultsrcPackageError(f"{label} contains a non-object JSONL row")
    return rows


def _require_sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise api.FaultsrcPackageError(
            f"{label} must be a 64-character SHA-256 digest"
        )
    return value.lower()


def _validate_quality_gates(quality: Mapping[str, Any]) -> None:
    gates = quality.get("gates")
    if not isinstance(gates, list):
        raise api.FaultsrcPackageError(
            "quality report gates must be a JSON array"
        )
    integer_fields = (
        "input_total",
        "not_applicable",
        "applicable_total",
        "passed",
        "failed",
        "skipped_or_unexecuted",
    )
    for index, gate in enumerate(gates):
        if not isinstance(gate, Mapping):
            raise api.FaultsrcPackageError(
                f"quality gate {index} must be a JSON object"
            )
        gate_name = gate.get("gate")
        if not isinstance(gate_name, str) or gate_name not in GATE_DATA_BASIS:
            raise api.FaultsrcPackageError(
                f"quality gate {index} has an unsupported name"
            )
        if gate.get("data_basis") != GATE_DATA_BASIS[gate_name]:
            raise api.FaultsrcPackageError(
                f"quality gate {gate_name!r} has invalid data_basis"
            )
        for field in integer_fields:
            value = gate.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise api.FaultsrcPackageError(
                    f"quality gate {gate_name!r} has invalid {field}"
                )
        applicable = (
            gate["passed"]
            + gate["failed"]
            + gate["skipped_or_unexecuted"]
        )
        if gate["applicable_total"] != applicable:
            raise api.FaultsrcPackageError(
                f"quality gate {gate_name!r} applicable_total is inconsistent"
            )
        if gate["input_total"] != applicable + gate["not_applicable"]:
            raise api.FaultsrcPackageError(
                f"quality gate {gate_name!r} input_total is inconsistent"
            )
        expected_rate = (
            gate["passed"] / applicable
            if applicable
            else None
        )
        if gate.get("pass_rate") != expected_rate:
            raise api.FaultsrcPackageError(
                f"quality gate {gate_name!r} pass_rate is inconsistent"
            )


def _validate_release_content(
    path: Path,
    *,
    expected_ref_id: Optional[str] = None,
    expected_version: Optional[int] = None,
    require_publishable: bool = True,
) -> dict[str, Any]:
    """Validate a release tree against its recorded identities and sidecars."""
    if not _is_complete_release_directory(path):
        raise api.FaultsrcPackageError(
            f"release directory is structurally incomplete: {path}"
        )
    root = _canonical_path(path)
    package_dir = root / "package"
    zip_path = root / "package.zip"
    record = _read_json_object(root / "release.json", "release record")
    quality_path = root / "quality_report.json"
    try:
        quality_bytes = quality_path.read_bytes()
    except OSError as error:
        raise api.FaultsrcPackageError(
            f"quality report is not readable: {quality_path}"
        ) from error
    quality_report_sha256 = _require_sha256(
        record.get("quality_report_sha256"),
        "release quality_report_sha256",
    )
    actual_quality_report_sha256 = hashlib.sha256(quality_bytes).hexdigest()
    if actual_quality_report_sha256 != quality_report_sha256:
        raise api.FaultsrcPackageError(
            "release quality_report_sha256 does not match "
            "quality_report.json bytes"
        )
    try:
        quality = json.loads(quality_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise api.FaultsrcPackageError(
            f"quality report is not readable: {quality_path}"
        ) from error
    if not isinstance(quality, dict):
        raise api.FaultsrcPackageError(
            f"quality report must be a JSON object: {quality_path}"
        )

    try:
        package_size = zip_path.stat().st_size
        if package_size > env_package.MAX_PACKAGE_COMPRESSED_BYTES:
            raise api.FaultsrcPackageError(
                "release package.zip exceeds the configured compressed size limit"
            )
        zip_bytes = zip_path.read_bytes()
    except api.FaultsrcPackageError:
        raise
    except OSError as error:
        raise api.FaultsrcPackageError(
            f"release package.zip is not readable: {zip_path}"
        ) from error
    asset_sha256 = hashlib.sha256(zip_bytes).hexdigest()
    recorded_asset_sha256 = _require_sha256(
        record.get("assetSha256"),
        "release assetSha256",
    )
    if asset_sha256 != recorded_asset_sha256:
        raise api.FaultsrcPackageError(
            "release package.zip SHA-256 does not match release.json assetSha256"
        )

    try:
        zip_members = env_package.read_env_package_zip_bytes(zip_bytes)
    except env_package.EnvPackageError as error:
        raise api.FaultsrcPackageError(
            f"release package content is invalid: {error}"
        ) from error

    split = quality.get("split")
    if not isinstance(split, Mapping) or not isinstance(
        split.get("supplied"), bool
    ):
        raise api.FaultsrcPackageError(
            "quality report split.supplied must be a boolean"
        )
    split_supplied = split["supplied"]
    split_member_present = _RELEASE_SPLIT_MEMBER in zip_members
    if split_member_present != split_supplied:
        raise api.FaultsrcPackageError(
            "release audit/split_plan.json presence does not match "
            "quality report split.supplied"
        )
    expected_members = set(_RELEASE_PUBLIC_MEMBERS)
    if split_supplied:
        expected_members.add(_RELEASE_SPLIT_MEMBER)
    actual_members = set(zip_members)
    unexpected = sorted(actual_members - expected_members)
    missing = sorted(expected_members - actual_members)
    if unexpected:
        raise api.FaultsrcPackageError(
            "release package.zip contains unexpected members: "
            + ", ".join(unexpected)
        )
    if missing:
        raise api.FaultsrcPackageError(
            "release package.zip is missing required members: "
            + ", ".join(missing)
        )

    try:
        zip_manifest, zip_files = env_package.load_env_package_zip_bytes(zip_bytes)
        package_manifest, package_files = env_package.load_env_package(
            str(package_dir)
        )
    except env_package.EnvPackageError as error:
        raise api.FaultsrcPackageError(
            f"release package content is invalid: {error}"
        ) from error

    package_payload = dict(package_files)
    package_payload["manifest.json"] = (
        package_dir / "manifest.json"
    ).read_bytes()
    if package_payload != zip_members:
        raise api.FaultsrcPackageError(
            "release package directory does not match package.zip members"
        )
    if package_manifest != zip_manifest:
        raise api.FaultsrcPackageError(
            "release package directory manifest does not match package.zip manifest"
        )

    release_manifest = record.get("manifest")
    if not isinstance(release_manifest, Mapping) or dict(release_manifest) != package_manifest:
        raise api.FaultsrcPackageError(
            "release.json manifest does not match package manifest"
        )
    audit_manifest = _read_json_object(
        package_dir / "audit" / "manifest.json",
        "package audit manifest",
    )
    if record.get("auditManifest") != audit_manifest:
        raise api.FaultsrcPackageError(
            "release.json auditManifest does not match package audit manifest"
        )
    release_gates = record.get("gates")
    if not isinstance(release_gates, Mapping):
        raise api.FaultsrcPackageError("release.json gates must be a JSON object")
    # The public audit manifest is intentionally reduced to a frozen,
    # answer-free schema and therefore no longer carries gate details. The
    # release record keeps the full gate report separately. Legacy manifests
    # that do expose gates remain cross-checked for compatibility.
    if "gates" in audit_manifest and release_gates.get("gates") != audit_manifest.get("gates"):
        raise api.FaultsrcPackageError(
            "release.json gates do not match package audit manifest gates"
        )

    ref_id = package_manifest.get("ref_id")
    fingerprint = package_manifest.get("fingerprint")
    profile = package_manifest.get("profile")
    if not isinstance(ref_id, str) or not ref_id:
        raise api.FaultsrcPackageError("package manifest ref_id is invalid")
    if not isinstance(profile, str) or not profile:
        raise api.FaultsrcPackageError("package manifest profile is invalid")
    if expected_ref_id is not None and ref_id != expected_ref_id:
        raise api.FaultsrcPackageError(
            f"package refId mismatch: expected {expected_ref_id!r}, got {ref_id!r}"
        )
    if record.get("refId") != ref_id:
        raise api.FaultsrcPackageError(
            "release.json refId does not match package manifest"
        )
    quality_ref_id = quality.get("refId")
    if quality_ref_id != ref_id and quality_ref_id != release_manifest.get("refId"):
        raise api.FaultsrcPackageError(
            "quality report refId does not match package manifest"
        )
    if record.get("fingerprint") != fingerprint:
        raise api.FaultsrcPackageError(
            "release.json fingerprint does not match package manifest"
        )

    release_version = record.get("version")
    quality_version = quality.get("version")
    if isinstance(release_version, bool) or not isinstance(release_version, int):
        raise api.FaultsrcPackageError("release.json version must be an integer")
    if quality_version != release_version:
        raise api.FaultsrcPackageError(
            "quality report version does not match release.json version"
        )
    if expected_version is not None and release_version != expected_version:
        raise api.FaultsrcPackageError(
            f"release version mismatch: expected {expected_version}, "
            f"got {release_version!r}"
        )

    digests = quality.get("digests")
    if not isinstance(digests, Mapping):
        raise api.FaultsrcPackageError(
            "quality report digests must be a JSON object"
        )
    if digests.get("asset_sha256") != asset_sha256:
        raise api.FaultsrcPackageError(
            "quality report asset digest does not match release package.zip"
        )
    recomputed_content_digest = compute_content_digest(
        ref_id,
        profile,
        zip_members,
    )
    if digests.get("content_digest") != recomputed_content_digest:
        raise api.FaultsrcPackageError(
            "quality report content_digest does not match release package content"
        )

    quality_summary = {
        "release_grade": quality.get("release_grade"),
        "quality_levels": quality.get("quality_levels"),
    }
    if not isinstance(quality_summary["release_grade"], str):
        raise api.FaultsrcPackageError(
            "quality report release_grade must be a string"
        )
    if not isinstance(quality_summary["quality_levels"], Mapping):
        raise api.FaultsrcPackageError(
            "quality report quality_levels must be a JSON object"
        )
    if record.get("quality") != quality_summary:
        raise api.FaultsrcPackageError(
            "release.json quality does not match quality report"
        )
    _validate_quality_gates(quality)
    release_mode = record.get("release_mode")
    if release_mode not in {"candidate", "final"}:
        raise api.FaultsrcPackageError(
            "release.json release_mode must be 'candidate' or 'final'"
        )
    try:
        recomputed_readiness = evaluate_publication_readiness(
            quality,
            release_mode=release_mode,
        )
    except FaultsrcReadinessError as error:
        raise api.FaultsrcPackageError(
            f"publication readiness cannot be recomputed: {error}"
        ) from error
    if (
        release_mode == "final"
        and require_publishable
        and not recomputed_readiness["publishable"]
    ):
        blockers = "; ".join(recomputed_readiness["blockers"])
        raise api.FaultsrcPackageError(
            f"final release readiness is not satisfied: {blockers}"
        )
    try:
        validate_readiness_record(
            quality.get("publication_readiness"),
            quality,
            release_mode,
        )
    except FaultsrcReadinessError as error:
        raise api.FaultsrcPackageError(
            f"publication readiness is invalid: {error}"
        ) from error
    if record.get("publication_readiness") != recomputed_readiness:
        raise api.FaultsrcPackageError(
            "release.json publication readiness does not match quality report"
        )
    if record.get("publishable") is not recomputed_readiness["publishable"]:
        raise api.FaultsrcPackageError(
            "release.json publishable does not match recomputed publication readiness"
        )

    task_rows = _jsonl_rows(zip_files["tasks.jsonl"], "package tasks.jsonl")
    coverage = quality.get("coverage")
    if not isinstance(coverage, Mapping):
        raise api.FaultsrcPackageError(
            "quality report coverage must be a JSON object"
        )
    coverage_total = coverage.get("total")
    if (
        isinstance(coverage_total, bool)
        or not isinstance(coverage_total, int)
        or coverage_total != len(task_rows)
    ):
        raise api.FaultsrcPackageError(
            "quality report coverage task count does not match package tasks"
        )
    if split_supplied:
        counts = split.get("counts")
        if not isinstance(counts, Mapping):
            raise api.FaultsrcPackageError(
                "quality report split counts are required when split is supplied"
            )
        count_values = []
        for name in ("search_train", "validation", "holdout"):
            value = counts.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise api.FaultsrcPackageError(
                    f"quality report split count {name!r} is invalid"
                )
            count_values.append(value)
        if sum(count_values) != len(task_rows):
            raise api.FaultsrcPackageError(
                "quality report split counts do not match package task count"
            )
        split_plan = _read_json_object(
            package_dir / _RELEASE_SPLIT_MEMBER,
            "package split plan",
        )
        for name in ("search_train", "validation", "holdout"):
            values = split_plan.get(name)
            if not isinstance(values, list):
                raise api.FaultsrcPackageError(
                    f"package split plan {name!r} must be a JSON array"
                )
            if len(values) != counts[name]:
                raise api.FaultsrcPackageError(
                    f"quality report split count {name!r} does not match "
                    "package split plan"
                )

    try:
        oracle = (root / "oracle.jsonl").read_bytes()
        oracle_pin = _read_json_object(
            root / "oracle.pin.json",
            "release oracle pin",
        )
    except OSError as error:
        raise api.FaultsrcPackageError(
            "release oracle sidecars are missing or unreadable"
        ) from error
    tasks_sha256 = hashlib.sha256(zip_files["tasks.jsonl"]).hexdigest()
    oracle_sha256 = hashlib.sha256(oracle).hexdigest()
    if oracle_pin.get("tasks_sha256") != tasks_sha256:
        raise api.FaultsrcPackageError(
            "release oracle pin tasks_sha256 does not match package tasks"
        )
    if oracle_pin.get("oracle_sha256") != oracle_sha256:
        raise api.FaultsrcPackageError(
            "release oracle pin oracle_sha256 does not match oracle.jsonl"
        )
    if record.get("oracle_sha256") != oracle_sha256:
        raise api.FaultsrcPackageError(
            "release.json oracle_sha256 does not match oracle.jsonl"
        )

    return {
        "ref_id": ref_id,
        "version": release_version,
        "fingerprint": fingerprint,
        "asset_sha256": asset_sha256,
        "content_digest": recomputed_content_digest,
        "quality": quality,
        "tasks": task_rows,
    }


def _is_valid_release_directory(
    path: Optional[Path],
    *,
    expected_ref_id: Optional[str] = None,
    expected_version: Optional[int] = None,
) -> bool:
    if not _is_complete_release_directory(path):
        return False
    if path is None:
        raise ValueError("release directory path must not be None")
    try:
        _validate_release_content(
            path,
            expected_ref_id=expected_ref_id,
            expected_version=expected_version,
        )
    except Exception:
        return False
    return True


def _require_staging_parent(path: Path) -> None:
    if not _path_exists(path):
        return
    try:
        mode = path.lstat().st_mode
    except OSError as error:
        raise api.FaultsrcPackageError(
            f"interrupted release staging parent cannot be inspected: {path}"
        ) from error
    if not stat_module.S_ISDIR(mode):
        raise api.FaultsrcPackageError(
            f"interrupted release staging parent must be a real directory: {path}"
        )


def _remove_staging_tree(staging: Optional[Path], *, strict: bool = True) -> None:
    if staging is None:
        return
    staging_parent = staging.parent
    remove_path = _remove_path if strict else _remove_path_quiet
    remove_path(staging)
    if (
        staging_parent.parent is not None
        and staging_parent.name.startswith(".")
        and ".staging-" in staging_parent.name
    ):
        try:
            if not any(staging_parent.iterdir()):
                staging_parent.rmdir()
            elif strict:
                raise OSError(
                    f"release staging parent is not empty: {staging_parent}"
                )
        except OSError:
            if strict:
                raise
            pass


def _remove_transaction_marker(target: Path, *, strict: bool = True) -> None:
    marker = _transaction_marker_path(target)
    if strict:
        _remove_path(marker)
    else:
        _remove_path_quiet(marker)


def _require_directory(path: Path, label: str) -> None:
    if not _path_exists(path) or path.is_symlink() or not path.is_dir():
        raise api.FaultsrcPackageError(
            f"interrupted release transaction has an invalid private audit {label}: {path}"
        )


def _rollback_private_audit(
    *,
    audit: Optional[Path],
    staging: Optional[Path],
    backup: Optional[Path],
) -> None:
    if audit is None:
        if staging is not None or backup is not None:
            raise api.FaultsrcPackageError(
                "interrupted release transaction has audit artifacts without an audit path"
            )
        return
    if _path_exists(audit):
        _require_directory(audit, "target")
    if backup is not None and _path_exists(backup):
        _require_directory(backup, "backup")
        if _path_exists(audit):
            _remove_path(audit)
        _replace_path(backup, audit)
    if staging is not None and _path_exists(staging):
        _require_directory(staging, "staging")
        _remove_path(staging)


def _prepare_private_audit_promotion(
    *,
    audit: Optional[Path],
    staging: Optional[Path],
) -> None:
    if audit is None:
        if staging is not None:
            raise api.FaultsrcPackageError(
                "interrupted release transaction has audit staging without an audit path"
            )
        return
    _require_directory(audit, "target")
    if staging is not None and _path_exists(staging):
        raise api.FaultsrcPackageError(
            "interrupted release transaction has both installed and staged private audits"
        )


def _cleanup_private_audit_promotion(
    *,
    staging: Optional[Path],
    backup: Optional[Path],
) -> None:
    for label, path in (("staging", staging), ("backup", backup)):
        if path is not None and _path_exists(path):
            _require_directory(path, label)
            _remove_path(path)


def _promote_staged_release(
    *,
    target: Path,
    staging: Optional[Path],
    backup: Optional[Path],
) -> None:
    if not _is_valid_release_directory(staging):
        raise api.FaultsrcPackageError(
            "interrupted release transaction has no valid staged package to promote"
        )
    if _path_exists(target):
        raise api.FaultsrcPackageError(
            "cannot promote interrupted staged release over an existing release path"
        )
    _replace_path(staging, target)
    if backup is not None and _path_exists(backup):
        _remove_path(backup)
    _remove_staging_tree(staging, strict=True)


def _rollback_staged_release(
    *,
    target: Path,
    staging: Optional[Path],
    backup: Optional[Path],
) -> None:
    if not _is_valid_release_directory(backup):
        raise api.FaultsrcPackageError(
            "interrupted release transaction has no valid previous package to restore"
        )
    if _path_exists(target):
        if not _is_valid_release_directory(target):
            _remove_path(target)
        else:
            raise api.FaultsrcPackageError(
                "cannot roll back interrupted release over an existing complete target"
            )
    _replace_path(backup, target)
    _remove_staging_tree(staging, strict=True)


def _recover_discovered_release_leftovers(target: Path) -> str:
    backups = sorted(target.parent.glob(f".{target.name}.backup-*"))
    staging_parents = sorted(target.parent.glob(f".{target.name}.staging-*"))
    for staging_parent in staging_parents:
        _require_staging_parent(staging_parent)
    stagings = [parent / "release" for parent in staging_parents]
    target_exists = _path_exists(target)

    if len(backups) > 1 or len(staging_parents) > 1:
        raise api.FaultsrcPackageError(
            "ambiguous interrupted release transaction: multiple backup or staging directories"
        )

    if (
        target_exists
        and not backups
        and not stagings
        and _is_valid_release_directory(target)
    ):
        return "nothing_to_recover"

    if target_exists:
        if not _is_valid_release_directory(target):
            if backups and _is_valid_release_directory(backups[0]):
                _rollback_staged_release(
                    target=target,
                    staging=stagings[0] if stagings else None,
                    backup=backups[0],
                )
                return "rolled_back"
            if not backups and not stagings:
                # A plain occupied directory is not an interrupted release
                # transaction. Report that there is nothing to recover; the
                # caller still owns the decision to refuse or replace it.
                return "nothing_to_recover"
            raise api.FaultsrcPackageError(
                "ambiguous interrupted release transaction: target is incomplete"
            )
        if backups and stagings:
            raise api.FaultsrcPackageError(
                "ambiguous interrupted release transaction: target, backup, and staging all exist"
            )
        if backups:
            _remove_path(backups[0])
        for staging in stagings:
            if _path_exists(staging) and not _is_valid_release_directory(staging):
                raise api.FaultsrcPackageError(
                    "ambiguous interrupted release transaction: incomplete staging remains"
                )
            _remove_staging_tree(staging)
        return "rolled_forward"

    if backups and stagings:
        raise api.FaultsrcPackageError(
            "ambiguous interrupted release transaction: both promoted and rollback candidates exist"
        )
    if backups and _is_valid_release_directory(backups[0]):
        _rollback_staged_release(
            target=target,
            staging=stagings[0] if stagings else None,
            backup=backups[0],
        )
        return "rolled_back"
    if stagings and _is_valid_release_directory(stagings[0]):
        _promote_staged_release(
            target=target,
            staging=stagings[0],
            backup=None,
        )
        return "rolled_forward"
    if backups or stagings:
        raise api.FaultsrcPackageError(
            "ambiguous interrupted release transaction: no complete recovery candidate"
        )
    return "nothing_to_recover"


def _recover_release_transaction(target: Path) -> str:
    target = Path(target).expanduser()
    payload = _read_transaction_marker(target)
    if payload is None:
        return _recover_discovered_release_leftovers(target)

    staging, backup, audit, audit_staging, audit_backup = (
        _validate_transaction_marker(target, payload)
    )
    phase = str(payload["phase"])
    target_exists = _path_exists(target)
    target_complete = _is_valid_release_directory(target)
    staging_complete = _is_valid_release_directory(staging)
    backup_complete = _is_valid_release_directory(backup)

    if phase in {"release_installed", "promoted"}:
        if not target_complete:
            _rollback_private_audit(
                audit=audit,
                staging=audit_staging,
                backup=audit_backup,
            )
            _rollback_staged_release(
                target=target,
                staging=staging,
                backup=backup,
            )
            action = "rolled_back"
        else:
            _prepare_private_audit_promotion(
                audit=audit,
                staging=audit_staging,
            )
            if backup is not None and _path_exists(backup):
                _remove_path(backup)
            _remove_staging_tree(staging)
            _cleanup_private_audit_promotion(
                staging=audit_staging,
                backup=audit_backup,
            )
            action = "rolled_forward"
        _remove_transaction_marker(target)
        return action

    if phase == "release_backing_up":
        if (
            target_complete
            and (backup is None or not _path_exists(backup))
            and staging_complete
        ):
            _rollback_private_audit(
                audit=audit,
                staging=audit_staging,
                backup=audit_backup,
            )
            _remove_staging_tree(staging)
            _remove_transaction_marker(target)
            return "rolled_back"
        if not target_exists and backup_complete and staging_complete:
            _prepare_private_audit_promotion(
                audit=audit,
                staging=audit_staging,
            )
            _promote_staged_release(
                target=target,
                staging=staging,
                backup=backup,
            )
            _cleanup_private_audit_promotion(
                staging=audit_staging,
                backup=audit_backup,
            )
            _remove_transaction_marker(target)
            return "rolled_forward"
        if not target_exists and backup_complete and not staging_complete:
            _rollback_private_audit(
                audit=audit,
                staging=audit_staging,
                backup=audit_backup,
            )
            _rollback_staged_release(
                target=target,
                staging=staging,
                backup=backup,
            )
            _remove_transaction_marker(target)
            return "rolled_back"
        raise api.FaultsrcPackageError(
            "ambiguous interrupted release transaction: release backup operation is not recoverable"
        )

    if phase == "release_backed_up":
        if not target_exists and staging_complete and backup_complete:
            _prepare_private_audit_promotion(
                audit=audit,
                staging=audit_staging,
            )
            _promote_staged_release(
                target=target,
                staging=staging,
                backup=backup,
            )
            _cleanup_private_audit_promotion(
                staging=audit_staging,
                backup=audit_backup,
            )
            _remove_transaction_marker(target)
            return "rolled_forward"
        if not target_exists and backup_complete and not staging_complete:
            _rollback_private_audit(
                audit=audit,
                staging=audit_staging,
                backup=audit_backup,
            )
            _rollback_staged_release(
                target=target,
                staging=staging,
                backup=backup,
            )
            _remove_transaction_marker(target)
            return "rolled_back"
        if target_complete and backup is not None and _path_exists(backup):
            if staging is not None and _path_exists(staging):
                raise api.FaultsrcPackageError(
                    "ambiguous interrupted release transaction: target and staging both present"
                )
            _prepare_private_audit_promotion(
                audit=audit,
                staging=audit_staging,
            )
            _remove_path(backup)
            _cleanup_private_audit_promotion(
                staging=audit_staging,
                backup=audit_backup,
            )
            _remove_transaction_marker(target)
            return "rolled_forward"
        if (
            target_complete
            and (backup is None or not _path_exists(backup))
            and staging_complete
        ):
            _rollback_private_audit(
                audit=audit,
                staging=audit_staging,
                backup=audit_backup,
            )
            _remove_staging_tree(staging)
            _remove_transaction_marker(target)
            return "rolled_back"
        raise api.FaultsrcPackageError(
            "ambiguous interrupted release transaction: release backup state is not recoverable"
        )

    if phase == "release_installing":
        if target_complete:
            _prepare_private_audit_promotion(
                audit=audit,
                staging=audit_staging,
            )
            if backup is not None and _path_exists(backup):
                _remove_path(backup)
            _remove_staging_tree(staging)
            _cleanup_private_audit_promotion(
                staging=audit_staging,
                backup=audit_backup,
            )
            _remove_transaction_marker(target)
            return "rolled_forward"
        if not target_exists and backup is None and staging_complete:
            _prepare_private_audit_promotion(
                audit=audit,
                staging=audit_staging,
            )
            _promote_staged_release(
                target=target,
                staging=staging,
                backup=None,
            )
            _cleanup_private_audit_promotion(
                staging=audit_staging,
                backup=audit_backup,
            )
            _remove_transaction_marker(target)
            return "rolled_forward"
        if not target_exists and backup_complete and staging_complete:
            _prepare_private_audit_promotion(
                audit=audit,
                staging=audit_staging,
            )
            _promote_staged_release(
                target=target,
                staging=staging,
                backup=backup,
            )
            _cleanup_private_audit_promotion(
                staging=audit_staging,
                backup=audit_backup,
            )
            _remove_transaction_marker(target)
            return "rolled_forward"
        raise api.FaultsrcPackageError(
            "ambiguous interrupted release transaction: release install operation is not recoverable"
        )

    # Prepared transactions have not committed the release swap. Preserve an
    # existing complete target and discard only a provably incomplete staging.
    if target_complete:
        if backup is not None and _path_exists(backup):
            raise api.FaultsrcPackageError(
                "ambiguous interrupted release transaction: target and backup both present"
            )
        _rollback_private_audit(
            audit=audit,
            staging=audit_staging,
            backup=audit_backup,
        )
        if staging is not None and _path_exists(staging):
            if not staging_complete:
                raise api.FaultsrcPackageError(
                    "ambiguous interrupted release transaction: staged package is incomplete"
                )
            _remove_staging_tree(staging)
        _remove_transaction_marker(target)
        return "rolled_back"
    if not target_exists and backup_complete and not staging_complete:
        _rollback_private_audit(
            audit=audit,
            staging=audit_staging,
            backup=audit_backup,
        )
        _rollback_staged_release(
            target=target,
            staging=staging,
            backup=backup,
        )
        _remove_transaction_marker(target)
        return "rolled_back"
    if not target_exists and staging_complete and backup is None:
        _prepare_private_audit_promotion(
            audit=audit,
            staging=audit_staging,
        )
        _promote_staged_release(
            target=target,
            staging=staging,
            backup=None,
        )
        _cleanup_private_audit_promotion(
            staging=audit_staging,
            backup=audit_backup,
        )
        _remove_transaction_marker(target)
        return "rolled_forward"
    raise api.FaultsrcPackageError(
        "ambiguous interrupted release transaction: prepared state is not recoverable"
    )


def recover_release_directory(
    target: Path,
    *,
    lock: bool = True,
) -> dict[str, Any]:
    """Recover an interrupted release transaction at ``target``."""
    target = _canonical_path(target)
    lock_target = target.parent / f".{target.name}.release"
    if lock:
        with ledger_lock(lock_target):
            action = _recover_release_transaction(target)
    else:
        action = _recover_release_transaction(target)
    return _recovery_result(action)


def _validate_private_audit_tree(root: Path) -> None:
    if root.is_symlink() or not root.is_dir():
        raise OSError(f"private audit path must be a directory: {root}")
    for current, directories, files in os.walk(
        str(root),
        topdown=True,
        followlinks=False,
    ):
        current_path = Path(current)
        for name in list(directories) + list(files):
            path = current_path / name
            try:
                mode = path.lstat().st_mode
            except OSError as error:
                raise OSError(f"cannot inspect private audit entry: {path}") from error
            if stat_module.S_ISLNK(mode):
                raise OSError(f"private audit tree contains symlink: {path}")
            if name in directories and not stat_module.S_ISDIR(mode):
                raise OSError(f"private audit tree contains a non-directory: {path}")
            if name in files and not stat_module.S_ISREG(mode):
                raise OSError(f"private audit tree contains a non-regular file: {path}")


def _audit_report_path(audit: Path, name: str) -> Path:
    root = audit.resolve(strict=False)
    candidate = (audit / name).resolve(strict=False)
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise OSError(f"private audit report path escapes audit directory: {candidate}") from error
    return candidate


def _write_private_audit(
    audit: Path,
    *,
    dedup_report: Mapping[str, Any],
    private_quality_report: Mapping[str, Any],
    counterfactual_report: Mapping[str, Any],
    consistency_report: Mapping[str, Any],
    effective: Sequence[FaultScenario],
    spec: ScenarioSpec,
) -> None:
    audit.mkdir(parents=True, exist_ok=True)
    _audit_report_path(audit, "dedup_report.json").write_bytes(
        _json_bytes(dedup_report)
    )
    _audit_report_path(audit, "quality_report_private.json").write_bytes(
        _json_bytes(private_quality_report)
    )
    _audit_report_path(audit, "counterfactual_records.json").write_bytes(
        _json_bytes(counterfactual_report)
    )
    _audit_report_path(audit, "forward_consistency_records.json").write_bytes(
        _json_bytes(consistency_report)
    )
    trace.write_private_traces(
        _audit_report_path(audit, trace.TRACE_DIRNAME),
        effective,
        spec,
    )


def _stage_private_audit(
    *,
    target: Path,
    staging_release: Path,
    private_audit_dir: Optional[str],
    dedup_report: Mapping[str, Any],
    private_quality_report: Mapping[str, Any],
    counterfactual_report: Mapping[str, Any],
    consistency_report: Mapping[str, Any],
    effective: Sequence[FaultScenario],
    spec: ScenarioSpec,
) -> Optional[Path]:
    """Return an external audit staging directory, if one is required."""
    if private_audit_dir is None:
        return None

    audit = _canonical_path(private_audit_dir)
    target_root = _canonical_path(target)
    staging_root = _canonical_path(staging_release)
    protected_paths = (
        target_root,
        staging_root,
        staging_root.parent,
        _transaction_marker_path(target_root),
        target_root.parent / f".{target_root.name}.release",
    )
    for protected in protected_paths:
        if _same_path(audit, protected):
            raise api.FaultsrcPackageError(
                "private audit path overlaps a protected release transaction "
                f"path: audit={audit}, protected={protected}"
            )
        if _is_path_ancestor(audit, protected):
            raise api.FaultsrcPackageError(
                "private audit path is an ancestor of the release target or "
                f"staging path: audit={audit}, protected={protected}"
            )

    if (
        audit.parent == target_root.parent
        and audit.name.startswith(
            (f".{target_root.name}.backup-", f".{target_root.name}.staging-")
        )
    ):
        raise api.FaultsrcPackageError(
            "private audit path collides with a release transaction path: "
            f"audit={audit}, target={target_root}"
        )

    relative = _path_relative_to(audit, target_root)

    if relative is not None:
        reserved_members = {
            "package",
            "package.zip",
            "release.json",
            "quality_report.json",
            "data_card.md",
            "oracle.jsonl",
            "oracle.pin.json",
        }
        if relative == Path("."):
            raise api.FaultsrcPackageError(
                "private audit path must not equal the release target: "
                f"audit={audit}, target={target_root}"
            )
        reserved = next(
            (
                member
                for member in reserved_members
                if relative.parts[0] == member
            ),
            None,
        )
        if reserved is not None:
            raise api.FaultsrcPackageError(
                "private audit path overlaps a reserved release member: "
                f"audit={audit}, reserved release member={reserved}"
            )
        staged_audit = staging_root / relative
        _write_private_audit(
            staged_audit,
            dedup_report=dedup_report,
            private_quality_report=private_quality_report,
            counterfactual_report=counterfactual_report,
            consistency_report=consistency_report,
            effective=effective,
            spec=spec,
        )
        return None

    if _path_exists(audit):
        _validate_private_audit_tree(audit)
    else:
        audit.parent.mkdir(parents=True, exist_ok=True)
    staged_audit = Path(
        tempfile.mkdtemp(
            dir=str(audit.parent),
            prefix=f".{audit.name}.staging-",
        )
    )
    try:
        if _path_exists(audit):
            shutil.copytree(audit, staged_audit, dirs_exist_ok=True, symlinks=False)
        _write_private_audit(
            staged_audit,
            dedup_report=dedup_report,
            private_quality_report=private_quality_report,
            counterfactual_report=counterfactual_report,
            consistency_report=consistency_report,
            effective=effective,
            spec=spec,
        )
        return staged_audit
    except Exception:
        _remove_path_quiet(staged_audit)
        raise


def _rollback_installed_path(
    target: Path,
    backup: Optional[Path],
    *,
    installed: bool,
) -> Optional[Exception]:
    try:
        if installed and _path_exists(target):
            _remove_path(target)
        if backup is not None and _path_exists(backup):
            _replace_path(backup, target)
        return None
    except Exception as error:  # pragma: no cover - exercised by OS failures
        return error


def _publish_staged_release(
    *,
    staging_release: Path,
    target: Path,
    staging_audit: Optional[Path],
    audit: Optional[Path],
) -> None:
    """Swap a fully built release into place with same-volume renames.

    Directory replacement is not a single atomic primitive on all supported
    filesystems. The release lock serializes writers; a durable marker records
    the swap so an interrupted process can recover on the next publication.
    Any handled failure restores both the release and an external audit
    directory.
    """
    audit_backup: Optional[Path] = None
    audit_installed = False
    release_backup: Optional[Path] = None
    release_installed = False
    transaction_payload: Optional[dict[str, Any]] = None

    if _path_exists(target):
        try:
            target_mode = target.lstat().st_mode
        except OSError as error:
            raise api.FaultsrcPackageError(
                f"release target cannot be inspected: {target}"
            ) from error
        if not stat_module.S_ISDIR(target_mode):
            raise api.FaultsrcPackageError(
                f"release target must be a real directory: {target}"
            )
    if _path_exists(staging_release) and staging_release.is_symlink():
        raise api.FaultsrcPackageError(
            f"staged release must not be a symlink: {staging_release}"
        )
    if staging_audit is not None and _path_exists(staging_audit):
        if staging_audit.is_symlink():
            raise api.FaultsrcPackageError(
                f"staged private audit must not be a symlink: {staging_audit}"
            )

    if _path_exists(target):
        release_backup = _new_sibling_path(target, "backup")
    if staging_audit is not None and audit is not None and _path_exists(audit):
        audit_backup = _new_sibling_path(audit, "backup")

    transaction_payload = {
        "schemaVersion": _RELEASE_TRANSACTION_SCHEMA,
        "phase": "prepared",
        "target": str(target.absolute()),
        "staging": str(staging_release.absolute()),
        "backup": (
            str(release_backup.absolute())
            if release_backup is not None
            else None
        ),
        "audit": str(audit.absolute()) if audit is not None else None,
        "auditStaging": (
            str(staging_audit.absolute())
            if staging_audit is not None
            else None
        ),
        "auditBackup": (
            str(audit_backup.absolute())
            if audit_backup is not None
            else None
        ),
    }
    _write_transaction_marker(target, transaction_payload)

    try:
        if staging_audit is not None and audit is not None:
            if _path_exists(audit):
                if audit_backup is None:
                    raise api.FaultsrcPackageError(
                        "audit backup path is required when replacing an existing audit"
                    )
                _replace_path(audit, audit_backup)
            _replace_path(staging_audit, audit)
            audit_installed = True

        if _path_exists(target):
            if release_backup is None:
                raise api.FaultsrcPackageError(
                    "release backup path is required when replacing an existing release"
                )
            transaction_payload = _set_transaction_phase(
                target,
                transaction_payload,
                "release_backing_up",
            )
            _replace_path(target, release_backup)
            transaction_payload = _set_transaction_phase(
                target,
                transaction_payload,
                "release_backed_up",
            )
        transaction_payload = _set_transaction_phase(
            target,
            transaction_payload,
            "release_installing",
        )
        _replace_path(staging_release, target)
        release_installed = True
        transaction_payload = _set_transaction_phase(
            target,
            transaction_payload,
            "release_installed",
        )
    except Exception as error:
        rollback_errors = []
        release_rollback_error = _rollback_installed_path(
            target,
            release_backup,
            installed=release_installed,
        )
        if release_rollback_error is not None:
            rollback_errors.append(
                f"release rollback failed: {release_rollback_error}"
            )
        if staging_audit is not None and audit is not None:
            audit_rollback_error = _rollback_installed_path(
                audit,
                audit_backup,
                installed=audit_installed,
            )
            if audit_rollback_error is not None:
                rollback_errors.append(
                    f"audit rollback failed: {audit_rollback_error}"
                )
        if rollback_errors:
            if transaction_payload is not None:
                _write_transaction_marker(target, transaction_payload)
            raise api.FaultsrcPackageError(
                "release commit failed and rollback was incomplete: "
                f"{error}; {'; '.join(rollback_errors)}"
            ) from error
        _remove_transaction_marker(target, strict=False)
        raise
    else:
        if transaction_payload is not None:
            transaction_payload = _set_transaction_phase(
                target,
                transaction_payload,
                "promoted",
            )
        cleanup_complete = True
        for backup in (release_backup, audit_backup):
            if backup is not None:
                try:
                    _remove_path(backup)
                except OSError:
                    cleanup_complete = False
        if cleanup_complete:
            _remove_transaction_marker(target, strict=False)


def _release_source_anchors(
    scenarios: Sequence[FaultScenario],
) -> tuple:
    anchors = []
    seen = set()

    def add(anchor) -> None:
        if anchor in seen:
            return
        seen.add(anchor)
        anchors.append(anchor)

    for scenario in scenarios:
        for step in scenario.chain.steps:
            add(step.evidence)
    return tuple(anchors)


def _verify_release_sources(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    source_checkout_roots: Optional[Mapping[str, str | Path]],
) -> None:
    if source_checkout_roots is None:
        raise api.FaultsrcPackageError(
            "source checkout mapping is required for a final release"
        )
    try:
        verify_source_pins(
            spec.pins,
            source_checkout_roots,
            _release_source_anchors(scenarios),
        )
    except (TypeError, ValueError) as error:
        raise api.FaultsrcPackageError(
            f"source checkout verification failed: {error}"
        ) from error


def _validate_effective_shipped_dedup(
    effective: Sequence[FaultScenario],
) -> dict[str, Any]:
    """Fail closed when holdout perturbation creates duplicate shipped content."""
    report = dedup.run_dedup(effective)
    duplicate_groups = report["duplicate_groups"]
    if duplicate_groups:
        raise api.FaultsrcPackageError(
            "shipped/effective duplicate content detected after holdout "
            f"perturbation: {duplicate_groups}"
        )
    return report


def _effective_expert_review(
    release_mode: str,
    expert_review: Optional[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """Apply release-mode policy before the package build and gates run."""
    if expert_review is not None and not isinstance(expert_review, Mapping):
        raise api.FaultsrcPackageError(
            "expert_review must be a JSON object when provided"
        )
    if release_mode == "candidate":
        return dict(expert_review) if expert_review is not None else None
    effective = (
        dict(expert_review)
        if expert_review is not None
        else {"mode": "waived", "sampleRate": 0.0}
    )
    effective["requireContentDigest"] = True
    return effective


def write_release(
    release_dir: str,
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    ref_id: str,
    version: int = 1,
    seed: int = 42,
    strategies: Optional[Mapping[str, str]] = None,
    split_plan: Optional[Mapping[str, Any]] = None,
    expert_review: Optional[Mapping[str, Any]] = None,
    expert_evidence_path: Optional[str] = None,
    negative_controls: Optional[Mapping[str, Any]] = None,
    private_audit_dir: Optional[str] = None,
    catalog_validator: Optional[
        Callable[[Sequence[FaultScenario], ScenarioSpec], None]
    ] = None,
    release_mode: str = "candidate",
    publish: bool = False,
    reproduction_only: bool = False,
    source_checkout_roots: Optional[Mapping[str, str | Path]] = None,
    provenance: Optional[Mapping[str, Any]] = None,
    pass_score: float = PASS_SCORE,
) -> dict[str, Any]:
    if release_mode not in {"candidate", "final"}:
        raise api.FaultsrcPackageError(
            f"release_mode must be 'candidate' or 'final', got {release_mode!r}"
        )
    if publish and release_mode != "final":
        raise api.FaultsrcPackageError(
            "cannot publish a release built with "
            f"release_mode={release_mode!r}"
        )
    if publish and reproduction_only:
        raise api.FaultsrcPackageError(
            "reproduction-only builds cannot be published"
        )
    effective_expert_review = _effective_expert_review(
        release_mode,
        expert_review,
    )
    stage = resolve_catalog_stage(scenarios)
    latest_stage = stage_registry()[-1]
    if release_mode == "final" and stage is not latest_stage:
        raise api.FaultsrcPackageError(
            f"complete {latest_stage.stage_id} manifest required for a final release"
        )
    if catalog_validator is not None:
        validator = catalog_validator
    elif stage is not None:
        validator = stage.catalog_validator
    else:
        validator = validate_s0_catalog
    validator_name = getattr(validator, "__name__", "catalog_validator")
    if stage is not None:
        try:
            stage.manifest_validator(
                scenarios,
                spec,
                require_complete=release_mode == "final",
            )
        except ValueError as error:
            raise api.FaultsrcPackageError(
                f"manifest delta gate failed: {error}"
            ) from error
    if release_mode == "final":
        strict_validator = (
            stage.catalog_validator if stage is not None else validate_s0_catalog
        )
        try:
            strict_validator(scenarios, spec)
            if validator is not strict_validator:
                validator(scenarios, spec)
        except ValueError as error:
            raise api.FaultsrcPackageError(
                f"final catalog gate failed: {error}"
            ) from error
        coverage = {
            "passed": True,
            "basis": f"{validator_name}: complete final catalog validated",
        }
    else:
        try:
            validator(scenarios, spec)
            coverage = {
                "passed": True,
                "basis": f"{validator_name}: catalog budget met",
            }
        except ValueError as error:
            coverage = {
                "passed": False,
                "basis": f"{validator_name}: {error}",
            }
    if release_mode == "final":
        if split_plan is None:
            raise api.FaultsrcPackageError(
                "final release requires an explicit split_plan"
            )
        try:
            validate_split_plan(
                split_plan,
                scenarios,
                require_strict_quota=True,
            )
        except ValueError as error:
            raise api.FaultsrcPackageError(
                "final release split plan failed strict quota validation: "
                f"{error}"
            ) from error
        _verify_release_sources(scenarios, spec, source_checkout_roots)

    if provenance is None:
        provenance = provenance_builder.build_provenance(
            scenarios,
            spec,
            recipe_name=ref_id,
            seed=seed,
            strategies=strategies,
            expert_evidence_path=expert_evidence_path,
        )

    dedup_report = dedup.run_dedup(scenarios)
    if dedup_report["duplicate_groups"]:
        raise api.FaultsrcPackageError(
            "duplicate canonical content detected (dedup hard gate): "
            f"{dedup_report['duplicate_groups']}"
        )

    kwargs = dict(
        ref_id=ref_id,
        version=version,
        seed=seed,
        strategies=strategies,
        split_plan=split_plan,
        expert_review=effective_expert_review,
        expert_evidence_path=expert_evidence_path,
        scenario_validator=validate_combined_scenario,
        provenance=provenance,
        pass_score=pass_score,
        project_public=False,
        require_strict_quota=release_mode == "final",
    )
    bundle = api.build_package(scenarios, spec, **kwargs)
    rebuild = api.build_package(scenarios, spec, **kwargs)
    identical = (
        bundle.files == rebuild.files
        and bundle.zip_bytes == rebuild.zip_bytes
        and bundle.asset_sha256 == rebuild.asset_sha256
    )
    determinism = {
        "builds": 2,
        "identical": identical,
        "asset_sha256": bundle.asset_sha256,
    }
    if not identical:
        raise api.FaultsrcPackageError(
            "Determinism gate failed: identical frozen inputs produced "
            "different package bytes"
        )
    # Reports must describe the shipped bytes: holdout tasks ship perturbed.
    effective = (
        variants.perturb_holdout(scenarios, split_plan)
        if split_plan is not None
        else list(scenarios)
    )
    _ = _validate_effective_shipped_dedup(effective)
    shipped = copy.deepcopy(bundle)
    api.project_public_surface(
        shipped,
        task_families={
            scenario.scenario_id: scenario.family for scenario in effective
        },
        require_split=release_mode == "final",
    )
    api.attach_oracle_sidecars(shipped, effective)
    determinism["asset_sha256"] = shipped.asset_sha256

    cf_report = counterfactual.run_catalog(effective)
    fc_report = consistency.run_catalog(effective)
    report = quality.build_quality_report(
        effective,
        spec,
        shipped,
        split_plan,
        internal_bundle=bundle,
        counterfactual_report=cf_report,
        determinism=determinism,
        negative_controls=negative_controls,
        coverage=coverage,
        consistency_report=fc_report,
        release_mode=release_mode,
    )
    public = report["public"]
    if public["quality_levels"]["G1"] != "passed":
        raise api.FaultsrcPackageError(
            "G1 structural validity is conditional; refusing to write a release"
        )
    leakage = next(
        (gate for gate in public["gates"] if gate["gate"] == "Leakage"),
        None,
    )
    if leakage is None or (
        leakage["failed"] != 0
        or leakage["skipped_or_unexecuted"] != 0
        or leakage["applicable_total"] != len(scenarios)
        or leakage["pass_rate"] != 1.0
    ):
        raise api.FaultsrcPackageError(
            "Leakage gate failed or was incomplete; refusing to write a release"
        )
    public["digests"]["content_digest"] = shipped.content_digest
    public["digests"]["asset_sha256"] = shipped.asset_sha256
    publication_readiness = evaluate_publication_readiness(
        public,
        release_mode=release_mode,
    )
    if (
        release_mode == "final"
        and not reproduction_only
        and not publication_readiness["publishable"]
    ):
        blockers = "; ".join(publication_readiness["blockers"])
        raise api.FaultsrcPackageError(
            f"final release readiness is not satisfied: {blockers}"
        )
    public["publication_readiness"] = publication_readiness
    quality_summary = {
        "release_grade": public["release_grade"],
        "quality_levels": public["quality_levels"],
    }
    target = Path(release_dir).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_target = target.parent / f".{target.name}.release"
    with ledger_lock(lock_target):
        _ = _recover_release_transaction(target)
        staging_parent = Path(
            tempfile.mkdtemp(
                dir=str(target.parent),
                prefix=f".{target.name}.staging-",
            )
        )
        staging_release = staging_parent / "release"
        staging_audit: Optional[Path] = None
        try:
            quality_bytes = _json_bytes(public)
            quality_report_sha256 = hashlib.sha256(
                quality_bytes
            ).hexdigest()
            record = env_package.write_release(
                str(staging_release),
                shipped,
                extra_record={
                    "provenance": dict(provenance),
                    "oracle_sha256": hashlib.sha256(
                        shipped.sidecars["oracle.jsonl"]
                    ).hexdigest(),
                    "quality": quality_summary,
                    "release_mode": release_mode,
                    "publishable": publication_readiness["publishable"],
                    "publication_readiness": publication_readiness,
                    "quality_report_sha256": quality_report_sha256,
                },
            )
            (staging_release / "quality_report.json").write_bytes(
                quality_bytes
            )
            (staging_release / "data_card.md").write_text(
                quality.build_data_card(public, spec), encoding="utf-8"
            )
            staging_audit = _stage_private_audit(
                target=target,
                staging_release=staging_release,
                private_audit_dir=private_audit_dir,
                dedup_report=dedup_report,
                private_quality_report=report["private"],
                counterfactual_report=cf_report,
                consistency_report=fc_report,
                effective=effective,
                spec=spec,
            )
            _validate_release_content(
                staging_release,
                expected_ref_id=ref_id,
                expected_version=version,
                require_publishable=not reproduction_only,
            )
        except Exception as error:
            _remove_path_quiet(staging_parent)
            if staging_audit is not None:
                _remove_path_quiet(staging_audit)
            raise api.FaultsrcPackageError(
                f"release staging failed: {error}"
            ) from error

        audit = (
            _canonical_path(private_audit_dir)
            if staging_audit is not None and private_audit_dir is not None
            else None
        )
        try:
            _publish_staged_release(
                staging_release=staging_release,
                target=target,
                staging_audit=staging_audit,
                audit=audit,
            )
        except Exception as error:
            _remove_path_quiet(staging_parent)
            if staging_audit is not None:
                _remove_path_quiet(staging_audit)
            if isinstance(error, api.FaultsrcPackageError):
                raise
            raise api.FaultsrcPackageError(
                f"release commit failed: {error}"
            ) from error
        finally:
            _remove_path_quiet(staging_parent)
            if staging_audit is not None:
                _remove_path_quiet(staging_audit)

    record["assetDir"] = str(target / "package")
    return {
        "release": record,
        "release_grade": public["release_grade"],
        "quality_levels": public["quality_levels"],
        "determinism": determinism,
        "release_mode": release_mode,
    }


__all__ = ["recover_release_directory", "write_release"]
