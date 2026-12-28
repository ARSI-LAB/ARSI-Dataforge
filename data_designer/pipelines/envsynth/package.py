"""Assemble, fingerprint, write and reload Gym-native environment bundles.

The package root follows Gym's ``package_loader`` schema.  DataForge
audit material (rich draft tasks, anchors, gates, source provenance) lives under
``audit/`` and is ignored by Gym but covered by the Gym fingerprint.

Determinism rules:
  * ``manifest.fingerprint`` is Gym's 16-hex canonical-json fingerprint.
  * ``asset_sha256`` is the SHA-256 of the deterministic zip (including manifest).
  * Absolute user-data paths never enter the package; only doc ids and SHAs do.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from data_designer.pipelines.envsynth import grounding
from data_designer.pipelines.envsynth import gym_contract
from data_designer.pipelines.envsynth.domain_adapters import (
    DomainAdapterError,
    adapt_environment,
    resolve_domain_adapter,
)
from data_designer.pipelines.envsynth.environment_model import (
    METADATA_DANGEROUS_ACTIONS,
    METADATA_DOMAIN_SCHEMA_VERSION,
    METADATA_GLOSSARY,
    EnvironmentModel,
)
from data_designer.pipelines.envsynth.package_identity import (
    DEFAULT_MAX_STEPS,
    compute_content_digest,
    compute_fingerprint,
    project_manifest,
)
from data_designer.pipelines.envsynth.profile_compilers import (
    CompileContext,
    ProfileCompileError,
    ProfileCompiler,
    get_profile_compiler,
    supported_profiles,
)
from data_designer.pipelines.envsynth.redaction import (
    redact,
    redact_json_text,
    redact_text,
    sanitize_record,
)
from data_designer.pipelines.envsynth.serialization import (
    json_bytes as _json_bytes,
    jsonl_bytes as _jsonl_bytes,
    yaml_bytes as _yaml_bytes,
)
PACKAGE_SCHEMA_VERSION = "gym-env-package-v1"
ENV_SPEC_SCHEMA_VERSION = "env-spec-v2"
RULES_SCHEMA_VERSION = "rules-v1"
EVENT_MODEL_SCHEMA_VERSION = "event-model-v1"
TASK_SCHEMA_VERSION = "env-task-v1"
RELEASE_SCHEMA_VERSION = "env-release-v1"
GENERATOR_NAME = "envsynth"
ZIP_NAME = "package.zip"
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_AUDIT_PREFIX = "audit/"
_RESERVED_COMPILER_FILES = frozenset({"manifest.json", "tasks.jsonl"})
MAX_PACKAGE_MEMBERS = 10_000
MAX_PACKAGE_MEMBER_BYTES = 64 * 1024 * 1024
MAX_PACKAGE_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_PACKAGE_COMPRESSED_BYTES = 256 * 1024 * 1024


class EnvPackageError(RuntimeError):
    """Package build, validation or write failure."""


def _validated_package_path(path: Any) -> str:
    if not isinstance(path, str) or not path:
        raise EnvPackageError("package file path must be a non-empty string")
    if "\x00" in path or "\\" in path:
        raise EnvPackageError(f"package file path is invalid: {path!r}")
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        raise EnvPackageError(f"package file path must be relative: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise EnvPackageError(f"package file path escapes its root: {path!r}")
    return path


def _validated_zip_member_path(path: str) -> str:
    if not isinstance(path, str) or not path:
        raise EnvPackageError("zip member path must be a non-empty string")
    candidate = path[:-1] if path.endswith("/") else path
    if "\x00" in candidate or "\\" in candidate:
        raise EnvPackageError(f"zip member path is invalid: {path!r}")
    if candidate.startswith("/") or re.match(r"^[A-Za-z]:", candidate):
        raise EnvPackageError(f"zip member path must be relative: {path!r}")
    parts = candidate.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise EnvPackageError(f"zip member path escapes its root: {path!r}")
    return candidate


def _validated_zip_members(
    archive: zipfile.ZipFile,
    *,
    max_members: int,
    max_member_bytes: int,
    max_uncompressed_bytes: int,
) -> List[tuple[zipfile.ZipInfo, str]]:
    if max_members < 1 or max_member_bytes < 1 or max_uncompressed_bytes < 1:
        raise ValueError("zip safety limits must be positive")
    members = archive.infolist()
    if len(members) > max_members:
        raise EnvPackageError(
            "zip member count {} exceeds limit {}".format(len(members), max_members)
        )
    total_uncompressed = sum(max(0, member.file_size) for member in members)
    if total_uncompressed > max_uncompressed_bytes:
        raise EnvPackageError(
            "zip uncompressed size {} exceeds limit {}".format(
                total_uncompressed, max_uncompressed_bytes
            )
        )
    seen: Dict[str, str] = {}
    validated: List[tuple[zipfile.ZipInfo, str]] = []
    for member in members:
        relative = _validated_zip_member_path(member.filename)
        mode = (member.external_attr >> 16) & 0xFFFF
        if member.is_dir() or stat.S_ISDIR(mode) or member.external_attr & 0x10:
            raise EnvPackageError(f"zip member is a directory: {relative!r}")
        normalized = relative.casefold()
        if normalized in seen:
            original = seen[normalized]
            if original == relative:
                raise EnvPackageError(f"zip contains duplicate member: {relative!r}")
            raise EnvPackageError(
                "zip member path case-insensitive collision: "
                f"{original!r} and {relative!r}"
            )
        seen[normalized] = relative
        if member.flag_bits & 0x1:
            raise EnvPackageError(f"zip member is encrypted: {relative!r}")
        if stat.S_ISLNK(mode):
            raise EnvPackageError(f"zip member is a symlink: {relative!r}")
        if member.file_size > max_member_bytes:
            raise EnvPackageError(
                "zip member {!r} size {} exceeds limit {}".format(
                    relative, member.file_size, max_member_bytes
                )
            )
        validated.append((member, relative))
    for normalized, relative in seen.items():
        parts = normalized.split("/")
        for index in range(1, len(parts)):
            ancestor = "/".join(parts[:index])
            if ancestor in seen:
                raise EnvPackageError(
                    "zip member path file/directory collision: "
                    f"{seen[ancestor]!r} and {relative!r}"
                )
    return validated


def read_env_package_zip_bytes(
    data: bytes,
    *,
    max_members: int = MAX_PACKAGE_MEMBERS,
    max_member_bytes: int = MAX_PACKAGE_MEMBER_BYTES,
    max_uncompressed_bytes: int = MAX_PACKAGE_UNCOMPRESSED_BYTES,
    max_compressed_bytes: int = MAX_PACKAGE_COMPRESSED_BYTES,
) -> Dict[str, bytes]:
    """Read safe ZIP members with hard limits on both stored and expanded bytes.

    This intentionally performs no package-semantic validation so callers can
    apply their own manifest/task contracts while sharing the same ZIP reader.
    """
    if (
        max_members < 1
        or max_member_bytes < 1
        or max_uncompressed_bytes < 1
        or max_compressed_bytes < 1
    ):
        raise ValueError("zip safety limits must be positive")
    if not isinstance(data, bytes):
        raise TypeError("env package zip data must be bytes")
    if len(data) > max_compressed_bytes:
        raise EnvPackageError(
            "zip compressed size {} exceeds limit {}".format(
                len(data), max_compressed_bytes
            )
        )
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = _validated_zip_members(
                archive,
                max_members=max_members,
                max_member_bytes=max_member_bytes,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
            files: Dict[str, bytes] = {}
            total_read = 0
            for member, relative in members:
                chunks: List[bytes] = []
                member_read = 0
                with archive.open(member) as source:
                    while True:
                        request = min(
                            1024 * 1024,
                            max_member_bytes - member_read + 1,
                            max_uncompressed_bytes - total_read + 1,
                        )
                        chunk = source.read(request)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        member_read += len(chunk)
                        total_read += len(chunk)
                        if member_read > max_member_bytes:
                            raise EnvPackageError(
                                "zip member {!r} expanded size exceeds limit {}".format(
                                    relative, max_member_bytes
                                )
                            )
                        if total_read > max_uncompressed_bytes:
                            raise EnvPackageError(
                                "zip uncompressed size exceeds limit {}".format(
                                    max_uncompressed_bytes
                                )
                            )
                if member_read != member.file_size:
                    raise EnvPackageError(
                        "zip member {!r} expanded size does not match its "
                        "directory metadata".format(relative)
                    )
                files[relative] = b"".join(chunks)
            return files
    except EnvPackageError:
        raise
    except (
        EOFError,
        OSError,
        RuntimeError,
        ValueError,
        NotImplementedError,
        zipfile.BadZipFile,
        zlib.error,
    ) as error:
        raise EnvPackageError(f"env package zip is unreadable: {error}") from error


def _validate_loaded_package(
    manifest: Any,
    files: Dict[str, bytes],
    *,
    expected_profile: Optional[str] = None,
    expected_result_contract: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
    if not isinstance(manifest, dict):
        raise EnvPackageError("env package manifest must be an object")
    for key in ("ref_id", "fingerprint", "profile"):
        if manifest.get(key) in (None, ""):
            raise EnvPackageError("env package manifest is missing field {}".format(key))
    if expected_profile is not None and manifest.get("profile") != expected_profile:
        raise EnvPackageError(
            "env package profile mismatch: expected {!r}, got {!r}".format(
                expected_profile, manifest.get("profile")
            )
        )
    if (
        expected_result_contract is not None
        and manifest.get("result_contract") != expected_result_contract
    ):
        raise EnvPackageError(
            "env package result_contract mismatch: expected {!r}, got {!r}".format(
                expected_result_contract, manifest.get("result_contract")
            )
        )
    if (
        manifest.get("profile") not in supported_profiles()
        and manifest.get("profile") != "neutral"
    ):
        raise EnvPackageError(
            "env package profile is not registered: {}".format(manifest.get("profile"))
        )
    if "tasks.jsonl" not in files:
        raise EnvPackageError("env package is missing tasks.jsonl")
    if "fs/snapshot.jsonl" not in files:
        raise EnvPackageError("env package is missing fs/snapshot.jsonl")
    expected_tasks_sha256 = manifest.get("tasks_sha256")
    if expected_tasks_sha256 is not None:
        if (
            not isinstance(expected_tasks_sha256, str)
            or len(expected_tasks_sha256) != 64
            or any(
                character not in "0123456789abcdefABCDEF"
                for character in expected_tasks_sha256
            )
        ):
            raise EnvPackageError(
                "env package manifest.tasks_sha256 must be a 64-character "
                "SHA-256 digest"
            )
        actual_tasks_sha256 = _sha256(files["tasks.jsonl"])
        if expected_tasks_sha256.lower() != actual_tasks_sha256:
            raise EnvPackageError(
                "env package manifest.tasks_sha256 does not match tasks.jsonl"
            )
    fingerprint = compute_fingerprint(
        str(manifest["ref_id"]),
        "1",
        str(manifest["profile"]),
        files,
    )
    if manifest.get("fingerprint") != fingerprint:
        raise EnvPackageError(
            "env package content fingerprint mismatch: manifest={} actual={}".format(
                manifest.get("fingerprint"), fingerprint
            )
        )
    return manifest, files


def _directory_package_files(
    root: Path,
    *,
    max_members: int = MAX_PACKAGE_MEMBERS,
    max_member_bytes: int = MAX_PACKAGE_MEMBER_BYTES,
    max_uncompressed_bytes: int = MAX_PACKAGE_UNCOMPRESSED_BYTES,
) -> Dict[str, bytes]:
    paths: List[Path] = []
    for directory, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current = Path(directory)
        for name in list(dirnames) + filenames:
            path = current / name
            if path.is_symlink():
                raise EnvPackageError(
                    "env package path is a symlink: {}".format(
                        path.relative_to(root)
                    )
                )
        paths.extend(current / name for name in filenames)
    if len(paths) > max_members:
        raise EnvPackageError(
            "env package file count {} exceeds limit {}".format(
                len(paths), max_members
            )
        )
    files: Dict[str, bytes] = {}
    total = 0
    for path in sorted(paths, key=lambda item: str(item.relative_to(root))):
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise EnvPackageError(
                "env package path escapes its root: {}".format(path.relative_to(root))
            )
        metadata = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(metadata.st_mode):
            raise EnvPackageError(
                "env package path is not a regular file: {}".format(
                    path.relative_to(root)
                )
            )
        if metadata.st_size > max_member_bytes:
            raise EnvPackageError(
                "env package file {!r} size {} exceeds limit {}".format(
                    str(path.relative_to(root)).replace("\\", "/"),
                    metadata.st_size,
                    max_member_bytes,
                )
            )
        total += metadata.st_size
        if total > max_uncompressed_bytes:
            raise EnvPackageError(
                "env package uncompressed size {} exceeds limit {}".format(
                    total, max_uncompressed_bytes
                )
            )
        relative = str(path.relative_to(root)).replace("\\", "/")
        files[relative] = path.read_bytes()
    return files


def load_env_package_zip_bytes(
    data: bytes,
    *,
    max_members: int = MAX_PACKAGE_MEMBERS,
    max_member_bytes: int = MAX_PACKAGE_MEMBER_BYTES,
    max_uncompressed_bytes: int = MAX_PACKAGE_UNCOMPRESSED_BYTES,
    max_compressed_bytes: int = MAX_PACKAGE_COMPRESSED_BYTES,
) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
    """Read package bytes without extracting them or trusting a mutable path."""
    files = read_env_package_zip_bytes(
        data,
        max_members=max_members,
        max_member_bytes=max_member_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_compressed_bytes=max_compressed_bytes,
    )
    manifest_bytes = files.pop("manifest.json", None)
    if manifest_bytes is None:
        raise EnvPackageError("env package zip is missing manifest.json")
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise EnvPackageError(f"env package manifest is not readable: {error}") from error
    return _validate_loaded_package(manifest, files)


def load_env_package_zip(
    package_path: str | Path,
    *,
    max_members: int = MAX_PACKAGE_MEMBERS,
    max_member_bytes: int = MAX_PACKAGE_MEMBER_BYTES,
    max_uncompressed_bytes: int = MAX_PACKAGE_UNCOMPRESSED_BYTES,
    max_compressed_bytes: int = MAX_PACKAGE_COMPRESSED_BYTES,
) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
    """Read one immutable ZIP snapshot with hard safety limits."""
    requested = Path(package_path).expanduser()
    if requested.is_symlink():
        raise EnvPackageError(f"env package zip must not be a symlink: {requested}")
    resolved = requested.resolve()
    if not resolved.is_file():
        raise EnvPackageError(f"env package zip is missing: {resolved}")
    try:
        with resolved.open("rb") as source:
            data = source.read(max_compressed_bytes + 1)
    except OSError as error:
        raise EnvPackageError(f"env package zip is unreadable: {error}") from error
    return load_env_package_zip_bytes(
        data,
        max_members=max_members,
        max_member_bytes=max_member_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_compressed_bytes=max_compressed_bytes,
    )


def _validated_compiler_files(files: Any) -> Dict[str, bytes]:
    if not isinstance(files, dict):
        raise EnvPackageError("ProfileCompiler.build_files() must return an object")
    result: Dict[str, bytes] = {}
    for path, data in files.items():
        relative = _validated_package_path(path)
        if relative in _RESERVED_COMPILER_FILES or relative.startswith(_AUDIT_PREFIX):
            raise EnvPackageError(
                f"ProfileCompiler must not write reserved package path: {relative!r}"
            )
        if not isinstance(data, bytes):
            raise EnvPackageError(f"package file {relative!r} content must be bytes")
        result[relative] = data
    return result


def _validated_audit_assets(
    assets: Mapping[str, str], reserved: set[str]
) -> Dict[str, bytes]:
    """Caller-supplied audit-only text assets such as strategies and split plans.

    Keys must stay inside ``audit/`` and never collide with compiler output,
    reserved audit files, or the audit manifest written later.
    """
    if not isinstance(assets, Mapping):
        raise EnvPackageError("audit_assets must be a mapping of path -> text")
    result: Dict[str, bytes] = {}
    taken = set(reserved) | {"audit/manifest.json"}
    for path, text in assets.items():
        relative = _validated_package_path(path)
        if not relative.startswith(_AUDIT_PREFIX):
            raise EnvPackageError(
                f"audit asset path must start with 'audit/': {relative!r}"
            )
        if relative in taken:
            raise EnvPackageError(
                f"audit asset collides with a reserved package path: {relative!r}"
            )
        # A file cannot also be a directory: reject segment-wise prefix
        # collisions in both directions before anything is fingerprinted.
        for other in taken:
            if relative.startswith(other + "/") or other.startswith(relative + "/"):
                raise EnvPackageError(
                    f"audit asset path conflicts with package path {other!r}: {relative!r}"
                )
        if not isinstance(text, str):
            raise EnvPackageError(f"audit asset {relative!r} content must be text")
        taken.add(relative)
        result[relative] = text.encode("utf-8")
    return result


def _redact_package_text(
    files: Dict[str, bytes], allowed_paths: Sequence[str]
) -> Dict[str, bytes]:
    result: Dict[str, bytes] = {}
    for path, data in files.items():
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise EnvPackageError(
                f"package file {path!r} must be UTF-8 text"
            ) from error
        if path.endswith(".json") or path.endswith(".jsonl"):
            try:
                redacted = redact_json_text(
                    text,
                    allowed_paths=allowed_paths,
                    jsonl=path.endswith(".jsonl"),
                )
            except ValueError as error:
                raise EnvPackageError(
                    f"package file {path!r} is not valid JSON: {error}"
                ) from error
        else:
            redacted = redact_text(text, allowed_paths=allowed_paths)
        result[path] = redacted.encode("utf-8")
    return result


def _validated_bundle_files(files: Dict[str, bytes]) -> None:
    for path, data in files.items():
        _ = _validated_package_path(path)
        if not isinstance(data, bytes):
            raise EnvPackageError(f"package file {path!r} content must be bytes")


def _validated_sidecar_files(sidecars: Dict[str, bytes]) -> None:
    for path, data in sidecars.items():
        _ = _validated_package_path(path)
        if not isinstance(data, bytes):
            raise EnvPackageError(f"release sidecar {path!r} content must be bytes")


def _allowed_virtual_paths(model: EnvironmentModel) -> tuple[str, ...]:
    allowed = {item.path for item in model.workspace}
    for task in model.tasks:
        allowed.update(task.expected_files)
    for entry in model.replay:
        allowed.add(entry.cwd)
        cwd_to = entry.outcome.get("cwd_to")
        if isinstance(cwd_to, str) and cwd_to.startswith("/"):
            allowed.add(cwd_to)
        writes = entry.outcome.get("fs_writes")
        if isinstance(writes, dict):
            allowed.update(path for path in writes if isinstance(path, str))
        deletes = entry.outcome.get("fs_deletes")
        if isinstance(deletes, list):
            allowed.update(path for path in deletes if isinstance(path, str))
    return tuple(
        sorted(path for path in allowed if path.startswith("/") and path != "/")
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def generator_code_hash() -> str:
    package_dir = Path(__file__).resolve().parent
    repo_root = package_dir.parents[2]
    files = sorted(package_dir.rglob("*.py")) + [
        repo_root / "scripts" / "gym_publish_env.py",
    ]
    digest = hashlib.sha256()
    for path in files:
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(repo_root)
        except ValueError:
            relative = path
        digest.update(str(relative).replace("\\", "/").encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\n")
    return digest.hexdigest()


def generator_ref(seed: int) -> str:
    return "{}@{}#seed={}".format(
        GENERATOR_NAME, generator_code_hash()[:16], int(seed)
    )


def _audit_env_spec(model: EnvironmentModel, profile: str) -> Dict[str, Any]:
    """Profile-neutral DD audit view; Gym never reads this file."""
    state_schema = {
        collection.audit_name or collection.name: dict(collection.fields)
        for collection in model.state_collections
    }
    initial_state = {
        collection.name: [sanitize_record(dict(row)) for row in collection.rows]
        for collection in model.state_collections
    }
    actions = [
        {
            "name": action.name,
            "description": action.description,
            "parameters": dict(action.parameters),
            "effect": dict(action.effect),
            "transitions": [
                {
                    "from": transition.from_state,
                    "to": transition.to_state,
                    "by_role": transition.role,
                }
                for transition in action.transitions
            ],
        }
        for action in model.actions
    ]
    return {
        "schemaVersion": ENV_SPEC_SCHEMA_VERSION,
        "profile": profile,
        "family": model.family,
        "domainSchemaVersion": model.metadata.get(
            METADATA_DOMAIN_SCHEMA_VERSION, "domain-unknown-v1"
        ),
        "stateSchema": state_schema,
        "glossary": list(model.metadata.get(METADATA_GLOSSARY) or []),
        "actions": actions,
        "dangerousActions": list(
            model.metadata.get(METADATA_DANGEROUS_ACTIONS) or []
        ),
        "initialState": initial_state,
    }


@dataclass
class EnvPackageBundle:
    manifest: Dict[str, Any]
    files: Dict[str, bytes]
    tasks: List[Dict[str, Any]]
    anchors: List[Dict[str, Any]]
    content_fingerprint: str
    sidecars: Dict[str, bytes] = field(default_factory=dict)
    content_digest: str = ""
    gym_tasks: List[Dict[str, Any]] = field(default_factory=list)
    audit_manifest: Dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    default_max_steps: int = DEFAULT_MAX_STEPS
    gate_report: Dict[str, Any] = field(default_factory=dict)
    zip_bytes: bytes = b""
    asset_sha256: str = ""
    model: Optional[EnvironmentModel] = None
    compiler: Optional[ProfileCompiler] = None
    compile_context: Optional[CompileContext] = None


def _manifest(
    *,
    draft: Dict[str, Any],
    family: str,
    domain_schema_version: str,
    glossary: Sequence[str],
    ref_id: str,
    version: int,
    seed: int,
    mode: str,
    max_rounds: int,
    anchor_ratio: float,
    synthesis_model: Optional[str],
    simulator_model: Optional[str],
    source_files: Sequence[Dict[str, Any]],
    seed_manifest_sha256: str,
    curation_resolved: bool,
    expert_review: Dict[str, Any],
    grounding_index: Dict[str, Any],
    assumptions: Sequence[str],
    clock: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    source_inventory = [
        {
            "sha256": item.get("sha256"),
            "mediaType": item.get("mediaType"),
            "role": item.get("role"),
            "docId": item.get("docId"),
            "byteSize": item.get("byteSize"),
        }
        for item in source_files
    ]
    manifest = {
        "schema_version": PACKAGE_SCHEMA_VERSION,
        "ref_id": ref_id,
        "version": int(version),
        "fingerprint": "",
        "generator": {
            "name": GENERATOR_NAME,
            "code_hash": generator_code_hash(),
            "synthesis_model": synthesis_model,
            "simulator_model": simulator_model,
            "seed": int(seed),
            "max_rounds": int(max_rounds),
            "mode": mode,
        },
        "source": {
            "seed_manifest_sha256": seed_manifest_sha256,
            "anchor_holdout_ratio": float(anchor_ratio),
            "curator_schema": "parsed-doc-v2",
            "files": source_inventory,
        },
        "gates": {
            "anchor_replay": "pending",
            "distribution": "pending",
            "expert_review": (
                "waived" if expert_review.get("mode") == "waived" else "pending"
            ),
        },
        "curation_questions_resolved": bool(curation_resolved),
        "grounding": {
            "embedding_model": grounding_index.get("embeddingModel"),
            "dim": grounding_index.get("dim"),
            "chunk_count": grounding_index.get("chunkCount"),
        },
        "schema_versions": {
            "domain": domain_schema_version,
            "env_spec": ENV_SPEC_SCHEMA_VERSION,
            "rules": RULES_SCHEMA_VERSION,
            "event_model": EVENT_MODEL_SCHEMA_VERSION,
            "task": TASK_SCHEMA_VERSION,
            "grounding": grounding.GROUNDING_SCHEMA_VERSION,
        },
        "family": family,
        "task_count": len(draft.get("tasks") or []),
        "anchor_count": len(draft.get("anchors") or []),
        "glossary": list(glossary),
        "assumptions": list(assumptions),
        "expert_review": dict(expert_review),
    }
    if clock is not None:
        manifest["clock"] = dict(clock)
    return manifest


def _validated_ref_id(ref_id: str) -> str:
    if not isinstance(ref_id, str) or not _SAFE_COMPONENT_RE.fullmatch(ref_id):
        raise EnvPackageError("ref_id must be a safe file-path component")
    return ref_id


def _resolve_compiler(profile: str) -> ProfileCompiler:
    try:
        return get_profile_compiler(profile)
    except ProfileCompileError as error:
        raise EnvPackageError(
            "Gym profile {} is not registered; registered profiles: {}".format(
                profile, supported_profiles()
            )
        ) from error


def build_env_package(
    domain: Dict[str, Any],
    draft: Dict[str, Any],
    *,
    ref_id: str,
    version: int,
    profile: str = "office",
    seed: int = 42,
    mode: str = "template",
    max_rounds: int = 3,
    anchor_ratio: float = 0.3,
    synthesis_model: Optional[str] = None,
    simulator_model: Optional[str] = None,
    backend: Optional[grounding.EmbeddingBackend] = None,
    source_files: Optional[Sequence[Dict[str, Any]]] = None,
    seed_manifest_sha256: str = "",
    curation_resolved: bool = True,
    expert_review: Optional[Dict[str, Any]] = None,
    audit_assets: Optional[Mapping[str, str]] = None,
) -> EnvPackageBundle:
    _ = _validated_ref_id(ref_id)
    if int(version) < 1:
        raise EnvPackageError("version must be >= 1")
    compiler = _resolve_compiler(profile)

    raw_tasks = draft.get("tasks")
    raw_anchors = draft.get("anchors")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise EnvPackageError("env package requires non-empty tasks")
    if not isinstance(raw_anchors, list) or not raw_anchors:
        raise EnvPackageError("env package requires non-empty anchors")
    if any(not isinstance(item, Mapping) for item in raw_anchors):
        raise EnvPackageError("env package anchors must all be objects")

    try:
        selected_adapter = resolve_domain_adapter(domain, draft)
    except DomainAdapterError as error:
        raise EnvPackageError("Domain semantic extraction failed: {}".format(error)) from error
    renderer = getattr(selected_adapter, "render_seed_text", None)
    grounding_chunks = grounding.chunks_from_domain(
        domain, renderer=renderer if callable(renderer) else None
    )
    index = grounding.build_index(grounding_chunks, backend=backend)
    chunks = [
        {key: value for key, value in chunk.items() if key != "vector"}
        for chunk in index.get("chunks") or []
    ]

    try:
        model = adapt_environment(
            domain,
            draft,
            grounding_chunks=chunks,
            adapter=selected_adapter,
        )
    except DomainAdapterError as error:
        raise EnvPackageError("Domain semantic extraction failed: {}".format(error)) from error
    allowed_paths = _allowed_virtual_paths(model)
    tasks = [
        sanitize_record(task, allowed_paths=allowed_paths)
        for task in raw_tasks
    ]
    anchors = [
        sanitize_record(anchor, allowed_paths=allowed_paths)
        for anchor in raw_anchors
    ]
    context = CompileContext(
        ref_id=ref_id,
        version=int(version),
        seed=int(seed),
        max_steps=DEFAULT_MAX_STEPS,
    )
    try:
        files = _validated_compiler_files(compiler.build_files(model, context))
    except ProfileCompileError as error:
        raise EnvPackageError("Gym package projection failed: {}".format(error)) from error
    files = _redact_package_text(files, allowed_paths)

    # DataForge audit view: rich draft tasks, anchors and original assets are
    # retained for gate/audit consumers, but Gym never reads this subtree.
    audit_chunks = [
        sanitize_record(chunk, allowed_paths=allowed_paths)
        for chunk in chunks
    ]
    audit_rules = sanitize_record(
        {
            "schemaVersion": RULES_SCHEMA_VERSION,
            "rules": draft.get("rules") or [],
        },
        allowed_paths=allowed_paths,
    )
    simulator_prompt = redact_text(
        str(draft.get("simulator_prompt") or ""), allowed_paths=allowed_paths
    )
    audit_files: Dict[str, bytes] = {
        "audit/env_spec.yaml": _yaml_bytes(_audit_env_spec(model, profile)),
        "audit/rules.yaml": _yaml_bytes(audit_rules),
        "audit/simulator_prompt.md": simulator_prompt.encode("utf-8"),
        "audit/event_model.yaml": _yaml_bytes(
            sanitize_record(
                draft.get("event_model") or {}, allowed_paths=allowed_paths
            )
        ),
        "audit/grounding/chunks.jsonl": _jsonl_bytes(audit_chunks),
        "audit/grounding/index.json": _json_bytes(
            sanitize_record(index, allowed_paths=allowed_paths)
        ),
        "audit/anchors/holdout.jsonl": _jsonl_bytes(anchors),
        "audit/tasks.jsonl": _jsonl_bytes(tasks),
        "audit/gym_projection.json": _json_bytes(
            sanitize_record(
                compiler.projection_report(model), allowed_paths=allowed_paths
            )
        ),
    }
    for actor in model.actors:
        role = str(actor.role)
        if not _SAFE_COMPONENT_RE.fullmatch(role):
            raise EnvPackageError("npc card role must be a safe file-path component")
        audit_files["audit/npc_cards/{}.yaml".format(role)] = _yaml_bytes(
            sanitize_record(dict(actor.card), allowed_paths=allowed_paths)
        )
    raw_replay = domain.get("replay", draft.get("replay"))
    terminal_config = domain.get("terminal")
    if raw_replay is None and isinstance(terminal_config, Mapping):
        raw_replay = terminal_config.get("replay")
    # Replay is an execution-surface asset. A neutral package must not carry
    # even an audit copy because its presence makes the core appear terminal
    # aware and forces consumers to distinguish "audit replay" from runnable
    # replay. Office/terminal retain the legacy audit view for compatibility.
    if raw_replay and compiler.profile != "neutral":
        audit_files["audit/replay/trie.json"] = _json_bytes(
            sanitize_record(raw_replay, allowed_paths=allowed_paths)
        )
    conflicts = sorted(set(files) & set(audit_files))
    if conflicts:
        raise EnvPackageError(
            "ProfileCompiler wrote audit/reserved paths: {}".format(conflicts)
        )
    if audit_assets is not None:
        audit_files.update(
            _validated_audit_assets(audit_assets, set(files) | set(audit_files))
        )
    files.update(_redact_package_text(audit_files, allowed_paths))

    expert = dict(expert_review or {"mode": "waived", "sampleRate": 0.0})
    audit_manifest = _manifest(
        draft=draft,
        family=model.family,
        domain_schema_version=str(
            model.metadata.get(METADATA_DOMAIN_SCHEMA_VERSION, "domain-unknown-v1")
        ),
        glossary=list(model.metadata.get(METADATA_GLOSSARY) or []),
        ref_id=ref_id,
        version=version,
        seed=seed,
        mode=mode,
        max_rounds=max_rounds,
        anchor_ratio=anchor_ratio,
        synthesis_model=synthesis_model,
        simulator_model=simulator_model,
        source_files=list(source_files or []),
        seed_manifest_sha256=seed_manifest_sha256,
        curation_resolved=curation_resolved,
        expert_review=expert,
        grounding_index=index,
        assumptions=draft.get("assumptions") or domain.get("assumptions") or [],
        clock=draft.get("clock") or domain.get("clock"),
    )
    # The audit manifest is package content and must not encode the release
    # version: versions are allocated from a version-independent content digest.
    audit_manifest.pop("version", None)
    audit_manifest.pop("fingerprint", None)
    audit_manifest = sanitize_record(audit_manifest, allowed_paths=allowed_paths)
    files["audit/manifest.json"] = _json_bytes(audit_manifest)
    manifest = project_manifest(
        ref_id=ref_id,
        profile=profile,
        fingerprint="",
        simulator_model=simulator_model,
        description="Gym-native synthetic environment for {}".format(ref_id),
    )
    bundle = EnvPackageBundle(
        manifest=manifest,
        files=files,
        tasks=tasks,
        anchors=anchors,
        content_fingerprint="",
        audit_manifest=audit_manifest,
        seed=int(seed),
        default_max_steps=DEFAULT_MAX_STEPS,
        model=model,
        compiler=compiler,
        compile_context=context,
    )
    bundle.content_digest = compute_content_digest(ref_id, profile, files)
    _refresh_identity(bundle)
    return bundle


def _refresh_identity(bundle: EnvPackageBundle) -> None:
    """Rebuild Gym fingerprint + task pins after content or version changes."""
    if bundle.model is None or bundle.compiler is None or bundle.compile_context is None:
        raise EnvPackageError("bundle is missing the EnvironmentModel/ProfileCompiler context")
    files = bundle.files
    files.pop("manifest.json", None)
    files.pop("tasks.jsonl", None)
    manifest = bundle.manifest
    fingerprint = compute_fingerprint(
        str(manifest["ref_id"]),
        "1",
        str(manifest["profile"]),
        files,
    )
    try:
        gym_tasks = bundle.compiler.build_tasks(
            bundle.model,
            bundle.compile_context,
            fingerprint=fingerprint,
        )
        gym_tasks = redact(
            gym_tasks, allowed_paths=_allowed_virtual_paths(bundle.model)
        )
        gym_contract.validate_tasks(gym_tasks)
    except ProfileCompileError as error:
        raise EnvPackageError("Gym package projection failed: {}".format(error)) from error
    except gym_contract.GymContractError as error:
        raise EnvPackageError("Gym task row validation failed: {}".format(error)) from error
    tasks_bytes = _jsonl_bytes(gym_tasks)
    files["tasks.jsonl"] = tasks_bytes
    manifest["fingerprint"] = fingerprint
    # M7: pin the exact public tasks bytes; tasks.jsonl stays fingerprint-excluded.
    manifest["tasks_sha256"] = _sha256(tasks_bytes)
    files["manifest.json"] = _json_bytes(manifest)
    _validated_bundle_files(files)
    bundle.gym_tasks = gym_tasks
    bundle.content_fingerprint = fingerprint


def deterministic_zip_bytes(files: Dict[str, bytes]) -> bytes:
    _validated_bundle_files(files)
    buffer = io.BytesIO()
    with zipfile.ZipFile(
        buffer, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
    ) as archive:
        for path in sorted(files):
            info = zipfile.ZipInfo(filename=path, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (0o644 & 0xFFFF) << 16
            archive.writestr(info, files[path])
    return buffer.getvalue()


def finalize_bundle(
    bundle: EnvPackageBundle, gate_report: Dict[str, Any]
) -> EnvPackageBundle:
    """Attach gate results and refresh Gym identity for the allocated version."""
    current = compute_content_digest(
        str(bundle.manifest["ref_id"]),
        str(bundle.manifest["profile"]),
        bundle.files,
    )
    if bundle.content_digest and current != bundle.content_digest:
        raise EnvPackageError(
            "Gate results changed the content digest; inspect the inputs to finalize_bundle"
        )
    bundle.gate_report = gate_report
    gate_summary = gate_report.get("gates")
    if isinstance(gate_summary, Mapping):
        audit_manifest = dict(bundle.audit_manifest)
        audit_manifest["gates"] = dict(gate_summary)
        bundle.audit_manifest = audit_manifest
        bundle.files["audit/manifest.json"] = _json_bytes(audit_manifest)
        bundle.content_digest = compute_content_digest(
            str(bundle.manifest["ref_id"]),
            str(bundle.manifest["profile"]),
            bundle.files,
        )
    _refresh_identity(bundle)
    bundle.zip_bytes = deterministic_zip_bytes(bundle.files)
    bundle.asset_sha256 = _sha256(bundle.zip_bytes)
    return bundle


def _release_record(bundle: EnvPackageBundle) -> Dict[str, Any]:
    return {
        "schemaVersion": RELEASE_SCHEMA_VERSION,
        "refId": bundle.manifest["ref_id"],
        "version": int(bundle.compile_context.version) if bundle.compile_context else 1,
        "fingerprint": bundle.content_fingerprint,
        "assetSha256": bundle.asset_sha256,
        "assetDir": "package",
        "manifest": bundle.manifest,
        "auditManifest": bundle.audit_manifest,
        "gates": bundle.gate_report,
    }


def write_release(
    release_dir: str,
    bundle: EnvPackageBundle,
    *,
    extra_record: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Write ``release_dir/{package,package.zip,release.json}`` atomically.

    ``extra_record`` merges additional registry-side fields (e.g. provenance)
    into release.json; they never enter the package bytes. Rewriting an
    existing release requires the extra fields to match what was recorded.
    """
    if not bundle.zip_bytes or not bundle.asset_sha256:
        raise EnvPackageError("bundle is not finalized (missing zip/assetSha256)")
    _validated_bundle_files(bundle.files)
    _validated_sidecar_files(bundle.sidecars)
    extra = dict(extra_record or {})
    target = Path(release_dir)
    if target.exists():
        record_path = target / "release.json"
        if not record_path.is_file():
            raise EnvPackageError(f"release directory already exists but is missing release.json: {target}")
        try:
            existing = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise EnvPackageError(
                "release directory release.json is not readable: {}".format(error)
            ) from error
        if not isinstance(existing, dict):
            raise EnvPackageError("release directory release.json must be an object")
        if existing.get("assetSha256") != bundle.asset_sha256:
            raise EnvPackageError(
                "release directory already exists with different content; refusing to overwrite (F1 immutability): {}".format(target)
            )
        try:
            existing_manifest, existing_files = load_env_package(
                str(target / "package")
            )
            actual_zip_sha = zip_sha256(str(target / "package"))
        except EnvPackageError as error:
            raise EnvPackageError(
                "release directory already exists but cannot be fully revalidated: {}".format(error)
            ) from error
        if existing_manifest != bundle.manifest:
            raise EnvPackageError(
                "release directory manifest does not match the pending content: {}".format(target)
            )
        expected_files = {
            path: data
            for path, data in bundle.files.items()
            if path != "manifest.json"
        }
        if existing_files != expected_files:
            raise EnvPackageError(
                "release directory package file has different content: {}".format(target)
            )
        if actual_zip_sha != bundle.asset_sha256:
            raise EnvPackageError(
                "release directory package and zip SHA-256 do not match: {}".format(target)
            )
        existing_sidecars = {
            path: (target / path).read_bytes()
            for path in bundle.sidecars
            if (target / path).is_file()
        }
        if existing_sidecars != bundle.sidecars:
            raise EnvPackageError(
                "release directory sidecar content mismatch (F1 immutability): {}".format(target)
            )
        zip_path = target / ZIP_NAME
        if not zip_path.is_file() or _sha256(zip_path.read_bytes()) != bundle.asset_sha256:
            raise EnvPackageError(
                "release directory zip file does not match assetSha256: {}".format(target)
            )
        record = dict(existing)
        for key, value in extra.items():
            if key in record and record[key] != value:
                raise EnvPackageError(
                    "release directory already records a different {!r} block "
                    "(F1 immutability): {}".format(key, target)
                )
            record[key] = value
        record["assetDir"] = str(target / "package")
        return record

    target.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(dir=str(target.parent), prefix=".envrel-"))
    try:
        package_dir = temp_dir / "package"
        for relative, data in sorted(bundle.files.items()):
            path = package_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        for relative, data in sorted(bundle.sidecars.items()):
            sidecar_path = temp_dir / relative
            sidecar_path.parent.mkdir(parents=True, exist_ok=True)
            sidecar_path.write_bytes(data)
        (temp_dir / ZIP_NAME).write_bytes(bundle.zip_bytes)
        fresh_record = _release_record(bundle)
        fresh_record.update(extra)
        (temp_dir / "release.json").write_bytes(_json_bytes(fresh_record))
        os.replace(str(temp_dir), str(target))
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
    record = _release_record(bundle)
    record.update(extra)
    record["assetDir"] = str(target / "package")
    return record


def load_env_package(
    package_dir: str,
    *,
    expected_profile: Optional[str] = None,
    expected_result_contract: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
    requested = Path(package_dir).expanduser()
    if requested.is_symlink():
        raise EnvPackageError(f"env package directory must not be a symlink: {requested}")
    root = requested.resolve()
    if not root.is_dir():
        raise EnvPackageError(f"env package directory is missing: {root}")
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink():
        raise EnvPackageError("env package path is a symlink: manifest.json")
    if not manifest_path.is_file():
        raise EnvPackageError(f"env package is missing manifest.json: {root}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise EnvPackageError(f"env package manifest is not readable: {error}") from error
    files = _directory_package_files(root)
    files.pop("manifest.json", None)
    return _validate_loaded_package(
        manifest,
        files,
        expected_profile=expected_profile,
        expected_result_contract=expected_result_contract,
    )


def zip_sha256(package_dir: str) -> str:
    _, files = load_env_package(package_dir)
    root = Path(package_dir).expanduser().resolve()
    files["manifest.json"] = (root / "manifest.json").read_bytes()
    return _sha256(deterministic_zip_bytes(files))


__all__ = [
    "ENV_SPEC_SCHEMA_VERSION",
    "EnvPackageBundle",
    "EnvPackageError",
    "MAX_PACKAGE_COMPRESSED_BYTES",
    "MAX_PACKAGE_MEMBERS",
    "MAX_PACKAGE_MEMBER_BYTES",
    "MAX_PACKAGE_UNCOMPRESSED_BYTES",
    "PACKAGE_SCHEMA_VERSION",
    "RELEASE_SCHEMA_VERSION",
    "TASK_SCHEMA_VERSION",
    "ZIP_NAME",
    "build_env_package",
    "deterministic_zip_bytes",
    "finalize_bundle",
    "generator_code_hash",
    "generator_ref",
    "load_env_package",
    "load_env_package_zip",
    "load_env_package_zip_bytes",
    "read_env_package_zip_bytes",
    "write_release",
]
