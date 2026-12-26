"""Validation and registration helpers for Gym-native environment packages.

Gym is the authoritative schema owner. Task rows, verifier kinds and benchmark
registration follow the loader/registry implementation in Gym PR #7;
DataForge no longer projects an opaque ``package_task_ref`` row.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import textwrap
from typing import Any, Dict, Iterable, Mapping, Optional

GYM_TASK_SCHEMA = "synth-env-task-v1"
GYM_CONTRACT_DESIGN = "Gym:合成环境接入设计_v0.2.md"
GYM_CONTRACT_SECTIONS = ("3.5", "3.6")
DEFAULT_MAX_STEPS = 40
GYM_FINGERPRINT_EXCLUDED = frozenset({"manifest.json", "tasks.jsonl"})
TASK_METADATA_SCHEMA_VERSION = 2
TASK_METADATA_FINGERPRINT_SCOPE = "package-excluding-task-metadata"
EVIDENCE_GRADES = frozenset(
    {
        "calibrated",
        "log-replay",
        "source-anchored",
        "parser-anchored",
        "report-derived",
    }
)


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_fingerprint(
    ref_id: str, version: str | int, profile: str, files: Mapping[str, bytes]
) -> str:
    payload = {
        "ref_id": ref_id,
        "version": str(version),
        "profile": profile,
        "files": {
            path: hashlib.sha256(content).hexdigest()
            for path, content in sorted(files.items())
            if path not in GYM_FINGERPRINT_EXCLUDED
        },
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def compute_content_digest(
    ref_id: str, profile: str, files: Mapping[str, bytes]
) -> str:
    return compute_fingerprint(ref_id, "0", profile, files)


SUPPORTED_VERIFIER_KINDS = frozenset(
    {"state_assert", "artifact_compare", "artifact_rubric", "answer_rubric"}
)
FORBIDDEN_TASK_KEYS = frozenset({"gold", "gold_solution", "negative_solution"})

TASK_FIELDS = (
    "task_id",
    "env_release",
    "goal",
    "success_check",
    "max_steps",
    "seed",
)
FAULTSRC_RESULT_CONTRACT = "faultsrc-diagnosis-v1"
TASK_METADATA_PATH = "audit/task_metadata.json"
TASK_METADATA_ROOT_KEYS = frozenset(
    {
        "schema_version",
        "fingerprint_scope",
        "package_fingerprint",
        "tasks",
    }
)
PUBLIC_PACKAGE_BASE_MEMBERS = frozenset(
    {
        "manifest.json",
        "tasks.jsonl",
        "fs/snapshot.jsonl",
        "audit/manifest.json",
        "audit/split_plan.json",
    }
)
FAULTSRC_PUBLIC_PACKAGE_MEMBERS = PUBLIC_PACKAGE_BASE_MEMBERS | {
    TASK_METADATA_PATH
}
PUBLIC_PACKAGE_MEMBERS = PUBLIC_PACKAGE_BASE_MEMBERS | {TASK_METADATA_PATH}
FORBIDDEN_PACKAGE_BYTES = (
    b"gold_solution",
    b"negative_solution",
    b"payload.gold",
    b"pinned_commit",
    b"/out/",
    b"/data/",
    b"mcp__",
    b"bash ",
)
SPLIT_PARTITIONS = ("search_train", "validation", "holdout")
PUBLIC_SPLIT_PLAN_KEYS = frozenset(
    {
        "schemaVersion",
        "quota_policy",
        "search_train",
        "validation",
        "holdout",
        "views",
        "quota_audit",
        "ood_coverage",
    }
)
PUBLIC_SPLIT_VIEW_KEYS = frozenset({"ood_probe", "non_ood_holdout"})
PUBLIC_QUOTA_AUDIT_KEYS = frozenset({"status"})
PUBLIC_OOD_COVERAGE_KEYS = frozenset(
    {"status", "target_size", "actual_size", "size_status"}
)
PUBLIC_AUDIT_MANIFEST_KEYS = frozenset(
    {"schema_version", "ref_id", "generator", "clock", "task_count"}
)
PUBLIC_AUDIT_GENERATOR_KEYS = frozenset({"name", "code_hash", "seed"})


class GymContractError(RuntimeError):
    """A package task row or benchmark registration is not Gym-compatible."""


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _reject_private_answers(value: Any, path: str = "task") -> None:
    if isinstance(value, dict):
        leaked = sorted(FORBIDDEN_TASK_KEYS & set(value))
        if leaked:
            raise GymContractError("{} leaks private answer fields {}".format(path, leaked))
        for key, item in value.items():
            _reject_private_answers(item, "{}.{}".format(path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_private_answers(item, "{}[{}]".format(path, index))


def _validate_verifier_payload(kind: str, payload: Mapping[str, Any]) -> None:
    if kind == "state_assert":
        if set(payload) != {"checks"}:
            raise GymContractError("state_assert payload may contain only checks")
        checks = payload.get("checks")
        if not isinstance(checks, list) or not checks:
            raise GymContractError("state_assert payload.checks must be a non-empty array")
        for index, check in enumerate(checks):
            if not isinstance(check, dict):
                raise GymContractError(
                    "state_assert.checks[{}] must be an object".format(index)
                )
            if set(check) != {"collection", "match", "expect"}:
                raise GymContractError(
                    "state_assert.checks[{}] fields must be collection/match/expect".format(
                        index
                    )
                )
            if not _non_empty_string(check["collection"]):
                raise GymContractError(
                    "state_assert.checks[{}].collection must be a non-empty string".format(index)
                )
            if not isinstance(check["match"], dict) or not check["match"]:
                raise GymContractError(
                    "state_assert.checks[{}].match must be a non-empty object".format(index)
                )
            if not isinstance(check["expect"], dict) or not check["expect"]:
                raise GymContractError(
                    "state_assert.checks[{}].expect must be a non-empty object".format(index)
                )
        return
    if kind == "artifact_compare":
        if set(payload) != {"expect_files"}:
            raise GymContractError("artifact_compare payload may contain only expect_files")
        expected = payload.get("expect_files")
        if not isinstance(expected, dict) or not expected:
            raise GymContractError(
                "artifact_compare payload.expect_files must be a non-empty object"
            )
        for path, content in expected.items():
            if not _non_empty_string(path) or not isinstance(content, str):
                raise GymContractError(
                    "artifact_compare payload.expect_files must be path -> string"
                )
        return
    if kind in {"artifact_rubric", "answer_rubric"}:
        allowed = {"path", "required", "fields", "pass_score", "abstain", "gate"}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise GymContractError(
                "artifact_rubric payload contains unknown fields {}".format(unknown)
            )
        if kind == "artifact_rubric" and not _non_empty_string(payload.get("path")):
            raise GymContractError("artifact_rubric payload.path must be a non-empty string")
        if kind == "answer_rubric" and "path" in payload:
            raise GymContractError("answer_rubric payload must not declare path")
        required = payload.get("required") or {}
        if not isinstance(required, dict):
            raise GymContractError("artifact_rubric payload.required must be an object")
        fields = payload.get("fields")
        if not isinstance(fields, dict) or not fields:
            raise GymContractError("artifact_rubric payload.fields must be a non-empty object")
        for name, spec in fields.items():
            if not _non_empty_string(name) or not isinstance(spec, dict):
                raise GymContractError("artifact_rubric.fields must map names to objects")
            if kind == "answer_rubric" and set(spec) != {"weight", "type"}:
                raise GymContractError(
                    "answer_rubric.fields.{} must declare only weight/type; "
                    "reference is host-only".format(name)
                )
            if kind == "artifact_rubric" and "reference" not in spec:
                raise GymContractError(
                    "artifact_rubric.fields.{} is missing reference".format(name)
                )
            weight = spec.get("weight", 1.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise GymContractError(
                    "artifact_rubric.fields.{}.weight must be a number".format(name)
                )
        # Fail closed: a missing pass_score must not silently default (I3/Q3).
        pass_score = payload.get("pass_score")
        if (
            isinstance(pass_score, bool)
            or not isinstance(pass_score, (int, float))
            or not 0 <= float(pass_score) <= 1
        ):
            raise GymContractError(
                "artifact_rubric payload.pass_score must be an explicit number in [0, 1]"
            )
        abstain = payload.get("abstain")
        if abstain is not None:
            if not isinstance(abstain, dict) or set(abstain) != {"field", "value", "floor"}:
                raise GymContractError(
                    "artifact_rubric payload.abstain must be an object with field/value/floor"
                )
            if not _non_empty_string(abstain["field"]) or abstain["field"] not in fields:
                raise GymContractError(
                    "artifact_rubric payload.abstain.field must reference a declared field"
                )
            if not _non_empty_string(abstain["value"]):
                raise GymContractError(
                    "artifact_rubric payload.abstain.value must be a non-empty string"
                )
            floor = abstain["floor"]
            if (
                isinstance(floor, bool)
                or not isinstance(floor, (int, float))
                or not 0 <= float(floor) <= 1
            ):
                raise GymContractError(
                    "artifact_rubric payload.abstain.floor must be in [0, 1]"
                )
        gate = payload.get("gate")
        if gate is not None:
            if not isinstance(gate, dict) or set(gate) != {"if_zero", "then_zero"}:
                raise GymContractError(
                    "artifact_rubric payload.gate must be an object with if_zero/then_zero"
                )
            if not _non_empty_string(gate["if_zero"]) or gate["if_zero"] not in fields:
                raise GymContractError(
                    "artifact_rubric payload.gate.if_zero must reference a declared field"
                )
            then_zero = gate["then_zero"]
            if not isinstance(then_zero, list) or not then_zero:
                raise GymContractError(
                    "artifact_rubric payload.gate.then_zero must be a non-empty array"
                )
            for name in then_zero:
                if not _non_empty_string(name) or name not in fields:
                    raise GymContractError(
                        "artifact_rubric payload.gate.then_zero must reference declared fields"
                    )


def validate_tasks(tasks: Iterable[Mapping[str, Any]]) -> None:
    seen: set = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise GymContractError("task[{}] must be an object".format(index))
        _reject_private_answers(task, "task[{}]".format(index))
        if set(task) != set(TASK_FIELDS):
            raise GymContractError(
                "task[{}] fields must be exactly {}; received {}".format(
                    index, list(TASK_FIELDS), sorted(task)
                )
            )
        task_id = task["task_id"]
        if not _non_empty_string(task_id):
            raise GymContractError("task[{}].task_id must be a non-empty string".format(index))
        if task_id in seen:
            raise GymContractError("Duplicate task_id: {}".format(task_id))
        seen.add(task_id)
        if not _non_empty_string(task["goal"]):
            raise GymContractError("{}: goal must be a non-empty string".format(task_id))

        release = task["env_release"]
        if not isinstance(release, dict) or set(release) != {
            "ref_id",
            "fingerprint",
        }:
            raise GymContractError("{}: invalid env_release field".format(task_id))
        if not _non_empty_string(release["ref_id"]):
            raise GymContractError("{}: invalid env_release.ref_id".format(task_id))
        fingerprint = release["fingerprint"]
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 16
            or any(char not in "0123456789abcdef" for char in fingerprint)
        ):
            raise GymContractError(
                "{}: env_release.fingerprint must be 16 lowercase hex characters".format(task_id)
            )

        success_check = task["success_check"]
        if not isinstance(success_check, dict) or set(success_check) != {
            "verifier_spec"
        }:
            raise GymContractError(
                "{}: success_check may contain only verifier_spec".format(task_id)
            )
        verifier = success_check["verifier_spec"]
        if not isinstance(verifier, dict) or set(verifier) != {"kind", "payload"}:
            raise GymContractError(
                "{}: verifier_spec may contain only kind/payload".format(task_id)
            )
        if verifier["kind"] not in SUPPORTED_VERIFIER_KINDS:
            raise GymContractError(
                "{}: Gym does not support verifier kind {!r}".format(task_id, verifier["kind"])
            )
        if not isinstance(verifier["payload"], dict) or not verifier["payload"]:
            raise GymContractError("{}: verifier payload must be a non-empty object".format(task_id))
        _validate_verifier_payload(verifier["kind"], verifier["payload"])

        if (
            not isinstance(task["max_steps"], int)
            or isinstance(task["max_steps"], bool)
            or task["max_steps"] < 1
        ):
            raise GymContractError("{}: max_steps must be a positive integer".format(task_id))
        if not isinstance(task["seed"], int) or isinstance(task["seed"], bool):
            raise GymContractError("{}: seed must be an integer".format(task_id))


def _package_tasks_from_files(
    package_files: Mapping[str, bytes],
) -> list[Dict[str, Any]]:
    raw = package_files.get("tasks.jsonl")
    if not isinstance(raw, bytes):
        raise GymContractError("package zip is missing tasks.jsonl")
    try:
        rows = [
            json.loads(line)
            for line in raw.decode("utf-8").splitlines()
            if line.strip()
        ]
    except (UnicodeDecodeError, ValueError) as error:
        raise GymContractError(
            "package tasks.jsonl is unreadable: {}".format(error)
        ) from error
    if not all(isinstance(row, dict) for row in rows):
        raise GymContractError("package tasks.jsonl rows must be objects")
    return rows


def is_faultsrc_package(
    manifest: Any,
    package_files: Mapping[str, bytes],
    package_tasks: Optional[Iterable[Mapping[str, Any]]] = None,
) -> bool:
    """Return whether a package claims or carries the faultsrc contract."""
    if isinstance(manifest, dict) and "result_contract" in manifest:
        return True
    if TASK_METADATA_PATH in package_files:
        return True
    tasks = package_tasks
    if tasks is None:
        try:
            tasks = _package_tasks_from_files(package_files)
        except GymContractError:
            return False
    for row in tasks:
        success_check = row.get("success_check") if isinstance(row, dict) else None
        verifier = (
            success_check.get("verifier_spec")
            if isinstance(success_check, dict)
            else None
        )
        if not isinstance(verifier, dict):
            continue
        if verifier.get("kind") not in {"artifact_rubric", "answer_rubric"}:
            continue
        payload = verifier.get("payload")
        required = payload.get("required") if isinstance(payload, dict) else None
        if (
            isinstance(required, dict)
            and required.get("schema_version") == FAULTSRC_RESULT_CONTRACT
        ):
            return True
    return False


def validate_faultsrc_contract_shape(manifest: Any) -> bool:
    """Validate a faultsrc claim without interpreting sidecar content."""
    if not isinstance(manifest, dict) or "result_contract" not in manifest:
        return False
    if (
        manifest.get("profile") != "neutral"
        or manifest.get("result_contract") != FAULTSRC_RESULT_CONTRACT
    ):
        raise GymContractError(
            "faultsrc manifest.profile must be 'neutral' and "
            "manifest.result_contract must be {!r}; got profile={!r}, "
            "contract={!r}".format(
                FAULTSRC_RESULT_CONTRACT,
                manifest.get("profile"),
                manifest.get("result_contract"),
            )
        )
    return True


def validate_tasks_sha256(
    manifest: Mapping[str, Any],
    package_files: Mapping[str, bytes],
) -> None:
    """Require faultsrc manifests to pin the exact tasks.jsonl bytes."""
    if manifest.get("result_contract") != FAULTSRC_RESULT_CONTRACT:
        return
    expected = manifest.get("tasks_sha256")
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in expected)
    ):
        raise GymContractError(
            "faultsrc manifest.tasks_sha256 must be a 64-character SHA-256 digest"
        )
    tasks_bytes = package_files.get("tasks.jsonl")
    if not isinstance(tasks_bytes, bytes):
        raise GymContractError("faultsrc package is missing tasks.jsonl")
    actual = hashlib.sha256(tasks_bytes).hexdigest()
    if expected.lower() != actual:
        raise GymContractError(
            "faultsrc manifest.tasks_sha256 does not match tasks.jsonl: "
            "expected {}, got {}".format(expected, actual)
        )


def validate_task_metadata(
    *,
    package_files: Mapping[str, bytes],
    manifest: Mapping[str, Any],
    package_tasks: Iterable[Mapping[str, Any]],
) -> tuple[bytes, Dict[str, str]]:
    """Validate the trusted task-family sidecar against one frozen package."""
    if TASK_METADATA_PATH not in package_files:
        raise GymContractError("package is missing task metadata sidecar")
    raw = package_files[TASK_METADATA_PATH]
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise GymContractError(
            "task metadata is not valid JSON: {}".format(error)
        ) from error
    if not isinstance(payload, dict) or set(payload) != TASK_METADATA_ROOT_KEYS:
        raise GymContractError(
            "task metadata must contain schema_version, fingerprint_scope, "
            "package_fingerprint and tasks"
        )
    schema_version = payload.get("schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != TASK_METADATA_SCHEMA_VERSION
    ):
        raise GymContractError(
            "task metadata schema_version must be {}".format(
                TASK_METADATA_SCHEMA_VERSION
            )
        )
    if payload.get("fingerprint_scope") != TASK_METADATA_FINGERPRINT_SCOPE:
        raise GymContractError(
            "task metadata fingerprint_scope must be {!r}".format(
                TASK_METADATA_FINGERPRINT_SCOPE
            )
        )
    base_fingerprint = payload.get("package_fingerprint")
    if not isinstance(base_fingerprint, str) or not base_fingerprint:
        raise GymContractError(
            "task metadata package_fingerprint must be non-empty"
        )
    entries = payload.get("tasks")
    if not isinstance(entries, dict):
        raise GymContractError("task metadata tasks must be an object")

    task_ids: set[str] = set()
    for row in package_tasks:
        task_id = row.get("task_id") if isinstance(row, dict) else None
        if not isinstance(task_id, str) or not task_id:
            raise GymContractError(
                "package task rows require a non-empty task_id"
            )
        if task_id in task_ids:
            raise GymContractError(
                "duplicate task id in package tasks.jsonl: {!r}".format(task_id)
            )
        task_ids.add(task_id)
    metadata_ids = set(entries)
    if metadata_ids != task_ids:
        missing = sorted(task_ids - metadata_ids)
        extra = sorted(metadata_ids - task_ids)
        raise GymContractError(
            "task metadata task set does not match package: "
            "missing={}, extra={}".format(missing, extra)
        )

    families: Dict[str, str] = {}
    for task_id, entry in entries.items():
        if not isinstance(task_id, str) or not task_id:
            raise GymContractError(
                "task metadata task ids must be non-empty strings"
            )
        if not isinstance(entry, dict):
            raise GymContractError(
                "task metadata entry for {!r} must be an object".format(task_id)
            )
        if not {"family", "evidence_grade"}.issubset(entry):
            raise GymContractError(
                "task metadata entry for {!r} is missing required family or "
                "evidence_grade".format(task_id)
            )
        if set(entry) != {"family", "evidence_grade"}:
            raise GymContractError(
                "task metadata entry for {!r} must contain exactly family and "
                "evidence_grade".format(task_id)
            )
        family = entry.get("family")
        if not isinstance(family, str) or not family.strip():
            raise GymContractError(
                "task metadata family for {!r} must be non-empty".format(
                    task_id
                )
            )
        evidence_grade = entry.get("evidence_grade")
        if evidence_grade not in EVIDENCE_GRADES:
            raise GymContractError(
                "task metadata evidence_grade for {!r} is required and must be "
                "valid".format(task_id)
            )
        families[task_id] = family

    files_without_sidecar = {
        path: content
        for path, content in package_files.items()
        if path != TASK_METADATA_PATH
    }
    expected_base = compute_fingerprint(
        str(manifest["ref_id"]),
        str(manifest.get("version", 1)),
        str(manifest["profile"]),
        files_without_sidecar,
    )
    if base_fingerprint != expected_base:
        raise GymContractError(
            "task metadata package_fingerprint mismatch: expected {}, got {}".format(
                expected_base, base_fingerprint
            )
        )
    return raw, families


def validate_public_audit_manifest(
    package_files: Mapping[str, bytes],
) -> Dict[str, Any]:
    """Validate the frozen, answer-free public audit manifest schema."""
    raw = package_files.get("audit/manifest.json")
    if not isinstance(raw, bytes):
        raise GymContractError("package is missing audit/manifest.json")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise GymContractError(
            "audit/manifest.json is not valid JSON: {}".format(error)
        ) from error
    if not isinstance(payload, dict) or set(payload) != PUBLIC_AUDIT_MANIFEST_KEYS:
        raise GymContractError(
            "audit/manifest.json must contain exactly schema_version, ref_id, "
            "generator, clock and task_count"
        )
    if not _non_empty_string(payload.get("schema_version")):
        raise GymContractError(
            "audit/manifest.json schema_version must be a non-empty string"
        )
    if not _non_empty_string(payload.get("ref_id")):
        raise GymContractError(
            "audit/manifest.json ref_id must be a non-empty string"
        )
    generator = payload.get("generator")
    if not isinstance(generator, dict) or set(generator) != PUBLIC_AUDIT_GENERATOR_KEYS:
        raise GymContractError(
            "audit/manifest.json generator must contain exactly name, "
            "code_hash and seed"
        )
    if not _non_empty_string(generator.get("name")):
        raise GymContractError(
            "audit/manifest.json generator.name must be a non-empty string"
        )
    if not _non_empty_string(generator.get("code_hash")):
        raise GymContractError(
            "audit/manifest.json generator.code_hash must be a non-empty string"
        )
    seed = generator.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise GymContractError(
            "audit/manifest.json generator.seed must be an integer"
        )
    clock = payload.get("clock")
    if clock is not None and not isinstance(clock, dict):
        raise GymContractError(
            "audit/manifest.json clock must be an object or null"
        )
    task_count = payload.get("task_count")
    if (
        isinstance(task_count, bool)
        or not isinstance(task_count, int)
        or task_count < 0
    ):
        raise GymContractError(
            "audit/manifest.json task_count must be a non-negative integer"
        )
    return payload


def validate_public_split_plan(
    package_tasks: Iterable[Mapping[str, Any]],
    split_plan: Any,
) -> None:
    """Require an exact, disjoint public split over the frozen task ids."""
    if not isinstance(split_plan, dict):
        raise GymContractError("audit/split_plan.json must be an object")
    unknown = sorted(set(split_plan) - PUBLIC_SPLIT_PLAN_KEYS)
    if unknown:
        raise GymContractError(
            "split_plan contains unknown keys: {}".format(unknown)
        )
    quota_audit = split_plan.get("quota_audit")
    if quota_audit is not None:
        if not isinstance(quota_audit, dict):
            raise GymContractError("split_plan quota_audit must be an object")
        unknown_quota = sorted(set(quota_audit) - PUBLIC_QUOTA_AUDIT_KEYS)
        if unknown_quota:
            raise GymContractError(
                "split_plan quota_audit contains public-unsafe keys: {}".format(
                    unknown_quota
                )
            )
        if not _non_empty_string(quota_audit.get("status")):
            raise GymContractError(
                "split_plan quota_audit.status must be a non-empty string"
            )
    ood_coverage = split_plan.get("ood_coverage")
    if ood_coverage is not None:
        if not isinstance(ood_coverage, dict):
            raise GymContractError("split_plan ood_coverage must be an object")
        unknown_ood = sorted(set(ood_coverage) - PUBLIC_OOD_COVERAGE_KEYS)
        if unknown_ood:
            raise GymContractError(
                "split_plan ood_coverage contains public-unsafe keys: {}".format(
                    unknown_ood
                )
            )
        if not _non_empty_string(ood_coverage.get("status")):
            raise GymContractError(
                "split_plan ood_coverage.status must be a non-empty string"
            )
    partitions = {
        name: split_plan.get(name)
        for name in SPLIT_PARTITIONS
    }
    if not all(isinstance(value, list) for value in partitions.values()):
        raise GymContractError(
            "split_plan must contain search_train/validation/holdout lists"
        )
    if any(
        not isinstance(task_id, str) or not task_id
        for values in partitions.values()
        for task_id in values
    ):
        raise GymContractError(
            "split_plan entries must be non-empty task-id strings"
        )

    task_ids: set[str] = set()
    for row in package_tasks:
        task_id = row.get("task_id") if isinstance(row, dict) else None
        if not isinstance(task_id, str) or not task_id:
            raise GymContractError(
                "package task rows require a non-empty task_id"
            )
        if task_id in task_ids:
            raise GymContractError(
                "duplicate task id in package tasks.jsonl: {!r}".format(
                    task_id
                )
            )
        task_ids.add(task_id)

    assigned_ids: set[str] = set()
    for name in SPLIT_PARTITIONS:
        values = partitions[name]
        if len(values) != len(set(values)):
            raise GymContractError(
                "split_plan contains duplicate task ids in {}".format(name)
            )
        current_ids = set(values)
        overlap = assigned_ids & current_ids
        if overlap:
            raise GymContractError(
                "split_plan assigns task ids to multiple partitions: {}".format(
                    sorted(overlap)
                )
            )
        assigned_ids.update(current_ids)

    unknown_ids = sorted(assigned_ids - task_ids)
    if unknown_ids:
        raise GymContractError(
            "split_plan references unknown task ids: {}".format(unknown_ids)
        )
    unassigned = sorted(task_ids - assigned_ids)
    if unassigned:
        raise GymContractError(
            "split_plan does not assign tasks: {}".format(unassigned)
        )

    views = split_plan.get("views")
    if not isinstance(views, dict):
        raise GymContractError("split_plan views must be an object")
    if set(views) != PUBLIC_SPLIT_VIEW_KEYS:
        raise GymContractError(
            "split_plan views must contain exactly ood_probe and "
            "non_ood_holdout"
        )
    view_members: dict[str, set[str]] = {}
    for name in sorted(PUBLIC_SPLIT_VIEW_KEYS):
        values = views[name]
        if not isinstance(values, list):
            raise GymContractError(
                "split_plan views.{} must be an array".format(name)
            )
        if any(not isinstance(task_id, str) or not task_id for task_id in values):
            raise GymContractError(
                "split_plan views.{} entries must be non-empty task-id "
                "strings".format(name)
            )
        if len(values) != len(set(values)):
            raise GymContractError(
                "split_plan views.{} contains duplicate task ids".format(name)
            )
        view_members[name] = set(values)

    view_unknown = sorted(set().union(*view_members.values()) - task_ids)
    if view_unknown:
        raise GymContractError(
            "split_plan views reference unknown task ids: {}".format(
                view_unknown
            )
        )
    holdout_ids = set(partitions["holdout"])
    if not view_members["ood_probe"] <= holdout_ids:
        raise GymContractError(
            "split_plan views.ood_probe must be a subset of holdout"
        )
    if view_members["non_ood_holdout"] != (
        holdout_ids - view_members["ood_probe"]
    ):
        raise GymContractError(
            "split_plan views.non_ood_holdout must equal holdout minus "
            "views.ood_probe"
        )


def validate_public_package(
    package_files: Mapping[str, bytes],
    *,
    package_tasks: Optional[Iterable[Mapping[str, Any]]] = None,
    enforce_whitelist: bool = True,
) -> Dict[str, Any]:
    """Validate the public package contract shared by publish and prepare."""
    if not isinstance(package_files, Mapping):
        raise GymContractError("package files must be a mapping")
    names = set(package_files)
    for name, content in package_files.items():
        if not isinstance(name, str) or not isinstance(content, bytes):
            raise GymContractError(
                "package files must map string paths to bytes"
            )
    tasks_bytes = package_files.get("tasks.jsonl")
    if isinstance(tasks_bytes, bytes):
        for token in (b"gold_solution", b"negative_solution", b"payload.gold"):
            if token in tasks_bytes:
                raise GymContractError(
                    "package member 'tasks.jsonl' leaks forbidden content {!r}".format(
                        token.decode("utf-8")
                    )
                )

    tasks = (
        list(package_tasks)
        if package_tasks is not None
        else _package_tasks_from_files(package_files)
    )
    manifest_bytes = package_files.get("manifest.json")
    manifest: Any = None
    if manifest_bytes is not None:
        try:
            manifest = json.loads(manifest_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            if is_faultsrc_package(None, package_files, tasks):
                raise GymContractError(
                    "manifest.json must be an object for faultsrc packages"
                ) from error
            raise GymContractError(
                "package manifest.json is not valid JSON: {}".format(error)
            ) from error

    faultsrc_package = is_faultsrc_package(manifest, package_files, tasks)
    if faultsrc_package:
        extra = sorted(names - FAULTSRC_PUBLIC_PACKAGE_MEMBERS)
        if extra:
            raise GymContractError(
                "package zip contains non-public members: {}".format(extra)
            )
        for name, content in package_files.items():
            for token in FORBIDDEN_PACKAGE_BYTES:
                if token in content:
                    raise GymContractError(
                        "package member {!r} leaks forbidden content {!r}".format(
                            name, token.decode("utf-8")
                        )
                    )
        if not isinstance(manifest, dict):
            raise GymContractError(
                "manifest.json must be an object for faultsrc packages"
            )
        if not validate_faultsrc_contract_shape(manifest):
            raise GymContractError(
                "faultsrc manifest.result_contract is required"
            )
        if "audit/split_plan.json" not in names:
            raise GymContractError(
                "audit/split_plan.json is required for faultsrc packages"
            )
        missing = sorted(FAULTSRC_PUBLIC_PACKAGE_MEMBERS - names)
        if missing:
            raise GymContractError(
                "package zip is missing public members: {}".format(missing)
            )
        audit_manifest = validate_public_audit_manifest(package_files)
        if audit_manifest["ref_id"] != manifest.get("ref_id"):
            raise GymContractError(
                "audit/manifest.json ref_id does not match package manifest"
            )
        if audit_manifest["task_count"] != len(tasks):
            raise GymContractError(
                "audit/manifest.json task_count does not match tasks.jsonl"
            )
        validate_tasks_sha256(manifest, package_files)
        _ = validate_task_metadata(
            package_files=package_files,
            manifest=manifest,
            package_tasks=tasks,
        )
    elif enforce_whitelist:
        extra = sorted(names - PUBLIC_PACKAGE_MEMBERS)
        if extra:
            raise GymContractError(
                "package zip contains non-public members: {}".format(extra)
            )
        missing = sorted(PUBLIC_PACKAGE_BASE_MEMBERS - names)
        if missing:
            raise GymContractError(
                "package zip is missing public members: {}".format(missing)
            )
    validate_tasks(tasks)
    pins = {
        (
            task["env_release"]["ref_id"],
            task["env_release"]["fingerprint"],
        )
        for task in tasks
    }
    if len(pins) != 1:
        raise GymContractError(
            "package tasks pin {} different releases".format(len(pins))
        )
    pin = next(iter(pins))

    if isinstance(manifest, dict):
        ref_id = manifest.get("ref_id")
        profile = manifest.get("profile")
        if not isinstance(ref_id, str) or not ref_id:
            raise GymContractError("package manifest ref_id must be non-empty")
        if not isinstance(profile, str) or not profile:
            raise GymContractError("package manifest profile must be non-empty")
        try:
            version = int(manifest.get("version", 1))
        except (TypeError, ValueError) as error:
            raise GymContractError(
                "package manifest version must be an integer"
            ) from error
        expected_fingerprint = compute_fingerprint(
            ref_id, version, profile, package_files
        )
        if manifest.get("fingerprint") != expected_fingerprint:
            raise GymContractError(
                "env package content fingerprint mismatch: manifest={}, actual={}".format(
                    manifest.get("fingerprint"), expected_fingerprint
                )
            )
        if faultsrc_package and pin != (ref_id, expected_fingerprint):
            raise GymContractError(
                "package task pins do not match the manifest identity"
            )
        if "content_digest" in manifest:
            actual_content_digest = compute_content_digest(
                ref_id, profile, package_files
            )
            if manifest.get("content_digest") != actual_content_digest:
                raise GymContractError(
                    "package manifest.content_digest does not match package content"
                )

    split_plan = None
    split_bytes = package_files.get("audit/split_plan.json")
    if split_bytes is not None:
        try:
            split_plan = json.loads(split_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise GymContractError(
                "audit/split_plan.json is not valid UTF-8 JSON: {}".format(
                    error
                )
            ) from error
    if faultsrc_package and split_plan is None:
        raise GymContractError(
            "audit/split_plan.json is required for faultsrc packages"
        )
    if split_plan is not None:
        validate_public_split_plan(tasks, split_plan)

    return {
        "manifest": manifest,
        "tasks": tasks,
        "faultsrc": faultsrc_package,
        "pin": pin,
        "split_plan": split_plan,
    }


def benchmark_config(
    name: str,
    *,
    data_name: str,
    prompt_name: str,
    binding_surface: Optional[str] = None,
) -> Dict[str, Any]:
    dataset = {
        "name": name,
        "type": "benchmark",
        "jsonl_fpath": "benchmarks/{}/data/{}".format(name, data_name),
        "holdout_dataset_fpath": "benchmarks/{}/data/{}-holdout.jsonl".format(
            name, data_name.removesuffix(".jsonl")
        ),
        "prompt_config": "benchmarks/prompts/{}/agent.yaml".format(prompt_name),
        "prepare_script": "benchmarks/{}/prepare.py".format(name),
    }
    agent_key = "{}_agent".format(name.replace("-", "_"))
    config: Dict[str, Any] = {
        "config_paths": [
            "resources_servers/synth_env/configs/synth_env.yaml",
            "responses_api_agents/synth_env_agent/configs/synth_env_agent.yaml",
            "responses_api_models/openai_model/configs/openai_model.yaml",
        ],
        agent_key: {
            "_inherit_from": "synth_env_agent",
            "responses_api_agents": {"synth_env_agent": {"datasets": [dataset]}},
        },
    }
    if binding_surface is not None:
        # Scope the Gym execution-identity pin to the surface this package
        # actually executes (native-only packages must not pin office/dynamics).
        config["synth_env"] = {
            "resources_servers": {"synth_env": {"binding_surface": binding_surface}}
        }
    return config


def benchmark_manifest(
    name: str,
    *,
    data_name: str,
    description: str,
) -> Dict[str, Any]:
    return {
        "name": name,
        "version": "0.1.0",
        "experimental": True,
        "kind": "benchmark",
        "integration_profile": "custom-gym-agent-loop",
        "domain": "agent",
        "description": description,
        "modality": "text",
        "licensing": "Apache-2.0",
        "authors": ["DataForge"],
        "reward": {"range": [0.0, 1.0], "higher_is_better": True},
        "determinism": "seeded",
        "resources_server": "synth_env",
        "agent_server": "synth_env_agent",
        "model_server": "policy_model",
        "datasets": [
            {
                "name": name,
                "type": "benchmark",
                "jsonl_fpath": "benchmarks/{}/data/{}".format(name, data_name),
                "holdout_dataset_fpath": "benchmarks/{}/data/{}-holdout.jsonl".format(
                    name, data_name.removesuffix(".jsonl")
                ),
                "prepare_script": "benchmarks/{}/prepare.py".format(name),
                "num_repeats": 1,
            }
        ],
        "prompt_source": "prepared",
        "canonical_split": "benchmark",
        "lifecycle": "active",
    }


# Single source of truth: Gym's committed prepare.py is this template's output.
# The marker lets the publisher tell generated drift (regenerate) from hand
# edits (fail closed) instead of silently overwriting local changes.
PREPARE_GENERATED_MARKER = (
    "# GENERATED by data_designer.pipelines.envsynth.gym_contract.prepare_script; "
    "do not edit by hand -- regenerate via gym env publish."
)


def _contract_validator_source() -> str:
    """Render the exact validator functions used by prepare.py at runtime."""
    functions = (
        canonical_json,
        compute_fingerprint,
        compute_content_digest,
        _non_empty_string,
        _reject_private_answers,
        _validate_verifier_payload,
        validate_tasks,
        _package_tasks_from_files,
        is_faultsrc_package,
        validate_faultsrc_contract_shape,
        validate_tasks_sha256,
        validate_task_metadata,
        validate_public_audit_manifest,
        validate_public_split_plan,
        validate_public_package,
    )
    return "\n\n".join(
        textwrap.dedent(inspect.getsource(function)).strip()
        for function in functions
    )


def prepare_script(
    name: str,
    *,
    zip_name: str,
    data_name: str,
    enforce_whitelist: bool = True,
) -> bytes:
    """Generate the Gym benchmark's thin prepare.py.

    The package zip is the single source of truth; ``data/`` is generated on
    demand and never committed.
    """
    required = json.dumps(list(TASK_FIELDS), ensure_ascii=False)
    validators = _contract_validator_source()
    task_metadata_root_keys = json.dumps(sorted(TASK_METADATA_ROOT_KEYS))
    public_audit_manifest_keys = json.dumps(
        sorted(PUBLIC_AUDIT_MANIFEST_KEYS)
    )
    public_audit_generator_keys = json.dumps(
        sorted(PUBLIC_AUDIT_GENERATOR_KEYS)
    )
    public_package_base_members = json.dumps(
        sorted(PUBLIC_PACKAGE_BASE_MEMBERS)
    )
    faultsrc_public_package_members = json.dumps(
        sorted(FAULTSRC_PUBLIC_PACKAGE_MEMBERS)
    )
    public_package_members = json.dumps(sorted(PUBLIC_PACKAGE_MEMBERS))
    forbidden_package_bytes = repr(FORBIDDEN_PACKAGE_BYTES)
    public_split_plan_keys = json.dumps(sorted(PUBLIC_SPLIT_PLAN_KEYS))
    public_split_view_keys = json.dumps(sorted(PUBLIC_SPLIT_VIEW_KEYS))
    public_quota_audit_keys = json.dumps(sorted(PUBLIC_QUOTA_AUDIT_KEYS))
    public_ood_coverage_keys = json.dumps(sorted(PUBLIC_OOD_COVERAGE_KEYS))
    holdout_name = (
        data_name[:-6] + "-holdout.jsonl"
        if data_name.endswith(".jsonl")
        else data_name + "-holdout"
    )
    text = '''"""Materialize the __NAME__ synth_env benchmark from its package zip."""

__MARKER__

import argparse
import hashlib
import io
import json
import stat
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional


BENCHMARK_DIR = Path(__file__).resolve().parent
PACKAGE_ZIP = BENCHMARK_DIR / "assets" / "__ZIP__"
OUTPUT_JSONL = BENCHMARK_DIR / "data" / "__DATA__"
HOLDOUT_JSONL = BENCHMARK_DIR / "data" / "__HOLDOUT__"
REQUIRED_FIELDS = __REQUIRED__
TASK_FIELDS = tuple(REQUIRED_FIELDS)
SUPPORTED_VERIFIERS = ("state_assert", "artifact_compare", "artifact_rubric", "answer_rubric")
SUPPORTED_VERIFIER_KINDS = frozenset(SUPPORTED_VERIFIERS)
FORBIDDEN_KEYS = ("gold", "gold_solution", "negative_solution")
FORBIDDEN_TASK_KEYS = frozenset(FORBIDDEN_KEYS)
FAULTSRC_RESULT_CONTRACT = "__FAULTSRC_CONTRACT__"
TASK_METADATA_PATH = "__TASK_METADATA_PATH__"
TASK_METADATA_SCHEMA_VERSION = __TASK_METADATA_SCHEMA_VERSION__
TASK_METADATA_FINGERPRINT_SCOPE = "__TASK_METADATA_FINGERPRINT_SCOPE__"
TASK_METADATA_ROOT_KEYS = __TASK_METADATA_ROOT_KEYS__
PUBLIC_AUDIT_MANIFEST_KEYS = __PUBLIC_AUDIT_MANIFEST_KEYS__
PUBLIC_AUDIT_GENERATOR_KEYS = __PUBLIC_AUDIT_GENERATOR_KEYS__
EVIDENCE_GRADES = __EVIDENCE_GRADES__
PUBLIC_PACKAGE_BASE_MEMBERS = __PUBLIC_PACKAGE_BASE_MEMBERS__
FAULTSRC_PUBLIC_PACKAGE_MEMBERS = __FAULTSRC_PUBLIC_PACKAGE_MEMBERS__
PUBLIC_PACKAGE_MEMBERS = __PUBLIC_PACKAGE_MEMBERS__
FORBIDDEN_PACKAGE_BYTES = __FORBIDDEN_PACKAGE_BYTES__
GYM_FINGERPRINT_EXCLUDED = __GYM_FINGERPRINT_EXCLUDED__
SPLIT_PARTITIONS = ("search_train", "validation", "holdout")
PUBLIC_SPLIT_PLAN_KEYS = __PUBLIC_SPLIT_PLAN_KEYS__
PUBLIC_SPLIT_VIEW_KEYS = __PUBLIC_SPLIT_VIEW_KEYS__
PUBLIC_QUOTA_AUDIT_KEYS = __PUBLIC_QUOTA_AUDIT_KEYS__
PUBLIC_OOD_COVERAGE_KEYS = __PUBLIC_OOD_COVERAGE_KEYS__
MAX_ZIP_MEMBERS = 10_000
MAX_ZIP_MEMBER_BYTES = 64 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_ZIP_COMPRESSED_BYTES = 256 * 1024 * 1024


class PackageZipError(ValueError):
    """A package ZIP failed the standalone safety contract."""


class GymContractError(RuntimeError):
    """A package failed the shared public contract."""


def _validated_member_path(path):
    if not isinstance(path, str) or not path:
        raise PackageZipError("zip member path must be a non-empty string")
    candidate = path[:-1] if path.endswith("/") else path
    if not candidate:
        raise PackageZipError("zip member path is empty")
    if chr(0) in candidate or "\\\\" in candidate:
        raise PackageZipError("zip member path is invalid")
    if candidate.startswith("/") or (
        len(candidate) >= 2 and candidate[0].isalpha() and candidate[1] == ":"
    ):
        raise PackageZipError("zip member path must be relative")
    if any(part in ("", ".", "..") for part in candidate.split("/")):
        raise PackageZipError("zip member path escapes its root")
    return candidate


# Gym executes this generated file without DataForge on sys.path; keep these
# checks in lockstep with package.py's hardened ZIP loader rather than importing it.
def _read_package_members(
    package_path,
    *,
    max_members=MAX_ZIP_MEMBERS,
    max_member_bytes=MAX_ZIP_MEMBER_BYTES,
    max_uncompressed_bytes=MAX_ZIP_UNCOMPRESSED_BYTES,
    max_compressed_bytes=MAX_ZIP_COMPRESSED_BYTES,
):
    if (
        max_members < 1
        or max_member_bytes < 1
        or max_uncompressed_bytes < 1
        or max_compressed_bytes < 1
    ):
        raise PackageZipError("zip safety limits must be positive")
    package_path = Path(package_path)
    if package_path.is_symlink():
        raise PackageZipError("package zip must not be a symlink")
    if not package_path.is_file():
        raise PackageZipError("package zip is missing")
    try:
        with package_path.open("rb") as source:
            data = source.read(max_compressed_bytes + 1)
        if len(data) > max_compressed_bytes:
            raise PackageZipError(
                "zip compressed size {} exceeds limit {}".format(
                    len(data), max_compressed_bytes
                )
            )
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if len(members) > max_members:
                raise PackageZipError(
                    "zip member count {} exceeds limit {}".format(
                        len(members), max_members
                    )
                )
            total_uncompressed = sum(max(0, member.file_size) for member in members)
            if total_uncompressed > max_uncompressed_bytes:
                raise PackageZipError(
                    "zip uncompressed size {} exceeds limit {}".format(
                        total_uncompressed, max_uncompressed_bytes
                    )
                )
            validated = []
            seen = {}
            for member in members:
                relative = _validated_member_path(member.filename)
                mode = (member.external_attr >> 16) & 0xFFFF
                if (
                    member.is_dir()
                    or stat.S_ISDIR(mode)
                    or member.external_attr & 0x10
                ):
                    raise PackageZipError(
                        "zip member is a directory: {!r}".format(relative)
                    )
                normalized = relative.casefold()
                if normalized in seen:
                    original = seen[normalized]
                    if original == relative:
                        raise PackageZipError(
                            "zip contains duplicate member: {!r}".format(relative)
                        )
                    raise PackageZipError(
                        "zip member path case-insensitive collision: "
                        "{!r} and {!r}".format(original, relative)
                    )
                seen[normalized] = relative
                if member.flag_bits & 0x1:
                    raise PackageZipError(
                        "zip member is encrypted: {!r}".format(relative)
                    )
                if stat.S_ISLNK(mode):
                    raise PackageZipError(
                        "zip member is a symlink: {!r}".format(relative)
                    )
                if member.file_size > max_member_bytes:
                    raise PackageZipError(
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
                        raise PackageZipError(
                            "zip member path file/directory collision: "
                            "{!r} and {!r}".format(seen[ancestor], relative)
                        )
            files = {}
            total_read = 0
            for member, relative in validated:
                chunks = []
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
                            raise PackageZipError(
                                "zip member {!r} expanded size exceeds limit {}".format(
                                    relative, max_member_bytes
                                )
                            )
                        if total_read > max_uncompressed_bytes:
                            raise PackageZipError(
                                "zip uncompressed size exceeds limit {}".format(
                                    max_uncompressed_bytes
                                )
                            )
                if member_read != member.file_size:
                    raise PackageZipError(
                        "zip member {!r} expanded size does not match its "
                        "directory metadata".format(relative)
                    )
                files[relative] = b"".join(chunks)
            return files
    except PackageZipError:
        raise
    except (
        EOFError,
        OSError,
        RuntimeError,
        ValueError,
        NotImplementedError,
        zipfile.BadZipFile,
        zlib.error,
    ):
        raise PackageZipError("package zip is unreadable") from None


def _reject(index, message):
    raise ValueError("row {}: {}".format(index, message))


def _non_empty_string(value):
    return isinstance(value, str) and bool(value.strip())


def _reject_private(value, path="task"):
    if isinstance(value, dict):
        leaked = sorted(set(FORBIDDEN_KEYS) & set(value))
        if leaked:
            raise ValueError("{} leaks private answer fields {}".format(path, leaked))
        for key, item in value.items():
            _reject_private(item, "{}.{}".format(path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_private(item, "{}[{}]".format(path, index))


def _validate_payload(kind, payload):
    if kind == "state_assert":
        if set(payload) != {"checks"}:
            raise ValueError("state_assert payload must contain only checks")
        checks = payload.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError("state_assert checks must be a non-empty list")
        for index, check in enumerate(checks):
            if not isinstance(check, dict) or set(check) != {"collection", "match", "expect"}:
                raise ValueError("state_assert check {} fields are invalid".format(index))
            if not _non_empty_string(check["collection"]):
                raise ValueError("state_assert check {} collection is invalid".format(index))
            if not isinstance(check["match"], dict) or not check["match"]:
                raise ValueError("state_assert check {} match is invalid".format(index))
            if not isinstance(check["expect"], dict) or not check["expect"]:
                raise ValueError("state_assert check {} expect is invalid".format(index))
        return
    if kind == "artifact_compare":
        if set(payload) != {"expect_files"}:
            raise ValueError("artifact_compare payload must contain only expect_files")
        expected = payload.get("expect_files")
        if not isinstance(expected, dict) or not expected:
            raise ValueError("artifact_compare expect_files must be a non-empty object")
        for key, value in expected.items():
            if not _non_empty_string(key) or not isinstance(value, str):
                raise ValueError("artifact_compare expect_files must map paths to strings")
        return
    if kind in {"artifact_rubric", "answer_rubric"}:
        allowed = {"path", "required", "fields", "pass_score", "abstain", "gate"}
        if set(payload) - allowed:
            raise ValueError("artifact_rubric payload has unknown fields")
        if kind == "artifact_rubric" and not _non_empty_string(payload.get("path")):
            raise ValueError("artifact_rubric path must be a non-empty string")
        if kind == "answer_rubric" and "path" in payload:
            raise ValueError("answer_rubric must not declare path")
        required = payload.get("required") or {}
        if not isinstance(required, dict):
            raise ValueError("artifact_rubric required must be an object")
        fields = payload.get("fields")
        if not isinstance(fields, dict) or not fields:
            raise ValueError("artifact_rubric fields must be a non-empty object")
        for name, spec in fields.items():
            if not _non_empty_string(name) or not isinstance(spec, dict):
                raise ValueError("artifact_rubric fields must map names to objects")
            if kind == "answer_rubric":
                if set(spec) != {"weight", "type"}:
                    raise ValueError(
                        "answer_rubric fields must declare only weight/type; reference is host-only"
                    )
            elif "reference" not in spec:
                raise ValueError("artifact_rubric fields must map names to rubrics")
            weight = spec.get("weight", 1.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ValueError("artifact_rubric field weights must be numbers")
        pass_score = payload.get("pass_score")
        if isinstance(pass_score, bool) or not isinstance(pass_score, (int, float)) or not 0 <= pass_score <= 1:
            raise ValueError("artifact_rubric pass_score must be an explicit number in [0, 1]")
        abstain = payload.get("abstain")
        if abstain is not None:
            if not isinstance(abstain, dict) or set(abstain) != {"field", "value", "floor"}:
                raise ValueError("artifact_rubric abstain must have field/value/floor")
            if not _non_empty_string(abstain["field"]) or abstain["field"] not in fields:
                raise ValueError("artifact_rubric abstain field must reference a declared field")
            if not _non_empty_string(abstain["value"]):
                raise ValueError("artifact_rubric abstain value must be a non-empty string")
            floor = abstain["floor"]
            if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0 <= floor <= 1:
                raise ValueError("artifact_rubric abstain floor must be in [0, 1]")
        gate = payload.get("gate")
        if gate is not None:
            if not isinstance(gate, dict) or set(gate) != {"if_zero", "then_zero"}:
                raise ValueError("artifact_rubric gate must have if_zero/then_zero")
            if not _non_empty_string(gate["if_zero"]) or gate["if_zero"] not in fields:
                raise ValueError("artifact_rubric gate if_zero must reference a declared field")
            then_zero = gate["then_zero"]
            if not isinstance(then_zero, list) or not then_zero:
                raise ValueError("artifact_rubric gate then_zero must be a non-empty list")
            for name in then_zero:
                if not _non_empty_string(name) or name not in fields:
                    raise ValueError("artifact_rubric gate then_zero must reference declared fields")


def _validate(rows):
    if not rows:
        raise ValueError("package contains no tasks")
    seen = set()
    pins = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            _reject(index, "task must be an object")
        try:
            _reject_private(row, "row {}".format(index))
        except ValueError as error:
            _reject(index, str(error))
        if set(row) != set(REQUIRED_FIELDS):
            _reject(index, "fields must be exactly {}".format(REQUIRED_FIELDS))
        task_id = row["task_id"]
        if not _non_empty_string(task_id):
            _reject(index, "task_id must be a non-empty string")
        if task_id in seen:
            _reject(index, "duplicate task_id: {}".format(task_id))
        seen.add(task_id)
        if not _non_empty_string(row["goal"]):
            _reject(index, "goal must be a non-empty string")
        release = row["env_release"]
        if not isinstance(release, dict) or set(release) != {"ref_id", "fingerprint"}:
            _reject(index, "env_release fields are invalid")
        if not _non_empty_string(release["ref_id"]):
            _reject(index, "env_release.ref_id is invalid")
        fingerprint = release["fingerprint"]
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 16
            or any(char not in "0123456789abcdef" for char in fingerprint)
        ):
            _reject(index, "env_release.fingerprint must be 16 lowercase hex chars")
        pins.add((release["ref_id"], fingerprint))
        success_check = row["success_check"]
        if not isinstance(success_check, dict) or set(success_check) != {"verifier_spec"}:
            _reject(index, "success_check fields are invalid")
        verifier = success_check["verifier_spec"]
        if not isinstance(verifier, dict) or set(verifier) != {"kind", "payload"}:
            _reject(index, "verifier fields are invalid")
        if verifier["kind"] not in SUPPORTED_VERIFIERS:
            _reject(index, "unsupported verifier kind: {}".format(verifier["kind"]))
        if not isinstance(verifier["payload"], dict) or not verifier["payload"]:
            _reject(index, "verifier payload must be a non-empty object")
        try:
            _validate_payload(verifier["kind"], verifier["payload"])
        except ValueError as error:
            _reject(index, str(error))
        for field in ("max_steps", "seed"):
            if not isinstance(row[field], int) or isinstance(row[field], bool):
                _reject(index, "{} must be an integer".format(field))
        if row["max_steps"] < 1:
            _reject(index, "max_steps must be >= 1")
    if len(pins) != 1:
        raise ValueError("package tasks pin {} different releases".format(len(pins)))
    return rows, next(iter(pins))


def _is_faultsrc_rows(rows):
    for row in rows:
        verifier = row["success_check"]["verifier_spec"]
        if verifier["kind"] not in {"artifact_rubric", "answer_rubric"}:
            continue
        required = verifier["payload"].get("required") or {}
        if required.get("schema_version") == FAULTSRC_RESULT_CONTRACT:
            return True
    return False


def _is_faultsrc_package(manifest, rows):
    if (
        isinstance(manifest, dict)
        and manifest.get("result_contract") == FAULTSRC_RESULT_CONTRACT
    ):
        return True
    return _is_faultsrc_rows(rows)


def _validate_faultsrc_manifest(manifest, tasks_bytes):
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json must be an object for faultsrc packages")
    if manifest.get("profile") != "neutral":
        raise ValueError("faultsrc manifest.profile must be 'neutral'")
    if manifest.get("result_contract") != FAULTSRC_RESULT_CONTRACT:
        raise ValueError(
            "faultsrc manifest.result_contract must be {!r}".format(
                FAULTSRC_RESULT_CONTRACT
            )
        )
    expected = manifest.get("tasks_sha256")
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in expected)
    ):
        raise ValueError(
            "faultsrc manifest.tasks_sha256 must be a 64-character SHA-256 digest"
        )
    actual = hashlib.sha256(tasks_bytes).hexdigest()
    if expected.lower() != actual:
        raise ValueError("manifest.tasks_sha256 does not match tasks.jsonl")


def _split_rows(rows, split_plan):
    if split_plan is None:
        return rows, []
    if not isinstance(split_plan, dict):
        raise ValueError("audit/split_plan.json must be an object")
    partitions = {name: split_plan.get(name) for name in SPLIT_PARTITIONS}
    if not all(isinstance(value, list) for value in partitions.values()):
        raise ValueError("split_plan must contain search_train/validation/holdout lists")
    if any(
        not isinstance(task_id, str)
        for value in partitions.values()
        for task_id in value
    ):
        raise ValueError("split_plan entries must be task-id strings")
    assigned_ids = set()
    for name in SPLIT_PARTITIONS:
        task_ids = partitions[name]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError(
                "split_plan contains duplicate task ids in {}".format(name)
            )
        current_ids = set(task_ids)
        overlap = assigned_ids & current_ids
        if overlap:
            raise ValueError(
                "split_plan assigns task ids to multiple partitions: {}".format(
                    sorted(overlap)
                )
            )
        assigned_ids.update(current_ids)
    by_id = {row["task_id"]: row for row in rows}
    missing = sorted(assigned_ids - set(by_id))
    if missing:
        raise ValueError("split_plan references unknown task ids: {}".format(missing))
    unassigned = sorted(set(by_id) - assigned_ids)
    if unassigned:
        raise ValueError("split_plan does not assign tasks: {}".format(unassigned))
    public_ids = set(partitions["search_train"]) | set(partitions["validation"])
    return [row for row in rows if row["task_id"] in public_ids], [
        by_id[task_id] for task_id in partitions["holdout"]
    ]


__CONTRACT_VALIDATORS__


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\\n") as sink:
        for row in rows:
            projected = dict(row)
            goal = projected.get('goal')
            if not isinstance(goal, str) or not goal.strip():
                raise ValueError(
                    'task {} is missing a non-empty goal'.format(projected.get('task_id'))
                )
            projected['responses_create_params'] = {'input': goal}
            row = projected
            sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\\n")


def prepare(
    package_zip: Path = PACKAGE_ZIP,
    output_jsonl: Path = OUTPUT_JSONL,
    holdout_jsonl: Path = HOLDOUT_JSONL,
) -> tuple[Path, Path]:
    files = _read_package_members(package_zip)
    validated = validate_public_package(
        files,
        enforce_whitelist=__ENFORCE_WHITELIST__,
    )
    rows = validated["tasks"]
    pin = validated["pin"]
    split_plan = validated["split_plan"]
    public_rows, holdout_rows = _split_rows(rows, split_plan)
    _write_rows(output_jsonl, public_rows)
    _write_rows(holdout_jsonl, holdout_rows)
    print(
        "wrote {} ({} tasks) and {} ({} tasks), pin {}".format(
            output_jsonl, len(public_rows), holdout_jsonl, len(holdout_rows), pin
        )
    )
    return output_jsonl, holdout_jsonl


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-zip", type=Path, default=PACKAGE_ZIP)
    parser.add_argument("--output", type=Path, default=OUTPUT_JSONL)
    parser.add_argument("--holdout-output", type=Path, default=HOLDOUT_JSONL)
    args = parser.parse_args()
    try:
        prepare(args.package_zip, args.output, args.holdout_output)
    except (
        FileNotFoundError,
        GymContractError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        print("prepare failed: {}".format(error), file=sys.stderr)
        raise SystemExit(1)
'''
    # The generated script receives these validators from the single source
    # rendered below; omit the legacy standalone copies from its output.
    legacy_start = text.index("def _reject(index, message):")
    legacy_end = text.index("def _split_rows(rows, split_plan):")
    text = text[:legacy_start] + text[legacy_end:]
    return (
        text.replace("__NAME__", name)
        .replace("__MARKER__", PREPARE_GENERATED_MARKER)
        .replace("__ZIP__", zip_name)
        .replace("__DATA__", data_name)
        .replace("__HOLDOUT__", holdout_name)
        .replace("__REQUIRED__", required)
        .replace("__ENFORCE_WHITELIST__", repr(enforce_whitelist))
        .replace("__FAULTSRC_CONTRACT__", FAULTSRC_RESULT_CONTRACT)
        .replace("__TASK_METADATA_PATH__", TASK_METADATA_PATH)
        .replace(
            "__TASK_METADATA_SCHEMA_VERSION__",
            str(TASK_METADATA_SCHEMA_VERSION),
        )
        .replace(
            "__TASK_METADATA_FINGERPRINT_SCOPE__",
            TASK_METADATA_FINGERPRINT_SCOPE,
        )
        .replace(
            "__TASK_METADATA_ROOT_KEYS__",
            "frozenset({})".format(task_metadata_root_keys),
        )
        .replace(
            "__PUBLIC_AUDIT_MANIFEST_KEYS__",
            "frozenset({})".format(public_audit_manifest_keys),
        )
        .replace(
            "__PUBLIC_AUDIT_GENERATOR_KEYS__",
            "frozenset({})".format(public_audit_generator_keys),
        )
        .replace(
            "__EVIDENCE_GRADES__",
            "frozenset({})".format(json.dumps(sorted(EVIDENCE_GRADES))),
        )
        .replace(
            "__PUBLIC_PACKAGE_BASE_MEMBERS__",
            "frozenset({})".format(public_package_base_members),
        )
        .replace(
            "__FAULTSRC_PUBLIC_PACKAGE_MEMBERS__",
            "frozenset({})".format(faultsrc_public_package_members),
        )
        .replace(
            "__PUBLIC_PACKAGE_MEMBERS__",
            "frozenset({})".format(public_package_members),
        )
        .replace("__FORBIDDEN_PACKAGE_BYTES__", forbidden_package_bytes)
        .replace(
            "__GYM_FINGERPRINT_EXCLUDED__",
            "frozenset({})".format(
                json.dumps(sorted(GYM_FINGERPRINT_EXCLUDED))
            ),
        )
        .replace(
            "__PUBLIC_SPLIT_PLAN_KEYS__",
            "frozenset({})".format(public_split_plan_keys),
        )
        .replace(
            "__PUBLIC_SPLIT_VIEW_KEYS__",
            "frozenset({})".format(public_split_view_keys),
        )
        .replace(
            "__PUBLIC_QUOTA_AUDIT_KEYS__",
            "frozenset({})".format(public_quota_audit_keys),
        )
        .replace(
            "__PUBLIC_OOD_COVERAGE_KEYS__",
            "frozenset({})".format(public_ood_coverage_keys),
        )
        .replace(
            "__CONTRACT_VALIDATORS__",
            validators
            + "\n\ndef _validate(tasks):\n"
            + "    try:\n"
            + "        return validate_tasks(tasks)\n"
            + "    except GymContractError as error:\n"
            + "        raise ValueError(str(error)) from error\n",
        )
        .encode("utf-8")
    )


__all__ = [
    "DEFAULT_MAX_STEPS",
    "FAULTSRC_RESULT_CONTRACT",
    "GYM_CONTRACT_DESIGN",
    "GYM_CONTRACT_SECTIONS",
    "GYM_TASK_SCHEMA",
    "GymContractError",
    "PREPARE_GENERATED_MARKER",
    "PUBLIC_AUDIT_GENERATOR_KEYS",
    "PUBLIC_AUDIT_MANIFEST_KEYS",
    "SUPPORTED_VERIFIER_KINDS",
    "SPLIT_PARTITIONS",
    "TASK_FIELDS",
    "benchmark_config",
    "benchmark_manifest",
    "prepare_script",
    "validate_public_audit_manifest",
    "validate_tasks",
]
