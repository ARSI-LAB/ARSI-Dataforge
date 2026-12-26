"""envsynth integration point for the faultsrc kernel.

This is the only faultsrc module allowed to import envsynth layers. It turns
validated scenarios into a host-scored package. The default surface is the
surface-neutral public core, with strict projection to the published file
contract; terminal execution projection is optional and exists only when
``surface="terminal"`` is requested explicitly. Terminal replay and tool
material belong to the Gym-side execution surface, not to the neutral core.
The host-only scoring oracle remains outside the published zip. Gate failure
raises instead of publishing a half-checked package.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Mapping, Optional, Sequence

from data_designer.pipelines.envsynth import gates, gym_contract, package
from data_designer.pipelines.envsynth.package_identity import (
    compute_content_digest,
    compute_fingerprint,
)
from data_designer.pipelines.envsynth.serialization import json_bytes, jsonl_bytes
from data_designer.pipelines.envsynth.domains import faultsrc_profile
from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.error_sites import EVIDENCE_GRADES
from data_designer.pipelines.faultsrc.package import (
    FAULTSRC_RESULT_CONTRACT,
    PASS_SCORE,
    TASK_METADATA_FINGERPRINT_SCOPE,
    TASK_METADATA_SCHEMA_VERSION,
)
from data_designer.pipelines.faultsrc.split import public_split_plan, validate_split_plan
from data_designer.pipelines.faultsrc import variants


class FaultsrcPackageError(RuntimeError):
    """The scenario set failed a pre-freeze gate; nothing is published."""


TASK_METADATA_PATH = gym_contract.TASK_METADATA_PATH
FAULTSRC_PUBLIC_PACKAGE_FILES = gym_contract.FAULTSRC_PUBLIC_PACKAGE_MEMBERS
FAULTSRC_SPLIT_PLAN_PATH = "audit/split_plan.json"
PUBLIC_AUDIT_MANIFEST_FIELDS = frozenset(
    ("schema_version", "ref_id", "generator", "clock", "task_count")
)
PUBLIC_AUDIT_GENERATOR_FIELDS = frozenset(("name", "code_hash", "seed"))


def _required_public_files(*, require_split: bool) -> frozenset[str]:
    required = FAULTSRC_PUBLIC_PACKAGE_FILES - {TASK_METADATA_PATH}
    if not require_split:
        required -= {FAULTSRC_SPLIT_PLAN_PATH}
    return required


def _resolve_surface(
    surface: Optional[str], surface_neutral: Optional[bool]
) -> str:
    if surface is not None:
        if not isinstance(surface, str) or surface not in ("neutral", "terminal"):
            raise FaultsrcPackageError(
                "surface must be either 'neutral' or 'terminal'"
            )
    if surface_neutral is not None and not isinstance(surface_neutral, bool):
        raise FaultsrcPackageError("surface_neutral must be a boolean")

    requested = None
    if surface_neutral is True:
        requested = "neutral"
    elif surface_neutral is False:
        requested = "terminal"
    if surface is not None and requested is not None and surface != requested:
        raise FaultsrcPackageError(
            "surface and surface_neutral request contradictory projections"
        )
    return surface or requested or "neutral"


def build_inputs(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    scenario_validator: Optional[Callable[[FaultScenario, ScenarioSpec], None]] = None,
    pass_score: float = PASS_SCORE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if scenario_validator is None:
        from data_designer.pipelines.faultsrc.scenarios.catalog import (
            validate_combined_scenario,
        )

        scenario_validator = validate_combined_scenario
    domain, draft = faultsrc_profile.build_inputs(
        scenarios, spec, scenario_validator=scenario_validator
    )
    for task in draft.get("tasks", []):
        if not isinstance(task, dict):
            continue
        metadata = task.setdefault("metadata", {})
        rubric = metadata.get("rubric")
        if isinstance(rubric, dict):
            rubric["pass_score"] = pass_score
    return domain, draft


def build_package(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    ref_id: str,
    version: int = 1,
    seed: int = 42,
    quality_threshold: float = 0.5,
    strategies: Optional[Mapping[str, str]] = None,
    split_plan: Optional[Mapping[str, Any]] = None,
    expert_review: Optional[Mapping[str, Any]] = None,
    expert_evidence_path: Optional[str] = None,
    scenario_validator: Optional[Callable[[FaultScenario, ScenarioSpec], None]] = None,
    provenance: Optional[Mapping[str, Any]] = None,
    pass_score: float = PASS_SCORE,
    surface_neutral: Optional[bool] = None,
    surface: Optional[str] = None,
    project_public: bool = True,
    require_strict_quota: bool = False,
) -> package.EnvPackageBundle:
    """Build a gated faultsrc package for one execution surface.

    The default surface is the surface-neutral public core. Passing
    ``surface="terminal"`` explicitly requests the optional terminal execution
    projection; the legacy ``surface_neutral`` flag is accepted as an alias.
    ``project_public=False`` returns the pre-projection terminal bundle with
    its oracle sidecars so callers can inspect the internal package.
    ``version`` is an internal ledger epoch and never selects a package for
    consumers. Unknown product or result-contract metadata does not change the
    neutral public contract.
    """
    if not isinstance(project_public, bool):
        raise FaultsrcPackageError("project_public must be a boolean")
    requested_surface = _resolve_surface(surface, surface_neutral)
    if (
        isinstance(pass_score, bool)
        or not isinstance(pass_score, (int, float))
        or not 0 <= float(pass_score) <= 1
    ):
        raise FaultsrcPackageError("pass_score must be an explicit number in [0, 1]")
    audit_assets = _s0_audit_assets(
        scenarios,
        strategies,
        split_plan,
        require_strict_quota=require_strict_quota,
    )
    if split_plan is not None:
        # Anti-memorization (§10): shipped holdout tasks are perturbed twins;
        # ids/budget/split stay frozen. Recorded in audit for provenance.
        scenarios = variants.perturb_holdout(scenarios, split_plan)
        record = {
            "operator_version": variants.OPERATOR_VERSION,
            "perturbed_task_ids": sorted(split_plan["holdout"]),
        }
        audit_assets = dict(audit_assets or {})
        audit_assets["audit/holdout_perturbation.json"] = (
            json.dumps(record, sort_keys=True, indent=2) + "\n"
        )
    domain, draft = build_inputs(
        scenarios,
        spec,
        scenario_validator=scenario_validator,
        pass_score=pass_score,
    )
    bundle = package.build_env_package(
        domain,
        draft,
        ref_id=ref_id,
        version=version,
        profile=requested_surface,
        seed=seed,
        mode="template",
        expert_review=dict(expert_review) if expert_review is not None else None,
        audit_assets=audit_assets,
    )
    bundle.manifest["pass_score"] = pass_score
    report = gates.run_gates(
        bundle,
        quality_threshold=quality_threshold,
        expert_review=dict(expert_review) if expert_review is not None else None,
        expert_evidence_path=expert_evidence_path,
    )
    if not report["passed"]:
        raise FaultsrcPackageError(
            "faultsrc package failed gates: {}".format(report["failedChecks"])
        )
    finalized = package.finalize_bundle(bundle, report)
    attach_oracle_sidecars(finalized, scenarios)
    if requested_surface == "neutral" and project_public:
        project_public_surface(
            finalized,
            task_families={
                scenario.scenario_id: scenario.family for scenario in scenarios
            },
            # Direct API builds are previews unless a split was explicitly
            # supplied. The publish boundary still rejects a missing split.
            require_split=split_plan is not None,
        )
        attach_oracle_sidecars(finalized, scenarios)
    return finalized


def attach_oracle_sidecars(
    bundle: package.EnvPackageBundle, scenarios: Sequence[FaultScenario]
) -> None:
    """Attach the host-only scoring oracle beside package.zip."""
    by_id = {scenario.scenario_id: scenario for scenario in scenarios}
    rows: list[dict[str, Any]] = []
    for task in bundle.gym_tasks:
        scenario = by_id[task["task_id"]]
        payload = task["success_check"]["verifier_spec"]["payload"]
        gold = scenario.gold_submission()
        rows.append(
            {
                "task_id": task["task_id"],
                "reference": {name: gold[name] for name in payload["fields"]},
            }
        )
    bundle.sidecars.clear()
    oracle = jsonl_bytes(rows)
    bundle.sidecars["oracle.jsonl"] = oracle
    bundle.sidecars["oracle.pin.json"] = json_bytes(
        {
            "tasks_sha256": bundle.manifest["tasks_sha256"],
            "oracle_sha256": hashlib.sha256(oracle).hexdigest(),
        }
    )


_INTERNAL_PACKAGE_FILES = frozenset(
    (
        "env_spec.json",
        "replay/replay.jsonl",
        "audit/env_spec.yaml",
        "audit/rules.yaml",
        "audit/event_model.yaml",
        "audit/simulator_prompt.md",
        "audit/grounding/chunks.jsonl",
        "audit/grounding/index.json",
        "audit/anchors/holdout.jsonl",
        "audit/tasks.jsonl",
        "audit/gym_projection.json",
        "audit/replay/trie.json",
        "audit/holdout_perturbation.json",
    )
)
_INTERNAL_PACKAGE_PREFIXES = (
    "audit/npc_cards/",
    "audit/strategies/",
)


def _validate_package_relative_path(path: Any) -> str:
    if not isinstance(path, str) or not path:
        raise FaultsrcPackageError("package file paths must be non-empty strings")
    if "\x00" in path or "\\" in path:
        raise FaultsrcPackageError(f"package file path is invalid: {path!r}")
    if path.startswith("/") or (len(path) >= 2 and path[1] == ":"):
        raise FaultsrcPackageError(
            f"package file path must stay inside the package root: {path!r}"
        )
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise FaultsrcPackageError(
            f"package file path escapes its root: {path!r}"
        )
    return path


def _internal_projection_file(path: str) -> bool:
    return path in _INTERNAL_PACKAGE_FILES or path.startswith(
        _INTERNAL_PACKAGE_PREFIXES
    )


def _validated_projection_files(
    files: Mapping[str, bytes],
    *,
    ignore_unknown: bool,
    require_split: bool,
) -> dict[str, bytes]:
    unknown: list[str] = []
    for path in files:
        validated = _validate_package_relative_path(path)
        if (
            validated not in FAULTSRC_PUBLIC_PACKAGE_FILES
            and not _internal_projection_file(validated)
        ):
            unknown.append(validated)
    if unknown and not ignore_unknown:
        raise FaultsrcPackageError(
            "package files are outside the declared neutral public and "
            "terminal internal contracts: {}".format(", ".join(sorted(unknown)))
        )

    projected = {
        path: data
        for path, data in files.items()
        if path in FAULTSRC_PUBLIC_PACKAGE_FILES
    }
    required_inputs = _required_public_files(require_split=require_split)
    missing = sorted(required_inputs - set(projected))
    if missing:
        raise FaultsrcPackageError(
            "package is missing required public projection files: {}".format(
                ", ".join(missing)
            )
        )
    return projected


def _project_public_files(
    files: dict[str, bytes],
    *,
    ignore_unknown: bool,
    require_split: bool,
) -> dict[str, bytes]:
    projected = _validated_projection_files(
        files,
        ignore_unknown=ignore_unknown,
        require_split=require_split,
    )
    projected.pop(TASK_METADATA_PATH, None)

    try:
        task_rows = [
            json.loads(line)
            for line in projected["tasks.jsonl"].decode("utf-8").splitlines()
            if line.strip()
        ]
        if not all(isinstance(row, dict) for row in task_rows):
            raise ValueError("task rows must be objects")
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise FaultsrcPackageError(
            f"package tasks.jsonl is not valid JSONL: {error}"
        ) from error
    for row in task_rows:
        row.pop("expected_files", None)
        verifier = (row.get("success_check") or {}).get("verifier_spec")
        if verifier is None:
            verifier = row.get("verifier_spec")
        payload = (verifier or {}).get("payload")
        if isinstance(payload, dict):
            payload.pop("path", None)
            payload.pop("artifact", None)
    projected["tasks.jsonl"] = jsonl_bytes(task_rows)

    try:
        snapshot_rows = [
            json.loads(line)
            for line in projected["fs/snapshot.jsonl"].decode("utf-8").splitlines()
            if line.strip()
        ]
        if not all(isinstance(row, dict) for row in snapshot_rows):
            raise ValueError("snapshot rows must be objects")
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise FaultsrcPackageError(
            f"package fs/snapshot.jsonl is not valid JSONL: {error}"
        ) from error
    for row in snapshot_rows:
        path = str(row.get("path") or "")
        if path.startswith("/"):
            row["path"] = path.lstrip("/")
        if row.get("path") == "data/tools/catalog.json":
            try:
                catalog = json.loads(str(row.get("content") or "{}"))
            except json.JSONDecodeError as error:
                raise FaultsrcPackageError(
                    f"package catalog.json is not valid JSON: {error}"
                ) from error
            if not isinstance(catalog, dict):
                raise FaultsrcPackageError("package catalog.json must be an object")
            catalog.pop("tools", None)
            evidence = catalog.get("evidence") or {}
            if not isinstance(evidence, Mapping):
                raise FaultsrcPackageError(
                    "package catalog.json evidence must be an object"
                )
            for entries in evidence.values():
                if not isinstance(entries, list):
                    raise FaultsrcPackageError(
                        "package catalog.json evidence entries must be lists"
                    )
                for entry in entries:
                    if not isinstance(entry, dict):
                        raise FaultsrcPackageError(
                            "package catalog.json evidence entries must be objects"
                        )
                    entry_path = str(entry.get("path") or "")
                    if entry_path.startswith("/"):
                        entry["path"] = entry_path.lstrip("/")
            row["content"] = (
                json.dumps(
                    catalog,
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                )
                + "\n"
            )
    projected["fs/snapshot.jsonl"] = jsonl_bytes(snapshot_rows)
    projected["audit/manifest.json"] = _project_public_audit_manifest(
        projected["audit/manifest.json"]
    )
    return projected


def _project_public_audit_manifest(raw: bytes) -> bytes:
    """Rebuild the public audit manifest from a strict field whitelist.

    The internal audit manifest intentionally carries generator, source,
    grounding, expert-review and gate provenance. None of that rich metadata
    belongs to the portable package contract. Public consumers receive a
    small, frozen projection whose shape can be validated without importing
    DataForge internals.
    """
    try:
        source = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FaultsrcPackageError(
            f"package audit/manifest.json is not valid JSON: {error}"
        ) from error
    if not isinstance(source, Mapping):
        raise FaultsrcPackageError("package audit/manifest.json must be an object")

    missing = sorted(PUBLIC_AUDIT_MANIFEST_FIELDS - set(source))
    if missing:
        raise FaultsrcPackageError(
            "package audit/manifest.json is missing public fields: {}".format(
                ", ".join(missing)
            )
        )

    schema_version = source.get("schema_version")
    ref_id = source.get("ref_id")
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise FaultsrcPackageError(
            "package audit/manifest.json schema_version must be a non-empty string"
        )
    if not isinstance(ref_id, str) or not ref_id.strip():
        raise FaultsrcPackageError(
            "package audit/manifest.json ref_id must be a non-empty string"
        )

    generator = source.get("generator")
    if not isinstance(generator, Mapping):
        raise FaultsrcPackageError(
            "package audit/manifest.json generator must be an object"
        )
    missing_generator = sorted(PUBLIC_AUDIT_GENERATOR_FIELDS - set(generator))
    if missing_generator:
        raise FaultsrcPackageError(
            "package audit/manifest.json generator is missing public fields: {}".format(
                ", ".join(missing_generator)
            )
        )
    name = generator.get("name")
    code_hash = generator.get("code_hash")
    seed = generator.get("seed")
    if not isinstance(name, str) or not name.strip():
        raise FaultsrcPackageError(
            "package audit/manifest.json generator.name must be a non-empty string"
        )
    if not isinstance(code_hash, str) or not code_hash.strip():
        raise FaultsrcPackageError(
            "package audit/manifest.json generator.code_hash must be a non-empty string"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise FaultsrcPackageError(
            "package audit/manifest.json generator.seed must be an integer"
        )

    clock = source.get("clock")
    if clock is not None and not isinstance(clock, Mapping):
        raise FaultsrcPackageError(
            "package audit/manifest.json clock must be an object or null"
        )
    task_count = source.get("task_count")
    if isinstance(task_count, bool) or not isinstance(task_count, int) or task_count < 0:
        raise FaultsrcPackageError(
            "package audit/manifest.json task_count must be a non-negative integer"
        )

    public = {
        "schema_version": schema_version,
        "ref_id": ref_id,
        "generator": {
            "name": name,
            "code_hash": code_hash,
            "seed": seed,
        },
        "clock": dict(clock) if clock is not None else None,
        "task_count": task_count,
    }
    return json_bytes(public)


def project_public_surface(
    bundle: package.EnvPackageBundle,
    *,
    task_families: Optional[Mapping[str, str]] = None,
    ignore_unknown: bool = False,
    require_split: bool = False,
) -> None:
    """Project a package bundle to the surface-neutral public contract.

    Contract files are allowed. Known terminal-only files are intentionally
    dropped. Any other file fails closed unless ``ignore_unknown=True`` is
    explicitly supplied. Direct calls produce a preview public core by default;
    final releases must explicitly pass ``require_split=True``. All validation
    and byte construction complete before the bundle is mutated.
    """
    if not isinstance(require_split, bool):
        raise FaultsrcPackageError("require_split must be a boolean")
    task_metadata = _validated_task_metadata(bundle, task_families)
    files = _project_public_files(
        dict(bundle.files),
        ignore_unknown=ignore_unknown,
        require_split=require_split,
    )

    manifest = dict(bundle.manifest)
    try:
        ref_id = str(manifest["ref_id"])
    except KeyError as error:
        raise FaultsrcPackageError("package manifest is missing ref_id") from error
    profile = "neutral"
    manifest["profile"] = profile
    manifest["result_contract"] = FAULTSRC_RESULT_CONTRACT
    base_fingerprint = compute_fingerprint(ref_id, "1", profile, files)
    files[TASK_METADATA_PATH] = json_bytes(
        {
            "schema_version": TASK_METADATA_SCHEMA_VERSION,
            "fingerprint_scope": TASK_METADATA_FINGERPRINT_SCOPE,
            "package_fingerprint": base_fingerprint,
            "tasks": {
                task_id: task_metadata[task_id]
                for task_id in sorted(task_metadata)
            },
        }
    )
    missing = sorted(_required_public_files(require_split=require_split) - set(files))
    if missing:
        raise FaultsrcPackageError(
            "package is missing required public projection files: {}".format(
                ", ".join(missing)
            )
        )
    fingerprint = compute_fingerprint(ref_id, "1", profile, files)

    try:
        task_rows = [
            json.loads(line)
            for line in files["tasks.jsonl"].decode("utf-8").splitlines()
            if line.strip()
        ]
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise FaultsrcPackageError(
            f"projected tasks.jsonl is not readable: {error}"
        ) from error
    for row in task_rows:
        release = row.get("env_release")
        if isinstance(release, dict):
            release["fingerprint"] = fingerprint
    files["tasks.jsonl"] = jsonl_bytes(task_rows)
    manifest["fingerprint"] = fingerprint
    manifest["tasks_sha256"] = hashlib.sha256(files["tasks.jsonl"]).hexdigest()
    files["manifest.json"] = json_bytes(manifest)
    content_digest = compute_content_digest(ref_id, profile, files)
    manifest["content_digest"] = content_digest
    files["manifest.json"] = json_bytes(manifest)
    zip_bytes = package.deterministic_zip_bytes(files)
    asset_sha256 = hashlib.sha256(zip_bytes).hexdigest()

    bundle.files = files
    bundle.manifest = manifest
    bundle.audit_manifest = json.loads(files["audit/manifest.json"].decode("utf-8"))
    bundle.content_fingerprint = fingerprint
    bundle.content_digest = content_digest
    bundle.zip_bytes = zip_bytes
    bundle.asset_sha256 = asset_sha256


def _trusted_task_metadata(
    tasks: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, str]]:
    entries: dict[str, dict[str, str]] = {}
    for task in tasks:
        if not isinstance(task, Mapping):
            raise FaultsrcPackageError("trusted task metadata entries must be objects")
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise FaultsrcPackageError(
                "trusted task metadata requires a non-empty task_id"
            )
        if task_id in entries:
            raise FaultsrcPackageError(
                f"duplicate trusted task id in task metadata: {task_id!r}"
            )
        metadata = task.get("metadata")
        family = metadata.get("family") if isinstance(metadata, Mapping) else None
        if not isinstance(family, str) or not family.strip():
            raise FaultsrcPackageError(
                f"trusted task metadata has no non-empty family for {task_id!r}"
            )
        evidence_grade = (
            metadata.get("evidence_grade")
            if isinstance(metadata, Mapping)
            else None
        )
        if evidence_grade not in EVIDENCE_GRADES:
            raise FaultsrcPackageError(
                f"trusted task metadata has an invalid evidence_grade for {task_id!r}"
            )
        entries[task_id] = {
            "family": family,
            "evidence_grade": evidence_grade,
        }
    return entries


def _package_task_ids(bundle: package.EnvPackageBundle) -> set[str]:
    try:
        rows = [
            json.loads(line)
            for line in bundle.files["tasks.jsonl"].decode("utf-8").splitlines()
            if line.strip()
        ]
    except (KeyError, UnicodeDecodeError, ValueError) as error:
        raise FaultsrcPackageError(
            f"package tasks.jsonl is not readable: {error}"
        ) from error
    task_ids: set[str] = set()
    for row in rows:
        task_id = row.get("task_id") if isinstance(row, Mapping) else None
        if not isinstance(task_id, str) or not task_id:
            raise FaultsrcPackageError("package task rows require a non-empty task_id")
        if task_id in task_ids:
            raise FaultsrcPackageError(
                f"duplicate task id in package tasks.jsonl: {task_id!r}"
            )
        task_ids.add(task_id)
    return task_ids


def _validated_task_metadata(
    bundle: package.EnvPackageBundle,
    task_families: Optional[Mapping[str, str]],
) -> dict[str, dict[str, str]]:
    trusted = _trusted_task_metadata(bundle.tasks)
    if task_families is None:
        entries = trusted
    else:
        entries = {
            task_id: dict(entry)
            for task_id, entry in trusted.items()
        }
        for task_id, family in task_families.items():
            if not isinstance(task_id, str) or not task_id:
                raise FaultsrcPackageError("task family map keys must be task ids")
            if task_id not in entries:
                raise FaultsrcPackageError(
                    f"task family map contains unknown task id: {task_id!r}"
                )
            if not isinstance(family, str) or not family.strip():
                raise FaultsrcPackageError(
                    f"task family map has no non-empty family for {task_id!r}"
                )
            if entries[task_id]["family"] != family:
                raise FaultsrcPackageError(
                    "task family map does not match construction-time task metadata"
                )

    public_ids = _package_task_ids(bundle)
    metadata_ids = set(entries)
    if metadata_ids != public_ids:
        missing = sorted(public_ids - metadata_ids)
        extra = sorted(metadata_ids - public_ids)
        raise FaultsrcPackageError(
            "trusted task metadata task set mismatch: "
            f"missing={missing}, extra={extra}"
        )
    return entries


def _s0_audit_assets(
    scenarios: Sequence[FaultScenario],
    strategies: Optional[Mapping[str, str]],
    split_plan: Optional[Mapping[str, Any]],
    *,
    require_strict_quota: bool = False,
) -> Optional[dict[str, str]]:
    """Reference strategies and split plan travel in audit/ only (§6.1/§7.1)."""
    if strategies is None and split_plan is None:
        return None
    assets: dict[str, str] = {}
    if strategies is not None:
        families = {scenario.family for scenario in scenarios}
        for family in sorted(families):
            text = strategies.get(family)
            if not isinstance(text, str) or not text.strip():
                raise FaultsrcPackageError(
                    f"missing reference strategy for scenario family {family!r}"
                )
            assets[f"audit/strategies/{family}.md"] = text
    if split_plan is not None:
        try:
            validate_split_plan(
                split_plan,
                scenarios,
                require_strict_quota=require_strict_quota,
            )
        except ValueError as error:
            raise FaultsrcPackageError(f"invalid split plan: {error}") from error
        try:
            payload = json.dumps(
                public_split_plan(split_plan),
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
            )
        except TypeError as error:
            raise FaultsrcPackageError(f"split plan is not JSON-serializable: {error}") from error
        assets["audit/split_plan.json"] = payload + "\n"
    return assets


__all__ = [
    "FaultsrcPackageError",
    "FAULTSRC_PUBLIC_PACKAGE_FILES",
    "TASK_METADATA_PATH",
    "TASK_METADATA_FINGERPRINT_SCOPE",
    "TASK_METADATA_SCHEMA_VERSION",
    "attach_oracle_sidecars",
    "build_inputs",
    "build_package",
    "project_public_surface",
]
