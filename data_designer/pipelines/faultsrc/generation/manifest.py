"""Generation bundle manifest binding candidate and draft-pack content."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .compiler import (
    _pack_summary,
    _validated_drafts,
    generation_status,
)
from .contracts import canonical_digest
from ..scenario_data import scenario_from_dict, scenario_to_dict
from .tools import (
    _read_json,
    _source_pin_map,
    _workspace_file,
    _workspace_owner,
    _workspace_request,
    _workspace_root,
    _workspace_ruleset,
    _write_once_json,
)

_DEFAULT_GENERATOR_ID = "data-designer-faultsrc-generation"
_MANIFEST_PATH = "bundle/generation-manifest.json"


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _parse_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"generation manifest {field} must be non-empty")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(
            f"generation manifest {field} must be an ISO-8601 timestamp"
        ) from error
    if parsed.tzinfo is None:
        raise ValueError(
            f"generation manifest {field} must include a timezone"
        )
    return parsed


def _generator_audit(request: Any, started_at: str, finished_at: str) -> dict[str, str]:
    generator_id = (
        os.environ.get("FAULTSRC_GENERATOR_ID", "").strip()
        or _DEFAULT_GENERATOR_ID
    )
    run_id = (
        os.environ.get("FAULTSRC_RUN_ID", "").strip()
        or request.request_id
    )
    _ = _parse_timestamp(started_at, "generator.started_at")
    _ = _parse_timestamp(finished_at, "generator.finished_at")
    return {
        "id": generator_id,
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def _manifest_finished_at(workspace: Path) -> str:
    path = _workspace_file(
        workspace,
        _MANIFEST_PATH,
        allow_missing=True,
    )
    if not path.exists():
        return _utc_now()
    existing = _read_json(path)
    if not isinstance(existing, Mapping):
        raise ValueError("generation manifest must be an object")
    generator = existing.get("generator")
    if not isinstance(generator, Mapping):
        raise ValueError("generation manifest generator must be an object")
    finished_at = generator.get("finished_at")
    _ = _parse_timestamp(finished_at, "generator.finished_at")
    return finished_at


def _pack_directories(workspace: Path) -> tuple[Path, ...]:
    packs_root = workspace / "bundle" / "packs"
    if packs_root.is_symlink() or not packs_root.is_dir():
        raise ValueError(f"generation packs directory is invalid: {packs_root}")
    directories: list[Path] = []
    for batch_dir in sorted(packs_root.iterdir(), key=lambda path: path.name):
        if batch_dir.is_symlink() or not batch_dir.is_dir():
            raise ValueError(f"pack batch path must be a directory: {batch_dir}")
        for pack_dir in sorted(batch_dir.iterdir(), key=lambda path: path.name):
            if pack_dir.is_symlink() or not pack_dir.is_dir():
                raise ValueError(f"pack path must be a directory: {pack_dir}")
            directories.append(pack_dir)
    if not directories:
        raise ValueError("generation workspace has no compiled draft packs")
    return tuple(directories)


def _load_pack(
    workspace: Path,
    pack_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    scenarios_path = _workspace_file(
        workspace,
        (pack_dir / "scenarios.json").relative_to(workspace).as_posix(),
    )
    record_path = _workspace_file(
        workspace,
        (pack_dir / "batch-delta.json").relative_to(workspace).as_posix(),
    )
    strategies_path = _workspace_file(
        workspace,
        (pack_dir / "strategies.json").relative_to(workspace).as_posix(),
    )
    payload = _read_json(scenarios_path)
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"pack scenarios.json must be a non-empty list: {pack_dir}")
    scenarios: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, Mapping):
            raise ValueError(f"pack scenario entries must be objects: {pack_dir}")
        try:
            scenarios.append(scenario_to_dict(scenario_from_dict(item)))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"pack scenario is invalid in {pack_dir}: {error}"
            ) from error

    record = _read_json(record_path)
    if not isinstance(record, Mapping) or record.get("schemaVersion") != 1:
        raise ValueError(f"pack batch-delta.json has an invalid schema: {pack_dir}")
    ids = [scenario["scenario_id"] for scenario in scenarios]
    if ids != list(record.get("expected_ids", ())):
        raise ValueError(f"pack scenarios differ from expected_ids: {pack_dir}")
    families = {scenario["family"] for scenario in scenarios}
    if families != {record.get("family")}:
        raise ValueError(f"pack scenarios differ from batch family: {pack_dir}")
    entry_codes = sorted(
        {
            code
            for scenario in scenarios
            for code in scenario["symptom"].get("entry_codes", ())
        }
    )
    if entry_codes != list(record.get("entry_codes", ())):
        raise ValueError(f"pack entry codes differ from batch-delta: {pack_dir}")
    root_types = sorted(
        {
            root_type
            for scenario in scenarios
            for root_type in scenario["root_cause"]["types"]
        }
    )
    if root_types != list(record.get("root_types", ())):
        raise ValueError(f"pack root types differ from batch-delta: {pack_dir}")

    strategies = _read_json(strategies_path)
    if not isinstance(strategies, Mapping):
        raise ValueError(f"pack strategies.json must be an object: {pack_dir}")
    family = record["family"]
    strategy = strategies.get(family)
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError(f"pack strategies.json does not cover {family!r}")
    return (
        scenarios,
        dict(record),
        dict(strategies),
    )


def _ruleset_lock(workspace: Path) -> dict[str, Any]:
    lock = _read_json(_workspace_file(workspace, "ruleset.lock.json"))
    if not isinstance(lock, Mapping):
        raise ValueError("ruleset.lock.json must be an object")
    identity = lock.get("ruleset")
    if (
        lock.get("schema_version") != 1
        or not isinstance(identity, Mapping)
        or not isinstance(lock.get("digest"), str)
    ):
        raise ValueError("ruleset.lock.json has an invalid schema")
    return {
        "id": identity.get("id"),
        "version": identity.get("version"),
        "digest": lock["digest"],
    }


def _candidate_summary(workspace: Path) -> tuple[str, int]:
    path = _workspace_file(workspace, "candidates.jsonl")
    content = path.read_bytes()
    count = sum(1 for line in content.splitlines() if line.strip())
    return hashlib.sha256(content).hexdigest(), count


def write_generation_manifest(workspace: Path) -> dict[str, Any]:
    """Write one deterministic manifest for all compiled draft packs."""
    root = _workspace_root(workspace)
    request = _workspace_request(root)
    _workspace_ruleset(root, request)
    pinned = _source_pin_map(root, request)
    owner = _workspace_owner(root)
    validated = {
        draft.scenario_id: draft
        for draft in _validated_drafts(root)
    }

    pack_summaries: list[dict[str, Any]] = []
    manifested_ids: set[str] = set()
    for pack_dir in _pack_directories(root):
        scenarios, record, strategies = _load_pack(root, pack_dir)
        for scenario in scenarios:
            scenario_id = scenario["scenario_id"]
            validated_draft = validated.get(scenario_id)
            if validated_draft is None:
                raise ValueError(
                    f"pack scenario {scenario_id!r} has no validated draft"
                )
            if canonical_digest(scenario) != validated_draft.digest:
                raise ValueError(
                    f"pack scenario {scenario_id!r} differs from its validated "
                    "content digest"
                )
            manifested_ids.add(scenario_id)
        pack_summaries.append(
            _pack_summary(
                root,
                pack_dir,
                scenarios,
                record,
                strategies,
            )
        )

    missing = sorted(set(validated) - manifested_ids)
    if missing:
        raise ValueError(f"generation manifest is missing validated drafts: {missing}")

    status = generation_status(root)
    candidates_digest, candidates_count = _candidate_summary(root)
    finished_at = _manifest_finished_at(root)
    body = {
        "schema_version": 1,
        "status": "generated_unreviewed",
        "request_id": request.request_id,
        "request_digest": canonical_digest(request.to_mapping()),
        "seed": request.seed,
        "generator": _generator_audit(
            request,
            owner["created_at"],
            finished_at,
        ),
        "ruleset": _ruleset_lock(root),
        "source": {
            "repositories": list(request.source["repositories"]),
            "commits": {
                repo: pinned[repo]["commit"]
                for repo in request.source["repositories"]
            },
            "checkout_roots": {
                repo: pinned[repo]["checkout_root"]
                for repo in request.source["repositories"]
            },
        },
        "candidates_digest": candidates_digest,
        "candidates_count": candidates_count,
        "packs": sorted(
            pack_summaries,
            key=lambda pack: (pack["family"], pack["batch_id"], pack["pack_dir"]),
        ),
        "unresolved_review": status["needs_review"],
        "warnings": {
            "pending_validation": status["pending_validation"],
            "stale_validation": status["stale_validation"],
            "invalid_drafts": status["invalid_drafts"],
        },
    }
    manifest = {**body, "content_digest": canonical_digest(body)}
    _write_once_json(
        root / "bundle" / "generation-manifest.json",
        manifest,
        root,
        label="generation manifest",
    )
    return manifest


__all__ = ["write_generation_manifest"]
