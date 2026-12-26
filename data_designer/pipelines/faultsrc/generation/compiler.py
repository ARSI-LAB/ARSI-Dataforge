"""Deterministic draft-pack compilation for faultsrc generation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import canonical_digest
from ..scenario_data import scenario_from_dict, scenario_to_dict
from .tools import (
    _SAFE_SCENARIO_ID,
    _read_json,
    _source_pin_map,
    _workspace_file,
    _workspace_request,
    _workspace_root,
    _workspace_ruleset,
    _write_once_json,
)

_BATCH_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_SAFE_FAMILY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True)
class _Draft:
    scenario_id: str
    family: str
    normalized: dict[str, Any]
    digest: str
    path: Path


def _draft_paths(workspace: Path) -> tuple[Path, ...]:
    drafts_dir = workspace / "drafts"
    if drafts_dir.is_symlink() or not drafts_dir.is_dir():
        raise ValueError(f"generation drafts directory is invalid: {drafts_dir}")
    return tuple(
        sorted(
            (
                _workspace_file(
                    workspace,
                    path.relative_to(workspace).as_posix(),
                )
                for path in drafts_dir.glob("*.json")
            ),
            key=lambda path: path.name,
        )
    )


def _load_draft(workspace: Path, path: Path) -> _Draft:
    try:
        scenario = scenario_from_dict(_read_json(path))
        normalized = scenario_to_dict(scenario)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"generation draft is invalid: {path}: {error}") from error
    scenario_id = scenario.scenario_id
    if not isinstance(scenario_id, str) or not _SAFE_SCENARIO_ID.fullmatch(
        scenario_id
    ):
        raise ValueError(f"generation draft has unsafe scenario_id: {path}")
    if not isinstance(scenario.family, str) or not _SAFE_FAMILY.fullmatch(
        scenario.family
    ):
        raise ValueError(f"generation draft has unsafe family: {path}")
    return _Draft(
        scenario_id=scenario_id,
        family=scenario.family,
        normalized=normalized,
        digest=canonical_digest(normalized),
        path=path,
    )


def _validation_path(workspace: Path, scenario_id: str) -> Path:
    return _workspace_file(
        workspace,
        f"validation/{scenario_id}.json",
    )


def _validated_drafts(workspace: Path) -> tuple[_Draft, ...]:
    validated: list[_Draft] = []
    seen: set[str] = set()
    for path in _draft_paths(workspace):
        draft = _load_draft(workspace, path)
        if draft.scenario_id in seen:
            raise ValueError(
                f"generation drafts contain duplicate scenario_id "
                f"{draft.scenario_id!r}"
            )
        seen.add(draft.scenario_id)
        try:
            record = _read_json(_validation_path(workspace, draft.scenario_id))
        except (OSError, ValueError) as error:
            raise ValueError(
                f"generation draft {draft.scenario_id!r} has no validation record"
            ) from error
        if not isinstance(record, Mapping) or record.get("ok") is not True:
            raise ValueError(
                f"generation draft {draft.scenario_id!r} did not pass validation"
            )
        if (
            record.get("scenario_id") != draft.scenario_id
            or record.get("content_digest") != draft.digest
        ):
            raise ValueError(
                f"generation draft {draft.scenario_id!r} differs from its "
                "validated content digest"
            )
        validated.append(draft)
    if not validated:
        raise ValueError("generation workspace has no validated drafts")
    return tuple(sorted(validated, key=lambda draft: draft.scenario_id))


def _normalize_strategies(strategies: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(strategies, Mapping):
        raise ValueError("strategies must be a family-to-text mapping")
    normalized: dict[str, str] = {}
    for family, text in strategies.items():
        if not isinstance(family, str) or not family.strip():
            raise ValueError("strategy family keys must be non-empty strings")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"strategies[{family!r}] must be non-empty text")
        normalized[family] = text
    return dict(sorted(normalized.items()))


def _ensure_workspace_directory(path: Path, workspace: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"pack directory must not be a symlink: {path}")
    try:
        relative = path.resolve(strict=False).relative_to(workspace)
    except ValueError as error:
        raise ValueError(f"pack directory escapes workspace: {path}") from error
    current = workspace
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"pack directory must not be a symlink: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"pack path must be a directory: {current}")
        current.mkdir(exist_ok=True)


def _batch_delta(
    batch_id: str,
    family: str,
    drafts: Sequence[_Draft],
) -> dict[str, Any]:
    entry_codes = sorted(
        {
            code
            for draft in drafts
            for code in draft.normalized["symptom"].get("entry_codes", ())
        }
    )
    root_types = sorted(
        {
            root_type
            for draft in drafts
            for root_type in draft.normalized["root_cause"]["types"]
        }
    )
    return {
        "schemaVersion": 1,
        "batch_id": batch_id,
        "family": family,
        "expected_ids": [draft.scenario_id for draft in drafts],
        "entry_codes": entry_codes,
        "root_types": root_types,
        "strategy_key": family,
    }


def _pack_summary(
    workspace: Path,
    pack_dir: Path,
    scenarios: Sequence[Mapping[str, Any]],
    record: Mapping[str, Any],
    strategies: Mapping[str, Any],
) -> dict[str, Any]:
    scenarios_payload = [dict(scenario) for scenario in scenarios]
    batch_delta_payload = dict(record)
    strategies_payload = dict(strategies)
    return {
        "batch_id": record["batch_id"],
        "family": record["family"],
        "pack_dir": pack_dir.relative_to(workspace).as_posix(),
        "status": "generated_unreviewed",
        "scenario_ids": list(record["expected_ids"]),
        "scenario_digests": {
            scenario["scenario_id"]: canonical_digest(scenario)
            for scenario in scenarios_payload
        },
        "scenarios_digest": canonical_digest(scenarios_payload),
        "batch_delta_digest": canonical_digest(batch_delta_payload),
        "strategies_digest": canonical_digest(strategies_payload),
        "content_digest": canonical_digest(
            {
                "scenarios": scenarios_payload,
                "batch_delta": batch_delta_payload,
                "strategies": strategies_payload,
            }
        ),
    }


def compile_packs(
    workspace: Path,
    batch_id: str,
    strategies: Mapping[str, str],
) -> dict[str, Any]:
    """Compile all validated, unchanged drafts into per-family draft packs."""
    if not isinstance(batch_id, str) or not _BATCH_ID_RE.fullmatch(batch_id):
        raise ValueError(
            f"batch_id must match {_BATCH_ID_RE.pattern!r}, got {batch_id!r}"
        )
    root = _workspace_root(workspace)
    request = _workspace_request(root)
    _workspace_ruleset(root, request)
    _source_pin_map(root, request)
    normalized_strategies = _normalize_strategies(strategies)
    drafts = _validated_drafts(root)

    grouped: dict[str, list[_Draft]] = {}
    for draft in drafts:
        grouped.setdefault(draft.family, []).append(draft)
    for family in sorted(grouped):
        if family not in normalized_strategies:
            raise ValueError(
                f"strategies must cover generation family {family!r}"
            )

    pending: list[
        tuple[Path, list[dict[str, Any]], dict[str, Any], dict[str, str]]
    ] = []
    for family in sorted(grouped):
        family_drafts = tuple(
            sorted(grouped[family], key=lambda draft: draft.scenario_id)
        )
        scenarios = [
            dict(draft.normalized)
            for draft in family_drafts
        ]
        record = _batch_delta(batch_id, family, family_drafts)
        pack_dir = root / "bundle" / "packs" / batch_id / family
        evidence_path = pack_dir / "evidence.json"
        if evidence_path.exists() or evidence_path.is_symlink():
            raise ValueError(
                f"draft pack must not contain evidence.json: {pack_dir}"
            )
        pending.append((pack_dir, scenarios, record, normalized_strategies))

    for pack_dir, _, _, _ in pending:
        _ensure_workspace_directory(pack_dir, root)

    pack_results: list[dict[str, Any]] = []
    for pack_dir, scenarios, record, pack_strategies in pending:
        _write_once_json(
            pack_dir / "scenarios.json",
            scenarios,
            root,
            label="pack scenarios.json",
        )
        _write_once_json(
            pack_dir / "batch-delta.json",
            record,
            root,
            label="pack batch-delta.json",
        )
        _write_once_json(
            pack_dir / "strategies.json",
            pack_strategies,
            root,
            label="pack strategies.json",
        )
        pack_results.append(
            _pack_summary(
                root,
                pack_dir,
                scenarios,
                record,
                pack_strategies,
            )
        )

    return {
        "schema_version": 1,
        "batch_id": batch_id,
        "status": "generated_unreviewed",
        "packs": pack_results,
    }


def _candidate_review_ids(workspace: Path) -> list[str]:
    path = _workspace_file(workspace, "candidates.jsonl")
    review_ids: list[str] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"candidates.jsonl line {line_number} is invalid: {error}"
            ) from error
        if not isinstance(record, Mapping):
            raise ValueError(
                f"candidates.jsonl line {line_number} must be an object"
            )
        if record.get("state") == "needs_review":
            review_ids.append(str(record.get("candidate_id", "")))
    return sorted(item for item in review_ids if item)


def generation_status(workspace: Path) -> dict[str, Any]:
    """Report validated drafts, stale/pending work, and target shortfall."""
    root = _workspace_root(workspace)
    request = _workspace_request(root)
    _workspace_ruleset(root, request)
    _source_pin_map(root, request)

    validated_ids: list[str] = []
    pending_ids: list[str] = []
    stale_ids: list[str] = []
    failed_ids: list[str] = []
    invalid_drafts: list[str] = []
    seen: set[str] = set()
    for path in _draft_paths(root):
        try:
            draft = _load_draft(root, path)
        except ValueError:
            invalid_drafts.append(path.stem)
            continue
        if draft.scenario_id in seen:
            raise ValueError(
                f"generation drafts contain duplicate scenario_id "
                f"{draft.scenario_id!r}"
            )
        seen.add(draft.scenario_id)
        validation_path = root / "validation" / f"{draft.scenario_id}.json"
        if not validation_path.exists():
            pending_ids.append(draft.scenario_id)
            continue
        record = _read_json(
            _workspace_file(
                root,
                validation_path.relative_to(root).as_posix(),
            )
        )
        if not isinstance(record, Mapping) or record.get("ok") is not True:
            failed_ids.append(draft.scenario_id)
            continue
        if (
            record.get("scenario_id") != draft.scenario_id
            or record.get("content_digest") != draft.digest
        ):
            stale_ids.append(draft.scenario_id)
            continue
        validated_ids.append(draft.scenario_id)

    candidate_review = _candidate_review_ids(root)
    target = request.scope["scene_target_size"]
    return {
        "schema_version": 1,
        "request_id": request.request_id,
        "scene_target_size": target,
        "validated_count": len(validated_ids),
        "validated_ids": sorted(validated_ids),
        "pending_validation": sorted(pending_ids),
        "stale_validation": sorted(stale_ids),
        "failed_validation": sorted(failed_ids),
        "invalid_drafts": sorted(invalid_drafts),
        "needs_review": sorted(
            set(candidate_review) | set(failed_ids) | set(stale_ids)
        ),
        "shortfall": max(0, target - len(validated_ids)),
    }


__all__ = [
    "_Draft",
    "_batch_delta",
    "_draft_paths",
    "_load_draft",
    "_pack_summary",
    "_validated_drafts",
    "compile_packs",
    "generation_status",
]
