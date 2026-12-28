"""Agent-facing tools for persistent faultsrc generation workspaces."""

from __future__ import annotations

import json
import os
import shutil
import re
import stat
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from data_designer.pipelines.faultsrc.error_sites import AnchorRef

from .contracts import GenerationRequest, canonical_digest
from .ruleset import load_ruleset

_FAULTSRC_ROOT = Path(__file__).resolve().parents[1]
_SAFE_SCENARIO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ANCHOR_FIELDS = {
    "kind",
    "repo",
    "file",
    "line",
    "function",
    "ref",
    "expected_text",
    "expected_guard",
}
_HOST_ONLY_CANDIDATE_FIELDS = frozenset(
    {
        "expert_evidence",
        "evidence",
        "oracle",
        "release",
        "gold",
        "negative_solution",
    }
)
_TEXT_CANDIDATE_FIELDS = frozenset(
    {
    "candidate_id",
    "root_type",
    "target",
    "domain",
    }
)


def _workspace_root(workspace: Path) -> Path:
    path = Path(workspace).expanduser()
    if path.is_symlink():
        raise ValueError(f"workspace must not be a symlink: {path}")
    if not path.is_dir():
        raise ValueError(f"workspace must be a real directory: {path}")
    return path.resolve()


def _workspace_file(
    workspace: Path,
    relative: str,
    *,
    allow_missing: bool = False,
) -> Path:
    path = workspace / relative
    if path.is_symlink():
        raise ValueError(f"workspace file must not be a symlink: {path}")
    resolved = path.resolve(strict=False)
    try:
        resolved.relative_to(workspace)
    except ValueError as error:
        raise ValueError(f"workspace file escapes its root: {path}") from error
    if not path.exists():
        if allow_missing:
            return path
        raise ValueError(f"workspace file does not exist: {path}")
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"workspace file must be regular: {path}")
    return path


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"workspace JSON file is invalid: {path}: {error}") from error


def _workspace_owner(workspace: Path) -> dict[str, Any]:
    owner = _read_json(_workspace_file(workspace, ".workspace-owner.json"))
    if not isinstance(owner, Mapping) or set(owner) != {
        "schema_version",
        "request_id",
        "request_digest",
        "ruleset_digest",
        "created_at",
    }:
        raise ValueError("workspace ownership record has an invalid schema")
    if type(owner["schema_version"]) is not int or owner["schema_version"] != 1:
        raise ValueError("workspace ownership schema_version must be 1")
    for field in ("request_id", "request_digest", "ruleset_digest"):
        if not isinstance(owner[field], str) or not owner[field]:
            raise ValueError(f"workspace ownership {field} must be non-empty")
    created_at = owner["created_at"]
    if not isinstance(created_at, str) or not created_at.strip():
        raise ValueError("workspace ownership created_at must be non-empty")
    try:
        parsed_created_at = datetime.fromisoformat(
            created_at.replace("Z", "+00:00")
        )
    except ValueError as error:
        raise ValueError(
            "workspace ownership created_at must be an ISO-8601 timestamp"
        ) from error
    if parsed_created_at.tzinfo is None:
        raise ValueError(
            "workspace ownership created_at must include a timezone"
        )
    return dict(owner)


def _workspace_request(workspace: Path) -> GenerationRequest:
    request = GenerationRequest.from_mapping(
        _read_json(_workspace_file(workspace, "request.json"))
    )
    owner = _workspace_owner(workspace)
    request_digest = canonical_digest(request.to_mapping())
    if (
        owner["request_id"] != request.request_id
        or owner["request_digest"] != request_digest
    ):
        raise ValueError(
            "request.json request_digest does not match workspace ownership"
        )
    return request


def _workspace_ruleset(
    workspace: Path,
    request: GenerationRequest,
) -> dict[str, Any]:
    lock = _read_json(_workspace_file(workspace, "ruleset.lock.json"))
    if not isinstance(lock, Mapping) or set(lock) != {
        "schema_version",
        "ruleset",
        "digest",
    }:
        raise ValueError("ruleset.lock.json has an invalid schema")
    if type(lock["schema_version"]) is not int or lock["schema_version"] != 1:
        raise ValueError("ruleset.lock.json schema_version must be 1")
    identity = lock["ruleset"]
    if not isinstance(identity, Mapping) or set(identity) != {"id", "version"}:
        raise ValueError("ruleset.lock.json ruleset identity is invalid")
    expected_identity = {
        "id": request.ruleset["id"],
        "version": request.ruleset["version"],
    }
    if dict(identity) != expected_identity:
        raise ValueError("ruleset.lock.json does not match the workspace request")

    ruleset, digest = load_ruleset(
        expected_identity["id"],
        expected_identity["version"],
    )
    if lock["digest"] != digest or canonical_digest(ruleset) != digest:
        raise ValueError("ruleset.lock.json digest does not match the loaded ruleset")
    owner = _workspace_owner(workspace)
    if owner["ruleset_digest"] != digest:
        raise ValueError(
            "ruleset.lock.json digest does not match workspace ownership"
        )
    request.validate_against_ruleset(ruleset)
    return ruleset


def _load_pin_entries(request: GenerationRequest) -> dict[str, dict[str, str]]:
    from data_designer.pipelines.faultsrc.scenarios.pins_data import (
        load_pin_entries,
    )

    root = _FAULTSRC_ROOT.resolve()
    target = root / Path(request.source["pins_path"])
    if target.is_symlink():
        raise ValueError(f"source pins file must not be a symlink: {target}")
    resolved = target.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"source pins path escapes the faultsrc package: {target}")
    return load_pin_entries(resolved)


def _write_once_json(
    path: Path,
    payload: Any,
    workspace: Path,
    *,
    label: str,
) -> None:
    try:
        path.resolve(strict=False).relative_to(workspace)
    except ValueError as error:
        raise ValueError(f"{label} escapes workspace: {path}") from error
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink: {path}")
    parent = path.parent
    if parent.is_symlink():
        raise ValueError(f"{label} directory must not be a symlink: {parent}")
    if not parent.is_dir():
        raise ValueError(f"{label} directory does not exist: {parent}")

    def existing() -> Any | None:
        if not path.exists():
            return None
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f"{label} must be regular: {path}")
        return _read_json(path)

    current = existing()
    if current is not None:
        if current != payload:
            raise ValueError(f"{label} conflicts with frozen workspace state")
        return

    content = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError:
        current = existing()
        if current == payload:
            return
        raise ValueError(f"{label} conflicts with frozen workspace state")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            written = handle.write(content)
            if written != len(content):
                raise OSError(
                    f"short {label} write: {written} of {len(content)} bytes"
                )
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _source_pin_map(
    workspace: Path,
    request: GenerationRequest,
) -> dict[str, dict[str, str]]:
    entries = _load_pin_entries(request)
    _write_once_json(
        workspace / "pins.lock.json",
        {
            "schema_version": 1,
            "pins_path": request.source["pins_path"],
            "digest": canonical_digest(entries),
        },
        workspace,
        label="pins.lock.json",
    )
    pinned: dict[str, dict[str, str]] = {}
    for repo in request.source["repositories"]:
        entry = entries.get(repo)
        if not isinstance(entry, Mapping):
            raise ValueError(f"source repository {repo!r} is not pinned")
        commit = entry.get("commit")
        if not isinstance(commit, str) or not commit:
            raise ValueError(f"source repository {repo!r} has no pinned commit")
        checkout_root = request.source["checkout_roots"].get(repo)
        if not isinstance(checkout_root, str) or not checkout_root:
            raise ValueError(f"source repository {repo!r} has no checkout root")
        pinned[repo] = {
            "commit": commit,
            "checkout_root": checkout_root,
        }
    return pinned


def _validate_checkout_head(
    repo: str,
    checkout_root: str,
    commit: str,
) -> None:
    checkout = Path(checkout_root).expanduser()
    if not checkout.exists():
        raise ValueError(f"checkout for {repo!r} does not exist: {checkout}")
    if not checkout.is_dir():
        raise ValueError(f"checkout for {repo!r} must be a directory: {checkout}")
    try:
        checkout = checkout.resolve(strict=True)
        with os.scandir(checkout) as entries:
            next(entries, None)
    except OSError as error:
        raise ValueError(
            f"checkout for {repo!r} is not readable: {checkout}: {error}"
        ) from error
    try:
        head = subprocess.run(
            [shutil.which("git") or "git", "-C", str(checkout), "rev-parse", "HEAD"],
            capture_output=True,
            check=False,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(
            f"checkout HEAD verification failed for {repo!r}: {error}"
        ) from error
    if head.returncode != 0:
        detail = head.stderr.strip() or head.stdout.strip() or "unknown error"
        raise ValueError(
            f"checkout HEAD verification failed for {repo!r}: {detail}"
        )
    actual_head = head.stdout.strip()
    if actual_head != commit:
        raise ValueError(
            f"checkout HEAD mismatch for {repo!r}: "
            f"expected {commit}, got {actual_head}"
        )


def generation_source_scope(workspace: Path) -> dict[str, Any]:
    """Return the read-only source and vocabulary scope for a workspace."""
    root = _workspace_root(workspace)
    request = _workspace_request(root)
    _ = _workspace_ruleset(root, request)
    pinned = _source_pin_map(root, request)
    for repo in request.source["repositories"]:
        _validate_checkout_head(
            repo,
            pinned[repo]["checkout_root"],
            pinned[repo]["commit"],
        )
    return {
        "repositories": list(request.source["repositories"]),
        "commits": {
            repo: pinned[repo]["commit"]
            for repo in request.source["repositories"]
        },
        "checkout_roots": {
            repo: pinned[repo]["checkout_root"]
            for repo in request.source["repositories"]
        },
        "families": list(request.scope["families"]),
        "components": list(request.scope["components"]),
        "domains": list(request.scope["domains"]),
    }


def _candidate_state(record: Mapping[str, Any], ruleset: Mapping[str, Any]) -> str:
    modeling_rules = ruleset.get("modeling_rules")
    states = (
        modeling_rules.get("candidate_states")
        if isinstance(modeling_rules, Mapping)
        else None
    )
    if (
        isinstance(states, (str, bytes))
        or not isinstance(states, Sequence)
        or not states
        or any(not isinstance(state, str) or not state for state in states)
    ):
        raise ValueError("ruleset candidate state enum is invalid")
    state = record.get("state")
    status = record.get("status")
    if state is not None and status is not None and state != status:
        raise ValueError(
            f"candidate state/status conflict: {state!r} != {status!r}"
        )
    if state is None:
        state = status
    if not isinstance(state, str) or state not in states:
        raise ValueError(
            f"candidate state must be one of {tuple(states)}, got {state!r}"
        )
    return state


def _reject_forbidden_candidate_fields(
    value: Any,
    forbidden: frozenset[str],
    *,
    path: str = "candidate",
) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            if key_text.lower() in forbidden:
                raise ValueError(
                    f"candidate contains forbidden field {key_text!r} at {path}"
                )
            _reject_forbidden_candidate_fields(
                item,
                forbidden,
                path=f"{path}.{key_text}",
            )
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_forbidden_candidate_fields(
                item,
                forbidden,
                path=f"{path}[{index}]",
            )


def _non_empty_candidate_text(record: Mapping[str, Any], field: str) -> None:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"candidate requires non-empty field {field!r}")


def _non_empty_candidate_signal(value: Any, field: str) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return bool(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return bool(value) and all(
            isinstance(item, str) and bool(item.strip()) for item in value
        )
    return False


def _required_candidate_fields(
    ruleset: Mapping[str, Any],
) -> tuple[str, ...]:
    modeling_rules = ruleset.get("modeling_rules")
    required = (
        modeling_rules.get("required_candidate_fields")
        if isinstance(modeling_rules, Mapping)
        else None
    )
    if (
        isinstance(required, (str, bytes))
        or not isinstance(required, Sequence)
        or not required
        or any(
            not isinstance(field, str) or not field.strip()
            for field in required
        )
        or len(set(required)) != len(required)
    ):
        raise ValueError(
            "ruleset required_candidate_fields must be a non-empty unique "
            "string list"
        )
    return tuple(required)


def _validate_candidate_fields(
    record: Mapping[str, Any],
    ruleset: Mapping[str, Any],
) -> None:
    modeling_rules = ruleset.get("modeling_rules")
    prohibited = (
        modeling_rules.get("prohibited")
        if isinstance(modeling_rules, Mapping)
        else None
    )
    if (
        isinstance(prohibited, (str, bytes))
        or not isinstance(prohibited, Sequence)
        or not prohibited
        or any(
            not isinstance(item, str) or not item.strip()
            for item in prohibited
        )
    ):
        raise ValueError("ruleset prohibited fields must be a non-empty string list")
    forbidden = frozenset(
        {
            *(_HOST_ONLY_CANDIDATE_FIELDS),
            *(item.lower() for item in prohibited),
        }
    )
    _reject_forbidden_candidate_fields(record, forbidden)
    for field in _required_candidate_fields(ruleset):
        if field in _TEXT_CANDIDATE_FIELDS:
            _non_empty_candidate_text(record, field)
        elif not _non_empty_candidate_signal(record.get(field), field):
            raise ValueError(f"candidate requires non-empty field {field!r}")
    domains = ruleset.get("domains")
    if (
        isinstance(domains, Sequence)
        and not isinstance(domains, (str, bytes))
        and record["domain"] not in domains
    ):
        raise ValueError(
            f"candidate domain {record['domain']!r} is outside the ruleset"
        )


def _anchor_payloads(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    for key in ("anchor", "source_anchor"):
        if key not in record:
            continue
        value = record[key]
        if not isinstance(value, Mapping):
            raise ValueError(f"candidate {key} must be an object")
        return [dict(value)]
    if "anchors" in record:
        value = record["anchors"]
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError("candidate anchors must be a list of objects")
        if not value:
            raise ValueError("candidate anchors must not be empty")
        if any(not isinstance(anchor, Mapping) for anchor in value):
            raise ValueError("candidate anchors entries must be objects")
        return [dict(anchor) for anchor in value]
    if "repo" in record and ("file" in record or "ref" in record):
        return [
            {
                field: record[field]
                for field in _ANCHOR_FIELDS
                if field in record
            }
        ]
    raise ValueError("candidate record requires an anchor")


def _anchor_ref(payload: Mapping[str, Any]) -> tuple[AnchorRef, str]:
    declared_commit = payload.get("commit", "")
    if not isinstance(declared_commit, str):
        raise ValueError("candidate anchor commit must be a string")
    fields = {
        key: value
        for key, value in payload.items()
        if key in _ANCHOR_FIELDS
    }
    if "kind" not in fields and fields.get("repo") and fields.get("file"):
        fields["kind"] = "source_anchor"
    unknown = sorted(set(payload) - _ANCHOR_FIELDS - {"commit"})
    if unknown:
        raise ValueError(f"candidate anchor contains unknown fields: {unknown}")
    try:
        anchor = AnchorRef(**fields)
    except TypeError as error:
        raise ValueError(f"candidate anchor has invalid fields: {error}") from error
    return anchor.validate(), declared_commit


def _resolution_record(
    anchor: AnchorRef,
    declared_commit: str,
    pinned: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    if anchor.kind != "source_anchor":
        return {
            "ok": True,
            "source_anchor": False,
            "repo": anchor.repo,
            "file": anchor.file,
            "line": anchor.line,
            "error": "",
        }

    pin = pinned.get(anchor.repo)
    resolution: dict[str, Any] = {
        "ok": False,
        "source_anchor": True,
        "repo": anchor.repo,
        "commit": pin["commit"] if pin else "",
        "file": anchor.file,
        "line": anchor.line,
        "error": "",
    }
    if pin is None:
        resolution["error"] = (
            f"source anchor repo {anchor.repo!r} is not in the workspace pins"
        )
        return resolution
    if declared_commit and declared_commit != pin["commit"]:
        resolution["error"] = (
            f"declared anchor commit {declared_commit} does not match pin "
            f"{pin['commit']}"
        )
        return resolution
    checkout_root = Path(pin["checkout_root"])
    try:
        head = subprocess.run(
            [shutil.which("git") or "git", "-C", str(checkout_root), "rev-parse", "HEAD"],
            capture_output=True,
            check=False,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        resolution["error"] = (
            f"checkout HEAD verification failed for {anchor.repo!r}: {error}"
        )
        return resolution
    if head.returncode != 0:
        detail = head.stderr.strip() or head.stdout.strip() or "unknown error"
        resolution["error"] = (
            f"checkout HEAD verification failed for {anchor.repo!r}: {detail}"
        )
        return resolution
    actual_head = head.stdout.strip()
    if actual_head != pin["commit"]:
        resolution["error"] = (
            f"checkout HEAD mismatch for {anchor.repo!r}: "
            f"expected {pin['commit']}, got {actual_head}"
        )
        return resolution
    try:
        from data_designer.pipelines.faultsrc.source_pins import (
            resolve_source_anchor,
        )

        resolve_source_anchor(
            anchor,
            checkout_root,
            commit=pin["commit"],
        )
    except (OSError, ValueError) as error:
        resolution["error"] = str(error)
        return resolution
    resolution["ok"] = True
    return resolution


def _append_jsonl(
    path: Path,
    payload: Mapping[str, Any],
    workspace: Path,
) -> dict[str, Any]:
    line = (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    _ = _workspace_file(
        workspace,
        path.relative_to(workspace).as_posix(),
        allow_missing=True,
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"workspace JSONL file must be regular: {path}")
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_EX)
        view = memoryview(line)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError(
                    "workspace JSONL append made no forward progress"
                )
            view = view[written:]
        os.fsync(descriptor)
    except OSError as error:
        raise ValueError(
            f"cannot append workspace JSONL file {path}: {error}"
        ) from error
    finally:
        os.close(descriptor)
    return json.loads(line)


def candidate_record(
    workspace: Path,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    """Append one candidate and resolve its anchor before persistence."""
    if not isinstance(record, Mapping):
        raise ValueError("candidate record must be an object")
    root = _workspace_root(workspace)
    request = _workspace_request(root)
    ruleset = _workspace_ruleset(root, request)
    state = _candidate_state(record, ruleset)
    _validate_candidate_fields(record, ruleset)
    pins = _source_pin_map(root, request)

    resolutions: list[dict[str, Any]] = []
    effective_state = state
    try:
        anchors = [_anchor_ref(payload) for payload in _anchor_payloads(record)]
    except (TypeError, ValueError) as error:
        anchors = []
        resolutions.append(
            {
                "ok": False,
                "source_anchor": True,
                "repo": "",
                "commit": "",
                "file": "",
                "line": None,
                "error": str(error),
            }
        )
    for anchor, declared_commit in anchors:
        resolution = _resolution_record(anchor, declared_commit, pins)
        resolutions.append(resolution)
        if not resolution["ok"]:
            effective_state = "needs_review"

    modeling_rules = ruleset.get("modeling_rules")
    source_anchor_required = bool(
        isinstance(modeling_rules, Mapping)
        and modeling_rules.get("source_anchor_required")
    )
    acceptance_error = ""
    if state == "accepted" and source_anchor_required:
        if not any(
            resolution["source_anchor"] and resolution["ok"]
            for resolution in resolutions
        ):
            acceptance_error = (
                "source_anchor_required: accepted candidates require at least "
                "one resolved source_anchor"
            )
        elif any(
            not resolution["source_anchor"]
            for resolution in resolutions
        ):
            acceptance_error = (
                "source_anchor_required: accepted candidates cannot include "
                "non-source anchors"
            )
        elif any(not resolution["ok"] for resolution in resolutions):
            acceptance_error = (
                "all candidate anchors must resolve before acceptance"
            )
        if acceptance_error:
            effective_state = "needs_review"

    enriched = dict(record)
    enriched.pop("status", None)
    enriched["state"] = effective_state
    if len(resolutions) == 1:
        resolution = dict(resolutions[0])
        if acceptance_error:
            existing_error = resolution.get("error", "")
            resolution["ok"] = False
            resolution["error"] = "; ".join(
                item for item in (existing_error, acceptance_error) if item
            )
        enriched["anchor_resolution"] = resolution
    else:
        errors = [
            item['error']
            for item in resolutions
            if item['error']
        ]
        if acceptance_error:
            errors.append(acceptance_error)
        enriched["anchor_resolution"] = {
            "ok": (
                bool(resolutions)
                and not acceptance_error
                and all(item["ok"] for item in resolutions)
            ),
            "source_anchor": any(item["source_anchor"] for item in resolutions),
            "error": "; ".join(errors),
        }
        enriched["anchor_resolutions"] = resolutions
    canonical_digest(enriched)
    return _append_jsonl(root / "candidates.jsonl", enriched, root)


def _scenario_id(draft: Mapping[str, Any]) -> str:
    scenario_id = draft.get("scenario_id")
    if not isinstance(scenario_id, str) or not _SAFE_SCENARIO_ID.fullmatch(
        scenario_id
    ):
        raise ValueError("draft scenario_id must be a safe non-empty identifier")
    return scenario_id


def _write_validation_record(
    workspace: Path,
    scenario_id: str,
    payload: Mapping[str, Any],
) -> None:
    validation_dir = workspace / "validation"
    target = validation_dir / f"{scenario_id}.json"
    _write_once_json(
        target,
        payload,
        workspace,
        label="validation record",
    )


def _raise_validation_failure(errors: Sequence[str]) -> None:
    raise ValueError("scenario validation failed: " + "; ".join(errors))


def scenario_validate(
    workspace: Path,
    draft: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate one scenario draft, persist the result, and freeze its digest."""
    if not isinstance(draft, Mapping):
        raise ValueError("scenario draft must be an object")
    root = _workspace_root(workspace)
    scenario_id = _scenario_id(draft)
    request = _workspace_request(root)
    _ = _workspace_ruleset(root, request)
    try:
        pinned = _source_pin_map(root, request)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"source pins are not usable: {error}") from error

    from data_designer.pipelines.faultsrc import recipe
    from data_designer.pipelines.faultsrc.scenario_data import (
        scenario_from_dict,
        scenario_to_dict,
    )
    from data_designer.pipelines.faultsrc.validators import validate_scenario

    errors: list[str] = []
    normalized: dict[str, Any] | None = None
    scenario = None
    content_digest = ""
    try:
        scenario = scenario_from_dict(draft)
        normalized = scenario_to_dict(scenario)
        content_digest = canonical_digest(normalized)
        scenario.removal.validate(scenario.chain)
        spec = recipe.load_recipe("full").spec_factory()
        validate_scenario(scenario, spec)
    except (KeyError, TypeError, ValueError) as error:
        errors.append(str(error))

    if not errors and scenario is not None:
        for index, step in enumerate(scenario.chain.steps):
            anchor = step.evidence
            if anchor.kind != "source_anchor":
                continue
            resolution = _resolution_record(anchor, "", pinned)
            if not resolution["ok"]:
                errors.append(
                    f"chain[{index}] source anchor {anchor.repo}:"
                    f"{anchor.file}:{anchor.line}: {resolution['error']}"
                )

    record = {
        "ok": not errors,
        "scenario_id": scenario_id,
        "content_digest": content_digest,
        "errors": errors,
    }
    _write_validation_record(root, scenario_id, record)
    if errors:
        _raise_validation_failure(errors)
    return record


def pack_compile(
    workspace: Path,
    batch_id: str,
    strategies: Mapping[str, str],
) -> dict[str, Any]:
    """Compile validated drafts into deterministic per-family draft packs."""
    from .compiler import compile_packs
    from .manifest import write_generation_manifest

    result = compile_packs(workspace, batch_id, strategies)
    write_generation_manifest(workspace)
    return result


def generation_status(workspace: Path) -> dict[str, Any]:
    """Report validated, stale, pending, and missing generation work."""
    from .compiler import generation_status as _generation_status

    return _generation_status(workspace)


def write_generation_manifest(workspace: Path) -> dict[str, Any]:
    """Write the deterministic generation audit manifest."""
    from .manifest import write_generation_manifest as _write_generation_manifest

    return _write_generation_manifest(workspace)


__all__ = [
    "candidate_record",
    "generation_status",
    "generation_source_scope",
    "pack_compile",
    "scenario_validate",
    "write_generation_manifest",
]
