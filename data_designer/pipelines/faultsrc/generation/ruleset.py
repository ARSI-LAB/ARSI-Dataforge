"""Loader for versioned faultsrc modeling rulesets."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .contracts import canonical_digest

_DEFAULT_RULES_ROOT = Path(__file__).resolve().parent / "rules"
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _segment(value: str, field: str) -> str:
    if not isinstance(value, str) or not _SEGMENT_RE.fullmatch(value):
        raise ValueError(f"{field} must be a safe path segment")
    return value


def load_ruleset(
    ruleset_id: str,
    version: str,
    rules_root: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Load one frozen ruleset and return its content with canonical digest."""
    ruleset_id = _segment(ruleset_id, "ruleset_id")
    version = _segment(version, "version")
    root = (
        Path(rules_root).expanduser()
        if rules_root is not None
        else _DEFAULT_RULES_ROOT
    )
    if root.is_symlink():
        raise ValueError(f"rules root must not be a symlink: {root}")
    root = root.resolve()
    ruleset_dir = root / ruleset_id
    if ruleset_dir.is_symlink():
        raise ValueError(f"ruleset directory must not be a symlink: {ruleset_dir}")

    path = ruleset_dir / f"v{version}.json"
    if path.is_symlink():
        raise ValueError(f"ruleset file must not be a symlink: {path}")
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"ruleset path escapes rules root: {path}")
    if not resolved.is_file():
        raise ValueError(
            f"unknown ruleset version {ruleset_id!r} version {version!r}"
        )

    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot load ruleset {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"ruleset {path} must be a JSON object")
    schema_version = payload.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError(f"ruleset {path} schema_version must be 1")
    if payload.get("id") != ruleset_id:
        raise ValueError(f"ruleset id does not match requested {ruleset_id!r}")
    if payload.get("version") != version:
        raise ValueError(
            f"ruleset version does not match requested {version!r}"
        )
    return payload, canonical_digest(payload)


__all__ = ["load_ruleset"]
