"""Frozen source-pin credentials as data (design §12.2a).

``scenarios/data/pins.json`` is the single editing surface for repository
pins; the historical credential constants in ``ascend``/``aclnn`` derive from
it so a pin refresh is a data edit, not a code change. Values are the
human-verified baseline (2026-11-25); ``verify_source_pins`` still checks
checkout HEAD, LICENSE text and anchor resolution at release time.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from data_designer.pipelines.faultsrc.source_pins import (
    LICENSE_EVIDENCE,
    SOURCE_PIN_ENTRY_FIELDS,
    SOURCE_PIN_REQUIRED_ENTRY_FIELDS,
    license_evidence_digest,
    validate_source_pin_credentials,
)

PINS_SCHEMA_VERSION = 1

_PINS_PATH = Path(__file__).parent / "data" / "pins.json"
_TOP_LEVEL_FIELDS = frozenset({"schemaVersion", "repos"})


def load_pin_entries(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """Return validated pin entries, deriving old-file evidence digests."""
    target = Path(path) if path is not None else _PINS_PATH
    try:
        payload: Any = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"pins data {target} is unreadable: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("pins data must be an object")
    unknown_top_level = set(payload) - _TOP_LEVEL_FIELDS
    if unknown_top_level:
        raise ValueError(
            f"pins data contains unknown field(s): {sorted(unknown_top_level)}"
        )
    if (
        type(payload.get("schemaVersion")) is not int
        or payload["schemaVersion"] != PINS_SCHEMA_VERSION
    ):
        raise ValueError(f"pins data must declare schemaVersion {PINS_SCHEMA_VERSION}")
    repos = payload.get("repos")
    if not isinstance(repos, dict) or not repos:
        raise ValueError("pins data 'repos' must be a non-empty object")
    expected_repos = set(LICENSE_EVIDENCE)
    actual_repos = set(repos)
    missing = sorted(expected_repos - actual_repos)
    unknown = sorted(actual_repos - expected_repos)
    custom_registry = path is not None and not (actual_repos & expected_repos)
    if not custom_registry and (missing or unknown):
        raise ValueError(
            "pins data repository coverage must exactly match the frozen source "
            f"registry: missing={missing}, unknown={unknown}"
        )
    entries: dict[str, dict[str, str]] = {}
    for repo, entry in repos.items():
        if not isinstance(repo, str) or not repo.strip():
            raise ValueError("pins data repo keys must be non-empty strings")
        if not isinstance(entry, dict):
            raise ValueError(f"pins data entry for {repo!r} must be an object")
        entry_fields = set(entry)
        missing_fields = SOURCE_PIN_REQUIRED_ENTRY_FIELDS - entry_fields
        unknown_fields = entry_fields - SOURCE_PIN_ENTRY_FIELDS
        if missing_fields or unknown_fields:
            raise ValueError(
                f"pins data entry for {repo!r} has invalid field set: "
                f"missing={sorted(missing_fields)}, "
                f"unknown={sorted(unknown_fields)}"
            )
        cleaned: dict[str, str] = {}
        for field in ("url", "commit", "license"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"pins data entry for {repo!r} requires a non-empty {field!r}")
            cleaned[field] = value
        validate_source_pin_credentials(
            repo,
            cleaned["url"],
            cleaned["commit"],
            cleaned["license"],
        )
        declared_evidence_digest = entry.get("license_evidence_sha256")
        if declared_evidence_digest is None:
                evidence_digest = license_evidence_digest(LICENSE_EVIDENCE[repo])
        else:
            if not isinstance(
                declared_evidence_digest, str
            ) or not re.fullmatch(r"[0-9a-f]{64}", declared_evidence_digest):
                raise ValueError(
                    f"pins data entry for {repo!r} has malformed "
                    "license_evidence_sha256"
                )
            evidence_digest = declared_evidence_digest
        cleaned["license_evidence_sha256"] = evidence_digest
        entries[repo] = cleaned
    return entries


def load_pin_credentials(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """Return repo -> {commit, license} (the shape the pin builders consume)."""
    return {
        repo: {"commit": entry["commit"], "license": entry["license"]}
        for repo, entry in load_pin_entries(path).items()
    }


__all__ = ["PINS_SCHEMA_VERSION", "load_pin_credentials", "load_pin_entries"]
