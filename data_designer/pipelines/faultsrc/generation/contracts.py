"""Versioned contracts for agent-native faultsrc generation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

GENERATION_SCHEMA_VERSION = 1
DIFFICULTY_LEVELS = ("L1", "L2", "L3", "L4")

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REQUEST_FIELDS = {
    "schema_version",
    "request_id",
    "seed",
    "ruleset",
    "source",
    "scope",
}
_RULESET_FIELDS = {"id", "version"}
_SOURCE_FIELDS = {"pins_path", "checkout_roots", "repositories"}
_SCOPE_FIELDS = {
    "families",
    "components",
    "domains",
    "scene_target_size",
    "difficulty_mix",
    "ambiguity_fraction",
}


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        converted: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("canonical JSON mappings require string keys")
            converted[key] = _json_value(item)
        return converted
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError(
        f"canonical JSON value has unsupported type {type(value).__name__}"
    )


def canonical_digest(value: Any) -> str:
    """Return the SHA-256 digest of compact, sorted UTF-8 JSON."""
    payload = json.dumps(
        _json_value(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _freeze_value(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def _thaw_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_value(item) for item in value]
    if isinstance(value, list):
        return [_thaw_value(item) for item in value]
    return value


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return dict(value)


def _reject_unknown(
    payload: Mapping[str, Any], allowed: set[str], field: str
) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"{field} contains unknown fields: {unknown}")


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(f"{field} must be a safe non-empty identifier")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _string_list(value: Any, field: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{field} must be a list of non-empty strings")
    items = [_text(item, field) for item in value]
    if not items:
        raise ValueError(f"{field} must be a non-empty list")
    if len(set(items)) != len(items):
        raise ValueError(f"{field} must not contain duplicates")
    return sorted(items)


def _relative_path(value: Any, field: str) -> str:
    raw = _text(value, field).replace("\\", "/")
    path = PurePosixPath(raw)
    if (
        path.is_absolute()
        or re.match(r"^[A-Za-z]:", raw)
        or ".." in path.parts
        or raw in {".", ""}
    ):
        raise ValueError(f"{field} must be a relative path without '..'")
    return raw


def _normalize_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    payload = _mapping(payload, "GenerationRequest")
    _reject_unknown(payload, _REQUEST_FIELDS, "GenerationRequest")
    missing = sorted(_REQUEST_FIELDS - set(payload))
    if missing:
        raise ValueError(f"GenerationRequest is missing fields: {missing}")

    schema_version = payload["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != GENERATION_SCHEMA_VERSION
    ):
        raise ValueError(
            f"schema_version must be {GENERATION_SCHEMA_VERSION}"
        )
    request_id = _identifier(payload["request_id"], "request_id")

    seed = payload["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    ruleset = _mapping(payload["ruleset"], "ruleset")
    _reject_unknown(ruleset, _RULESET_FIELDS, "ruleset")
    if set(ruleset) != _RULESET_FIELDS:
        raise ValueError("ruleset must contain exactly id and version")
    ruleset_id = _identifier(ruleset["id"], "ruleset.id")
    ruleset_version = _identifier(ruleset["version"], "ruleset.version")

    source = _mapping(payload["source"], "source")
    _reject_unknown(source, _SOURCE_FIELDS, "source")
    if set(source) != _SOURCE_FIELDS:
        raise ValueError(
            "source must contain pins_path, checkout_roots and repositories"
        )
    pins_path = _relative_path(source["pins_path"], "source.pins_path")
    checkout_roots = _mapping(source["checkout_roots"], "source.checkout_roots")
    normalized_roots: dict[str, str] = {}
    for repo, root in checkout_roots.items():
        repo_name = _text(repo, "source.checkout_roots key")
        if isinstance(root, Path):
            root = str(root)
        normalized_roots[repo_name] = _text(
            root, f"source.checkout_roots[{repo_name!r}]"
        )
    repositories = _string_list(
        source["repositories"], "source.repositories"
    )
    missing_roots = sorted(set(repositories) - set(normalized_roots))
    if missing_roots:
        raise ValueError(
            "source.repositories must be present in source.checkout_roots: "
            f"{missing_roots}"
        )

    scope = _mapping(payload["scope"], "scope")
    _reject_unknown(scope, _SCOPE_FIELDS, "scope")
    if set(scope) != _SCOPE_FIELDS:
        raise ValueError(
            "scope must contain families, components, domains, "
            "scene_target_size, difficulty_mix and ambiguity_fraction"
        )
    families = _string_list(scope["families"], "scope.families")
    components = _string_list(scope["components"], "scope.components")
    domains = _string_list(scope["domains"], "scope.domains")
    scene_target_size = scope["scene_target_size"]
    if (
        isinstance(scene_target_size, bool)
        or not isinstance(scene_target_size, int)
        or scene_target_size < 1
    ):
        raise ValueError("scope.scene_target_size must be a positive integer")

    difficulty_mix = _mapping(
        scope["difficulty_mix"], "scope.difficulty_mix"
    )
    if not difficulty_mix:
        raise ValueError("scope.difficulty_mix must be non-empty")
    normalized_mix: dict[str, float] = {}
    for level, weight in difficulty_mix.items():
        if level not in DIFFICULTY_LEVELS:
            raise ValueError(
                f"scope.difficulty_mix has unknown level {level!r}"
            )
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(float(weight))
            or not 0 <= float(weight) <= 1
        ):
            raise ValueError(
                "scope.difficulty_mix weights must be finite numbers in [0, 1]"
            )
        normalized_mix[level] = float(weight)
    if not math.isclose(
        sum(normalized_mix.values()), 1.0, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError("scope.difficulty_mix weights must sum to 1")

    ambiguity_fraction = scope["ambiguity_fraction"]
    if (
        isinstance(ambiguity_fraction, bool)
        or not isinstance(ambiguity_fraction, (int, float))
        or not math.isfinite(float(ambiguity_fraction))
        or not 0 <= float(ambiguity_fraction) <= 1
    ):
        raise ValueError("scope.ambiguity_fraction must be between 0 and 1")

    return {
        "schema_version": GENERATION_SCHEMA_VERSION,
        "request_id": request_id,
        "seed": seed,
        "ruleset": {"id": ruleset_id, "version": ruleset_version},
        "source": {
            "pins_path": pins_path,
            "checkout_roots": dict(sorted(normalized_roots.items())),
            "repositories": repositories,
        },
        "scope": {
            "families": families,
            "components": components,
            "domains": domains,
            "scene_target_size": scene_target_size,
            "difficulty_mix": dict(sorted(normalized_mix.items())),
            "ambiguity_fraction": float(ambiguity_fraction),
        },
    }


@dataclass(frozen=True)
class GenerationRequest:
    """Normalized request for one persistent generation session."""

    schema_version: int
    request_id: str
    seed: int
    ruleset: Mapping[str, str]
    source: Mapping[str, Any]
    scope: Mapping[str, Any]

    def __post_init__(self) -> None:
        normalized = _normalize_request(self.to_mapping())
        object.__setattr__(self, "schema_version", normalized["schema_version"])
        object.__setattr__(self, "request_id", normalized["request_id"])
        object.__setattr__(self, "seed", normalized["seed"])
        object.__setattr__(self, "ruleset", _freeze_value(normalized["ruleset"]))
        object.__setattr__(self, "source", _freeze_value(normalized["source"]))
        object.__setattr__(self, "scope", _freeze_value(normalized["scope"]))

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "GenerationRequest":
        normalized = _normalize_request(payload)
        return cls(
            schema_version=normalized["schema_version"],
            request_id=normalized["request_id"],
            seed=normalized["seed"],
            ruleset=normalized["ruleset"],
            source=normalized["source"],
            scope=normalized["scope"],
        )

    def to_mapping(self) -> dict[str, Any]:
        return _thaw_value(
            {
                "schema_version": self.schema_version,
                "request_id": self.request_id,
                "seed": self.seed,
                "ruleset": self.ruleset,
                "source": self.source,
                "scope": self.scope,
            }
        )

    def validate_against_ruleset(self, ruleset: Mapping[str, Any]) -> None:
        """Reject request vocabulary that the frozen ruleset does not define."""
        if not isinstance(ruleset, Mapping):
            raise ValueError("ruleset must be an object")
        expected_identity = {
            "id": self.ruleset["id"],
            "version": self.ruleset["version"],
        }
        actual_identity = {
            "id": ruleset.get("id"),
            "version": ruleset.get("version"),
        }
        if actual_identity != expected_identity:
            raise ValueError(
                "request ruleset identity does not match the loaded ruleset"
            )

        checks = (
            ("families", self.scope["families"]),
            ("components", self.scope["components"]),
            ("domains", self.scope["domains"]),
            (
                "difficulty_levels",
                tuple(self.scope["difficulty_mix"]),
            ),
        )
        for field, values in checks:
            allowed = ruleset.get(field)
            if (
                isinstance(allowed, (str, bytes))
                or not isinstance(allowed, Sequence)
                or not allowed
            ):
                raise ValueError(f"ruleset.{field} must be a non-empty list")
            unknown = sorted(set(values) - set(allowed))
            if unknown:
                raise ValueError(
                    f"request values are outside ruleset.{field}: {unknown}"
                )


__all__ = [
    "DIFFICULTY_LEVELS",
    "GENERATION_SCHEMA_VERSION",
    "GenerationRequest",
    "canonical_digest",
]
