"""Catalog dedup gates (design §12.5).

Hard gate: canonical content digests (identity, calibration, absolute
timestamps, and authoring-only suffixes removed, before any holdout
perturbation) must be unique across the catalog. Soft report: tasks sharing a
mechanism signature (family + entry codes + root types + removal boundary)
are listed for expert review, not auto-rejected — legitimate variants differ
in target/evidence or distinguishing facts.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Sequence

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import scenario_to_dict

DEDUP_ALGORITHM = "sha256-canonical-v2"

# Identity/organizational fields are not diagnostic content; renaming a
# scenario, moving its split group, or changing its difficulty label must not
# mask a content duplicate.
_IDENTIFIER_FIELDS = ("scenario_id", "base_scene_group", "difficulty")
_IDENTIFIER_TOKEN = "<scenario-identity>"
_REMOVED_ARTIFACT_SUFFIX = re.compile(r"-i\d+$")
_INITIAL_INSTANCE_LINE = re.compile(r"^\s*initial-instance=.*$", re.MULTILINE)
_TIMESTAMP_PATTERNS = (
    re.compile(
        r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b"
    ),
    re.compile(
        r"\b\d{4}-\d{2}-\d{2}-\d{2}:\d{2}:\d{2}(?:\.\d+)+\b"
    ),
)
_NON_CONTENT_KEYS = frozenset({"confidence"})
_EVIDENCE_ID_SEGMENT = re.compile(r"(?P<prefix>/evidence/)[^/]+(?P<suffix>/)")


def _identifier_parity(value: str) -> str:
    return "odd" if int(value) % 2 else "even"


def _node_parity_group(value: str) -> str:
    letter = value[-1]
    return "node-ab" if letter in ("a", "b") else "node-cd"


_MECHANISM_IDENTIFIER_PATTERNS = (
    (
        re.compile(r"(?<![A-Za-z0-9_])rank-(?P<value>\d+)"),
        lambda match: "rank-" + _identifier_parity(match.group("value")),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_])rank\[(?P<value>\d+)\]"),
        lambda match: "rank[" + _identifier_parity(match.group("value")) + "]",
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_])rank(?P<value>\d+)"),
        lambda match: "rank" + _identifier_parity(match.group("value")),
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_])rank(?P<gap>\s+)(?P<value>\d+)"
        ),
        lambda match: (
            "rank"
            + match.group("gap")
            + _identifier_parity(match.group("value"))
        ),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_])job-worker-(?P<value>\d+)"),
        lambda match: (
            "job-worker-" + _identifier_parity(match.group("value"))
        ),
    ),
    (
        re.compile(r'(?P<prefix>"rank_id":\s*")(?P<value>\d+)"'),
        lambda match: (
            match.group("prefix")
            + _identifier_parity(match.group("value"))
            + '"'
        ),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_-])pod-uid-(?P<value>\d+)"),
        lambda match: "pod-uid-" + _identifier_parity(match.group("value")),
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_-])device-(?P<value>\d+)"),
        lambda match: "device-" + _identifier_parity(match.group("value")),
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9-])(?P<value>node-[a-z])"
            r"(?=$|[/\s\"'.,;:()[\]{}]|-[A-Za-z0-9])"
        ),
        lambda match: _node_parity_group(match.group("value")),
    ),
    (
        re.compile(
            r"(?<![\d.])192\.168\.[12]\.(?P<value>10|11)(?!\d)"
        ),
        lambda match: "192.168.<identifier>." + match.group("value"),
    ),
    (
        re.compile(r"(?<![\d.])10\.20\.0\.[78](?!\d)"),
        "<identifier>",
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_])plog-\d+(?P<suffix>_\d+\.log)"),
        lambda match: "plog-<identifier>" + match.group("suffix"),
    ),
)


def _normalize_text(value: str, scenario_id: str) -> str:
    text = _EVIDENCE_ID_SEGMENT.sub(
        rf"\g<prefix>{_IDENTIFIER_TOKEN}\g<suffix>",
        value,
    )
    text = text.replace(scenario_id, _IDENTIFIER_TOKEN)
    if _INITIAL_INSTANCE_LINE.search(text):
        text = _INITIAL_INSTANCE_LINE.sub("", text)
    for pattern in _TIMESTAMP_PATTERNS:
        text = pattern.sub("<timestamp>", text)
    return text.rstrip("\n")


def _normalize_artifact_name(name: str) -> str:
    return _REMOVED_ARTIFACT_SUFFIX.sub("", name)


def _normalize_mechanism_text(value: str, scenario_id: str) -> str:
    """Canonicalize identifier values that holdout perturbation rewrites."""
    text = _normalize_text(value, scenario_id)
    for pattern, replacement in _MECHANISM_IDENTIFIER_PATTERNS:
        text = pattern.sub(replacement, text)
    return _normalize_artifact_name(text)


def _normalize_payload(value: Any, scenario_id: str) -> Any:
    if isinstance(value, str):
        return _normalize_text(value, scenario_id)
    if isinstance(value, list):
        return [_normalize_payload(item, scenario_id) for item in value]
    if isinstance(value, tuple):
        return [_normalize_payload(item, scenario_id) for item in value]
    if not isinstance(value, dict):
        return value

    normalized: dict[str, Any] = {}
    for key, item in value.items():
        if key in _NON_CONTENT_KEYS:
            continue
        normalized_key = (
            _normalize_text(key, scenario_id)
            if isinstance(key, str)
            else key
        )
        if key == "removed_artifacts" and isinstance(item, (list, tuple)):
            normalized[normalized_key] = [
                _normalize_artifact_name(entry)
                if isinstance(entry, str)
                else entry
                for entry in item
            ]
            continue
        normalized_item = _normalize_payload(item, scenario_id)
        if (
            key == "removed_content"
            and isinstance(normalized_item, dict)
        ):
            normalized[normalized_key] = {
                _normalize_artifact_name(entry_key): entry_value
                for entry_key, entry_value in normalized_item.items()
                if isinstance(entry_key, str)
            }
            continue
        normalized[normalized_key] = normalized_item
    return normalized


def canonical_content_digest(scenario: FaultScenario) -> str:
    payload = scenario_to_dict(scenario)
    for field in _IDENTIFIER_FIELDS:
        payload.pop(field, None)
    normalized = _normalize_payload(payload, scenario.scenario_id)
    text = json.dumps(
        normalized,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mechanism_signature(scenario: FaultScenario) -> tuple:
    return (
        scenario.family,
        tuple(sorted(scenario.symptom.get("entry_codes", ()))),
        tuple(sorted(scenario.root_cause.types)),
        tuple(
            sorted(
                _normalize_mechanism_text(node, scenario.scenario_id)
                for node in scenario.removal.removed_nodes
            )
        ),
        tuple(
            sorted(
                _normalize_mechanism_text(artifact, scenario.scenario_id)
                for artifact in scenario.removal.removed_artifacts
            )
        ),
    )


def run_dedup(scenarios: Sequence[FaultScenario]) -> dict[str, Any]:
    by_digest: dict[str, list[str]] = {}
    by_signature: dict[tuple, list[str]] = {}
    for scenario in scenarios:
        by_digest.setdefault(canonical_content_digest(scenario), []).append(
            scenario.scenario_id
        )
        by_signature.setdefault(mechanism_signature(scenario), []).append(
            scenario.scenario_id
        )
    duplicate_groups = [
        sorted(ids)
        for ids in by_digest.values()
        if len(ids) > 1
    ]
    signature_groups = [
        {
            "signature": {
                "family": signature[0],
                "entry_codes": list(signature[1]),
                "root_cause_types": list(signature[2]),
                "removed_nodes": list(signature[3]),
                "removed_artifacts": list(signature[4]),
            },
            "scenario_ids": sorted(ids),
        }
        for signature, ids in sorted(by_signature.items())
        if len(ids) > 1
    ]
    return {
        "schemaVersion": 1,
        "algorithm": DEDUP_ALGORITHM,
        "excluded_identifier_fields": list(_IDENTIFIER_FIELDS),
        "normalized_non_content": [
            "confidence",
            "absolute_timestamps",
            "removed_artifact_i_suffix",
            "initial_instance_marker",
        ],
        "task_count": len(scenarios),
        "unique_content_digests": len(by_digest),
        "duplicate_groups": sorted(duplicate_groups),
        "mechanism_signature_groups": signature_groups,
    }


__all__ = [
    "DEDUP_ALGORITHM",
    "canonical_content_digest",
    "mechanism_signature",
    "run_dedup",
]
