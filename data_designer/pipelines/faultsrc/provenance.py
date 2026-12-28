"""Release provenance and the append-only pin ledger (design §12.2d).

Provenance is always recorded in ``release.json`` and never enters the public
package. The registry-side ``pin-history.jsonl`` ledger also stays outside the
published zip.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_designer.pipelines.envsynth.gates import DEFAULT_CONTENT_DIGEST_EXCLUSIONS
from data_designer.pipelines.faultsrc import variants
from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.ledger_lock import append_jsonl_batch
from data_designer.pipelines.faultsrc.scenario_data import scenario_to_dict

PROVENANCE_SCHEMA_VERSION = 1


def canonical_sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scenario_data_digest(scenarios: Sequence[FaultScenario]) -> str:
    """Digest of the frozen scenario data behind one release."""
    return canonical_sha256([scenario_to_dict(s) for s in scenarios])


def build_provenance(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    recipe_name: str,
    seed: int,
    strategies: Mapping[str, str] | None = None,
    expert_evidence_path: str | Path | None = None,
) -> dict[str, Any]:
    """Assemble the reproducible-input record for one release."""
    if not isinstance(recipe_name, str) or not recipe_name.strip():
        raise ValueError("provenance recipe_name must be a non-empty string")
    evidence_digest = None
    if expert_evidence_path is not None:
        evidence_digest = hashlib.sha256(
            Path(expert_evidence_path).read_bytes()
        ).hexdigest()
    return {
        "schemaVersion": PROVENANCE_SCHEMA_VERSION,
        "recipe": {"name": recipe_name, "seed": int(seed)},
        "pins": {pin.repo: pin.commit for pin in spec.pins},
        "scenario_data_digest": scenario_data_digest(scenarios),
        "strategies_digest": canonical_sha256(dict(strategies)) if strategies else None,
        "expert_evidence_digest": evidence_digest,
        "perturbation_operator_version": variants.OPERATOR_VERSION,
        "content_digest_exclusions": list(DEFAULT_CONTENT_DIGEST_EXCLUSIONS),
    }


_HISTORY_FIELDS = ("repo", "old_sha", "new_sha", "version", "refreshedAt")


def append_pin_history(
    path: str | Path, entries: Sequence[Mapping[str, Any]]
) -> None:
    """Append pin-refresh records to the registry-side ledger (never public)."""
    if not entries:
        raise ValueError("pin history entries must be non-empty")
    validated_entries = []
    for entry in entries:
        if not isinstance(entry, Mapping) or any(
            field not in entry for field in _HISTORY_FIELDS
        ):
            raise ValueError(f"pin history entries require fields {_HISTORY_FIELDS}")
        if not isinstance(entry["version"], int) or isinstance(entry["version"], bool):
            raise ValueError("pin history version must be an integer")
        for field in ("repo", "old_sha", "new_sha", "refreshedAt"):
            if not isinstance(entry[field], str) or not entry[field].strip():
                raise ValueError(f"pin history {field!r} must be a non-empty string")
        validated_entries.append(dict(entry))
    append_jsonl_batch(path, validated_entries)


__all__ = [
    "PROVENANCE_SCHEMA_VERSION",
    "append_pin_history",
    "build_provenance",
    "canonical_sha256",
    "scenario_data_digest",
]
