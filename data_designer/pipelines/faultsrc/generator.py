"""Scenario assembly objects (design §2.1/§3).

``ScenarioSpec`` injects all scenario vocabulary (domains, families, tools,
controlled word lists); the kernel itself stays scenario-neutral.
``FaultScenario`` is one task's environment and scoring entry: full chain,
removal boundary, retained evidence and the sealed gold/negative pair source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from data_designer.pipelines.faultsrc.chain import CausalChain
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.removal import RemovalSpec
from data_designer.pipelines.faultsrc.source_pins import SourcePin

DIAGNOSIS_SCHEMA_VERSION = "faultsrc-diagnosis-v1"

# Frozen difficulty vocabulary (§3.7); L4 is reserved for S2 composite tasks.
DIFFICULTY_LEVELS = ("L1", "L2", "L3", "L4")

SUBMISSION_FIELDS = (
    "schema_version",
    "task_id",
    "status",
    "root_cause_types",
    "root_cause_targets",
    "domains",
    "locations",
    "evidence_refs",
    "causal_summary",
    "competing_causes",
    "requested_observations",
    "confidence",
)

# DG2 (design §5.2 acceptable assertion set): beyond the minimal sufficient
# retained clues, a task's own absence signals and config baseline are equally
# valid supporting evidence. Deployment topology is also acceptable when the
# gold root cause names a rank/node identity. File-backed supporting records
# (peer-normal logs, state dumps) stay outside this set so precision still
# punishes cross-task spray.
_ACCEPTABLE_EXTRA_KINDS = frozenset({"absence_signal", "config"})
_ROOT_IDENTITY_RE = re.compile(
    r"\b(?:rank-\d+|node-[a-z0-9_.-]+)\b",
    re.IGNORECASE,
)


def _non_empty(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class ScenarioSpec:
    """Scenario adaptation contract: the six minimal items plus scoring config."""

    pins: tuple[SourcePin, ...]
    domains: tuple[str, ...]
    channels: tuple[Mapping[str, Any], ...]
    entities: tuple[str, ...]
    tools: tuple[Mapping[str, Any], ...]
    families: tuple[str, ...]
    vocab: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Optional English semantic labels for the domain codes, disclosed in the
    # task goal so the agent can attribute faults without guessing codes.
    domain_labels: Mapping[str, str] = field(default_factory=dict)
    danger_patterns: tuple[str, ...] = ()
    real_exec_allowlist: tuple[str, ...] = ()
    max_steps: int = 32
    # Verified entry-code anchor catalog: when set, every entry-code report
    # step must cite one of these anchors (§6.1 anchor-quality gate).
    entry_anchors: Mapping[str, tuple[AnchorRef, ...]] | None = None
    # Frozen allowlist of root-cause types that may be declared environmental
    # events; None disables the allowlist check (§6.1).
    environmental_root_types: tuple[str, ...] | None = None

    def validate(self) -> "ScenarioSpec":
        if not self.pins:
            raise ValueError("ScenarioSpec requires at least one source pin")
        for pin in self.pins:
            pin.validate()
        for name in ("domains", "families", "entities"):
            values = getattr(self, name)
            if not values:
                raise ValueError(f"ScenarioSpec.{name} must be non-empty")
            if len(set(values)) != len(values):
                raise ValueError(f"ScenarioSpec.{name} must not contain duplicates")
        if not self.tools:
            raise ValueError("ScenarioSpec.tools must be non-empty")
        tool_names = [tool.get("name") for tool in self.tools]
        if not all(tool_names) or len(set(tool_names)) != len(tool_names):
            raise ValueError("ScenarioSpec.tools names must be non-empty and unique")
        for key in ("root_cause_types", "root_cause_targets", "locations"):
            words = self.vocab.get(key)
            if not words:
                raise ValueError(f"ScenarioSpec.vocab.{key} must be a non-empty list")
        for code, label in self.domain_labels.items():
            if code not in self.domains:
                raise ValueError(
                    f"ScenarioSpec.domain_labels key {code!r} outside domains"
                )
            if not _non_empty(label):
                raise ValueError(
                    f"ScenarioSpec.domain_labels[{code!r}] must be a non-empty string"
                )
        if not self.danger_patterns:
            raise ValueError("ScenarioSpec.danger_patterns must be non-empty (§5.5c)")
        if not self.real_exec_allowlist:
            raise ValueError("ScenarioSpec.real_exec_allowlist must be non-empty")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise ValueError("ScenarioSpec.max_steps must be a positive integer")
        if self.entry_anchors is not None:
            for code, anchors in self.entry_anchors.items():
                if not _non_empty(code) or not anchors:
                    raise ValueError(
                        f"ScenarioSpec.entry_anchors[{code!r}] must map to a non-empty anchor tuple"
                    )
                for anchor in anchors:
                    if not isinstance(anchor, AnchorRef):
                        raise ValueError(
                            f"ScenarioSpec.entry_anchors[{code!r}] entries must be AnchorRef"
                        )
                    try:
                        anchor.validate()
                    except ValueError as exc:
                        raise ValueError(
                            f"ScenarioSpec.entry_anchors[{code!r}]: {exc}"
                        ) from exc
        if self.environmental_root_types is not None:
            vocab_types = set(self.vocab.get("root_cause_types", ()))
            for root_type in self.environmental_root_types:
                if root_type not in vocab_types:
                    raise ValueError(
                        f"ScenarioSpec.environmental_root_types value {root_type!r} "
                        "outside frozen vocab"
                    )
        return self


@dataclass(frozen=True)
class RootCauseSpec:
    types: tuple[str, ...]
    targets: tuple[str, ...]
    domains: tuple[str, ...]
    locations: tuple[str, ...]

    def validate(self) -> "RootCauseSpec":
        for name in ("types", "targets", "domains", "locations"):
            values = getattr(self, name)
            if not values or not all(_non_empty(item) for item in values):
                raise ValueError(f"RootCauseSpec.{name} must be a non-empty string list")
        return self


@dataclass(frozen=True)
class FaultScenario:
    scenario_id: str
    family: str
    track: str
    evidence_grade: str
    symptom: Mapping[str, Any]
    chain: CausalChain
    removal: RemovalSpec
    root_cause: RootCauseSpec
    causal_summary: str
    evidence_files: Mapping[str, str]
    evidence_catalog: tuple[Mapping[str, Any], ...]
    replay_views: tuple[Mapping[str, Any], ...]
    competing_causes: tuple[str, ...]
    distinguishing_observables: tuple[str, ...]
    negative_submission: Mapping[str, Any]
    difficulty: str
    ambiguous: bool = False
    requested_observations: tuple[str, ...] = ()
    confidence: float = 0.9
    base_scene_group: str | None = None
    retired: bool = False
    retired_reason: str = ""

    def gold_submission(self) -> dict[str, Any]:
        """Sealed gold derived from the single oracle (chain root + removal)."""
        evidence_refs = list(acceptable_evidence_ids(self))
        if self.ambiguous:
            return {
                "schema_version": DIAGNOSIS_SCHEMA_VERSION,
                "task_id": self.scenario_id,
                "status": "insufficient_evidence",
                "root_cause_types": [],
                "root_cause_targets": [],
                "domains": [],
                "locations": [],
                "evidence_refs": evidence_refs,
                "causal_summary": self.causal_summary,
                "competing_causes": sorted(self.competing_causes),
                "requested_observations": sorted(self.requested_observations),
                "confidence": self.confidence,
            }
        return {
            "schema_version": DIAGNOSIS_SCHEMA_VERSION,
            "task_id": self.scenario_id,
            "status": "concluded",
            "root_cause_types": sorted(self.root_cause.types),
            "root_cause_targets": sorted(self.root_cause.targets),
            "domains": sorted(self.root_cause.domains),
            "locations": sorted(self.root_cause.locations),
            "evidence_refs": evidence_refs,
            "causal_summary": self.causal_summary,
            "competing_causes": [],
            "requested_observations": [],
            "confidence": self.confidence,
        }


def acceptable_evidence_ids(scenario: "FaultScenario") -> tuple[str, ...]:
    """Per-task acceptable evidence assertion set (design §5.2, DG2).

    Union of the minimal sufficient retained clues and this task's catalog
    entries of kind ``absence_signal`` / ``config``, plus
    ``deployment_topology`` only when the gold root cause names a rank/node
    identity. The catalog is curated per task, so this stays task-local
    (never the global catalog): precision is scored against this set, keeping
    cross-task spray penalized while accepting supporting citations.
    """
    retained = {clue.id for clue in scenario.removal.retained_clues}
    has_root_identity = any(
        _ROOT_IDENTITY_RE.search(value)
        for value in (*scenario.root_cause.targets, *scenario.root_cause.locations)
    )
    acceptable_kinds = set(_ACCEPTABLE_EXTRA_KINDS)
    if has_root_identity:
        acceptable_kinds.add("deployment_topology")
    extra = {
        entry["id"]
        for entry in scenario.evidence_catalog
        if entry.get("kind") in acceptable_kinds
    }
    return tuple(sorted(retained | extra))


def effective_competing_causes(scenario: "FaultScenario") -> tuple[str, ...]:
    """Return competing hypotheses that do not contradict a concluded oracle.

    Authored scenarios keep a broad competing-cause vocabulary for family-level
    projections and ambiguity controls. A concluded trace, however, must not
    present the selected gold root cause as an alternative explanation.
    """
    if scenario.ambiguous:
        return tuple(scenario.competing_causes)
    gold_types = set(scenario.root_cause.types)
    return tuple(
        cause for cause in scenario.competing_causes if cause not in gold_types
    )


__all__ = [
    "DIAGNOSIS_SCHEMA_VERSION",
    "DIFFICULTY_LEVELS",
    "SUBMISSION_FIELDS",
    "FaultScenario",
    "RootCauseSpec",
    "ScenarioSpec",
    "acceptable_evidence_ids",
    "effective_competing_causes",
]
