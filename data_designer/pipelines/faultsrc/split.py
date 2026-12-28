"""Build and validate the faultsrc split plan.

The plan's three ID arrays are exactly what ``envsynth.split.split_tasks``
consumes; extra keys (holdout_families, ambiguity_coverage) are metadata
carried in ``audit/split_plan.json``.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from data_designer.pipelines.faultsrc.dedup import canonical_content_digest
from data_designer.pipelines.faultsrc.generator import FaultScenario

SPLIT_PLAN_SCHEMA_VERSION = "faultsrc-split-plan-v1"

_SPLITS = ("search_train", "validation", "holdout")
_MAIN_SPLITS = ("search_train", "validation", "holdout")
_LOGICAL_SPLITS = _MAIN_SPLITS

DIFFICULTY_LEVELS = ("L1", "L2", "L3")

_QUOTA_GATE_MIN_TASKS = 30
_QUOTA_SEARCH_SEEDS = 512
_QUOTA_LOCAL_SEARCH_PASSES = 100
_QUOTA_LOCAL_REPLACEMENT_LIMIT = 3
_NEAR_DUPLICATE_ALGORITHM = "gold-evidence-signature-v1"
_NEAR_DUPLICATE_VERSION = 1
_NEAR_DUPLICATE_THRESHOLD = 1.0


@dataclass(frozen=True)
class RootCoveragePolicy:
    """Scenario-owned root-cause coverage requirements for split auditing."""

    critical_root_causes: tuple[str, ...] = ()
    confusion_pairs: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        roots = tuple(sorted(set(self.critical_root_causes)))
        if any(not isinstance(root, str) or not root.strip() for root in roots):
            raise ValueError("critical_root_causes must be non-empty strings")
        pairs: set[tuple[str, str]] = set()
        for pair in self.confusion_pairs:
            if (
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or any(not isinstance(item, str) or not item.strip() for item in pair)
            ):
                raise ValueError("confusion_pairs entries must be string pairs")
            left, right = pair
            if left == right:
                continue
            pairs.add(tuple(sorted((left, right))))
        object.__setattr__(self, "critical_root_causes", roots)
        object.__setattr__(self, "confusion_pairs", tuple(sorted(pairs)))

    def as_dict(self) -> dict[str, Any]:
        return {
            "critical_root_causes": list(self.critical_root_causes),
            "confusion_pairs": [list(pair) for pair in self.confusion_pairs],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RootCoveragePolicy":
        if not isinstance(payload, Mapping):
            raise ValueError("root coverage policy must be a mapping")
        roots = payload.get("critical_root_causes", ())
        pairs = payload.get("confusion_pairs", ())
        if not isinstance(roots, (list, tuple)):
            raise ValueError("critical_root_causes must be a list of strings")
        if not isinstance(pairs, (list, tuple)):
            raise ValueError("confusion_pairs must be a list of string pairs")
        parsed_pairs = []
        for pair in pairs:
            if not isinstance(pair, (list, tuple)):
                raise ValueError(
                    "confusion_pairs entries must be string pairs"
                )
            parsed_pairs.append(tuple(pair))
        return cls(
            critical_root_causes=tuple(roots),
            confusion_pairs=tuple(parsed_pairs),
        )


def public_split_plan(split_plan: Mapping[str, Any]) -> dict[str, Any]:
    """Return the answer-free split view safe for the public package."""
    public: dict[str, Any] = {
        "schemaVersion": split_plan.get("schemaVersion", SPLIT_PLAN_SCHEMA_VERSION),
    }
    quota_policy = split_plan.get("quota_policy")
    if isinstance(quota_policy, str) and quota_policy:
        public["quota_policy"] = quota_policy
    for key in _SPLITS:
        value = split_plan.get(key)
        if isinstance(value, (list, tuple)):
            public[key] = list(value)

    views = split_plan.get("views")
    if isinstance(views, Mapping):
        public_views: dict[str, list[str]] = {}
        for key in ("ood_probe", "non_ood_holdout"):
            value = views.get(key)
            if isinstance(value, (list, tuple)) and all(
                isinstance(item, str) for item in value
            ):
                public_views[key] = list(value)
        if set(public_views) == {"ood_probe", "non_ood_holdout"}:
            public["views"] = public_views

    quota_audit = split_plan.get("quota_audit")
    if isinstance(quota_audit, Mapping):
        status = quota_audit.get("status")
        if isinstance(status, str) and status:
            public["quota_audit"] = {"status": status}

    ood_coverage = split_plan.get("ood_coverage")
    if isinstance(ood_coverage, Mapping):
        safe_ood = {
            key: ood_coverage[key]
            for key in (
                "status",
                "target_size",
                "actual_size",
                "size_status",
            )
            if key in ood_coverage
        }
        if safe_ood:
            public["ood_coverage"] = safe_ood
    return public


def build_split_plan(
    scenarios: Sequence[FaultScenario],
    *,
    holdout_families: Sequence[str],
    strict_quotas: bool = True,
    previous_plan: Mapping[str, Any] | None = None,
    root_coverage_policy: RootCoveragePolicy | None = None,
    ratio: Mapping[str, float] | None = None,
    expected_size: int | None = None,
) -> dict[str, Any]:
    """Build the external 6:2:2 split with derived holdout report views.

    The public partition contract is ``search_train``/``validation``/``holdout``.
    The OOD probe is a deterministic subset of holdout; it never changes the
    membership of the complete holdout used for promotion.
    """
    coverage_policy = root_coverage_policy or RootCoveragePolicy()
    families = {s.family for s in scenarios}
    if not holdout_families:
        raise ValueError("holdout_families must be non-empty")
    if any(not isinstance(name, str) for name in holdout_families):
        raise ValueError("holdout_families entries must be strings")
    unknown = sorted(set(holdout_families) - families)
    if unknown:
        raise ValueError(f"holdout families absent from scenario set: {unknown}")
    _validate_unique_scenarios(scenarios)
    if expected_size is not None:
        if (
            not isinstance(expected_size, int)
            or isinstance(expected_size, bool)
            or expected_size <= 0
        ):
            raise ValueError("expected_size must be a positive integer")
        actual_size = len(scenarios)
        if actual_size != expected_size:
            gap = abs(expected_size - actual_size)
            raise ValueError(
                f"target size {expected_size} does not match active catalog "
                f"size {actual_size}: {gap}-task gap"
            )
    normalized_ratio = _normalize_split_ratio(ratio) if ratio is not None else None
    if len(scenarios) < 2:
        raise ValueError("at least two scenarios are required to build a split plan")
    if len(scenarios) < _QUOTA_GATE_MIN_TASKS:
        return _build_subset_fixture_plan(
            scenarios,
            holdout_families=holdout_families,
            root_coverage_policy=coverage_policy,
            ratio=normalized_ratio,
            expected_size=expected_size,
        )

    components = _atomic_components(scenarios)
    targets = _target_sizes(len(scenarios), ratio=normalized_ratio)
    quota_policy = "strict" if strict_quotas else "degraded"

    if previous_plan is not None:
        assignments = _carry_forward_assignments(
            components,
            previous_plan=previous_plan,
            targets=targets,
        )
    else:
        assignments, _ = _search_main_assignment(
            components,
            targets,
            scenarios=scenarios,
            root_coverage_policy=coverage_policy,
            ood_candidate_families=set(holdout_families),
            ood_target_size=_ood_target_size(targets["holdout"]),
            require_ood_subset=strict_quotas,
            require_ambiguity_coverage=strict_quotas,
        )

    split_scenarios = _components_to_splits(assignments)
    quota_audit = _audit_main_partitions(
        split_scenarios,
        targets=targets,
        strict=strict_quotas,
        root_coverage_policy=coverage_policy,
    )
    if quota_audit["status"] == "failed":
        raise ValueError(
            _strict_conflict_message(
                quota_audit,
                components=components,
                targets=targets,
                tolerance=2,
            )
        )
    if not strict_quotas:
        quota_audit = _mark_degraded_quota(
            quota_audit,
            reason="caller selected relaxed quota search for an intermediate plan",
        )

    search_ids = _ids_for_components(assignments["search_train"])
    validation_ids = _ids_for_components(assignments["validation"])
    holdout_components = assignments["holdout"]
    baseline_ids = search_ids | validation_ids
    ood_target = _ood_target_size(targets["holdout"])
    ood_components = _select_ood_components(
        holdout_components,
        candidate_families=set(holdout_families),
        target_size=ood_target,
        baseline_scenarios=[
            scenario
            for scenario in scenarios
            if scenario.scenario_id in baseline_ids
        ],
        allow_whole_family=not strict_quotas,
    )
    ood_ids = _ids_for_components(ood_components)
    holdout_ids = _ids_for_components(holdout_components)
    if not ood_ids <= holdout_ids:
        raise ValueError("OOD probe must be a subset of holdout")
    non_ood_ids = holdout_ids - ood_ids
    ood_coverage = _ood_coverage(
        scenarios,
        ood_ids,
        target_size=ood_target,
        baseline_ids=baseline_ids,
    )
    if strict_quotas and not (
        ood_coverage["unseen_families"] or ood_coverage["unseen_root_cause_types"]
    ):
        raise ValueError("OOD probe must contain an unseen family or unseen root cause")

    _reject_whole_family_holdout(scenarios, holdout_ids)
    plan: dict[str, Any] = {
        "schemaVersion": SPLIT_PLAN_SCHEMA_VERSION,
        "quota_policy": quota_policy,
        "search_train": sorted(search_ids),
        "validation": sorted(validation_ids),
        "holdout": sorted(holdout_ids),
        "views": {
            "ood_probe": sorted(ood_ids),
            "non_ood_holdout": sorted(non_ood_ids),
        },
        "holdout_families": sorted(ood_coverage["families"]),
        "ood_source_families": sorted(set(holdout_families)),
        "root_coverage_policy": coverage_policy.as_dict(),
        "quota_audit": quota_audit,
        "ood_coverage": ood_coverage,
        "ambiguity_coverage": _expected_coverage(
            scenarios,
            {
                "search_train": search_ids,
                "validation": validation_ids,
                "holdout": holdout_ids,
            },
        ),
        "holdout_independence": _holdout_independence(
            scenarios,
            set(ood_coverage["families"]),
            baseline_ids,
            ood_ids=ood_ids,
            split_members={
                "search_train": search_ids,
                "validation": validation_ids,
                "holdout": holdout_ids,
            },
        ),
    }
    if expected_size is not None:
        plan["target_size"] = expected_size
    if normalized_ratio is not None:
        plan["ratio"] = normalized_ratio
    validate_split_plan(
        plan,
        scenarios,
        root_coverage_policy=coverage_policy,
    )
    return plan


def _build_subset_fixture_plan(
    scenarios: Sequence[FaultScenario],
    *,
    holdout_families: Sequence[str],
    root_coverage_policy: RootCoveragePolicy,
    ratio: Mapping[str, float] | None = None,
    expected_size: int | None = None,
) -> dict[str, Any]:
    """Build the deterministic fixture plan used by small catalogs."""
    holdout_set = set(holdout_families)
    holdout_ids = {
        scenario.scenario_id
        for scenario in scenarios
        if scenario.family in holdout_set
    }
    search_train, validation = _canonical_assignment(scenarios, holdout_set)
    split_scenarios = {
        "search_train": [
            scenario
            for scenario in scenarios
            if scenario.scenario_id in search_train
        ],
        "validation": [
            scenario
            for scenario in scenarios
            if scenario.scenario_id in validation
        ],
        "holdout": [
            scenario
            for scenario in scenarios
            if scenario.scenario_id in holdout_ids
        ],
    }
    quota_audit = _audit_main_partitions(
        split_scenarios,
        targets={name: len(split_scenarios[name]) for name in _MAIN_SPLITS},
        strict=False,
        root_coverage_policy=root_coverage_policy,
    )
    quota_audit = _mark_degraded_quota(
        quota_audit,
        reason=(
            "catalog is below the 30-task production quota minimum; "
            "using deterministic fixture split"
        ),
    )
    plan: dict[str, Any] = {
        "schemaVersion": SPLIT_PLAN_SCHEMA_VERSION,
        "quota_policy": "degraded",
        "search_train": sorted(search_train),
        "validation": sorted(validation),
        "holdout": sorted(holdout_ids),
        "views": {
            "ood_probe": [],
            "non_ood_holdout": sorted(holdout_ids),
        },
        "holdout_families": sorted(holdout_set),
        "ood_source_families": sorted(holdout_set),
        "root_coverage_policy": root_coverage_policy.as_dict(),
        "quota_audit": quota_audit,
        "ood_coverage": _ood_coverage(
            scenarios,
            set(),
            baseline_ids=search_train | validation,
        ),
        "ambiguity_coverage": _expected_coverage(
            scenarios,
            {
                "search_train": search_train,
                "validation": validation,
                "holdout": set(holdout_ids),
            },
        ),
        "holdout_independence": _holdout_independence(
            scenarios,
            holdout_set,
            search_train | validation,
            ood_ids=holdout_ids,
            split_members={
                "search_train": search_train,
                "validation": validation,
                "holdout": holdout_ids,
            },
        ),
    }
    if expected_size is not None:
        plan["target_size"] = expected_size
    if ratio is not None:
        plan["ratio"] = dict(ratio)
    validate_split_plan(
        plan,
        scenarios,
        root_coverage_policy=root_coverage_policy,
    )
    return plan


def validate_split_quota_gate(
    split_scenarios: Mapping[str, Sequence[FaultScenario]],
    *,
    strict: bool = True,
    tolerance: int = 2,
    root_coverage_policy: RootCoveragePolicy | None = None,
) -> dict[str, Any]:
    """Validate family/difficulty/ambiguity composition of the main splits.

    Root-cause balance is reported but is not a hard count gate because a
    catalog may legitimately have a long tail of singleton root causes.
    """
    if set(split_scenarios) != set(_MAIN_SPLITS):
        raise ValueError(
            f"split_scenarios must cover exactly {_MAIN_SPLITS} for the quota gate"
        )
    audit = _audit_main_partitions(
        split_scenarios,
        targets={split: len(split_scenarios[split]) for split in _MAIN_SPLITS},
        strict=strict,
        tolerance=tolerance,
        root_coverage_policy=root_coverage_policy,
    )
    if audit["status"] == "failed":
        raise ValueError(
            "split quota gate failed: " + "; ".join(audit["failures"])
        )
    return audit


def validate_split_plan(
    plan: Mapping[str, Any],
    scenarios: Sequence[FaultScenario],
    *,
    root_coverage_policy: RootCoveragePolicy | None = None,
    require_target_size: bool = False,
    require_strict_quota: bool = False,
) -> None:
    """Enforce one complete holdout and its derived report-only views."""
    if plan.get("schemaVersion") != SPLIT_PLAN_SCHEMA_VERSION:
        raise ValueError(f"schemaVersion must be {SPLIT_PLAN_SCHEMA_VERSION!r}")

    for legacy_key in ("promotion_holdout", "ood_probe"):
        if legacy_key in plan:
            raise ValueError(
                f"top-level {legacy_key!r} is retired; use plan['views']"
            )

    recorded_policy_payload = plan.get("root_coverage_policy")
    recorded_policy = (
        RootCoveragePolicy.from_dict(recorded_policy_payload)
        if recorded_policy_payload is not None
        else RootCoveragePolicy()
    )
    coverage_policy = root_coverage_policy or recorded_policy
    if recorded_policy != coverage_policy:
        raise ValueError(
            "root_coverage_policy differs from the policy recorded in the split plan"
        )

    _validate_unique_scenarios(scenarios)
    ids = {s.scenario_id for s in scenarios}
    scenario_by_id = {s.scenario_id: s for s in scenarios}

    members: dict[str, set[str]] = {}
    for split in _SPLITS:
        value = plan.get(split)
        if not isinstance(value, list) or any(not isinstance(i, str) for i in value):
            raise ValueError(f"plan[{split!r}] must be a list of scenario ids")
        if len(value) != len(set(value)):
            raise ValueError(f"plan[{split!r}] contains duplicate scenario ids")
        members[split] = set(value)

    listed: list[str] = []
    for split in _SPLITS:
        listed.extend(plan[split])
    if len(listed) != len(set(listed)):
        raise ValueError("split plan contains duplicate scenario ids")
    if set(listed) != ids:
        missing = sorted(ids - set(listed))
        extra = sorted(set(listed) - ids)
        raise ValueError(
            "split plan must partition all scenarios exactly once "
            f"(missing={missing}, extra={extra})"
        )

    views = plan.get("views")
    if not isinstance(views, Mapping) or set(views) != {
        "ood_probe",
        "non_ood_holdout",
    }:
        raise ValueError(
            "plan['views'] must contain exactly ood_probe and non_ood_holdout"
        )
    view_members: dict[str, set[str]] = {}
    for view in ("ood_probe", "non_ood_holdout"):
        value = views[view]
        if not isinstance(value, list) or any(
            not isinstance(scenario_id, str) for scenario_id in value
        ):
            raise ValueError(f"plan['views'][{view!r}] must be a list of ids")
        if len(value) != len(set(value)):
            raise ValueError(f"plan['views'][{view!r}] contains duplicate ids")
        unknown_view_ids = sorted(set(value) - ids)
        if unknown_view_ids:
            raise ValueError(
                f"plan['views'][{view!r}] contains unknown ids: "
                f"{unknown_view_ids}"
            )
        view_members[view] = set(value)
    if not view_members["ood_probe"] <= members["holdout"]:
        raise ValueError("views.ood_probe must be a subset of holdout")
    if view_members["non_ood_holdout"] != (
        members["holdout"] - view_members["ood_probe"]
    ):
        raise ValueError(
            "views.non_ood_holdout must equal holdout minus views.ood_probe"
        )

    production_split = len(scenarios) >= _QUOTA_GATE_MIN_TASKS
    quota_policy = plan.get("quota_policy", "strict")
    if quota_policy not in ("strict", "degraded"):
        raise ValueError("quota_policy must be 'strict' or 'degraded'")
    if require_strict_quota and quota_policy != "strict":
        raise ValueError("final release split plan quota_policy must be 'strict'")
    recorded_target_size = plan.get("target_size")
    if recorded_target_size is None:
        if require_target_size:
            raise ValueError("plan target_size is required")
    elif (
        not isinstance(recorded_target_size, int)
        or isinstance(recorded_target_size, bool)
        or recorded_target_size <= 0
    ):
        raise ValueError("plan target_size must be a positive integer")
    elif recorded_target_size != len(scenarios):
        raise ValueError(
            f"plan target_size {recorded_target_size!r} does not match catalog "
            f"size {len(scenarios)}"
        )
    recorded_ratio = plan.get("ratio")
    ratio = (
        _normalize_split_ratio(recorded_ratio)
        if recorded_ratio is not None
        else None
    )
    strict_quota_gate = production_split and quota_policy == "strict"
    holdout_family_set = {
        scenario.family
        for scenario in scenarios
        if scenario.scenario_id in members["holdout"]
    }

    _validate_group_independence(members, scenario_by_id, _SPLITS)
    for component in _atomic_components(scenarios):
        component_splits = {
            split
            for split in _SPLITS
            if set(component["scenario_ids"]) & members[split]
        }
        if len(component_splits) > 1:
            raise ValueError(
                "atomic component crosses splits: "
                f"{component['scenario_ids']!r} at {sorted(component_splits)}"
            )
    if not members["validation"]:
        raise ValueError("validation split must be non-empty")

    if production_split:
        targets = _target_sizes(len(scenarios), ratio=ratio)
        actual_sizes = {split: len(members[split]) for split in _SPLITS}
        if actual_sizes != targets:
            raise ValueError(
                f"split sizes {actual_sizes} do not match targets {targets}"
            )
        ood_target = _ood_target_size(targets["holdout"])
        if strict_quota_gate and not view_members["ood_probe"]:
            raise ValueError("views.ood_probe must be non-empty for production")
        if (
            strict_quota_gate
            and len(view_members["ood_probe"]) != ood_target
        ):
            raise ValueError(
                "views.ood_probe size differs from target: "
                f"{len(view_members['ood_probe'])} != {ood_target}"
            )

    expected = _expected_coverage(
        scenarios,
        {
            "search_train": members["search_train"],
            "validation": members["validation"],
            "holdout": members["holdout"],
        },
    )
    if plan.get("ambiguity_coverage") != expected:
        raise ValueError(
            f"ambiguity_coverage must be {expected!r} for this partition; "
            "ambiguous tasks must be covered by validation, holdout, or both"
        )

    split_scenarios = {
        split: [
            scenario_by_id[scenario_id]
            for scenario_id in sorted(members[split])
        ]
        for split in _MAIN_SPLITS
    }
    quota_audit = _audit_main_partitions(
        split_scenarios,
        targets={split: len(members[split]) for split in _MAIN_SPLITS},
        strict=strict_quota_gate,
        root_coverage_policy=coverage_policy,
    )
    if quota_audit["status"] == "failed":
        raise ValueError(
            "split quota audit failed: "
            + "; ".join(quota_audit.get("failures", ()))
        )
    if quota_policy == "degraded":
        quota_audit = _mark_degraded_quota(
            quota_audit,
            reason=(
                "caller selected relaxed quota search for an intermediate plan"
                if production_split
                else (
                    "catalog is below the 30-task production quota minimum; "
                    "using deterministic fixture split"
                )
            ),
        )
    if require_strict_quota:
        _validate_final_release_quota(quota_audit)
    recorded_quota = plan.get("quota_audit")
    if recorded_quota is None:
        raise ValueError("quota_audit is required")
    if recorded_quota != quota_audit:
        raise ValueError(
            "quota_audit does not match the family/difficulty/ambiguity/root "
            "distribution of the current split plan"
        )

    recorded_ood = plan.get("ood_coverage")
    if not isinstance(recorded_ood, Mapping):
        raise ValueError("ood_coverage is required")
    target_size = (
        _ood_target_size(_target_sizes(len(scenarios), ratio=ratio)["holdout"])
        if production_split
        else None
    )
    actual_ood = _ood_coverage(
        scenarios,
        view_members["ood_probe"],
        target_size=target_size,
        baseline_ids=members["search_train"] | members["validation"],
    )
    if dict(recorded_ood) != actual_ood:
        raise ValueError("ood_coverage does not match ood_probe")

    holdout_families = plan.get("holdout_families")
    if not isinstance(holdout_families, list) or any(
        not isinstance(name, str) for name in holdout_families
    ):
        raise ValueError("holdout_families must be a list of strings")
    expected_holdout_families = (
        set(actual_ood["families"]) if production_split else holdout_family_set
    )
    if set(holdout_families) != expected_holdout_families:
        raise ValueError(
            "holdout_families must identify the families represented by "
            + ("ood_probe" if production_split else "holdout")
        )

    if production_split:
        _reject_whole_family_holdout(scenarios, members["holdout"])

    if not production_split:
        canonical_train, canonical_validation = _canonical_assignment(
            scenarios, holdout_family_set
        )
        if members["search_train"] != canonical_train:
            raise ValueError(
                "small fixture search_train must follow deterministic "
                "base_scene_group alternation"
            )
        if members["validation"] != canonical_validation:
            raise ValueError(
                "small fixture validation must follow deterministic "
                "base_scene_group alternation"
            )

    independence = plan.get("holdout_independence")
    if independence is not None:
        groups = independence.get("groups")
        if not isinstance(groups, Mapping) or set(groups) != set(holdout_families):
            raise ValueError(
                "holdout_independence.groups must cover exactly the OOD families"
            )
        for family, record in groups.items():
            claims = record.get("unseen_claims") if isinstance(record, Mapping) else None
            dims = claims.get("dimensions") if isinstance(claims, Mapping) else None
            if not isinstance(dims, list):
                raise ValueError(
                    f"OOD family {family!r} must record unseen dimension claims"
                )
        if strict_quota_gate and not any(
            record["unseen_claims"]["dimensions"]
            for record in groups.values()
        ):
            raise ValueError(
                "OOD probe must declare at least one unseen dimension versus "
                "the main pool"
            )


def _holdout_independence(
    scenarios: Sequence[FaultScenario],
    holdout_family_set: set[str],
    main_ids: set[str],
    *,
    ood_ids: set[str],
    split_members: Mapping[str, set[str]],
) -> dict[str, Any]:
    """Protected split-manifest obligations (design §2.8/§7.1, audit I2).

    Records full group keys and per-dimension unseen claims for each holdout
    family, and honestly records semantic near-duplicate review as a reasoned
    gap rather than implying it was performed.
    """
    main = [s for s in scenarios if s.scenario_id in main_ids]
    main_families = {s.family for s in main}
    main_codes = {
        c
        for s in main
        for c in s.symptom.get('entry_codes', ())
    }
    main_roots = {
        r
        for s in main
        for r in s.root_cause.types
    }
    groups: dict[str, Any] = {}
    for family in sorted(holdout_family_set):
        members = [
            s
            for s in scenarios
            if s.family == family and s.scenario_id in ood_ids
        ]
        codes = sorted({c for s in members for c in s.symptom.get("entry_codes", ())})
        roots = sorted({r for s in members for r in s.root_cause.types})
        unseen_dims: list[str] = []
        if family not in main_families:
            unseen_dims.append("family")
        unseen_codes = [c for c in codes if c not in main_codes]
        if unseen_codes:
            unseen_dims.append("entry_code")
        unseen_roots = [root for root in roots if root not in main_roots]
        if unseen_roots:
            unseen_dims.append("root_cause_type")
        groups[family] = {
            "group_keys": {
                "family": family,
                "entry_codes": codes,
                "base_scene_groups": sorted({_scene_group(s) for s in members}),
                "root_cause_types": roots,
                "multi_root": any(len(s.root_cause.types) > 1 for s in members),
            },
            "unseen_claims": {
                "dimensions": unseen_dims,
                "unseen_entry_codes": unseen_codes,
                "unseen_root_cause_types": unseen_roots,
            },
        }
    return {
        "groups": groups,
        "near_duplicate_review": _near_duplicate_review(
            scenarios,
            split_members,
        ),
    }


def _semantic_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().casefold())


def _semantic_gold_evidence_signature(scenario: FaultScenario) -> tuple:
    """Stable cross-split diagnosis identity independent of labels and prose."""
    processed = tuple(
        sorted(
            (
                _semantic_text(clue.id),
                _semantic_text(clue.kind),
                _semantic_text(clue.target),
                _semantic_text(clue.expected),
            )
            for clue in scenario.removal.retained_clues
        )
    )
    return (
        _semantic_text(scenario.family),
        tuple(
            sorted(
                _semantic_text(code)
                for code in scenario.symptom.get("entry_codes", ())
            )
        ),
        "insufficient_evidence" if scenario.ambiguous else "concluded",
        tuple(sorted(_semantic_text(value) for value in scenario.root_cause.types)),
        tuple(
            sorted(_semantic_text(value) for value in scenario.root_cause.targets)
        ),
        tuple(
            sorted(_semantic_text(value) for value in scenario.root_cause.domains)
        ),
        tuple(
            sorted(_semantic_text(value) for value in scenario.root_cause.locations)
        ),
        tuple(
            sorted(_semantic_text(value) for value in scenario.competing_causes)
        ),
        tuple(
            sorted(
                _semantic_text(value)
                for value in scenario.requested_observations
            )
        ),
        processed,
        tuple(
            sorted(
                _semantic_text(value)
                for value in scenario.removal.absence_signals
            )
        ),
    )


def _near_duplicate_review(
    scenarios: Sequence[FaultScenario],
    split_members: Mapping[str, set[str]],
) -> dict[str, Any]:
    """Review structured gold/evidence identities across split boundaries."""
    normalized = {
        split: {str(task_id) for task_id in split_members.get(split, set())}
        for split in _SPLITS
    }
    split_by_id: dict[str, str] = {}
    for split, ids in normalized.items():
        overlap = split_by_id.keys() & ids
        if overlap:
            raise ValueError(
                f"split assignment duplicates task ids across splits: {sorted(overlap)[:5]}"
            )
        for task_id in ids:
            split_by_id[task_id] = split

    grouped: dict[tuple, list[tuple[str, str]]] = {}
    for scenario in scenarios:
        split = split_by_id.get(scenario.scenario_id)
        if split is None:
            raise ValueError(
                f"scenario {scenario.scenario_id!r} is not assigned to a split"
            )
        signature = _semantic_gold_evidence_signature(scenario)
        grouped.setdefault(signature, []).append((split, scenario.scenario_id))

    matches: list[dict[str, Any]] = []
    for members in grouped.values():
        splits = sorted({split for split, _task_id in members})
        if len(splits) <= 1:
            continue
        matches.append(
            {
                "splits": splits,
                "scenario_ids": sorted(task_id for _split, task_id in members),
            }
        )
    matches.sort(key=lambda item: (item["splits"], item["scenario_ids"]))
    checked_pairs = (
        len(normalized["search_train"]) * len(normalized["validation"])
        + len(normalized["search_train"]) * len(normalized["holdout"])
        + len(normalized["validation"]) * len(normalized["holdout"])
    )
    return {
        "status": "passed" if not matches else "failed",
        "algorithm": _NEAR_DUPLICATE_ALGORITHM,
        "version": _NEAR_DUPLICATE_VERSION,
        "threshold": _NEAR_DUPLICATE_THRESHOLD,
        "scope": "cross_split",
        "checked_pairs": checked_pairs,
        "cross_split_matches": matches,
        "reason": (
            "structured gold/evidence signatures are disjoint across "
            "search_train, validation, and holdout"
            if not matches
            else "structured gold/evidence signatures collide across splits"
        ),
    }


def _validate_unique_scenarios(scenarios: Sequence[FaultScenario]) -> None:
    ids = [scenario.scenario_id for scenario in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("scenario set contains duplicate scenario_id values")


def _validate_group_independence(
    members: Mapping[str, set[str]],
    scenario_by_id: Mapping[str, FaultScenario],
    splits: Sequence[str],
) -> None:
    digest_splits: dict[str, set[str]] = {}
    for split in splits:
        for scenario_id in members[split]:
            digest = canonical_content_digest(scenario_by_id[scenario_id])
            digest_splits.setdefault(digest, set()).add(split)
    for digest, digest_members in sorted(digest_splits.items()):
        if len(digest_members) > 1:
            scenario_ids = sorted(
                scenario_id
                for split in digest_members
                for scenario_id in members[split]
                if canonical_content_digest(scenario_by_id[scenario_id]) == digest
            )
            raise ValueError(
                "canonical content duplicate crosses splits: "
                f"{sorted(digest_members)} at {scenario_ids!r}"
            )

    group_splits: dict[str, set[str]] = {}
    for split in splits:
        for scenario_id in members[split]:
            group = _scene_group(scenario_by_id[scenario_id])
            group_splits.setdefault(group, set()).add(split)
    for group, group_members in sorted(group_splits.items()):
        if len(group_members) > 1:
            raise ValueError(
                f"base_scene_group {group!r} crosses splits: "
                f"{sorted(group_members)}"
            )


def _atomic_components(
    scenarios: Sequence[FaultScenario],
) -> list[dict[str, Any]]:
    """Group scenarios by their author-declared indivisible scene lineage."""
    parent = {scenario.scenario_id: scenario.scenario_id for scenario in scenarios}

    def find(scenario_id: str) -> str:
        root = scenario_id
        while parent[root] != root:
            root = parent[root]
        while parent[scenario_id] != scenario_id:
            next_id = parent[scenario_id]
            parent[scenario_id] = root
            scenario_id = next_id
        return root

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    by_group: dict[str, list[str]] = {}
    for scenario in scenarios:
        by_group.setdefault(_scene_group(scenario), []).append(scenario.scenario_id)
    for scenario_ids in by_group.values():
        first = scenario_ids[0]
        for scenario_id in scenario_ids[1:]:
            union(first, scenario_id)

    scenario_by_id = {scenario.scenario_id: scenario for scenario in scenarios}
    grouped: dict[str, list[FaultScenario]] = {}
    for scenario in scenarios:
        grouped.setdefault(find(scenario.scenario_id), []).append(scenario)

    components: list[dict[str, Any]] = []
    for members in grouped.values():
        members.sort(key=lambda scenario: scenario.scenario_id)
        ids = [scenario.scenario_id for scenario in members]
        components.append(
            {
                "scenario_ids": ids,
                "scenarios": members,
                "size": len(members),
                "family_counts": dict(Counter(s.family for s in members)),
                "difficulty_counts": dict(Counter(s.difficulty for s in members)),
                "ambiguous_count": sum(s.ambiguous for s in members),
                "root_cause_types": sorted(
                    {root for s in members for root in s.root_cause.types}
                ),
                "entry_codes": sorted(
                    {
                        code
                        for s in members
                        for code in s.symptom.get("entry_codes", ())
                    }
                ),
            }
        )
    components.sort(key=lambda component: component["scenario_ids"][0])
    return components


def _normalize_split_ratio(
    ratio: Mapping[str, float],
) -> dict[str, float]:
    if not isinstance(ratio, Mapping):
        raise ValueError("ratio must be a mapping of split weights")
    if set(ratio) != set(_SPLITS):
        raise ValueError(f"ratio must cover exactly {_SPLITS}")
    weights: dict[str, float] = {}
    for split in _SPLITS:
        value = ratio[split]
        if isinstance(value, bool):
            raise ValueError(
                f"ratio weight for {split!r} must be a finite positive number"
            )
        try:
            weight = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"ratio weight for {split!r} must be a finite positive number"
            ) from error
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(
                f"ratio weight for {split!r} must be a finite positive number"
            )
        weights[split] = weight
    total = sum(weights.values())
    return {split: weights[split] / total for split in _SPLITS}


def _target_sizes(
    task_count: int,
    *,
    ratio: Mapping[str, float] | None = None,
) -> dict[str, int]:
    if task_count < 4:
        raise ValueError(
            "at least four scenarios are required to form train, validation, "
            "and holdout"
        )
    if ratio is None:
        validation = max(1, int(math.ceil(task_count * 0.2)))
        holdout = max(2, int(math.ceil(task_count * 0.2)))
        search_train = task_count - validation - holdout
        if search_train < 1:
            holdout = max(2, task_count - validation - 1)
            search_train = task_count - validation - holdout
    else:
        weights = _normalize_split_ratio(ratio)
        raw = {split: task_count * weights[split] for split in _SPLITS}
        sizes = {split: int(math.floor(raw[split])) for split in _SPLITS}
        remaining = task_count - sum(sizes.values())
        destination_order = sorted(
            _SPLITS,
            key=lambda split: (
                -(raw[split] - sizes[split]),
                _SPLITS.index(split),
            ),
        )
        for split in destination_order[:remaining]:
            sizes[split] += 1
        search_train = sizes["search_train"]
        validation = sizes["validation"]
        holdout = sizes["holdout"]
    if search_train < 1:
        raise ValueError("scenario count is too small for the 6:2:2 split")
    if validation < 1 or holdout < 2:
        raise ValueError(
            "ratio leaves validation or holdout too small for the 6:2:2 split"
        )
    return {
        "search_train": search_train,
        "validation": validation,
        "holdout": holdout,
    }


def _ood_target_size(holdout_size: int) -> int:
    """Return the report-only OOD view size for a complete holdout."""
    return max(1, round(holdout_size * 0.2))


def _component_signature(component: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(component["scenario_ids"])


def _select_ood_components(
    components: Sequence[Mapping[str, Any]],
    *,
    candidate_families: set[str],
    target_size: int,
    baseline_scenarios: Sequence[FaultScenario],
    allow_whole_family: bool = False,
) -> list[Mapping[str, Any]]:
    candidates = [
        component
        for component in components
        if set(component["family_counts"]) & candidate_families
    ]
    if not candidates:
        if allow_whole_family:
            return []
        raise ValueError("no atomic component belongs to the OOD candidate families")

    all_scenarios = [
        *baseline_scenarios,
        *(
            scenario
            for component in components
            for scenario in component["scenarios"]
        ),
    ]
    family_ids: dict[str, set[str]] = {}
    for scenario in all_scenarios:
        family_ids.setdefault(scenario.family, set()).add(scenario.scenario_id)
    family_totals: Counter[str] = Counter()
    domain_totals: Counter[str] = Counter()
    for scenario in all_scenarios:
        family_totals[scenario.family] += 1
        domain_totals.update(scenario.root_cause.domains)
    total_scenarios = sum(family_totals.values())

    choices: list[tuple[tuple[float, ...], list[Mapping[str, Any]]]] = []
    max_parts = min(max(4, target_size), len(candidates))
    for part_count in range(1, max_parts + 1):
        for combo in combinations(candidates, part_count):
            ood_ids = {
                scenario_id
                for component in combo
                for scenario_id in component["scenario_ids"]
            }
            if not allow_whole_family and any(
                ids <= ood_ids
                for family in {
                    scenario.family
                    for component in combo
                    for scenario in component["scenarios"]
                }
                for ids in (family_ids[family],)
            ):
                continue

            main_scenarios = list(baseline_scenarios)
            ood_scenarios = [
                scenario
                for component in combo
                for scenario in component["scenarios"]
            ]
            ood_family_counts = Counter(
                scenario.family for scenario in ood_scenarios
            )
            ood_domain_counts = Counter(
                domain
                for scenario in ood_scenarios
                for domain in scenario.root_cause.domains
            )
            family_overruns = [
                max(
                    0.0,
                    ood_family_counts[family]
                    - (
                        target_size * family_total / total_scenarios
                        + 2.0
                    ),
                )
                for family, family_total in family_totals.items()
            ]
            domain_overruns = [
                max(
                    0.0,
                    ood_domain_counts[domain]
                    - (
                        target_size * domain_total / total_scenarios
                        + 2.0
                    ),
                )
                for domain, domain_total in domain_totals.items()
            ]
            unseen_families = {
                scenario.family for scenario in ood_scenarios
            } - {scenario.family for scenario in main_scenarios}
            unseen_roots = {
                root for scenario in ood_scenarios for root in scenario.root_cause.types
            } - {
                root for scenario in main_scenarios for root in scenario.root_cause.types
            }
            unseen_codes = {
                code
                for scenario in ood_scenarios
                for code in scenario.symptom.get("entry_codes", ())
            } - {
                code
                for scenario in main_scenarios
                for code in scenario.symptom.get("entry_codes", ())
            }
            total = len(ood_ids)
            exact = total == target_size
            score = (
                1.0 if exact else 0.0,
                -float(sum(value > 0 for value in family_overruns)),
                -float(sum(family_overruns)),
                -float(sum(value > 0 for value in domain_overruns)),
                -float(sum(domain_overruns)),
                float(len(unseen_families)),
                float(len(unseen_roots)),
                float(len(unseen_codes)),
                -float(abs(total - target_size)),
                -float(len(combo)),
            )
            choices.append((score, list(combo)))

    if not choices:
        if allow_whole_family:
            return []
        raise ValueError(
            "cannot select an OOD probe without moving an entire fault family "
            "into holdout"
        )
    choices.sort(key=lambda item: (item[0], tuple(map(_component_signature, item[1]))))
    _, best = choices[-1]
    return best


def _apply_component(
    assignments: Mapping[str, list[Mapping[str, Any]]],
    split: str,
    component: Mapping[str, Any],
) -> None:
    assignments[split].append(component)


def _remove_component(
    assignments: Mapping[str, list[Mapping[str, Any]]],
    split: str,
    component: Mapping[str, Any],
) -> None:
    assignments[split].pop()


def _assignment_scenarios(
    assignments: Mapping[str, Sequence[Mapping[str, Any]]],
    split: str,
) -> list[FaultScenario]:
    return [
        scenario
        for component in assignments[split]
        for scenario in component["scenarios"]
    ]


def _assignment_score(
    assignments: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    targets: Mapping[str, int],
    all_scenarios: Sequence[FaultScenario],
) -> float:
    family_totals = Counter(s.family for s in all_scenarios)
    difficulty_totals = Counter(s.difficulty for s in all_scenarios)
    ambiguity_total = sum(s.ambiguous for s in all_scenarios)
    domain_totals = Counter(
        domain
        for scenario in all_scenarios
        for domain in scenario.root_cause.domains
    )
    total = len(all_scenarios)
    if total == 0:
        return 0.0
    family_sets: list[set[str]] = []
    domain_sets: list[set[str]] = []
    score = 0.0

    for split in _MAIN_SPLITS:
        scenarios = _assignment_scenarios(assignments, split)
        family_counts = Counter(s.family for s in scenarios)
        difficulty_counts = Counter(s.difficulty for s in scenarios)
        domain_counts = Counter(
            domain
            for scenario in scenarios
            for domain in scenario.root_cause.domains
        )
        family_sets.append(set(family_counts))
        domain_sets.append(
            {
                domain
                for scenario in scenarios
                for domain in scenario.root_cause.domains
            }
        )
        split_size = targets.get(split, len(scenarios))

        for family, family_total in family_totals.items():
            expected = split_size * family_total / total
            deviation = family_counts.get(family, 0) - expected
            score += 10.0 * deviation ** 2
            if abs(deviation) > 2.0:
                score += 20.0 * (abs(deviation) - 2.0) ** 2
        for level, level_total in difficulty_totals.items():
            expected = split_size * level_total / total
            deviation = difficulty_counts.get(level, 0) - expected
            score += 3.0 * deviation ** 2
        for domain, domain_total in domain_totals.items():
            expected = split_size * domain_total / total
            deviation = domain_counts.get(domain, 0) - expected
            score += 5.0 * deviation ** 2
            if abs(deviation) > 2.0:
                score += 10.0 * (abs(deviation) - 2.0) ** 2

        ambiguous = sum(s.ambiguous for s in scenarios)
        if ambiguity_total:
            expected = split_size * ambiguity_total / total
            score += 20.0 * (ambiguous - expected) ** 2 / max(expected, 1.0)
            if ambiguous == 0:
                score += 100.0

    for family, family_total in family_totals.items():
        coverage = sum(family in family_set for family_set in family_sets)
        target_coverage = min(3, family_total)
        if family_total >= 12:
            weight = 20.0
        elif family_total >= 6:
            weight = 5.0
        elif family_total >= 3:
            weight = 2.0
        else:
            weight = 1.0
        score += weight * (target_coverage - coverage) ** 2
    for domain, domain_total in domain_totals.items():
        if domain_total < 3:
            continue
        coverage = sum(domain in domain_set for domain_set in domain_sets)
        score += 2.0 * (min(3, domain_total) - coverage) ** 2
    return score


def _search_main_assignment(
    components: Sequence[Mapping[str, Any]],
    targets: Mapping[str, int],
    *,
    scenarios: Sequence[FaultScenario],
    root_coverage_policy: RootCoveragePolicy,
    ood_candidate_families: set[str] | None = None,
    ood_target_size: int | None = None,
    require_ood_subset: bool = True,
    require_ambiguity_coverage: bool = False,
) -> tuple[dict[str, list[Mapping[str, Any]]], dict[str, Any]]:
    """Find a deterministic balanced assignment without exponential backtracking.

    Atomic components are placed largest-first. For each placement we score the
    incremental change against the final per-split family, difficulty, domain,
    and ambiguity targets, then keep the best complete assignment across a
    bounded set of deterministic seeds.
    """
    best_score = math.inf
    best_assignments: dict[str, list[Mapping[str, Any]]] | None = None
    family_totals = Counter(scenario.family for scenario in scenarios)
    difficulty_totals = Counter(scenario.difficulty for scenario in scenarios)
    domain_totals = Counter(
        domain
        for scenario in scenarios
        for domain in scenario.root_cause.domains
    )
    ambiguity_total = sum(scenario.ambiguous for scenario in scenarios)
    total = len(scenarios)
    if total == 0:
        return {split: [] for split in _MAIN_SPLITS}, _audit_main_partitions(
            {split: [] for split in _MAIN_SPLITS},
            targets=targets,
            strict=True,
            root_coverage_policy=root_coverage_policy,
        )

    split_sizes = {split: int(targets[split]) for split in _MAIN_SPLITS}
    expected = {
        split: {
            "family": {
                key: split_sizes[split] * value / total
                for key, value in family_totals.items()
            },
            "difficulty": {
                key: split_sizes[split] * value / total
                for key, value in difficulty_totals.items()
            },
            "domain": {
                key: split_sizes[split] * value / total
                for key, value in domain_totals.items()
            },
            "ambiguity": split_sizes[split] * ambiguity_total / total,
        }
        for split in _MAIN_SPLITS
    }

    prepared: list[
        tuple[Mapping[str, Any], dict[str, Any]]
    ] = []
    for component in components:
        prepared.append(
            (
                component,
                {
                    "family": Counter(component["family_counts"]),
                    "difficulty": Counter(component["difficulty_counts"]),
                    "domain": Counter(
                        domain
                        for scenario in component["scenarios"]
                        for domain in scenario.root_cause.domains
                    ),
                    "ambiguous": int(component["ambiguous_count"]),
                },
            )
        )

    def weighted_deviation(deviation: float, weight: float) -> float:
        cost = weight * deviation * deviation
        if abs(deviation) > 2.0:
            cost += weight * 20.0 * (abs(deviation) - 2.0) ** 2
        return cost

    def empty_state() -> dict[str, dict[str, Any]]:
        return {
            split: {
                "family": Counter(),
                "difficulty": Counter(),
                "domain": Counter(),
                "ambiguous": 0,
            }
            for split in _MAIN_SPLITS
        }

    def placement_delta(
        state: Mapping[str, Mapping[str, Any]],
        split: str,
        component_counts: Mapping[str, Any],
    ) -> float:
        split_state = state[split]
        split_expected = expected[split]
        delta = 0.0
        for key, weight in (
            ("family", 100.0),
            ("difficulty", 10.0),
            ("domain", 20.0),
        ):
            current_counts = split_state[key]
            for name, added in component_counts[key].items():
                before = float(current_counts.get(name, 0))
                after = before + float(added)
                target = float(split_expected[key].get(name, 0.0))
                delta += weighted_deviation(after - target, weight)
                delta -= weighted_deviation(before - target, weight)
        before_ambiguous = float(split_state["ambiguous"])
        after_ambiguous = before_ambiguous + float(component_counts["ambiguous"])
        target_ambiguous = float(split_expected["ambiguity"])
        delta += 500.0 * (
            (after_ambiguous - target_ambiguous) ** 2
            - (before_ambiguous - target_ambiguous) ** 2
        )
        return delta

    def apply_placement(
        state: dict[str, dict[str, Any]],
        split: str,
        component_counts: Mapping[str, Any],
    ) -> None:
        split_state = state[split]
        split_state["family"].update(component_counts["family"])
        split_state["difficulty"].update(component_counts["difficulty"])
        split_state["domain"].update(component_counts["domain"])
        split_state["ambiguous"] += int(component_counts["ambiguous"])

    for seed in range(_QUOTA_SEARCH_SEEDS):
        rng = random.Random(seed)
        ordered: list[
            tuple[Mapping[str, Any], dict[str, Any]]
        ] = []
        for size in sorted(
            {int(component["size"]) for component, _ in prepared},
            reverse=True,
        ):
            bucket = [
                item
                for item in prepared
                if int(item[0]["size"]) == size
            ]
            rng.shuffle(bucket)
            ordered.extend(bucket)

        assignments: dict[str, list[Mapping[str, Any]]] = {
            split: []
            for split in _MAIN_SPLITS
        }
        remaining = dict(targets)
        state = empty_state()
        feasible = True
        for component, component_counts in ordered:
            size = int(component["size"])
            options: list[tuple[float, str]] = []
            for split in _MAIN_SPLITS:
                if remaining[split] < size:
                    continue
                score = placement_delta(
                    state,
                    split,
                    component_counts,
                )
                options.append((score + rng.random() * 50.0, split))
            if not options:
                feasible = False
                break
            options.sort()
            _, split = options[0]
            _apply_component(assignments, split, component)
            apply_placement(state, split, component_counts)
            remaining[split] -= size
        if not feasible or any(remaining.values()):
            continue
        if not _main_assignment_satisfies_quota(
            assignments,
            targets=targets,
            scenarios=scenarios,
            ood_candidate_families=ood_candidate_families,
            ood_target_size=ood_target_size,
            require_ood_subset=require_ood_subset,
            require_ambiguity_coverage=require_ambiguity_coverage,
        ):
            continue
        score = _assignment_score(
            assignments,
            targets=targets,
            all_scenarios=scenarios,
        )
        if score < best_score:
            best_score = score
            best_assignments = {
                split: list(items)
                for split, items in assignments.items()
            }

    if best_assignments is None:
        ambiguous_items = sorted(
            (
                component
                for component in components
                if int(component.get("ambiguous_count", 0)) > 0
            ),
            key=lambda component: (
                -int(component["size"]),
                tuple(component["scenario_ids"]),
            ),
        )
        ood_needed = bool(
            require_ood_subset
            and ood_candidate_families
            and ood_target_size is not None
            and ood_target_size > 0
        )
        if len(ambiguous_items) >= len(_MAIN_SPLITS):
            for reverse_ambiguous in (False, True):
                ordered_ambiguous = (
                    list(reversed(ambiguous_items))
                    if reverse_ambiguous
                    else list(ambiguous_items)
                )
                for shift in range(len(_MAIN_SPLITS)):
                    base_assignments: dict[
                        str, list[Mapping[str, Any]]
                    ] = {split: [] for split in _MAIN_SPLITS}
                    base_remaining = dict(targets)
                    used_keys: set[tuple[str, ...]] = set()
                    placed_all = True
                    for index, component in enumerate(
                        ordered_ambiguous[: len(_MAIN_SPLITS)]
                    ):
                        size = int(component["size"])
                        split = _MAIN_SPLITS[
                            (shift + index) % len(_MAIN_SPLITS)
                        ]
                        if base_remaining[split] < size:
                            placed_all = False
                            break
                        base_assignments[split].append(component)
                        base_remaining[split] -= size
                        used_keys.add(tuple(component["scenario_ids"]))
                    if not placed_all:
                        continue

                    ood_choices: list[tuple[Mapping[str, Any], ...]] = [()]
                    if ood_needed:
                        ood_choices = []
                        available = [
                            component
                            for component in components
                            if tuple(component["scenario_ids"]) not in used_keys
                            and set(component["family_counts"])
                            & set(ood_candidate_families or ())
                        ]
                        for part_count in range(
                            1,
                            min(
                                len(available),
                                max(1, int(ood_target_size)),
                            )
                            + 1,
                        ):
                            for combo in combinations(available, part_count):
                                if (
                                    sum(int(item["size"]) for item in combo)
                                    == int(ood_target_size)
                                ):
                                    ood_choices.append(combo)
                                    if len(ood_choices) >= 128:
                                        break
                            if len(ood_choices) >= 128:
                                break
                        if not ood_choices:
                            continue

                    for ood_combo in ood_choices:
                        assignments = {
                            split: list(base_assignments[split])
                            for split in _MAIN_SPLITS
                        }
                        remaining = dict(base_remaining)
                        used = set(used_keys)
                        combo_valid = True
                        for component in ood_combo:
                            key = tuple(component["scenario_ids"])
                            if key in used:
                                continue
                            size = int(component["size"])
                            if remaining["holdout"] < size:
                                combo_valid = False
                                break
                            assignments["holdout"].append(component)
                            remaining["holdout"] -= size
                            used.add(key)
                        if not combo_valid:
                            continue
                        rest = sorted(
                            (
                                component
                                for component in components
                                if tuple(component["scenario_ids"]) not in used
                            ),
                            key=lambda component: (
                                -int(component["size"]),
                                tuple(component["scenario_ids"]),
                            ),
                        )
                        filled = True
                        for component in rest:
                            size = int(component["size"])
                            options = [
                                split
                                for split in _MAIN_SPLITS
                                if remaining[split] >= size
                            ]
                            if not options:
                                filled = False
                                break
                            split = min(
                                options,
                                key=lambda candidate: (
                                    remaining[candidate] - size,
                                    _MAIN_SPLITS.index(candidate),
                                ),
                            )
                            assignments[split].append(component)
                            remaining[split] -= size
                        if (
                            filled
                            and all(value == 0 for value in remaining.values())
                            and _main_assignment_satisfies_quota(
                                assignments,
                                targets=targets,
                                scenarios=scenarios,
                                ood_candidate_families=ood_candidate_families,
                                ood_target_size=ood_target_size,
                                require_ood_subset=require_ood_subset,
                                require_ambiguity_coverage=(
                                    require_ambiguity_coverage
                                ),
                            )
                        ):
                            best_assignments = assignments
                            break
                    if best_assignments is not None:
                        break
                if best_assignments is not None:
                    break

    if best_assignments is None:
        best_assignments = _fallback_assign_components(components, targets)
    best_assignments = _improve_main_assignment(
        best_assignments,
        targets=targets,
        scenarios=scenarios,
        ood_candidate_families=ood_candidate_families,
        ood_target_size=ood_target_size,
        require_ood_subset=require_ood_subset,
        require_ambiguity_coverage=require_ambiguity_coverage,
    )
    audit = _audit_main_partitions(
        _components_to_splits(best_assignments),
        targets=targets,
        strict=True,
        root_coverage_policy=root_coverage_policy,
    )
    return best_assignments, audit


def _improve_main_assignment(
    assignments: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    targets: Mapping[str, int],
    scenarios: Sequence[FaultScenario],
    ood_candidate_families: set[str] | None,
    ood_target_size: int | None,
    require_ood_subset: bool,
    require_ambiguity_coverage: bool = False,
) -> dict[str, list[Mapping[str, Any]]]:
    """Improve a greedy assignment with deterministic same-size atomic swaps."""
    improved = {
        split: list(assignments[split])
        for split in _MAIN_SPLITS
    }
    best_score = _assignment_score(
        improved,
        targets=targets,
        all_scenarios=scenarios,
    )
    split_pairs = tuple(combinations(_MAIN_SPLITS, 2))

    for _ in range(_QUOTA_LOCAL_SEARCH_PASSES):
        best_swap: tuple[str, int, str, int] | None = None
        best_candidate_score = best_score
        for left_split, right_split in split_pairs:
            for left_index, left_component in enumerate(improved[left_split]):
                for right_index, right_component in enumerate(
                    improved[right_split]
                ):
                    if int(left_component["size"]) != int(
                        right_component["size"]
                    ):
                        continue
                    improved[left_split][left_index] = right_component
                    improved[right_split][right_index] = left_component
                    score = _assignment_score(
                        improved,
                        targets=targets,
                        all_scenarios=scenarios,
                    )
                    if score < best_candidate_score and (
                        _main_assignment_satisfies_quota(
                            improved,
                            targets=targets,
                            scenarios=scenarios,
                            ood_candidate_families=ood_candidate_families,
                            ood_target_size=ood_target_size,
                            require_ood_subset=require_ood_subset,
                            require_ambiguity_coverage=(
                                require_ambiguity_coverage
                            ),
                        )
                    ):
                        best_candidate_score = score
                        best_swap = (
                            left_split,
                            left_index,
                            right_split,
                            right_index,
                        )
                    improved[left_split][left_index] = left_component
                    improved[right_split][right_index] = right_component
        if best_swap is not None:
            left_split, left_index, right_split, right_index = best_swap
            improved[left_split][left_index], improved[right_split][right_index] = (
                improved[right_split][right_index],
                improved[left_split][left_index],
            )
            best_score = best_candidate_score
            continue

        best_replacement: dict[str, list[Mapping[str, Any]]] | None = None
        for left_split, right_split in split_pairs:
            for donor_split, recipient_split in (
                (left_split, right_split),
                (right_split, left_split),
            ):
                donor = improved[donor_split]
                recipient = improved[recipient_split]
                for recipient_index, recipient_component in enumerate(recipient):
                    for donor_indices in _replacement_indices(
                        donor,
                        target_size=int(recipient_component["size"]),
                    ):
                        candidate = {
                            split: list(improved[split])
                            for split in _MAIN_SPLITS
                        }
                        incoming = [
                            candidate[donor_split][index]
                            for index in donor_indices
                        ]
                        candidate[recipient_split] = [
                            component
                            for index, component in enumerate(
                                candidate[recipient_split]
                            )
                            if index != recipient_index
                        ]
                        candidate[recipient_split].extend(incoming)
                        candidate[donor_split] = [
                            component
                            for index, component in enumerate(
                                candidate[donor_split]
                            )
                            if index not in donor_indices
                        ]
                        candidate[donor_split].append(recipient_component)
                        score = _assignment_score(
                            candidate,
                            targets=targets,
                            all_scenarios=scenarios,
                        )
                        if score < best_candidate_score and (
                            _main_assignment_satisfies_quota(
                                candidate,
                                targets=targets,
                                scenarios=scenarios,
                                ood_candidate_families=ood_candidate_families,
                                ood_target_size=ood_target_size,
                                require_ood_subset=require_ood_subset,
                                require_ambiguity_coverage=(
                                    require_ambiguity_coverage
                                ),
                            )
                        ):
                            best_candidate_score = score
                            best_replacement = candidate
        if best_replacement is None:
            break
        improved = best_replacement
        best_score = best_candidate_score
    return improved


def _replacement_indices(
    components: Sequence[Mapping[str, Any]],
    *,
    target_size: int,
) -> list[tuple[int, ...]]:
    """Return deterministic small component groups that replace one component."""
    matches: list[tuple[int, ...]] = []
    max_items = min(
        _QUOTA_LOCAL_REPLACEMENT_LIMIT,
        len(components),
    )
    for item_count in range(2, max_items + 1):
        for indices in combinations(range(len(components)), item_count):
            if sum(int(components[index]["size"]) for index in indices) == target_size:
                matches.append(indices)
    return matches


def _main_assignment_satisfies_quota(
    assignments: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    targets: Mapping[str, int],
    scenarios: Sequence[FaultScenario],
    ood_candidate_families: set[str] | None = None,
    ood_target_size: int | None = None,
    require_ood_subset: bool = True,
    require_ambiguity_coverage: bool = False,
) -> bool:
    """Require an exact, complete partition before scoring a candidate."""
    split_scenarios = _components_to_splits(assignments)
    if any(
        len(split_scenarios[split]) != int(targets[split])
        for split in _MAIN_SPLITS
    ):
        return False
    assigned_ids = {
        scenario.scenario_id
        for split in _MAIN_SPLITS
        for scenario in split_scenarios[split]
    }
    if assigned_ids != {scenario.scenario_id for scenario in scenarios}:
        return False
    holdout_ids = {
        scenario.scenario_id
        for scenario in split_scenarios['holdout']
    }
    if _whole_family_names(scenarios, holdout_ids):
        return False
    if require_ambiguity_coverage:
        ambiguity_total = sum(scenario.ambiguous for scenario in scenarios)
        if ambiguity_total >= len(_MAIN_SPLITS) and any(
            not any(scenario.ambiguous for scenario in split_scenarios[split])
            for split in _MAIN_SPLITS
        ):
            return False
    if (
        require_ood_subset
        and ood_candidate_families is not None
        and ood_target_size is not None
    ):
        return _has_non_whole_family_ood_subset(
            assignments["holdout"],
            scenarios=scenarios,
            baseline_scenarios=[
                *split_scenarios["search_train"],
                *split_scenarios["validation"],
            ],
            candidate_families=ood_candidate_families,
            target_size=ood_target_size,
        )
    return True


def _has_non_whole_family_ood_subset(
    holdout_components: Sequence[Mapping[str, Any]],
    *,
    scenarios: Sequence[FaultScenario],
    baseline_scenarios: Sequence[FaultScenario],
    candidate_families: set[str],
    target_size: int,
) -> bool:
    """Return whether holdout contains a novel, exact, non-whole-family subset."""
    candidates = [
        component
        for component in holdout_components
        if set(component["family_counts"]) & candidate_families
    ]
    if not candidates:
        return False

    family_ids: dict[str, set[str]] = {}
    for scenario in scenarios:
        family_ids.setdefault(scenario.family, set()).add(scenario.scenario_id)
    baseline_families = {scenario.family for scenario in baseline_scenarios}
    baseline_roots = {
        root
        for scenario in baseline_scenarios
        for root in scenario.root_cause.types
    }

    max_parts = min(max(4, target_size), len(candidates))
    for part_count in range(1, max_parts + 1):
        for combo in combinations(candidates, part_count):
            total = sum(int(component["size"]) for component in combo)
            if total != target_size:
                continue
            ood_ids = {
                scenario_id
                for component in combo
                for scenario_id in component["scenario_ids"]
            }
            families = {
                scenario.family
                for component in combo
                for scenario in component["scenarios"]
            }
            if any(family_ids[family] <= ood_ids for family in families):
                continue
            unseen_families = families - baseline_families
            unseen_roots = {
                root
                for component in combo
                for scenario in component["scenarios"]
                for root in scenario.root_cause.types
            } - baseline_roots
            if not (unseen_families or unseen_roots):
                continue
            return True
    return False


def _strict_conflict_message(
    quota_audit: Mapping[str, Any],
    *,
    components: Sequence[Mapping[str, Any]],
    targets: Mapping[str, int],
    tolerance: int = 2,
) -> str:
    """Explain a strict quota failure without weakening the gate."""
    failed_dimensions: list[str] = []
    if any(
        item.get("status") == "failed"
        for item in quota_audit.get("family", {}).values()
    ):
        failed_dimensions.append("family")
    if any(
        item.get("status") == "failed"
        for item in quota_audit.get("domain", {}).values()
    ):
        failed_dimensions.append("domain")
    if any(
        item.get("status") == "failed"
        for item in quota_audit.get("difficulty", {}).values()
    ):
        failed_dimensions.append("difficulty")
    if quota_audit.get("ambiguity", {}).get("status") == "failed":
        failed_dimensions.append("ambiguity")
    if (
        quota_audit.get("root_cause", {}).get("status") == "failed"
        or quota_audit.get("confusion_pair", {}).get("status") == "failed"
    ):
        failed_dimensions.append("root_coverage")
    if not failed_dimensions:
        failed_dimensions.append("quota")

    failed_families = sorted(
        family
        for family, item in quota_audit.get("family", {}).items()
        if item.get("status") == "failed"
    )
    blockers: list[str] = []
    for family in failed_families:
        family_components = sorted(
            {
                tuple(component["scenario_ids"])
                for component in components
                if int(component["family_counts"].get(family, 0)) > tolerance
            },
            key=lambda scenario_ids: (-len(scenario_ids), scenario_ids),
        )
        if family_components:
            rendered = "; ".join(
                repr(list(scenario_ids)) for scenario_ids in family_components
            )
            blockers.append(
                f"family {family!r} blocking atomic components: {rendered}"
            )
        else:
            blockers.append(
                f"family {family!r} has no atomic component large enough "
                "to satisfy every main split"
            )

    sections = [
        (
            "strict split conflict: "
            f"targets: search_train={targets['search_train']} "
            f"validation={targets['validation']} "
            f"holdout={targets['holdout']}"
        ),
        f"failed audit dimensions: {', '.join(failed_dimensions)}",
    ]
    sections.extend(blockers)
    failures = list(quota_audit.get("failures", ()))
    if failures:
        sections.append("audit failures: " + "; ".join(failures))
    return "; ".join(sections)


def _fallback_assign_components(
    components: Sequence[Mapping[str, Any]],
    targets: Mapping[str, int],
) -> dict[str, list[Mapping[str, Any]]]:
    assignments: dict[str, list[Mapping[str, Any]]] = {
        split: []
        for split in _MAIN_SPLITS
    }
    loads = {split: 0 for split in _MAIN_SPLITS}
    ordered = sorted(
        components,
        key=lambda component: (-int(component["size"]), _component_signature(component)),
    )
    for component in ordered:
        size = int(component["size"])
        split = min(
            _MAIN_SPLITS,
            key=lambda name: (
                (loads[name] + size) / max(targets[name], 1),
                -targets[name] + loads[name],
                name,
            ),
        )
        _apply_component(assignments, split, component)
        loads[split] += size
    return assignments


def _carry_forward_assignments(
    components: Sequence[Mapping[str, Any]],
    *,
    previous_plan: Mapping[str, Any],
    targets: Mapping[str, int],
) -> dict[str, list[Mapping[str, Any]]]:
    """Keep existing atomic components in place and place only new ones."""
    assignments: dict[str, list[Mapping[str, Any]]] = {
        split: []
        for split in _MAIN_SPLITS
    }
    loads = {split: 0 for split in _MAIN_SPLITS}
    previous_split_by_id = {
        scenario_id: split
        for split in _MAIN_SPLITS
        for scenario_id in previous_plan.get(split, ())
    }
    pending: list[Mapping[str, Any]] = []
    for component in components:
        previous_splits = {
            previous_split_by_id[scenario_id]
            for scenario_id in component["scenario_ids"]
            if scenario_id in previous_split_by_id
        }
        if not previous_splits:
            pending.append(component)
            continue
        if len(previous_splits) > 1:
            raise ValueError(
                "atomic component crossed splits in the previous plan: "
                f"{sorted(component['scenario_ids'])}"
            )
        split = previous_splits.pop()
        _apply_component(assignments, split, component)
        loads[split] += int(component["size"])

    for component in sorted(pending, key=_component_signature):
        size = int(component["size"])
        split = min(
            _MAIN_SPLITS,
            key=lambda name: (
                (loads[name] + size) / max(targets[name], 1),
                loads[name],
                name,
            ),
        )
        _apply_component(assignments, split, component)
        loads[split] += size
    return assignments


def _components_to_splits(
    assignments: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[FaultScenario]]:
    return {
        split: _assignment_scenarios(assignments, split)
        for split in _MAIN_SPLITS
    }


def _ids_for_components(components: Sequence[Mapping[str, Any]]) -> set[str]:
    return {
        scenario_id
        for component in components
        for scenario_id in component["scenario_ids"]
    }


def _ood_coverage(
    scenarios: Sequence[FaultScenario],
    ood_ids: set[str],
    *,
    target_size: int | None = None,
    baseline_ids: set[str],
) -> dict[str, Any]:
    main = [
        scenario
        for scenario in scenarios
        if scenario.scenario_id in baseline_ids
    ]
    ood = [scenario for scenario in scenarios if scenario.scenario_id in ood_ids]
    main_families = {scenario.family for scenario in main}
    main_roots = {
        root
        for scenario in main
        for root in scenario.root_cause.types
    }
    main_codes = {
        code
        for scenario in main
        for code in scenario.symptom.get("entry_codes", ())
    }
    ood_families = {scenario.family for scenario in ood}
    ood_roots = {
        root
        for scenario in ood
        for root in scenario.root_cause.types
    }
    ood_codes = {
        code
        for scenario in ood
        for code in scenario.symptom.get('entry_codes', ())
    }
    unseen_families = sorted(ood_families - main_families)
    unseen_roots = sorted(ood_roots - main_roots)
    unseen_codes = sorted(ood_codes - main_codes)
    coverage_limits: list[dict[str, Any]] = []
    if target_size is not None and len(ood_ids) != target_size:
        coverage_limits.append(
            {
                "dimension": "ood_probe",
                "key": "insufficient_candidate_components",
                "actual_size": len(ood_ids),
                "target_size": target_size,
                "reason": (
                    "holdout does not contain enough eligible atomic components "
                    "to build the target OOD view"
                ),
            }
        )
    elif ood and not (unseen_families or unseen_roots):
        coverage_limits.append(
            {
                "dimension": "ood_probe",
                "key": "no_unseen_dimension",
                "actual_size": len(ood_ids),
                "target_size": target_size,
                "reason": (
                    "the selected OOD view has no unseen family or root-cause "
                    "dimension relative to search_train plus validation"
                ),
            }
        )
    if coverage_limits:
        status = "limited_coverage"
    elif not ood:
        status = "not_applicable"
    else:
        status = "passed"
    size_status = None
    if target_size is not None:
        size_status = "passed" if len(ood_ids) == target_size else "degraded"
    return {
        "status": status,
        "target_size": target_size,
        "actual_size": len(ood_ids),
        "size_status": size_status,
        "families": sorted(ood_families),
        "root_cause_types": sorted(ood_roots),
        "entry_codes": sorted(ood_codes),
        "unseen_families": unseen_families,
        "unseen_root_cause_types": unseen_roots,
        "unseen_entry_codes": unseen_codes,
        "coverage_limits": coverage_limits,
    }


def _reject_whole_family_holdout(
    scenarios: Sequence[FaultScenario], holdout_ids: set[str]
) -> None:
    whole = _whole_family_names(scenarios, holdout_ids)
    if whole:
        raise ValueError(
            f"holdout may not contain an entire fault family: {whole}"
        )


def _whole_family_names(
    scenarios: Sequence[FaultScenario], holdout_ids: set[str]
) -> list[str]:
    by_family: dict[str, set[str]] = {}
    for scenario in scenarios:
        by_family.setdefault(scenario.family, set()).add(scenario.scenario_id)
    return sorted(
        family
        for family, family_ids in by_family.items()
        if family_ids and family_ids <= holdout_ids
    )


def _audit_main_partitions(
    split_scenarios: Mapping[str, Sequence[FaultScenario]],
    *,
    targets: Mapping[str, int],
    strict: bool,
    tolerance: int = 2,
    root_coverage_policy: RootCoveragePolicy | None = None,
) -> dict[str, Any]:
    if set(split_scenarios) != set(_MAIN_SPLITS):
        raise ValueError(f"split_scenarios must cover exactly {_MAIN_SPLITS}")
    all_scenarios = [
        scenario
        for split in _MAIN_SPLITS
        for scenario in split_scenarios[split]
    ]
    total = len(all_scenarios)
    failures: list[str] = []
    degraded: list[dict[str, Any]] = []
    coverage_limits: list[dict[str, Any]] = []
    atomic_components = _atomic_components(all_scenarios)

    def blocking_components(
        matches_scenario: Callable[[FaultScenario], bool],
    ) -> list[list[str]]:
        blockers: list[list[str]] = []
        for component in atomic_components:
            scenarios = component["scenarios"]
            if any(matches_scenario(scenario) for scenario in scenarios):
                blockers.append(list(component["scenario_ids"]))
        return sorted(blockers, key=lambda ids: (-len(ids), ids))

    family_totals = Counter(s.family for s in all_scenarios)
    family_counts = {
        split: Counter(s.family for s in split_scenarios[split])
        for split in _MAIN_SPLITS
    }
    family_audit: dict[str, Any] = {}
    for family, family_total in sorted(family_totals.items()):
        expected = {
            split: targets[split] * family_total / max(total, 1)
            for split in _MAIN_SPLITS
        }
        counts = {
            split: family_counts[split].get(family, 0)
            for split in _MAIN_SPLITS
        }
        out_of_tolerance = any(
            abs(counts[split] - expected[split]) > tolerance
            for split in _MAIN_SPLITS
        )
        absent = any(value == 0 for value in counts.values())
        family_status = "passed"
        if out_of_tolerance or absent:
            family_status = "limited_coverage"
            coverage_limits.append(
                {
                    "dimension": "family",
                    "key": family,
                    "actual": counts,
                    "expected": {
                        split: round(expected[split], 3)
                        for split in _MAIN_SPLITS
                    },
                    "blocking_atomic_components": blocking_components(
                        lambda scenario: scenario.family == family
                    ),
                    "reason": (
                        f"family has {family_total} tasks in the main pool and "
                        "cannot satisfy the balanced quota without breaking an "
                        "author-declared base_scene_group"
                    ),
                }
            )
        family_audit[family] = {
            "counts": counts,
            "actual": counts,
            "expected": {
                split: round(expected[split], 3) for split in _MAIN_SPLITS
            },
            "status": family_status,
        }
        if family_status == "limited_coverage":
            _ = blocking_components(lambda scenario: scenario.family == family)
            family_audit[family]["blocking_atomic_components"] = _

    domain_totals = Counter(
        domain
        for scenario in all_scenarios
        for domain in scenario.root_cause.domains
    )
    domain_counts = {
        split: Counter(
            domain
            for scenario in split_scenarios[split]
            for domain in scenario.root_cause.domains
        )
        for split in _MAIN_SPLITS
    }
    domain_audit: dict[str, Any] = {}
    for domain, domain_total in sorted(domain_totals.items()):
        expected = {
            split: targets[split] * domain_total / max(total, 1)
            for split in _MAIN_SPLITS
        }
        counts = {
            split: domain_counts[split].get(domain, 0)
            for split in _MAIN_SPLITS
        }
        out_of_tolerance = any(
            abs(counts[split] - expected[split]) > tolerance
            for split in _MAIN_SPLITS
        )
        absent = domain_total >= 3 and any(
            count == 0 for count in counts.values()
        )
        status = "limited_coverage" if out_of_tolerance or absent else "passed"
        if status == "limited_coverage":
            coverage_limits.append(
                {
                    "dimension": "domain",
                    "key": domain,
                    "actual": counts,
                    "expected": {
                        split: round(expected[split], 3)
                        for split in _MAIN_SPLITS
                    },
                    "blocking_atomic_components": blocking_components(
                        lambda scenario: domain in scenario.root_cause.domains
                    ),
                    "reason": (
                        "domain cannot satisfy the balanced quota without "
                        "breaking an author-declared base_scene_group"
                    ),
                }
            )
        domain_audit[domain] = {
            "counts": counts,
            "actual": counts,
            "expected": {
                split: round(expected[split], 3) for split in _MAIN_SPLITS
            },
            "status": status,
        }
        if status == "limited_coverage":
            _ = blocking_components(
                lambda scenario: domain in scenario.root_cause.domains
            )
            domain_audit[domain]["blocking_atomic_components"] = _

    difficulty_totals = Counter(s.difficulty for s in all_scenarios)
    difficulty_counts = {
        split: Counter(s.difficulty for s in split_scenarios[split])
        for split in _MAIN_SPLITS
    }
    difficulty_audit: dict[str, Any] = {}
    for level, level_total in sorted(difficulty_totals.items()):
        expected = {
            split: targets[split] * level_total / max(total, 1)
            for split in _MAIN_SPLITS
        }
        counts = {
            split: difficulty_counts[split].get(level, 0)
            for split in _MAIN_SPLITS
        }
        out_of_tolerance = any(
            abs(counts[split] - expected[split]) > tolerance
            for split in _MAIN_SPLITS
        )
        status = "limited_coverage" if out_of_tolerance else "passed"
        if status == "limited_coverage":
            coverage_limits.append(
                {
                    "dimension": "difficulty",
                    "key": level,
                    "actual": counts,
                    "expected": {
                        split: round(expected[split], 3)
                        for split in _MAIN_SPLITS
                    },
                    "blocking_atomic_components": blocking_components(
                        lambda scenario: scenario.difficulty == level
                    ),
                    "reason": (
                        "difficulty cannot satisfy the balanced quota without "
                        "breaking an author-declared base_scene_group"
                    ),
                }
            )
        difficulty_audit[level] = {
            "counts": counts,
            "actual": counts,
            "expected": {
                split: round(expected[split], 3) for split in _MAIN_SPLITS
            },
            "status": status,
        }
        if status == "limited_coverage":
            _ = blocking_components(
                lambda scenario: scenario.difficulty == level
            )
            difficulty_audit[level]["blocking_atomic_components"] = _

    ambiguity_counts = {
        split: sum(s.ambiguous for s in split_scenarios[split])
        for split in _MAIN_SPLITS
    }
    ambiguity_total = sum(ambiguity_counts.values())
    ambiguity_status = "passed"
    if strict and ambiguity_total:
        empty = [split for split, count in ambiguity_counts.items() if count == 0]
        if empty:
            failures.append(
                "ambiguity distribution leaves splits without an ambiguous task: "
                f"{empty}"
            )
            ambiguity_status = "failed"
        elif ambiguity_total < len(_MAIN_SPLITS):
            ambiguity_status = "degraded"
            degraded.append(
                {
                    "dimension": "ambiguity",
                    "key": "insufficient_ambiguous_tasks",
                    "reason": (
                        f"only {ambiguity_total} ambiguous tasks are available "
                        "for three main splits"
                    ),
                }
            )

    policy = root_coverage_policy or RootCoveragePolicy()
    root_counts = {
        split: dict(
            Counter(
                root
                for scenario in split_scenarios[split]
                for root in scenario.root_cause.types
            )
        )
        for split in _MAIN_SPLITS
    }
    all_roots = sorted(
        set(policy.critical_root_causes)
        | {
            root
            for split_counts in root_counts.values()
            for root in split_counts
        }
    )
    root_items: dict[str, Any] = {}
    root_failures: list[str] = []
    critical_roots: dict[str, Any] = {}
    for root in all_roots:
        counts = {
            split: root_counts[split].get(root, 0)
            for split in _MAIN_SPLITS
        }
        total = sum(counts.values())
        is_critical = root in policy.critical_root_causes
        if total == 0:
            root_status = "failed"
            root_failures.append(
                f"critical root {root!r} is absent from the main split pool"
            )
        elif any(count == 0 for count in counts.values()):
            root_status = "limited_coverage"
            coverage_limits.append(
                {
                    "dimension": "root_cause",
                    "key": root,
                    "blocking_atomic_components": blocking_components(
                        lambda scenario: root in scenario.root_cause.types
                    ),
                    "reason": (
                        "root cause is absent from at least one main split; "
                        + (
                            "it is configured as critical"
                            if is_critical
                            else "it remains outside the configured critical policy"
                        )
                    ),
                }
            )
        else:
            root_status = "passed"
        root_items[root] = {
            "counts": counts,
            "total": total,
            "policy": "critical" if is_critical else "observed",
            "status": root_status,
        }
        if is_critical:
            critical_roots[root] = root_items[root]
    failures.extend(root_failures)
    root_status = (
        "failed"
        if root_failures
        else (
            "limited_coverage"
            if any(
                item["status"] == "limited_coverage"
                for item in root_items.values()
            )
            else "passed"
        )
    )

    pair_counts = {
        pair: {split: 0 for split in _MAIN_SPLITS}
        for pair in policy.confusion_pairs
    }
    for split in _MAIN_SPLITS:
        for scenario in split_scenarios[split]:
            for pair in _scenario_confusion_pairs(scenario):
                if pair in pair_counts:
                    pair_counts[pair][split] += 1
    pair_coverage: dict[str, Any] = {}
    missing_pairs: list[str] = []
    limited_pairs: list[str] = []
    pair_failures: list[str] = []
    for pair in policy.confusion_pairs:
        counts = pair_counts[pair]
        total = sum(counts.values())
        key = _pair_key(pair)
        if total == 0:
            status = "failed"
            missing_pairs.append(key)
            message = (
                f"critical confusion pair {key!r} is absent from the main split pool"
            )
            pair_failures.append(message)
            failures.append(message)
        elif any(count == 0 for count in counts.values()):
            status = "limited_coverage"
            limited_pairs.append(key)
            coverage_limits.append(
                {
                    "dimension": "confusion_pair",
                    "key": key,
                    "blocking_atomic_components": blocking_components(
                        lambda scenario: pair
                        in _scenario_confusion_pairs(scenario)
                    ),
                    "reason": (
                        "confusion pair is absent from at least one main split"
                    ),
                }
            )
        else:
            status = "passed"
        pair_coverage[key] = {
            "counts": counts,
            "total": total,
            "status": status,
        }
    pair_status = (
        "failed"
        if missing_pairs
        else ("limited_coverage" if limited_pairs else "passed")
    )
    status = (
        "failed"
        if failures
        else ("degraded" if degraded or coverage_limits else "passed")
    )
    return {
        "status": status,
        "family": family_audit,
        "domain": domain_audit,
        "difficulty": difficulty_audit,
        "ambiguity": {
            "counts": ambiguity_counts,
            "total": ambiguity_total,
            "status": ambiguity_status,
        },
        "root_cause": {
            "counts": root_counts,
            "critical": critical_roots,
            "items": root_items,
            "policy": policy.as_dict(),
            "status": root_status,
            "failures": root_failures,
        },
        "confusion_pair": {
            "coverage": pair_coverage,
            "missing_pairs": missing_pairs,
            "limited_pairs": limited_pairs,
            "status": pair_status,
            "failures": pair_failures,
        },
        "degraded": degraded,
        "coverage_limits": coverage_limits,
        "failures": failures,
    }


def _validate_final_release_quota(quota_audit: Mapping[str, Any]) -> None:
    """Allow only auditable limited-coverage degradation in a final release."""
    status = quota_audit.get("status")
    if status == "passed":
        return
    if status != "degraded":
        raise ValueError(
            "final release split plan quota_audit must be 'passed' or "
            "blocked 'degraded'"
        )
    if quota_audit.get("failures"):
        raise ValueError(
            "final release quota_audit must not contain failures"
        )
    if quota_audit.get("degraded"):
        raise ValueError(
            "final release quota_audit may only contain limited_coverage "
            "degradation"
        )
    coverage_limits = quota_audit.get("coverage_limits")
    if not isinstance(coverage_limits, (list, tuple)) or not coverage_limits:
        raise ValueError(
            "final release degraded quota_audit requires coverage_limits"
        )
    for item in coverage_limits:
        blockers = item.get("blocking_atomic_components")
        if not isinstance(blockers, (list, tuple)) or not blockers:
            raise ValueError(
                "final release limited coverage requires "
                "blocking_atomic_components for every coverage limit"
            )


def _scenario_confusion_pairs(
    scenario: FaultScenario,
) -> set[tuple[str, str]]:
    return {
        tuple(sorted((root, competing)))
        for root in scenario.root_cause.types
        for competing in scenario.competing_causes
        if root != competing
    }


def _pair_key(pair: tuple[str, str]) -> str:
    return "::".join(pair)


def _mark_degraded_quota(
    audit: Mapping[str, Any], *, reason: str
) -> dict[str, Any]:
    marked = dict(audit)
    degraded = [dict(item) for item in marked.get("degraded", ())]
    degraded.append(
        {
            "dimension": "quota_policy",
            "key": "intermediate_catalog",
            "reason": reason,
        }
    )
    marked["degraded"] = degraded
    marked["status"] = "degraded"
    return marked


def validate_append_order(
    previous: Sequence[FaultScenario],
    current: Sequence[FaultScenario],
    *,
    retired_ids: Sequence[str] = (),
) -> None:
    """Enforce append-only evolution of the scenario catalog (design §12.2c).

    Existing scenarios keep their family and base_scene_group; within each
    family new group names must sort after every existing group so canonical
    even/odd alternation leaves existing assignments untouched. Removals are
    only allowed when declared as retired (append-only retirement ledger).
    """
    retired = set(retired_ids)
    prev_by_id = {s.scenario_id: s for s in previous}
    curr_by_id = {s.scenario_id: s for s in current}
    revived = sorted(retired & set(curr_by_id))
    if revived:
        raise ValueError(
            f"retired scenarios must not remain in the current catalog: {revived}"
        )
    removed = sorted(set(prev_by_id) - set(curr_by_id) - retired)
    if removed:
        raise ValueError(
            f"existing scenarios removed without retirement declaration: {removed}"
        )
    for scenario_id, prev in prev_by_id.items():
        curr = curr_by_id.get(scenario_id)
        if curr is None:
            continue
        if curr.family != prev.family:
            raise ValueError(
                f"scenario {scenario_id!r} changed family: {prev.family!r} -> {curr.family!r}"
            )
        if _scene_group(curr) != _scene_group(prev):
            raise ValueError(
                f"scenario {scenario_id!r} changed base_scene_group: "
                f"{_scene_group(prev)!r} -> {_scene_group(curr)!r}"
            )
    prev_groups: dict[str, set[str]] = {}
    curr_groups: dict[str, set[str]] = {}
    for scenario in previous:
        if scenario.scenario_id not in retired:
            prev_groups.setdefault(scenario.family, set()).add(_scene_group(scenario))
    for scenario in current:
        curr_groups.setdefault(scenario.family, set()).add(_scene_group(scenario))
    for family, existing in sorted(prev_groups.items()):
        ordered_existing = sorted(existing)
        ordered_current = sorted(curr_groups.get(family, set()))
        if ordered_current[: len(ordered_existing)] != ordered_existing:
            raise ValueError(
                f"family {family!r} violates append order: new base_scene_group names "
                "must sort after all existing groups so canonical assignment is stable"
            )


def check_assignment_drift(
    previous_plan: Mapping[str, Any],
    current_plan: Mapping[str, Any],
    *,
    retired_ids: Sequence[str] = (),
) -> None:
    """Existing task ids must keep their split across versions (design §12.2c)."""
    retired = set(retired_ids)
    current_ids = {
        scenario_id
        for split in _SPLITS
        for scenario_id in current_plan.get(split, [])
    }
    revived = sorted(retired & current_ids)
    if revived:
        raise ValueError(
            f"retired scenarios must not reappear in the current plan: {revived}"
        )
    drifted: list[str] = []
    for split in _SPLITS:
        prev_ids = set(previous_plan.get(split, [])) - retired
        curr_ids = set(current_plan.get(split, []))
        drifted.extend(sorted(prev_ids - curr_ids))
    if drifted:
        raise ValueError(
            f"cross-version split assignment drift for existing tasks: {sorted(drifted)}"
        )


def validate_target_ratio(
    counts: Mapping[str, int],
    *,
    target_size: int,
    ratio: Mapping[str, float] | None = None,
    tolerance: int = 2,
) -> None:
    """Accept split sizes within ±tolerance of the configured target (§12.4)."""
    if not isinstance(target_size, int) or target_size <= 0:
        raise ValueError("target_size must be a positive integer")
    if not isinstance(tolerance, int) or tolerance < 0:
        raise ValueError("tolerance must be a non-negative integer")
    weights = dict(ratio) if ratio is not None else {
        "search_train": 0.6,
        "validation": 0.2,
        "holdout": 0.2,
    }
    if set(counts) != set(weights) or set(weights) != set(_SPLITS):
        raise ValueError(f"counts/ratio must cover exactly {_SPLITS}")
    validated_weights: dict[str, float] = {}
    for split in _SPLITS:
        try:
            weight = float(weights[split])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"ratio weight for {split!r} must be a finite non-negative number"
            ) from error
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                f"ratio weight for {split!r} must be a finite non-negative number"
            )
        validated_weights[split] = weight
    if not math.isclose(
        sum(validated_weights.values()),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise ValueError("ratio weights must sum to 1")
    weights = validated_weights
    for split in _SPLITS:
        expected = target_size * weights[split]
        actual = counts[split]
        if not isinstance(actual, int) or actual < 0:
            raise ValueError(f"counts[{split!r}] must be a non-negative integer")
        if abs(actual - expected) > tolerance:
            raise ValueError(
                f"split {split!r} size {actual} deviates from target {expected:g} "
                f"by more than ±{tolerance}"
            )


def difficulty_by_split(
    split_scenarios: Mapping[str, Sequence[FaultScenario]],
    *,
    levels: Sequence[str] = DIFFICULTY_LEVELS,
) -> dict[str, dict[str, int]]:
    """Per-split difficulty counts (L1/L2/L3) for balance reporting (§12.1)."""
    if set(split_scenarios) != set(_SPLITS):
        raise ValueError(f"split_scenarios must cover exactly {_SPLITS}")
    result: dict[str, dict[str, int]] = {}
    for split in _SPLITS:
        counts = Counter(s.difficulty for s in split_scenarios[split])
        result[split] = {level: counts.get(level, 0) for level in levels}
    return result


def validate_difficulty_balance(
    split_scenarios: Mapping[str, Sequence[FaultScenario]],
    *,
    tolerance: int = 2,
    levels: Sequence[str] = DIFFICULTY_LEVELS,
) -> None:
    """Each split's difficulty mix must track the overall catalog mix (§12.1).

    The stratification reference is the pooled proportion across all splits. A
    split passes when every level count sits within ±tolerance tasks of its
    expectation (split_size * reference_proportion). The count-based tolerance
    mirrors validate_target_ratio and absorbs small-split quantization. This is
    a convergence gate for validating catalog growth, not a re-split rule:
    existing assignment stays drift-free.
    """
    if set(split_scenarios) != set(_SPLITS):
        raise ValueError(f"split_scenarios must cover exactly {_SPLITS}")
    if not isinstance(tolerance, int) or tolerance < 0:
        raise ValueError("tolerance must be a non-negative integer")
    by_split = difficulty_by_split(split_scenarios, levels=levels)
    pooled: Counter[str] = Counter()
    for split in _SPLITS:
        pooled.update(by_split[split])
    total = sum(pooled.values())
    if total == 0:
        return
    for split in _SPLITS:
        size = sum(by_split[split].values())
        for level in levels:
            expected = size * (pooled[level] / total)
            actual = by_split[split][level]
            if abs(actual - expected) > tolerance:
                raise ValueError(
                    f"split {split!r} difficulty {level} count {actual} deviates "
                    f"from the catalog-mix expectation {expected:.2f} by more "
                    f"than ±{tolerance}"
                )


def _canonical_assignment(
    scenarios: Sequence[FaultScenario], holdout_family_set: set[str]
) -> tuple[set[str], set[str]]:
    holdout_ids = {
        scenario.scenario_id
        for scenario in scenarios
        if scenario.family in holdout_family_set
    }
    by_family: dict[tuple[str, ...], list[Mapping[str, Any]]] = {}
    for component in _atomic_components(scenarios):
        component_ids = set(component["scenario_ids"])
        if component_ids & holdout_ids:
            if not component_ids <= holdout_ids:
                scene_groups = sorted(
                    {
                        _scene_group(scenario)
                        for scenario in scenarios
                        if scenario.scenario_id in component_ids
                    }
                )
                raise ValueError(
                    "atomic component crosses the holdout boundary between "
                    "search_train/validation and holdout; "
                    f"base_scene_groups={scene_groups!r}, "
                    f"scenario_ids={component['scenario_ids']!r}"
                )
            continue
        family_key = tuple(sorted(component["family_counts"]))
        by_family.setdefault(family_key, []).append(component)

    train: set[str] = set()
    validation: set[str] = set()
    for family in sorted(by_family):
        components = sorted(by_family[family], key=_component_signature)
        for index, component in enumerate(components):
            destination = train if index % 2 == 0 else validation
            destination.update(component["scenario_ids"])
    return train, validation


def _scene_group(scenario: FaultScenario) -> str:
    group = scenario.base_scene_group
    if group is None:
        return scenario.scenario_id
    if not isinstance(group, str) or not group.strip():
        raise ValueError(
            f"base_scene_group for {scenario.scenario_id!r} must be a non-empty string"
        )
    return group


def _expected_coverage(
    scenarios: Sequence[FaultScenario],
    members: Mapping[str, set[str]],
) -> str:
    ambiguous = {s.scenario_id for s in scenarios if s.ambiguous}
    if not ambiguous:
        return "none"
    covered = {
        split
        for (split, ids) in members.items()
        if ambiguous & ids
    }
    if covered == {"validation"}:
        return "validation"
    if covered and covered <= {"holdout"}:
        return "holdout"
    if len(covered) > 1:
        return "stratified"
    raise ValueError(
        "ambiguous scenarios must not be confined to search_train; distribute "
        "them across validation/holdout or record an explicit stratified split"
    )
