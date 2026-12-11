"""S0 split-plan construction and validation (design §7.1).

The plan's three ID arrays are exactly what ``envsynth.split.split_tasks``
consumes; extra keys (holdout_families, ambiguity_coverage) are metadata
carried in ``audit/split_plan.json``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from data_designer.pipelines.faultsrc.generator import FaultScenario

SPLIT_PLAN_SCHEMA_VERSION = "faultsrc-split-plan-v1"

_SPLITS = ("search_train", "validation", "holdout")


def build_split_plan(
    scenarios: Sequence[FaultScenario],
    *,
    holdout_families: Sequence[str],
) -> dict[str, Any]:
    """Partition scenarios into search_train/validation/holdout deterministically.

    Holdout takes whole families; the remaining families alternate by sorted
    base scene group (even index -> search_train, odd -> validation).
    """
    families = {s.family for s in scenarios}
    if not holdout_families:
        raise ValueError("holdout_families must be non-empty")
    if any(not isinstance(name, str) for name in holdout_families):
        raise ValueError("holdout_families entries must be strings")
    unknown = sorted(set(holdout_families) - families)
    if unknown:
        raise ValueError(f"holdout families absent from scenario set: {unknown}")
    holdout_set = set(holdout_families)

    holdout: list[str] = []
    for scenario in scenarios:
        if scenario.family in holdout_set:
            holdout.append(scenario.scenario_id)
    search_train, validation = _canonical_assignment(scenarios, holdout_set)

    plan: dict[str, Any] = {
        "schemaVersion": SPLIT_PLAN_SCHEMA_VERSION,
        "search_train": sorted(search_train),
        "validation": sorted(validation),
        "holdout": sorted(holdout),
        "holdout_families": sorted(holdout_set),
        "ambiguity_coverage": _expected_coverage(scenarios, set(validation), set(holdout)),
        "holdout_independence": _holdout_independence(
            scenarios, holdout_set, set(search_train) | set(validation)
        ),
    }
    validate_split_plan(plan, scenarios)
    return plan


def validate_split_plan(
    plan: Mapping[str, Any], scenarios: Sequence[FaultScenario]
) -> None:
    """Enforce partition, whole-family holdout and ambiguity-coverage rules."""
    if plan.get("schemaVersion") != SPLIT_PLAN_SCHEMA_VERSION:
        raise ValueError(f"schemaVersion must be {SPLIT_PLAN_SCHEMA_VERSION!r}")

    ids = {s.scenario_id for s in scenarios}
    if len(ids) != len(scenarios):
        raise ValueError("scenario set contains duplicate scenario_id values")
    family_of = {s.scenario_id: s.family for s in scenarios}

    listed: list[str] = []
    members: dict[str, set[str]] = {}
    for split in _SPLITS:
        value = plan.get(split)
        if not isinstance(value, list) or any(not isinstance(i, str) for i in value):
            raise ValueError(f"plan[{split!r}] must be a list of scenario ids")
        members[split] = set(value)
        listed.extend(value)
    if len(listed) != len(set(listed)):
        raise ValueError("split plan contains duplicate scenario ids")
    if set(listed) != ids:
        missing = sorted(ids - set(listed))
        extra = sorted(set(listed) - ids)
        raise ValueError(f"split plan must partition all scenarios exactly once (missing={missing}, extra={extra})")

    holdout_families = plan.get("holdout_families")
    if not isinstance(holdout_families, list) or not holdout_families:
        raise ValueError("holdout_families must be a non-empty list")
    if any(not isinstance(name, str) for name in holdout_families):
        raise ValueError("holdout_families entries must be strings")
    holdout_family_set = set(holdout_families)
    unknown = sorted(holdout_family_set - set(family_of.values()))
    if unknown:
        raise ValueError(f"holdout families absent from scenario set: {unknown}")
    expected_holdout = {sid for sid, fam in family_of.items() if fam in holdout_family_set}
    if not expected_holdout:
        raise ValueError("holdout split must be non-empty")
    if members["holdout"] != expected_holdout:
        raise ValueError("holdout must contain ALL scenarios of the holdout families and no others")
    if not members["validation"]:
        raise ValueError("validation split must be non-empty")

    scenario_by_id = {scenario.scenario_id: scenario for scenario in scenarios}
    group_splits: dict[str, set[str]] = {}
    for split in _SPLITS:
        for scenario_id in members[split]:
            group = _scene_group(scenario_by_id[scenario_id])
            group_splits.setdefault(group, set()).add(split)
    for group, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            raise ValueError(
                f"base_scene_group {group!r} crosses splits: {sorted(splits)}"
            )

    canonical_train, canonical_validation = _canonical_assignment(scenarios, holdout_family_set)
    if members["search_train"] != canonical_train or members["validation"] != canonical_validation:
        raise ValueError(
            "search_train/validation must follow deterministic per-family base_scene_group "
            "alternation (sorted group, even index -> search_train, odd -> validation)"
        )

    expected = _expected_coverage(scenarios, members["validation"], members["holdout"])
    if plan.get("ambiguity_coverage") != expected:
        raise ValueError(
            f"ambiguity_coverage must be {expected!r} for this partition; "
            "ambiguous tasks may not sit only in search_train"
        )

    independence = plan.get("holdout_independence")
    if independence is not None:
        groups = independence.get("groups")
        if not isinstance(groups, Mapping) or set(groups) != holdout_family_set:
            raise ValueError(
                "holdout_independence.groups must cover exactly the holdout families"
            )
        for family, record in groups.items():
            claims = record.get("unseen_claims") if isinstance(record, Mapping) else None
            dims = claims.get("dimensions") if isinstance(claims, Mapping) else None
            if not isinstance(dims, list) or not dims:
                raise ValueError(
                    f"holdout family {family!r} must declare at least one unseen "
                    "dimension (family or entry_code) versus the train pool"
                )


def _holdout_independence(
    scenarios: Sequence[FaultScenario],
    holdout_family_set: set[str],
    train_ids: set[str],
) -> dict[str, Any]:
    """Protected split-manifest obligations (design §2.8/§7.1, audit I2).

    Records full group keys and per-dimension unseen claims for each holdout
    family, and honestly records semantic near-duplicate review as a reasoned
    gap rather than implying it was performed.
    """
    train = [s for s in scenarios if s.scenario_id in train_ids]
    train_families = {s.family for s in train}
    train_codes = {c for s in train for c in s.symptom.get("entry_codes", ())}
    groups: dict[str, Any] = {}
    for family in sorted(holdout_family_set):
        members = [s for s in scenarios if s.family == family]
        codes = sorted({c for s in members for c in s.symptom.get("entry_codes", ())})
        unseen_dims: list[str] = []
        if family not in train_families:
            unseen_dims.append("family")
        unseen_codes = [c for c in codes if c not in train_codes]
        if unseen_codes:
            unseen_dims.append("entry_code")
        groups[family] = {
            "group_keys": {
                "family": family,
                "entry_codes": codes,
                "base_scene_groups": sorted({_scene_group(s) for s in members}),
                "root_cause_types": sorted(
                    {r for s in members for r in s.root_cause.types}
                ),
                "multi_root": any(len(s.root_cause.types) > 1 for s in members),
            },
            "unseen_claims": {
                "dimensions": unseen_dims,
                "unseen_entry_codes": unseen_codes,
            },
        }
    return {
        "groups": groups,
        "near_duplicate_review": {
            "status": "reasoned_gap",
            "reason": (
                "structural base_scene_group cohesion and whole-family holdout are "
                "enforced; semantic near-duplicate review (recorded threshold and "
                "algorithm version) is not yet implemented"
            ),
        },
    }


def _canonical_assignment(
    scenarios: Sequence[FaultScenario], holdout_family_set: set[str]
) -> tuple[set[str], set[str]]:
    by_family: dict[str, dict[str, list[str]]] = {}
    for scenario in scenarios:
        if scenario.family not in holdout_family_set:
            groups = by_family.setdefault(scenario.family, {})
            groups.setdefault(_scene_group(scenario), []).append(scenario.scenario_id)
    train: set[str] = set()
    validation: set[str] = set()
    for family in sorted(by_family):
        for index, group in enumerate(sorted(by_family[family])):
            destination = train if index % 2 == 0 else validation
            destination.update(by_family[family][group])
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
    scenarios: Sequence[FaultScenario], validation: set[str], holdout: set[str]
) -> str:
    ambiguous = {s.scenario_id for s in scenarios if s.ambiguous}
    if not ambiguous:
        return "none"
    if ambiguous & validation:
        return "validation"
    if ambiguous <= holdout:
        return "holdout"
    raise ValueError(
        "ambiguous scenarios must be covered by validation or entirely by holdout; "
        "leaving them only in search_train is not allowed"
    )
