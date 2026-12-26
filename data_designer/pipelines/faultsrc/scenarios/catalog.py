"""S0 scenario-catalog budget gate and grouping report (design §7.1/§7.2).

The gate guards the human-authored catalog before packaging: 15-20 static
diagnosis scenarios covering every S0 family, 1-2 constructed-ambiguity
tasks confined to execution-sync (§3.5 decision C), 3-5 entry error codes
with >=3 base scenarios and >=2 distinct root causes each, and >=2
multi-rank-asymmetric scenarios in build-handshake/execution-sync (§3.4).
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Any, Sequence

from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import validate_s1_batch
from data_designer.pipelines.faultsrc.validators import validate_scenario

S0_MIN_SCENARIOS = 15
S0_MAX_SCENARIOS = 20
S0_AMBIGUOUS_FAMILY = "execution-sync"
S0_REQUIRED_DIFFICULTY = ("L1", "L2", "L3")
S0_MIN_ENTRY_CODES = 3
S0_MAX_ENTRY_CODES = 5
S0_MIN_SCENARIOS_PER_CODE = 3
S0_MIN_ROOT_CAUSES_PER_CODE = 2
# Verified singleton entry codes (design §7.2). A source-verified code may carry
# a single scenario/root when the pinned source proves only one mechanism maps to
# it within the S0 architecture scope: EI0016 TLS-switch consistency in ascend910
# has exactly one root (tls_cert_mismatch) and the frozen 22-type vocab offers no
# second TLS root. This is an explicit, named exemption bounded to verified codes
# whose entry anchors still pass resolve_source_anchor; it is NOT a blanket
# lowering of the per-code budget. Every other code keeps >=3 scenarios / >=2 roots.
S0_VERIFIED_SINGLETON_CODES = frozenset({"EI0016"})
S0_ASYMMETRIC_FAMILIES = ("build-handshake", "execution-sync")
S0_MIN_ASYMMETRIC_PER_FAMILY = 2


def validate_s0_catalog(
    scenarios: Sequence[FaultScenario], spec: ScenarioSpec
) -> None:
    count = len(scenarios)
    if not S0_MIN_SCENARIOS <= count <= S0_MAX_SCENARIOS:
        raise ValueError(
            f"S0 catalog must contain {S0_MIN_SCENARIOS}-{S0_MAX_SCENARIOS} scenarios, got {count}"
        )
    families = {scenario.family for scenario in scenarios}
    if families != set(spec.families):
        missing = sorted(set(spec.families) - families)
        extra = sorted(families - set(spec.families))
        raise ValueError(f"catalog families must equal spec.families (missing={missing}, extra={extra})")
    ids = [scenario.scenario_id for scenario in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError("catalog scenario ids must be unique")
    ambiguous = [scenario for scenario in scenarios if scenario.ambiguous]
    if not 1 <= len(ambiguous) <= 2:
        raise ValueError(f"S0 requires 1-2 ambiguous scenarios, got {len(ambiguous)}")
    for scenario in ambiguous:
        if scenario.family != S0_AMBIGUOUS_FAMILY:
            raise ValueError(
                f"ambiguous scenario {scenario.scenario_id!r} must stay in {S0_AMBIGUOUS_FAMILY!r}"
            )
    for scenario in scenarios:
        if scenario.track != "diagnosis-static":
            raise ValueError(
                f"S0 is static-only: {scenario.scenario_id!r} has track {scenario.track!r}"
            )
        validate_scenario(scenario, spec)
    levels = {scenario.difficulty for scenario in scenarios}
    missing_levels = [level for level in S0_REQUIRED_DIFFICULTY if level not in levels]
    if missing_levels:
        raise ValueError(
            f"S0 catalog must cover difficulty levels {S0_REQUIRED_DIFFICULTY}, "
            f"missing {missing_levels} (§3.7)"
        )
    _check_entry_code_coverage(scenarios)
    _check_asymmetry_coverage(scenarios)


def _entry_code_groups(
    scenarios: Sequence[FaultScenario],
) -> dict[str, list[FaultScenario]]:
    # Job-level or container-init failures may carry no HCCL entry code; only
    # declared codes participate in the per-code budget (§7.2).
    groups: dict[str, list[FaultScenario]] = {}
    for scenario in scenarios:
        for code in scenario.symptom.get("entry_codes", ()):
            groups.setdefault(code, []).append(scenario)
    return groups


def validate_s1_catalog(
    scenarios: Sequence[FaultScenario], spec: ScenarioSpec
) -> None:
    """Stage-aware gate for the combined S0+S1 catalog (design §7.2/§8).

    The frozen S0 subset keeps the full S0 budget gate under the frozen S0
    spec; new-family scenarios pass the S1 batch gate under the combined spec.
    """
    ids = [scenario.scenario_id for scenario in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError("catalog scenario ids must be unique")
    families = {scenario.family for scenario in scenarios}
    if families != set(spec.families):
        missing = sorted(set(spec.families) - families)
        extra = sorted(families - set(spec.families))
        raise ValueError(
            f"catalog families must equal spec.families (missing={missing}, extra={extra})"
        )
    from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
        S1_BATCH_MANIFEST,
        is_s1_stage_scenario,
    )
    from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
        is_s2_stage_scenario,
    )

    if any(is_s2_stage_scenario(scenario) for scenario in scenarios):
        raise ValueError("catalog contains S2 scenarios; use validate_s2_catalog")
    s0_subset = [s for s in scenarios if not is_s1_stage_scenario(s)]
    s1_batch = [s for s in scenarios if is_s1_stage_scenario(s)]
    present_ids = {scenario.scenario_id for scenario in s1_batch}
    allowed_extensions = sorted(
        {
            family
            for batch in S1_BATCH_MANIFEST
            if present_ids.intersection(batch.expected_ids)
            for family in batch.allowed_s0_families
        }
    )
    s0_spec = _frozen_s0_spec()
    validate_s0_catalog(s0_subset, s0_spec)
    validate_s1_batch(
        s1_batch,
        spec,
        allowed_s0_families=allowed_extensions,
    )


def validate_s2_catalog(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
) -> None:
    """Validate the cumulative S0+S1+S2 ACLNN catalog."""
    ids = [scenario.scenario_id for scenario in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError("catalog scenario ids must be unique")
    families = {scenario.family for scenario in scenarios}
    if families != set(spec.families):
        missing = sorted(set(spec.families) - families)
        extra = sorted(families - set(spec.families))
        raise ValueError(
            f"catalog families must equal spec.families (missing={missing}, extra={extra})"
        )

    from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
        S1_BATCH_MANIFEST,
        is_s1_stage_scenario,
    )
    from data_designer.pipelines.faultsrc.scenarios.aclnn import (
        validate_s2_batch,
    )
    from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
        is_s2_stage_scenario,
    )

    s0 = [
        scenario
        for scenario in scenarios
        if not is_s1_stage_scenario(scenario)
        and not is_s2_stage_scenario(scenario)
    ]
    s1 = [scenario for scenario in scenarios if is_s1_stage_scenario(scenario)]
    s2 = [scenario for scenario in scenarios if is_s2_stage_scenario(scenario)]
    if len(s0) + len(s1) + len(s2) != len(scenarios):
        raise ValueError("catalog contains unclassified scenarios")

    validate_s0_catalog(s0, _frozen_s0_spec())
    validate_s1_catalog(
        tuple(s0) + tuple(s1),
        S1_BATCH_MANIFEST[-1].spec_factory(),
    )
    validate_s2_batch(s2, spec)


def _frozen_s0_spec() -> ScenarioSpec:
    return ascend.make_spec(
        pins=ascend.s0_pins(ascend.S0_VERIFIED_CREDENTIALS), vocab=ascend.S0_VOCAB
    )


def validate_combined_scenario(scenario: FaultScenario, spec: ScenarioSpec) -> None:
    """Stage-aware per-scenario validation for the projection path (§3.6/§7.2).

    Mirrors ``validate_s1_catalog`` at scenario granularity: a frozen S0-family
    scenario is validated under the frozen S0 vocab (its id/evidence were authored
    against the S0 vocab), while an S1 scenario is validated under the combined
    spec. This keeps the projection's neutral-id leak gate consistent with the
    catalog gate when a later batch expands the vocab with a token that also
    appears in a frozen S0 component namespace (e.g. ``hccl``). Only the vocab
    is narrowed; the caller's anchor catalog, pins and families are kept so
    synthetic fixtures and stage-specific anchors still resolve.
    """
    from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
        is_s1_stage_scenario,
    )
    from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
        is_s2_stage_scenario,
    )
    from data_designer.pipelines.faultsrc.scenarios.initial_catalog import (
        initial_addition_ids,
    )

    s0_roots = set(ascend.S0_VOCAB["root_cause_types"])
    if (
        not is_s1_stage_scenario(scenario)
        and not is_s2_stage_scenario(scenario)
        and scenario.scenario_id not in initial_addition_ids()
        and s0_roots <= set(spec.vocab["root_cause_types"])
    ):
        validate_scenario(
            scenario,
            dataclasses.replace(
                spec,
                vocab=ascend.S0_VOCAB,
                environmental_root_types=ascend.S0_ENVIRONMENTAL_ROOT_TYPES,
            ),
        )
    else:
        validate_scenario(scenario, spec)


def _check_entry_code_coverage(scenarios: Sequence[FaultScenario]) -> None:
    groups = _entry_code_groups(scenarios)
    if not S0_MIN_ENTRY_CODES <= len(groups) <= S0_MAX_ENTRY_CODES:
        raise ValueError(
            f"S0 requires {S0_MIN_ENTRY_CODES}-{S0_MAX_ENTRY_CODES} distinct entry codes, "
            f"got {len(groups)} (§7.2)"
        )
    for code, group in sorted(groups.items()):
        if code in S0_VERIFIED_SINGLETON_CODES:
            continue
        if len(group) < S0_MIN_SCENARIOS_PER_CODE:
            raise ValueError(
                f"entry code {code} needs >= {S0_MIN_SCENARIOS_PER_CODE} base scenarios, "
                f"got {len(group)} (§7.2)"
            )
        roots = {
            root
            for scenario in group
            for root in scenario.root_cause.types
        }
        if len(roots) < S0_MIN_ROOT_CAUSES_PER_CODE:
            raise ValueError(
                f"entry code {code} needs >= {S0_MIN_ROOT_CAUSES_PER_CODE} semantically "
                f"distinct root causes, got {sorted(roots)} (§7.2)"
            )


def _check_asymmetry_coverage(scenarios: Sequence[FaultScenario]) -> None:
    for family in S0_ASYMMETRIC_FAMILIES:
        count = sum(
            1
            for scenario in scenarios
            if scenario.family == family
            and scenario.symptom.get("multi_rank_asymmetric") is True
        )
        if count < S0_MIN_ASYMMETRIC_PER_FAMILY:
            raise ValueError(
                f"{family} needs >= {S0_MIN_ASYMMETRIC_PER_FAMILY} multi-rank asymmetric "
                f"scenarios, got {count} (§3.4/§7.2)"
            )


def catalog_report(scenarios: Sequence[FaultScenario]) -> dict[str, Any]:
    by_domain: Counter[str] = Counter()
    for scenario in scenarios:
        by_domain.update(scenario.root_cause.domains)
    groups = _entry_code_groups(scenarios)
    asymmetric: Counter[str] = Counter()
    for scenario in scenarios:
        if scenario.symptom.get("multi_rank_asymmetric") is True:
            asymmetric.update((scenario.family,))
    total = len(scenarios)
    environmental = sum(1 for s in scenarios if s.chain.root_step.environmental_event)
    return {
        "total": total,
        "by_family": dict(sorted(Counter(s.family for s in scenarios).items())),
        "by_domain": dict(sorted(by_domain.items())),
        "by_grade": dict(sorted(Counter(s.evidence_grade for s in scenarios).items())),
        "by_difficulty": dict(sorted(Counter(s.difficulty for s in scenarios).items())),
        "ambiguous": sum(1 for s in scenarios if s.ambiguous),
        "by_entry_code": {code: len(group) for code, group in sorted(groups.items())},
        "root_causes_by_entry_code": {
            code: sorted({root for scenario in group for root in scenario.root_cause.types})
            for code, group in sorted(groups.items())
        },
        "asymmetric_by_family": dict(sorted(asymmetric.items())),
        "asymmetric_ratio": (sum(asymmetric.values()) / total) if total else 0.0,
        "environmental_roots": environmental,
        "environmental_ratio": (environmental / total) if total else 0.0,
    }


__all__ = [
    "S0_AMBIGUOUS_FAMILY",
    "S0_ASYMMETRIC_FAMILIES",
    "S0_MAX_ENTRY_CODES",
    "S0_MAX_SCENARIOS",
    "S0_MIN_ASYMMETRIC_PER_FAMILY",
    "S0_MIN_ENTRY_CODES",
    "S0_MIN_ROOT_CAUSES_PER_CODE",
    "S0_MIN_SCENARIOS",
    "S0_MIN_SCENARIOS_PER_CODE",
    "S0_REQUIRED_DIFFICULTY",
    "catalog_report",
    "validate_combined_scenario",
    "validate_s0_catalog",
    "validate_s1_catalog",
    "validate_s2_catalog",
]
