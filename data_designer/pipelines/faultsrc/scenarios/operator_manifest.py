"""Frozen S2 ACLNN batch and combined S0+S1+S2 release gate."""

from __future__ import annotations

import dataclasses
import functools
from typing import Sequence

from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.scenarios import aclnn
from data_designer.pipelines.faultsrc.scenarios.catalog import validate_s2_catalog
from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
    StageBatchManifest,
    S1_BATCH_MANIFEST,
    StageManifest,
    _index_unique,
    all_s1_scenarios,
    is_s1_stage_scenario,
    pin_fingerprints,
    register_stage,
    stage_scenario_ids,
    validate_batch_delta,
    validate_manifest_catalog,
)


S2_IDS = (
    "fault.opaq.m01.001",
    "fault.opaq.m02.002",
    "fault.opaq.m03.003",
    "fault.opaq.c01.004",
    "fault.opaq.c02.005",
    "fault.opaq.c03.006",
)

S2_ROOT_ANCHOR_CONTRACTS = (
    (
        "fault.opaq.m01.001",
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        202,
        "CheckShapeValid",
        "if (selfKDim != mat2KDim) {",
        "",
    ),
    (
        "fault.opaq.m02.002",
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        308,
        "CheckOutputShapeValid",
        "if (outShape.GetShapeSize() != expectNumel) {",
        "",
    ),
    (
        "fault.opaq.m03.003",
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        394,
        "CheckWeightNzShapeValid",
        "if (!isSupportNpuArch) {",
        "",
    ),
    (
        "fault.opaq.c01.004",
        "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
        1674,
        "CheckChannelAndGroups",
        "if (engine.meta.weight.C() * engine.params.groups != inChannel) {",
        "",
    ),
    (
        "fault.opaq.c02.005",
        "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
        753,
        "CheckParameterSizes",
        "if (strideSize != inputDim - CONST_VALUE_TWO) {",
        "",
    ),
    (
        "fault.opaq.c03.006",
        "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp",
        2107,
        "TemporarySoftwareLimitChecker::Check",
        "if (engine.params.transposed || inputDim != CONV_2D_DIM_SIZE) {",
        "",
    ),
)


def _ordered_union(*groups: Sequence[str]) -> tuple[str, ...]:
    result: list[str] = []
    for group in groups:
        for value in group:
            if value not in result:
                result.append(value)
    return tuple(result)


@functools.cache
def make_s2_combined_spec() -> ScenarioSpec:
    """Return the cumulative S0+S1+S2 adaptation contract."""
    s1_spec = S1_BATCH_MANIFEST[-1].spec_factory()
    s2_spec = aclnn.make_s2_aclnn_spec()
    s2_vocab = s2_spec.vocab
    vocab = dict(s1_spec.vocab)
    for key in ("root_cause_types", "root_cause_targets", "locations"):
        vocab[key] = _ordered_union(
            s1_spec.vocab.get(key, ()),
            s2_vocab.get(key, ()),
        )
    return dataclasses.replace(
        s1_spec,
        pins=_ordered_pins(s1_spec, s2_spec),
        domains=_ordered_union(s1_spec.domains, s2_spec.domains),
        domain_labels={**s1_spec.domain_labels, **s2_spec.domain_labels},
        families=_ordered_union(s1_spec.families, s2_spec.families),
        vocab=vocab,
        danger_patterns=_ordered_union(
            s1_spec.danger_patterns,
            s2_spec.danger_patterns,
        ),
        real_exec_allowlist=_ordered_union(
            s1_spec.real_exec_allowlist,
            s2_spec.real_exec_allowlist,
        ),
        entry_anchors={
            **(s1_spec.entry_anchors or {}),
            **s2_spec.entry_anchors,
        },
    ).validate()


def _ordered_pins(
    base: ScenarioSpec,
    addition: ScenarioSpec,
):
    seen = {(pin.repo, pin.commit) for pin in base.pins}
    result = list(base.pins)
    for pin in addition.pins:
        key = (pin.repo, pin.commit)
        if key not in seen:
            result.append(pin)
            seen.add(key)
    return tuple(result)


S2_BATCH_MANIFEST = (
    StageBatchManifest(
        batch_id="S2-B1",
        factory=aclnn.aclnn_scenarios,
        expected_count=6,
        expected_ids=S2_IDS,
        entry_codes=(
            aclnn.S2_ACLNN_MATMUL_ENTRY,
            aclnn.S2_ACLNN_CONVOLUTION_ENTRY,
        ),
        root_types=aclnn.S2_ACLNN_ROOT_CAUSES,
        expected_new_root_types=aclnn.S2_ACLNN_ROOT_CAUSES,
        family=aclnn.S2_ACLNN_FAMILY,
        strategy_key="operator-exec",
        spec_factory=make_s2_combined_spec,
        expected_pins=pin_fingerprints(make_s2_combined_spec()),
    ),
)

_S2_SCENARIO_IDS = frozenset(
    scenario_id
    for batch in S2_BATCH_MANIFEST
    for scenario_id in batch.expected_ids
)


def is_s2_stage_scenario(scenario: FaultScenario) -> bool:
    """Classify S2 via the stage registry's frozen manifest IDs, never family."""
    return scenario.scenario_id in stage_scenario_ids("S2")


def all_s2_scenarios() -> tuple[FaultScenario, ...]:
    scenarios: list[FaultScenario] = []
    for batch in S2_BATCH_MANIFEST:
        generated = batch.factory()
        if len(generated) != batch.expected_count:
            raise ValueError(
                f"{batch.batch_id} expected {batch.expected_count} scenarios, "
                f"got {len(generated)}"
            )
        if tuple(scenario.scenario_id for scenario in generated) != batch.expected_ids:
            raise ValueError(
                f"{batch.batch_id} factory output differs from frozen scenario IDs"
            )
        scenarios.extend(generated)
    if len({scenario.scenario_id for scenario in scenarios}) != len(scenarios):
        raise ValueError("S2 manifest contains duplicate scenario IDs")
    return tuple(scenarios)


def _validate_root_anchor_contracts(
    scenarios: Sequence[FaultScenario],
) -> None:
    by_id = _index_unique(scenarios, "S2 manifest")
    actual = tuple(
        (
            scenario_id,
            by_id[scenario_id].chain.root_step.evidence.file,
            by_id[scenario_id].chain.root_step.evidence.line,
            by_id[scenario_id].chain.root_step.evidence.function,
            by_id[scenario_id].chain.root_step.evidence.expected_text,
            by_id[scenario_id].chain.root_step.evidence.expected_guard,
        )
        for scenario_id in S2_IDS
    )
    if actual != S2_ROOT_ANCHOR_CONTRACTS:
        raise ValueError("S2-B1 root anchor contracts differ from manifest")


def validate_s2_manifest_catalog(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    require_complete: bool = False,
) -> None:
    """Validate the exact S0+S1 prefix followed by the frozen S2 batch."""
    if pin_fingerprints(spec) != S2_BATCH_MANIFEST[0].expected_pins:
        raise ValueError("S2 manifest requires the cumulative S0+S1+S2 spec")
    indexed = _index_unique(scenarios, "S2 combined catalog")
    s0 = [
        scenario
        for scenario in scenarios
        if not is_s1_stage_scenario(scenario)
        and not is_s2_stage_scenario(scenario)
    ]
    s1 = [scenario for scenario in scenarios if is_s1_stage_scenario(scenario)]
    s2 = [scenario for scenario in scenarios if is_s2_stage_scenario(scenario)]
    if len(s0) + len(s1) + len(s2) != len(scenarios):
        raise ValueError("S2 combined catalog contains unclassified scenarios")

    s1_spec = S1_BATCH_MANIFEST[-1].spec_factory()
    validate_manifest_catalog(
        tuple(s0) + tuple(s1),
        s1_spec,
        require_complete=True,
    )

    included = 0
    previous: list[FaultScenario] = list(s0) + list(s1)
    s2_index = _index_unique(s2, "manifest S2 catalog")
    if not s2_index:
        if require_complete:
            raise ValueError(
                "complete S2 manifest required; missing batches "
                f"{[batch.batch_id for batch in S2_BATCH_MANIFEST]}"
            )
        return
    for batch in S2_BATCH_MANIFEST:
        present = [
            scenario_id
            for scenario_id in batch.expected_ids
            if scenario_id in s2_index
        ]
        if not present:
            break
        missing = sorted(set(batch.expected_ids) - set(present))
        if missing:
            raise ValueError(
                f"{batch.batch_id} missing expected scenario IDs {missing}"
            )
        current = previous + [
            s2_index[scenario_id] for scenario_id in batch.expected_ids
        ]
        validate_batch_delta(previous, current, batch)
        _validate_root_anchor_contracts(
            [s2_index[scenario_id] for scenario_id in batch.expected_ids]
        )
        previous = current
        included += 1

    unexpected = sorted(set(s2_index) - set(S2_IDS))
    if unexpected:
        raise ValueError(
            f"manifest S2 catalog contains unexpected scenario IDs {unexpected}"
        )
    if set(s2_index) != set(S2_IDS):
        missing = sorted(set(S2_IDS) - set(s2_index))
        raise ValueError(f"S2-B1 missing expected scenario IDs {missing}")
    if require_complete and included != len(S2_BATCH_MANIFEST):
        raise ValueError(
            "complete S2 manifest required; missing batches "
            f"{[batch.batch_id for batch in S2_BATCH_MANIFEST[included:]]}"
        )
    del indexed


register_stage(
    StageManifest(
        stage_id="S2",
        scenario_ids=_S2_SCENARIO_IDS,
        catalog_validator=validate_s2_catalog,
        manifest_validator=validate_s2_manifest_catalog,
    )
)


__all__ = [
    "S2_BATCH_MANIFEST",
    "S2_IDS",
    "S2_ROOT_ANCHOR_CONTRACTS",
    "all_s2_scenarios",
    "is_s2_stage_scenario",
    "make_s2_combined_spec",
    "pin_fingerprints",
    "validate_s2_manifest_catalog",
]
