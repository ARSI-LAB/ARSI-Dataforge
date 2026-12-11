"""Minimal S2 static batch for ACLNN MatMul and Convolution parameter faults.

The six scenarios are pinned to cann/ops-nn at
``d1602d8121a856fe4e534272769043192bf2e75a``. Their root-cause and entry-code
anchors were checked in that clone. The evidence files are synthetic,
structured reconstructions of ACLNN host-side parameter-validation failures,
not captures from a production run.
"""

from __future__ import annotations

from typing import Sequence

from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.scenario_data import load_family
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    CHANNELS,
    DANGER_PATTERNS,
    DOMAIN_LABELS,
    ENTITIES,
    REAL_EXEC_ALLOWLIST,
    TOOL_CATALOG,
)
from data_designer.pipelines.faultsrc.source_pins import (
    SourcePin,
    license_evidence_for,
)
from data_designer.pipelines.faultsrc.validators import validate_scenario

S2_ACLNN_FAMILY = "operator-exec"
S2_ACLNN_DOMAIN = "D4"

S2_ACLNN_MATMUL_ENTRY = "aclnn.matmul.param_invalid"
S2_ACLNN_CONVOLUTION_ENTRY = "aclnn.convolution.param_invalid"

_MATMUL_TARGET = "matmul-op"
_CONVOLUTION_TARGET = "convolution-op"
_MATMUL_LOCATION = "cann/ops-nn/matmul/mat_mul_v3/op_host/op_api"
_CONVOLUTION_LOCATION = (
    "cann/ops-nn/conv/convolution_forward/op_host/op_api"
)

S2_ACLNN_ROOT_CAUSES = (
    "matmul_shape_contract_mismatch",
    "matmul_dtype_format_soc_capability_mismatch",
    "convolution_shape_attr_contract_mismatch",
    "convolution_dtype_format_soc_capability_mismatch",
)

_MATMUL_FILE = "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp"
_CONVOLUTION_FILE = (
    "conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp"
)


def _source(
    file: str,
    line: int,
    function: str,
    expected_text: str = "",
) -> AnchorRef:
    return AnchorRef(
        kind="source_anchor",
        repo="cann/ops-nn",
        file=file,
        line=line,
        function=function,
        expected_text=expected_text,
    )


S2_ACLNN_SOURCE_ANCHORS = {
    "matmul_entry": _source(
        _MATMUL_FILE,
        900,
        "aclnnMatmulGetWorkspaceSize",
        "aclnnMatmulGetWorkspaceSize(const aclTensor* self",
    ),
    "matmul_weight_nz_entry": _source(
        _MATMUL_FILE,
        944,
        "aclnnMatmulWeightNzGetWorkspaceSize",
        "aclnnMatmulWeightNzGetWorkspaceSize(const aclTensor* self",
    ),
    "matmul_k_axis": _source(
        _MATMUL_FILE,
        202,
        "CheckShapeValid",
        "if (selfKDim != mat2KDim)",
    ),
    "matmul_output_numel": _source(
        _MATMUL_FILE,
        308,
        "CheckOutputShapeValid",
        "if (outShape.GetShapeSize() != expectNumel)",
    ),
    "matmul_weight_nz_arch": _source(
        _MATMUL_FILE,
        394,
        "CheckWeightNzShapeValid",
        "if (!isSupportNpuArch)",
    ),
    "convolution_entry": _source(
        _CONVOLUTION_FILE,
        5559,
        "aclnnConvolutionGetWorkspaceSize",
        "aclnnConvolutionGetWorkspaceSize(const aclTensor* input",
    ),
    "convolution_channel_groups": _source(
        _CONVOLUTION_FILE,
        1674,
        "CheckChannelAndGroups",
        "if (engine.meta.weight.C() * engine.params.groups != inChannel)",
    ),
    "convolution_stride_size": _source(
        _CONVOLUTION_FILE,
        753,
        "CheckParameterSizes",
        "if (strideSize != inputDim - CONST_VALUE_TWO)",
    ),
    "convolution_dav_3002": _source(
        _CONVOLUTION_FILE,
        2107,
        "TemporarySoftwareLimitChecker::Check",
        "if (engine.params.transposed || inputDim != CONV_2D_DIM_SIZE)",
    ),
}

S2_ACLNN_ENTRY_ANCHORS = {
    S2_ACLNN_MATMUL_ENTRY: (
        S2_ACLNN_SOURCE_ANCHORS["matmul_entry"],
        S2_ACLNN_SOURCE_ANCHORS["matmul_weight_nz_entry"],
    ),
    S2_ACLNN_CONVOLUTION_ENTRY: (
        S2_ACLNN_SOURCE_ANCHORS["convolution_entry"],
    ),
}

S2_ACLNN_SOURCE_PIN = SourcePin(
    repo="cann/ops-nn",
    url="https://gitcode.com/cann/ops-nn",
    commit="d1602d8121a856fe4e534272769043192bf2e75a",
    license="CANN Open Software License Agreement Version 2.0",
    license_sha256=(
        "cb282ac2b66d7d6734c3fb354db792b28cf23ab29fbc16d5cfd8bd542bedeb1e"
    ),
    license_evidence=license_evidence_for("cann/ops-nn"),
)


def make_s2_aclnn_spec() -> ScenarioSpec:
    """Return the standalone S2 specification for the minimal ACLNN batch."""
    return ScenarioSpec(
        pins=(S2_ACLNN_SOURCE_PIN,),
        domains=(S2_ACLNN_DOMAIN,),
        domain_labels={S2_ACLNN_DOMAIN: DOMAIN_LABELS[S2_ACLNN_DOMAIN]},
        channels=CHANNELS,
        entities=ENTITIES,
        tools=TOOL_CATALOG,
        families=(S2_ACLNN_FAMILY,),
        vocab={
            "root_cause_types": S2_ACLNN_ROOT_CAUSES,
            "root_cause_targets": (_MATMUL_TARGET, _CONVOLUTION_TARGET),
            "locations": (_MATMUL_LOCATION, _CONVOLUTION_LOCATION),
        },
        danger_patterns=DANGER_PATTERNS,
        real_exec_allowlist=REAL_EXEC_ALLOWLIST,
        entry_anchors=S2_ACLNN_ENTRY_ANCHORS,
        environmental_root_types=(),
    )


def aclnn_scenarios() -> tuple[FaultScenario, ...]:
    """Return the six independently composable S2 ACLNN scenarios."""
    return load_family("aclnn")


def validate_s2_batch(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
) -> None:
    """Validate the static, two-entry-code minimal S2 ACLNN batch."""
    if len(scenarios) != 6:
        raise ValueError(
            "S2 ACLNN batch must contain exactly six base scenarios, "
            f"got {len(scenarios)}"
        )
    for scenario in scenarios:
        if scenario.difficulty == "L3":
            if scenario.ambiguous:
                if (
                    len(scenario.competing_causes) < 2
                    or not scenario.distinguishing_observables
                ):
                    raise ValueError(
                        "L3 ambiguous scenario requires concrete competing "
                        "causes and distinguishing evidence"
                    )
                gold = scenario.gold_submission()
                if gold["status"] != "insufficient_evidence":
                    raise ValueError(
                        "L3 ambiguous gold must be insufficient_evidence, got "
                        f"{gold['status']!r}"
                    )
                public_evidence = "\n".join(
                    (
                        *scenario.evidence_files.values(),
                        *(
                            str(entry)
                            for entry in scenario.evidence_catalog
                            if entry.get("kind") != "absence_signal"
                        ),
                        *(view.get("stdout", "") for view in scenario.replay_views),
                    )
                )
                present = [
                    observation
                    for observation in scenario.requested_observations
                    if observation in public_evidence
                ]
                if present:
                    raise ValueError(
                        "L3 requested observations are already present in "
                        f"public evidence: {present}"
                    )
                related = any(
                    set(observation.lower().split())
                    & set(observable.lower().split())
                    for observation in scenario.requested_observations
                    for observable in scenario.distinguishing_observables
                )
                if not related:
                    raise ValueError(
                        "L3 requested observations are unrelated to "
                        "distinguishing observables"
                    )
        validate_scenario(scenario, spec)
        if scenario.family != S2_ACLNN_FAMILY:
            raise ValueError(
                f"unexpected S2 family {scenario.family!r} in "
                f"{scenario.scenario_id!r}"
            )
        if scenario.track != "diagnosis-static":
            raise ValueError(
                f"S2 ACLNN is static-only: {scenario.scenario_id!r} has "
                f"track {scenario.track!r}"
            )
        if set(scenario.root_cause.domains) != {S2_ACLNN_DOMAIN}:
            raise ValueError(
                f"S2 ACLNN root domain must be D4 in {scenario.scenario_id!r}"
            )

    roots = {
        root for scenario in scenarios for root in scenario.root_cause.types
    }
    if roots != set(S2_ACLNN_ROOT_CAUSES):
        raise ValueError(
            "S2 ACLNN batch must cover exactly the four frozen root causes, "
            f"got {sorted(roots)}"
        )

    by_entry: dict[str, list[FaultScenario]] = {}
    for scenario in scenarios:
        for code in scenario.symptom.get("entry_codes", ()):
            by_entry.setdefault(code, []).append(scenario)
    if set(by_entry) != set(S2_ACLNN_ENTRY_ANCHORS):
        raise ValueError(
            "S2 ACLNN batch must use exactly the two ACLNN parameter entry "
            f"codes, got {sorted(by_entry)}"
        )
    for code, group in sorted(by_entry.items()):
        if len(group) != 3:
            raise ValueError(
                f"S2 ACLNN entry code {code!r} needs exactly three scenarios, "
                f"got {len(group)}"
            )
        code_roots = {
            root for scenario in group for root in scenario.root_cause.types
        }
        if len(code_roots) < 2:
            raise ValueError(
                f"S2 ACLNN entry code {code!r} needs two root families, "
                f"got {sorted(code_roots)}"
            )

    levels = {scenario.difficulty for scenario in scenarios}
    missing = [level for level in ("L1", "L2", "L3") if level not in levels]
    if missing:
        raise ValueError(
            f"S2 ACLNN batch must cover L1-L3, missing {missing}"
        )
    for scenario in scenarios:
        if scenario.difficulty != "L3":
            continue
        multi_rank = scenario.symptom.get("multi_rank_asymmetric") is True
        ambiguous = (
            scenario.ambiguous
            and bool(scenario.requested_observations)
            and all(
                isinstance(observation, str) and bool(observation.strip())
                for observation in scenario.requested_observations
            )
            and scenario.gold_submission()["status"] == "insufficient_evidence"
        )
        if not (multi_rank or ambiguous):
            raise ValueError(
                f"L3 scenario {scenario.scenario_id!r} requires a defensible "
                "mechanism: multi_rank_asymmetric or ambiguous with a requested "
                "observation"
            )


__all__ = [
    "S2_ACLNN_CONVOLUTION_ENTRY",
    "S2_ACLNN_DOMAIN",
    "S2_ACLNN_ENTRY_ANCHORS",
    "S2_ACLNN_FAMILY",
    "S2_ACLNN_MATMUL_ENTRY",
    "S2_ACLNN_ROOT_CAUSES",
    "S2_ACLNN_SOURCE_ANCHORS",
    "S2_ACLNN_SOURCE_PIN",
    "aclnn_scenarios",
    "make_s2_aclnn_spec",
    "validate_s2_batch",
]
