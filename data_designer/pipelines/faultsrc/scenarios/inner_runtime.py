"""S1 first batch: inner-runtime scenarios (design §3.5/§7.2/§8).

Six static diagnosis scenarios over two verified entry codes on pinned
cann/runtime: ACL 207001 memory-allocation failure (device HBM exhaustion,
host memory exhaustion, huge-only policy misconfiguration) and EE1023 stream
resource failure (over-provisioning, unpaired-destroy leak, co-located process
contention). Evidence texts are synthetic reconstructions of the verified log
formats, not production captures. Expert review per design §3.1/§6.1 is
required before real packaging.
"""

# Frozen scenario content lives in data/inner_runtime.json; the generic
# renderer is faultsrc.scenario_data. Data edits pass the same gates.

from __future__ import annotations

from typing import Sequence

from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.scenario_data import load_family
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.validators import validate_scenario


def inner_runtime_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("inner_runtime")


def validate_s1_batch(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    allowed_s0_families: Sequence[str] = (),
) -> None:
    """S1 batch budget gate: new families only, static track, per-code budget.

    Mirrors the S0 per-code rule (>=3 base scenarios, >=2 distinct roots) with
    no singleton exemption; difficulty must span L1-L3 across the batch.
    """
    if not scenarios:
        raise ValueError("S1 batch must be non-empty")
    s0_families = set(ascend.S0_FAMILIES)
    allowed_extensions = set(allowed_s0_families)
    for scenario in scenarios:
        if scenario.family in s0_families - allowed_extensions:
            raise ValueError(
                f"S1 batch must not contain S0 family {scenario.family!r}"
            )
        if scenario.track != "diagnosis-static":
            raise ValueError(
                f"S1 batch is static-only for now: {scenario.scenario_id!r} "
                f"has track {scenario.track!r}"
            )
        validate_scenario(scenario, spec)
    groups: dict[str, list[FaultScenario]] = {}
    for scenario in scenarios:
        for code in scenario.symptom.get("entry_codes", ()):
            groups.setdefault(code, []).append(scenario)
    for code, group in sorted(groups.items()):
        if len(group) < 3:
            raise ValueError(
                f"S1 entry code {code} needs >= 3 base scenarios, got {len(group)} (§7.2)"
            )
        roots = {
            root
            for scenario in group
            for root in scenario.root_cause.types
        }
        if len(roots) < 2:
            raise ValueError(
                f"S1 entry code {code} needs >= 2 distinct root causes, got {sorted(roots)}"
            )
    levels = {scenario.difficulty for scenario in scenarios}
    missing = [level for level in ("L1", "L2", "L3") if level not in levels]
    if missing:
        raise ValueError(f"S1 batch must cover difficulty L1-L3, missing {missing}")


__all__ = ["inner_runtime_scenarios", "validate_s1_batch"]
