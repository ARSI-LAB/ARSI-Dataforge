"""envsynth integration point for the faultsrc kernel.

This is the only faultsrc module allowed to import envsynth layers. It turns
validated scenarios into a frozen Gym terminal package: draft projection ->
``build_env_package(profile="terminal")`` -> pre-freeze gates -> finalize.
Gate failure raises instead of publishing a half-checked package.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Optional, Sequence

from data_designer.pipelines.envsynth import gates, package
from data_designer.pipelines.envsynth.domains import faultsrc_profile
from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.split import validate_split_plan
from data_designer.pipelines.faultsrc import variants


class FaultsrcPackageError(RuntimeError):
    """The scenario set failed a pre-freeze gate; nothing is published."""


def build_inputs(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    scenario_validator: Optional[Callable[[FaultScenario, ScenarioSpec], None]] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if scenario_validator is None:
        from data_designer.pipelines.faultsrc.scenarios.catalog import (
            validate_combined_scenario,
        )

        scenario_validator = validate_combined_scenario
    return faultsrc_profile.build_inputs(
        scenarios, spec, scenario_validator=scenario_validator
    )


def build_package(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    ref_id: str,
    version: int = 1,
    seed: int = 42,
    quality_threshold: float = 0.5,
    strategies: Optional[Mapping[str, str]] = None,
    split_plan: Optional[Mapping[str, Any]] = None,
    expert_review: Optional[Mapping[str, Any]] = None,
    expert_evidence_path: Optional[str] = None,
    scenario_validator: Optional[Callable[[FaultScenario, ScenarioSpec], None]] = None,
) -> package.EnvPackageBundle:
    audit_assets = _s0_audit_assets(scenarios, strategies, split_plan)
    if split_plan is not None:
        # Anti-memorization (§10): shipped holdout tasks are perturbed twins;
        # ids/budget/split stay frozen. Recorded in audit for provenance.
        scenarios = variants.perturb_holdout(scenarios, split_plan)
        record = {
            "operator_version": variants.OPERATOR_VERSION,
            "perturbed_task_ids": sorted(split_plan["holdout"]),
        }
        audit_assets = dict(audit_assets or {})
        audit_assets["audit/holdout_perturbation.json"] = (
            json.dumps(record, sort_keys=True, indent=2) + "\n"
        )
    domain, draft = build_inputs(scenarios, spec, scenario_validator=scenario_validator)
    bundle = package.build_env_package(
        domain,
        draft,
        ref_id=ref_id,
        version=version,
        profile="terminal",
        seed=seed,
        mode="template",
        audit_assets=audit_assets,
    )
    report = gates.run_gates(
        bundle,
        quality_threshold=quality_threshold,
        expert_review=dict(expert_review) if expert_review is not None else None,
        expert_evidence_path=expert_evidence_path,
    )
    if not report["passed"]:
        raise FaultsrcPackageError(
            "faultsrc package failed gates: {}".format(report["failedChecks"])
        )
    return package.finalize_bundle(bundle, report)


def _s0_audit_assets(
    scenarios: Sequence[FaultScenario],
    strategies: Optional[Mapping[str, str]],
    split_plan: Optional[Mapping[str, Any]],
) -> Optional[dict[str, str]]:
    """Reference strategies and split plan travel in audit/ only (§6.1/§7.1)."""
    if strategies is None and split_plan is None:
        return None
    assets: dict[str, str] = {}
    if strategies is not None:
        families = {scenario.family for scenario in scenarios}
        for family in sorted(families):
            text = strategies.get(family)
            if not isinstance(text, str) or not text.strip():
                raise FaultsrcPackageError(
                    f"missing reference strategy for scenario family {family!r}"
                )
            assets[f"audit/strategies/{family}.md"] = text
    if split_plan is not None:
        try:
            validate_split_plan(split_plan, scenarios)
        except ValueError as error:
            raise FaultsrcPackageError(f"invalid split plan: {error}") from error
        try:
            payload = json.dumps(split_plan, sort_keys=True, indent=2, ensure_ascii=False)
        except TypeError as error:
            raise FaultsrcPackageError(f"split plan is not JSON-serializable: {error}") from error
        assets["audit/split_plan.json"] = payload + "\n"
    return assets


__all__ = ["FaultsrcPackageError", "build_inputs", "build_package"]
