"""S0 release entry: deterministic double build + immutable release (§7.3/§7.4).

Fail-closed: a non-deterministic rebuild or a conditional G1 raises before
anything is written. A conditional G2 (e.g. unexecuted counterfactual
fixtures) still writes an immutable release candidate, but the public grade
stays ``preview-candidate`` and must not be presented as ``dataset-preview``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from data_designer.pipelines.envsynth import package as env_package
from data_designer.pipelines.faultsrc import (
    api,
    consistency,
    counterfactual,
    quality,
    trace,
    variants,
)
from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.scenarios.catalog import (
    validate_combined_scenario,
    validate_s0_catalog,
)
# Importing operator_manifest registers the S2 stage (S1 registers on its own import).
from data_designer.pipelines.faultsrc.scenarios import operator_manifest  # noqa: F401
from data_designer.pipelines.faultsrc.scenarios.batch_manifest import (
    resolve_catalog_stage,
    stage_registry,
)
from data_designer.pipelines.faultsrc.source_pins import verify_source_pins


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def _release_source_anchors(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
) -> tuple:
    anchors = []
    seen = set()

    def add(anchor) -> None:
        if anchor in seen:
            return
        seen.add(anchor)
        anchors.append(anchor)

    for catalog in (spec.entry_anchors or {}).values():
        for anchor in catalog:
            add(anchor)
    for scenario in scenarios:
        for step in scenario.chain.steps:
            add(step.evidence)
    return tuple(anchors)


def _verify_release_sources(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    source_checkout_roots: Optional[Mapping[str, str | Path]],
) -> None:
    if source_checkout_roots is None:
        raise api.FaultsrcPackageError(
            "source checkout mapping is required for a final release"
        )
    try:
        verify_source_pins(
            spec.pins,
            source_checkout_roots,
            _release_source_anchors(scenarios, spec),
        )
    except (TypeError, ValueError) as error:
        raise api.FaultsrcPackageError(
            f"source checkout verification failed: {error}"
        ) from error


def write_release(
    release_dir: str,
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    ref_id: str,
    version: int = 1,
    seed: int = 42,
    strategies: Optional[Mapping[str, str]] = None,
    split_plan: Optional[Mapping[str, Any]] = None,
    expert_review: Optional[Mapping[str, Any]] = None,
    expert_evidence_path: Optional[str] = None,
    negative_controls: Optional[Mapping[str, Any]] = None,
    private_audit_dir: Optional[str] = None,
    catalog_validator: Optional[
        Callable[[Sequence[FaultScenario], ScenarioSpec], None]
    ] = None,
    release_mode: str = "candidate",
    source_checkout_roots: Optional[Mapping[str, str | Path]] = None,
) -> dict[str, Any]:
    if release_mode not in {"candidate", "final"}:
        raise api.FaultsrcPackageError(
            f"release_mode must be 'candidate' or 'final', got {release_mode!r}"
        )
    stage = resolve_catalog_stage(scenarios)
    latest_stage = stage_registry()[-1]
    if release_mode == "final" and stage is not latest_stage:
        raise api.FaultsrcPackageError(
            f"complete {latest_stage.stage_id} manifest required for a final release"
        )
    if catalog_validator is not None:
        validator = catalog_validator
    elif stage is not None:
        validator = stage.catalog_validator
    else:
        validator = validate_s0_catalog
    validator_name = getattr(validator, "__name__", "catalog_validator")
    if stage is not None:
        try:
            stage.manifest_validator(
                scenarios,
                spec,
                require_complete=release_mode == "final",
            )
        except ValueError as error:
            raise api.FaultsrcPackageError(
                f"manifest delta gate failed: {error}"
            ) from error
    if release_mode == "final":
        strict_validator = (
            stage.catalog_validator if stage is not None else validate_s0_catalog
        )
        try:
            strict_validator(scenarios, spec)
            if validator is not strict_validator:
                validator(scenarios, spec)
        except ValueError as error:
            raise api.FaultsrcPackageError(
                f"final catalog gate failed: {error}"
            ) from error
        coverage = {
            "passed": True,
            "basis": f"{validator_name}: complete final catalog validated",
        }
    else:
        try:
            validator(scenarios, spec)
            coverage = {
                "passed": True,
                "basis": f"{validator_name}: catalog budget met",
            }
        except ValueError as error:
            coverage = {
                "passed": False,
                "basis": f"{validator_name}: {error}",
            }
    if release_mode == "final":
        _verify_release_sources(scenarios, spec, source_checkout_roots)

    kwargs = dict(
        ref_id=ref_id,
        version=version,
        seed=seed,
        strategies=strategies,
        split_plan=split_plan,
        expert_review=expert_review,
        expert_evidence_path=expert_evidence_path,
        scenario_validator=validate_combined_scenario,
    )
    bundle = api.build_package(scenarios, spec, **kwargs)
    rebuild = api.build_package(scenarios, spec, **kwargs)
    identical = (
        bundle.files == rebuild.files
        and bundle.zip_bytes == rebuild.zip_bytes
        and bundle.asset_sha256 == rebuild.asset_sha256
    )
    determinism = {
        "builds": 2,
        "identical": identical,
        "asset_sha256": bundle.asset_sha256,
    }
    if not identical:
        raise api.FaultsrcPackageError(
            "Determinism gate failed: identical frozen inputs produced "
            "different package bytes"
        )
    # Reports must describe the shipped bytes: holdout tasks ship perturbed.
    effective = (
        variants.perturb_holdout(scenarios, split_plan)
        if split_plan is not None
        else list(scenarios)
    )
    cf_report = counterfactual.run_catalog(effective)
    fc_report = consistency.run_catalog(effective)
    report = quality.build_quality_report(
        effective,
        spec,
        bundle,
        split_plan,
        counterfactual_report=cf_report,
        determinism=determinism,
        negative_controls=negative_controls,
        coverage=coverage,
        consistency_report=fc_report,
    )
    public = report["public"]
    if public["quality_levels"]["G1"] != "passed":
        raise api.FaultsrcPackageError(
            "G1 structural validity is conditional; refusing to write a release"
        )
    leakage = next(
        (gate for gate in public["gates"] if gate["gate"] == "Leakage"),
        None,
    )
    if leakage is None or (
        leakage["failed"] != 0
        or leakage["skipped_or_unexecuted"] != 0
        or leakage["applicable_total"] != len(scenarios)
        or leakage["pass_rate"] != 1.0
    ):
        raise api.FaultsrcPackageError(
            "Leakage gate failed or was incomplete; refusing to write a release"
        )
    record = env_package.write_release(release_dir, bundle)
    target = Path(release_dir)
    (target / "quality_report.json").write_bytes(_json_bytes(public))
    (target / "data_card.md").write_text(
        quality.build_data_card(public, spec), encoding="utf-8"
    )
    if private_audit_dir is not None:
        audit = Path(private_audit_dir)
        audit.mkdir(parents=True, exist_ok=True)
        (audit / "quality_report_private.json").write_bytes(
            _json_bytes(report["private"])
        )
        (audit / "counterfactual_records.json").write_bytes(
            _json_bytes(cf_report)
        )
        (audit / "forward_consistency_records.json").write_bytes(
            _json_bytes(fc_report)
        )
        trace.write_private_traces(audit / trace.TRACE_DIRNAME, effective, spec)
    return {
        "release": record,
        "release_grade": public["release_grade"],
        "quality_levels": public["quality_levels"],
        "determinism": determinism,
        "release_mode": release_mode,
    }


__all__ = ["write_release"]
