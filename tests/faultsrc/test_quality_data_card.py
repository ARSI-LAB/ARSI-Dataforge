"""Quality report and data card expose final product metadata, not phases."""

from __future__ import annotations

import copy
import dataclasses
import json

from data_designer.pipelines.faultsrc import (
    api,
    counterfactual,
    quality,
    readiness,
    variants,
)
from data_designer.pipelines.faultsrc.scenarios.strategies import REFERENCE_STRATEGIES
from data_designer.pipelines.faultsrc.split import _atomic_components, build_split_plan
from tests.faultsrc.fixtures import (
    ambiguous_scenario_at,
    ambiguous_scenario,
    identifiable_scenario,
    identifiable_scenario_at,
    make_spec,
)


def _report():
    scenarios = _quality_scenarios()
    split_plan = _quality_split_plan(scenarios)
    bundle = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-quality-data-card-test",
        split_plan=split_plan,
    )
    return bundle, quality.build_quality_report(
        scenarios,
        make_spec(),
        bundle,
        split_plan,
        counterfactual_report=counterfactual.run_catalog(scenarios),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": bundle.asset_sha256,
        },
    )


def _with_anchor_line_offset(scenario, offset):
    steps = tuple(
        dataclasses.replace(
            step,
            evidence=dataclasses.replace(
                step.evidence,
                line=step.evidence.line + offset,
            ),
        )
        for step in scenario.chain.steps
    )
    return dataclasses.replace(
        scenario,
        chain=dataclasses.replace(scenario.chain, steps=steps),
    )


def _quality_scenarios():
    return [
        _with_anchor_line_offset(
            dataclasses.replace(
                identifiable_scenario_at(101, root_type="peer_process_exit"),
                base_scene_group="faultsrc-quality-internal-train-a",
            ),
            0,
        ),
        _with_anchor_line_offset(
            dataclasses.replace(
                identifiable_scenario_at(102, root_type="host_nic_misconfig"),
                base_scene_group="faultsrc-quality-internal-validation",
            ),
            100,
        ),
        dataclasses.replace(
            ambiguous_scenario_at(101),
            base_scene_group="faultsrc-quality-internal-holdout",
        ),
    ]


def _quality_split_plan(scenarios):
    return build_split_plan(scenarios, holdout_families=["execution-sync"])


def test_quality_fixture_scenarios_are_independent_atomic_components():
    scenarios = _quality_scenarios()

    assert {
        tuple(component["scenario_ids"])
        for component in _atomic_components(scenarios)
    } == {(scenario.scenario_id,) for scenario in scenarios}


def _internal_quality_fixture():
    scenarios = _quality_scenarios()
    spec = make_spec()
    split_plan = _quality_split_plan(scenarios)
    strategies = {
        family: REFERENCE_STRATEGIES[family]
        for family in {scenario.family for scenario in scenarios}
    }
    internal_bundle = api.build_package(
        scenarios,
        spec,
        ref_id="faultsrc-internal-quality-test",
        strategies=strategies,
        split_plan=split_plan,
        project_public=False,
    )
    shipped = copy.deepcopy(internal_bundle)
    api.project_public_surface(
        shipped,
        task_families={
            scenario.scenario_id: scenario.family for scenario in scenarios
        },
    )
    api.attach_oracle_sidecars(shipped, scenarios)
    effective = variants.perturb_holdout(scenarios, split_plan)
    return scenarios, spec, split_plan, internal_bundle, shipped, effective


def _jsonl_rows(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line]


def _jsonl_bytes(rows):
    return b"".join(
        (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        for row in rows
    )


def test_quality_report_uses_internal_bundle_for_generated_task_gates():
    scenarios, spec, split_plan, internal_bundle, shipped, effective = (
        _internal_quality_fixture()
    )

    public = quality.build_quality_report(
        effective,
        spec,
        shipped,
        split_plan,
        internal_bundle=internal_bundle,
        counterfactual_report=counterfactual.run_catalog(effective),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": shipped.asset_sha256,
        },
    )["public"]
    gates = {gate["gate"]: gate for gate in public["gates"]}

    family_count = len({scenario.family for scenario in scenarios})
    assert gates["Solvability"]["applicable_total"] == family_count
    assert gates["Solvability"]["passed"] == family_count
    assert gates["AntiMemorization"]["applicable_total"] == 1
    assert gates["AntiMemorization"]["passed"] == 1


def test_quality_report_marks_each_gate_with_its_frozen_data_basis():
    _ = _internal_quality_fixture()
    scenarios, spec, split_plan, internal_bundle, shipped, effective = _

    public = quality.build_quality_report(
        effective,
        spec,
        shipped,
        split_plan,
        internal_bundle=internal_bundle,
        counterfactual_report=counterfactual.run_catalog(effective),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": shipped.asset_sha256,
        },
    )["public"]
    gates = {gate["gate"]: gate for gate in public["gates"]}

    assert set(gates) == set(readiness.GATE_DATA_BASIS)
    for name, basis in readiness.GATE_DATA_BASIS.items():
        assert gates[name]["data_basis"] == basis


def test_final_quality_report_rejects_degraded_split_quota():
    _ = _internal_quality_fixture()
    scenarios, spec, split_plan, internal_bundle, shipped, effective = _
    assert split_plan["quota_policy"] == "degraded"

    public = quality.build_quality_report(
        effective,
        spec,
        shipped,
        split_plan,
        internal_bundle=internal_bundle,
        counterfactual_report=counterfactual.run_catalog(effective),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": shipped.asset_sha256,
        },
        release_mode="final",
    )["public"]
    gates = {gate["gate"]: gate for gate in public["gates"]}

    for name in ("AntiMemorization", "SplitIndependence"):
        assert gates[name]["passed"] == 0
        assert gates[name]["failed"] == 1
        assert "quota_policy" in gates[name]["basis"]


def test_quality_report_blocks_g2_for_coordinate_only_source_anchors():
    _ = _internal_quality_fixture()
    scenarios, spec, split_plan, internal_bundle, shipped, effective = _

    public = quality.build_quality_report(
        effective,
        spec,
        shipped,
        split_plan,
        internal_bundle=internal_bundle,
        counterfactual_report=counterfactual.run_catalog(effective),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": shipped.asset_sha256,
        },
    )["public"]
    mechanism = next(
        gate for gate in public["gates"] if gate["gate"] == "AnchorMechanism"
    )
    source_anchor_count = sum(
        step.evidence.kind == "source_anchor"
        for scenario in effective
        for step in scenario.chain.steps
    )

    assert mechanism["applicable_total"] == source_anchor_count
    assert mechanism["failed"] == source_anchor_count
    assert mechanism["pass_rate"] == 0.0
    assert mechanism["proof_classes"] == {
        "mechanism": 0,
        "coordinate-only": source_anchor_count,
        "external": 0,
    }
    assert public["quality_levels"]["G2"] == "conditional"


def test_quality_report_closes_the_frozen_scoring_rubric():
    _ = _internal_quality_fixture()
    scenarios, spec, split_plan, internal_bundle, shipped, effective = _

    public = quality.build_quality_report(
        effective,
        spec,
        shipped,
        split_plan,
        internal_bundle=internal_bundle,
        counterfactual_report=counterfactual.run_catalog(effective),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": shipped.asset_sha256,
        },
    )["public"]
    closure = next(
        gate for gate in public["gates"] if gate["gate"] == "ScoreClosure"
    )

    assert closure["input_total"] == 2 * len(effective)
    assert closure["passed"] == 2 * len(effective)
    assert closure["failed"] == 0
    assert closure["pass_rate"] == 1.0


def test_quality_report_marks_generated_task_gates_not_applicable_without_internal_bundle():
    _ = _internal_quality_fixture()
    scenarios, spec, split_plan, _, shipped, effective = _

    public = quality.build_quality_report(
        effective,
        spec,
        shipped,
        split_plan,
        counterfactual_report=counterfactual.run_catalog(effective),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": shipped.asset_sha256,
        },
    )["public"]
    gates = {gate["gate"]: gate for gate in public["gates"]}

    for gate_name in ("Solvability", "AntiMemorization"):
        gate = gates[gate_name]
        assert gate["applicable_total"] == 0
        assert gate["not_applicable"] > 0
        assert gate["pass_rate"] is None
        assert gate["failed"] == 0
        assert "internal" in gate["basis"].lower()
    assert gates["SplitIndependence"]["pass_rate"] == 1.0
    assert "status=passed" in gates["SplitIndependence"]["basis"]


def test_passed_near_duplicate_review_allows_split_independence():
    _ = _internal_quality_fixture()
    scenarios, spec, split_plan, internal_bundle, shipped, effective = _
    assert (
        split_plan["holdout_independence"]["near_duplicate_review"]["status"]
        == "passed"
    )

    report = quality.build_quality_report(
        effective,
        spec,
        shipped,
        split_plan,
        internal_bundle=internal_bundle,
        counterfactual_report=counterfactual.run_catalog(effective),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": shipped.asset_sha256,
        },
    )
    public = report["public"]
    independence = next(
        gate
        for gate in public["gates"]
        if gate["gate"] == "SplitIndependence"
    )

    assert independence["passed"] == 1
    assert independence["failed"] == 0
    assert independence["pass_rate"] == 1.0
    assert "status=passed" in independence["basis"]


def test_failed_or_missing_near_duplicate_review_fails_closed():
    _ = _internal_quality_fixture()
    scenarios, spec, split_plan, internal_bundle, shipped, effective = _

    for review in (
        {
            "status": "failed",
            "cross_split_matches": [{"splits": ["search_train", "holdout"]}],
        },
        {},
    ):
        changed = copy.deepcopy(split_plan)
        changed["holdout_independence"]["near_duplicate_review"] = review
        public = quality.build_quality_report(
            effective,
            spec,
            shipped,
            changed,
            internal_bundle=internal_bundle,
            counterfactual_report=counterfactual.run_catalog(effective),
            determinism={
                "builds": 2,
                "identical": True,
                "asset_sha256": shipped.asset_sha256,
            },
        )["public"]
        independence = next(
            gate
            for gate in public["gates"]
            if gate["gate"] == "SplitIndependence"
        )

        assert independence["passed"] == 0
        assert independence["failed"] == 1
        assert independence["pass_rate"] == 0.0
        assert "block" in independence["basis"].lower()
        assert any(
            "SplitIndependence" in blocker
            for blocker in public["publication_readiness"]["blockers"]
        )


def test_quality_report_reads_leakage_from_shipped_bundle_not_internal():
    scenarios, spec, split_plan, internal_bundle, shipped, effective = (
        _internal_quality_fixture()
    )
    rows = _jsonl_rows(shipped.files["fs/snapshot.jsonl"])
    rows[0]["content"] += "\n" + scenarios[0].causal_summary
    shipped.files["fs/snapshot.jsonl"] = _jsonl_bytes(rows)

    public = quality.build_quality_report(
        effective,
        spec,
        shipped,
        split_plan,
        internal_bundle=internal_bundle,
        counterfactual_report=counterfactual.run_catalog(effective),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": shipped.asset_sha256,
        },
    )["public"]
    leakage = next(
        gate for gate in public["gates"] if gate["gate"] == "Leakage"
    )

    assert leakage["failed"] >= 1
    assert leakage["pass_rate"] < 1.0


def test_quality_report_and_data_card_use_manifest_product_name():
    _ = _report()
    bundle, report = _
    bundle.manifest["productName"] = "Reviewed Fault Environment"

    public = quality.build_quality_report(
        [identifiable_scenario(), ambiguous_scenario()],
        make_spec(),
        bundle,
        None,
        counterfactual_report=counterfactual.run_catalog(
            [identifiable_scenario(), ambiguous_scenario()]
        ),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": bundle.asset_sha256,
        },
    )["public"]
    card = quality.build_data_card(public, make_spec())

    assert public["product"]["name"] == "Reviewed Fault Environment"
    assert card.startswith("# Reviewed Fault Environment ")
    assert "S0" not in card
    assert "G3" in card


def test_quality_product_name_falls_back_from_contract_without_phase_label():
    _ = _report()
    bundle, report = _

    assert report["public"]["product"]["name"] == "Ascend-FaultBench"
    card = quality.build_data_card(report["public"], make_spec())
    assert "S0" not in card


def test_quality_product_name_prefers_nested_manifest_product():
    scenarios = _quality_scenarios()
    split_plan = _quality_split_plan(scenarios)
    bundle = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-quality-nested-product-test",
        split_plan=split_plan,
    )
    bundle.manifest["product"] = {"name": "Nested Product Name"}
    public = quality.build_quality_report(
        scenarios,
        make_spec(),
        bundle,
        split_plan,
        counterfactual_report=counterfactual.run_catalog(scenarios),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": bundle.asset_sha256,
        },
    )["public"]

    assert public["product"]["name"] == "Nested Product Name"


def test_quality_product_name_uses_neutral_fallback_for_unknown_contract():
    scenarios = _quality_scenarios()
    split_plan = _quality_split_plan(scenarios)
    bundle = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-quality-unknown-contract-test",
        split_plan=split_plan,
    )
    bundle.manifest["result_contract"] = "unknown-result-contract"
    public = quality.build_quality_report(
        scenarios,
        make_spec(),
        bundle,
        split_plan,
        counterfactual_report=counterfactual.run_catalog(scenarios),
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": bundle.asset_sha256,
        },
    )["public"]
    card = quality.build_data_card(public, make_spec())

    assert public["product"]["name"] == "Ascend Fault Environment"
    assert card.startswith("# Ascend Fault Environment ")
    assert "S0" not in card


def test_neutral_quality_report_scans_available_public_surfaces():
    _ = _report()
    bundle, report = _

    leakage = next(
        gate for gate in report["public"]["gates"] if gate["gate"] == "Leakage"
    )

    assert leakage["failed"] == 0
    assert leakage["pass_rate"] == 1.0
    assert "replay/replay.jsonl" not in leakage["basis"]


def test_data_card_describes_surface_neutral_core_and_optional_terminal_projection():
    _ = _report()
    bundle, report = _

    card = quality.build_data_card(report["public"], make_spec())

    assert "surface-neutral 核心公开包" in card
    assert "tasks.jsonl" in card
    assert "证据快照 fs/snapshot.jsonl" in card
    assert "公开审计清单" in card
    assert "faultsrc-diagnosis-v1 诊断结果契约" in card
    assert "provenance/quality" in card
    assert "可选 terminal 执行投影" in card
    assert "不属于 surface-neutral 核心公开包" in card
    assert "公开包：tasks.jsonl、证据快照、replay 视图与工具目录" not in card


def test_data_card_labels_version_as_internal_ledger_epoch():
    _ = _report()
    bundle, report = _

    card = quality.build_data_card(report["public"], make_spec())

    assert "内部账本 epoch" in card
    assert "不参与包选择" in card
    assert "version：" not in card
