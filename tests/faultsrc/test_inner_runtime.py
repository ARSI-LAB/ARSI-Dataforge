"""S1 first batch: inner-runtime family on pinned cann/runtime (design §3.5/§7.2).

Six scenarios over two verified entry codes (ACL 207001 memory allocation,
EE1023 stream resource), six new method-level root types. All source anchors
must resolve against the pinned runtime clone; the combined S0+S1 catalog must
pass the stage-aware budget gate and release entry.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import release
from data_designer.pipelines.faultsrc.error_sites import grade_for_anchor_kinds
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_FAMILIES,
    S0_VOCAB,
    S0_VERIFIED_CREDENTIALS,
    S1_ERROR_ANCHORS,
    S1_FAMILIES,
    S1_ROOT_CAUSE_ANCHORS,
    S1_STRATEGIES,
    S1_VOCAB,
    make_s1_spec,
)
from data_designer.pipelines.faultsrc.scenarios.catalog import validate_s1_catalog
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import (
    inner_runtime_scenarios,
    validate_s1_batch,
)
from data_designer.pipelines.faultsrc.split import build_split_plan
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.batch_manifest_expectations import expected_s1_count_through

NEW_ROOT_TYPES = (
    "device_memory_exhausted",
    "host_memory_exhausted",
    "huge_page_policy_misconfig",
    "stream_leak",
    "stream_overprovision",
    "stream_resource_contention",
)


def test_s1_vocab_extends_s0_with_six_new_root_types():
    assert set(S1_VOCAB["root_cause_types"]) == set(S0_VOCAB["root_cause_types"]) | set(NEW_ROOT_TYPES)
    assert S1_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1_VOCAB["locations"] == S0_VOCAB["locations"]


def test_s1_families_append_inner_runtime():
    assert S1_FAMILIES == S0_FAMILIES + ("inner-runtime",)


def test_s1_entry_codes_have_source_and_doc_anchors():
    for code in ("207001", "EE1023"):
        anchors = S1_ERROR_ANCHORS[code]
        kinds = [anchor.validate().kind for anchor in anchors]
        assert "source_anchor" in kinds, code
        assert "doc_anchor" in kinds, code
        assert grade_for_anchor_kinds(kinds) == "source-anchored", code


def test_s1_source_anchors_reference_verified_runtime_repo():
    for code, anchors in S1_ERROR_ANCHORS.items():
        for anchor in anchors:
            if anchor.kind == "source_anchor":
                assert anchor.repo == "cann/runtime", (code, anchor.repo)
                assert anchor.repo in S0_VERIFIED_CREDENTIALS
                assert isinstance(anchor.line, int) and anchor.line > 0, anchor.file
                assert anchor.function.strip(), anchor.file


def test_s1_root_cause_anchors_cover_new_types():
    assert set(S1_ROOT_CAUSE_ANCHORS) == set(NEW_ROOT_TYPES)
    for root_type, anchor in S1_ROOT_CAUSE_ANCHORS.items():
        anchor.validate()
        if root_type == "stream_resource_contention":
            # Environmental root: co-located process occupancy has no single
            # source line; the FAQ multi-process section is the doc fallback.
            assert anchor.kind == "doc_anchor", root_type
        else:
            assert anchor.kind == "source_anchor", root_type
            assert anchor.repo == "cann/runtime", root_type


def test_s1_scenarios_validate_against_s1_spec():
    scenarios = inner_runtime_scenarios()
    assert len(scenarios) == 6
    spec = make_s1_spec()
    for scenario in scenarios:
        assert scenario.family == "inner-runtime"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        validate_scenario(scenario, spec)


def test_s1_batch_budget_per_code():
    scenarios = inner_runtime_scenarios()
    validate_s1_batch(scenarios, make_s1_spec())
    by_code: dict[str, list] = {}
    for scenario in scenarios:
        for code in scenario.symptom["entry_codes"]:
            by_code.setdefault(code, []).append(scenario)
    assert {code: len(group) for code, group in by_code.items()} == {"207001": 3, "EE1023": 3}
    for code, group in by_code.items():
        roots = {root for scenario in group for root in scenario.root_cause.types}
        assert len(roots) >= 2, (code, roots)
    assert {s.difficulty for s in scenarios} >= {"L1", "L2", "L3"}


def test_combined_catalog_passes_s1_gate():
    combined = list(build_scenarios()) + list(inner_runtime_scenarios())
    assert len(combined) == len(build_scenarios()) + expected_s1_count_through("S1-B1")
    validate_s1_catalog(combined, make_s1_spec())


def test_s1_strategy_is_method_level():
    text = S1_STRATEGIES["inner-runtime"]
    assert "207001" in text and "EE1023" in text
    assert "insufficient_evidence" in text
    for scenario in inner_runtime_scenarios():
        assert scenario.scenario_id not in text


def test_s1_counterfactual_fixtures_all_pass():
    from data_designer.pipelines.faultsrc import counterfactual

    report = counterfactual.run_catalog(inner_runtime_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1_anchors_resolve_against_pinned_clone():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    root = Path("/tmp/ascend-pins/runtime")
    if not root.is_dir():
        pytest.skip("pinned runtime clone not available at /tmp/ascend-pins/runtime")
    anchors = [a for group in S1_ERROR_ANCHORS.values() for a in group if a.kind == "source_anchor"]
    anchors.extend(a for a in S1_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for anchor in anchors:
        resolve_source_anchor(anchor, root)


def test_combined_split_keeps_s0_holdout_frozen():
    combined = list(build_scenarios()) + list(inner_runtime_scenarios())
    plan = build_split_plan(combined, holdout_families=("execution-sync",))
    s0_plan = build_split_plan(build_scenarios(), holdout_families=("execution-sync",))
    assert plan["holdout"] == s0_plan["holdout"]
    for key in ("search_train", "validation"):
        assert set(s0_plan[key]) <= set(plan[key])
    inner = {s.scenario_id for s in inner_runtime_scenarios()}
    assert inner <= set(plan["search_train"]) | set(plan["validation"])


def test_release_accepts_catalog_validator_override(tmp_path):
    combined = list(build_scenarios()) + list(inner_runtime_scenarios())
    spec = make_s1_spec()
    plan = build_split_plan(combined, holdout_families=("execution-sync",))
    evidence = {
        "schemaVersion": 1,
        "reviewer": "independent-test-reviewer",
        "reviewedAt": "2026-11-25",
        "sampleRate": 1.0,
        "verdicts": [{"taskId": s.scenario_id, "verdict": "pass"} for s in combined],
    }
    evidence_path = tmp_path / "expert_evidence.json"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    target = tmp_path / "release"
    result = release.write_release(
        str(target),
        combined,
        spec,
        ref_id="faultsrc-s1-test",
        version=1,
        strategies=S1_STRATEGIES,
        split_plan=plan,
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=str(evidence_path),
        catalog_validator=validate_s1_catalog,
    )
    assert result["determinism"]["identical"] is True
    written = json.loads((target / "quality_report.json").read_text(encoding="utf-8"))
    coverage_gate = next(g for g in written["gates"] if g["gate"] == "Coverage")
    assert coverage_gate["passed"] == 1
