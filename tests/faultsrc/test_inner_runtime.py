"""S1 first batch: inner-runtime family on pinned cann/runtime (design §3.5/§7.2).

Six scenarios over two verified entry codes (ACL 207001 memory allocation,
EE1023 stream resource), six new method-level root types. All source anchors
must resolve against the pinned runtime clone; the combined S0+S1 catalog must
pass the stage-aware budget gate and release entry.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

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
        roots = {
            root
            for scenario in group
            for root in scenario.root_cause.types
        }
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

    root = pinned_repo("runtime")
    if not root.is_dir():
        pytest.skip("pinned runtime clone is not configured or unavailable")
    anchors = [
        a
        for group in S1_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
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


@lru_cache(maxsize=1)
def _full_catalog_by_id():
    from data_designer.pipelines.faultsrc.recipe import load_recipe

    return {
        scenario.scenario_id: scenario
        for scenario in load_recipe("full").catalog_factory()
    }


def _resolve_pinned_runtime_anchor(anchor):
    from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    root = pinned_repo("runtime")
    if not root.is_dir():
        pytest.skip("pinned runtime clone is not configured or unavailable")
    resolve_source_anchor(
        anchor,
        root,
        commit=load_pin_entries()["cann/runtime"]["commit"],
    )


@pytest.mark.parametrize(
    ("scenario_id", "rank", "node", "peer_ranks"),
    [
        (
            "fault.cann.mem207001.003",
            "rank-2",
            "node-b",
            ("rank-0", "rank-1", "rank-3"),
        ),
        (
            "fault.cann.mem207001.201",
            "rank-3",
            "node-d",
            ("rank-1", "rank-2", "rank-4"),
        ),
    ],
)
def test_mem207001_huge_only_tasks_show_device_hbm_policy_and_healthy_peers(
    scenario_id, rank, node, peer_ranks
):
    scenario = _full_catalog_by_id()[scenario_id]
    root_step = scenario.chain.steps[0]

    assert (
        root_step.evidence.repo,
        root_step.evidence.file,
        root_step.evidence.line,
        root_step.evidence.function,
        root_step.evidence.expected_text,
    ) == (
        "cann/runtime",
        "src/runtime/api/impl/api_impl_memory.cc",
        355,
        "ApiImpl::DevMalloc",
        "} else if (policy == RT_MEM_MALLOC_HUGE_ONLY) {",
    )
    _resolve_pinned_runtime_anchor(root_step.evidence)

    catalog = {entry["id"]: entry for entry in scenario.evidence_catalog}
    non_empty_paths = [
        entry['path']
        for entry in scenario.evidence_catalog
        if entry['path']
    ]
    assert len(non_empty_paths) == len(set(non_empty_paths))

    policy_entry = next(
        entry
        for entry in scenario.evidence_catalog
        if entry["path"].endswith("/configs/malloc-policy.json")
    )
    assert policy_entry["kind"] == "config"
    assert json.loads(scenario.evidence_files[policy_entry["path"]]) == {
        "allocator_policy": "ACL_MEM_MALLOC_HUGE_ONLY",
        "driver_page_flag": "MEM_PAGE_HUGE",
        "host_hugetlb_pool_required": False,
        "huge_only": True,
        "node": node,
        "rank": rank,
        "runtime_policy": "RT_MEMORY_POLICY_HUGE_PAGE_ONLY",
        "target_memory": "device_hbm",
    }

    host_text = scenario.evidence_files[
        catalog["ev.host.hugepage_pool"]["path"]
    ]
    assert "host hugetlb pool" in host_text.lower()
    assert "not runtime device hbm policy" in host_text.lower()
    assert "HugePages_Free: 0" in host_text

    hbm_text = scenario.evidence_files[
        catalog[f"ev.{rank.replace('-', '')}.hbm_free"]["path"]
    ]
    assert "HBM Free: 12.0GB" in hbm_text

    peers = catalog["ev.peers.malloc_ok"]
    peer_text = scenario.evidence_files[peers["path"]]
    assert peer_text.count("rtMalloc success") == len(peer_ranks)
    for peer_rank in peer_ranks:
        assert f"{peer_rank} rtMalloc success" in peer_text
    assert f"{rank} rtMalloc" not in peer_text

    gold_refs = set(scenario.gold_submission()["evidence_refs"])
    assert gold_refs == set(catalog)


def test_ee1023_003_gold_cites_catalogued_peer_stream_health():
    scenario = _full_catalog_by_id()["fault.cann.ee1023.003"]
    catalog = {entry["id"]: entry for entry in scenario.evidence_catalog}

    assert "ev.peers.stream_ok" in catalog
    peer_text = scenario.evidence_files[catalog["ev.peers.stream_ok"]["path"]]
    for peer_rank in ("rank-0", "rank-2", "rank-3"):
        assert f"{peer_rank} stream id alloc success" in peer_text

    gold_refs = set(scenario.gold_submission()["evidence_refs"])
    assert "ev.peers.stream_ok" in gold_refs
    assert gold_refs == set(catalog)


def test_ee1023_003_public_evidence_supports_inference_domain():
    scenario = _full_catalog_by_id()["fault.cann.ee1023.003"]
    catalog = {entry["id"]: entry for entry in scenario.evidence_catalog}
    process_text = scenario.evidence_files[
        catalog["ev.device.foreign_pid_streams"]["path"]
    ]

    assert scenario.root_cause.domains == ("D2",)
    assert "MindIE" in process_text
    assert "inference" in process_text.lower()


def test_rt1013_005_domain_is_uniquely_host_supported():
    scenario = _full_catalog_by_id()["fault.cann.rt1013.005"]
    root_step = scenario.chain.steps[0]

    assert scenario.root_cause.types == ("host_alloc_limit_misconfig",)
    assert scenario.root_cause.domains == ("D6",)
    assert root_step.domain == "D6"
    assert root_step.component == "host"

    proc_path = next(
        path
        for path in scenario.evidence_files
        if path.endswith("/configs/proc-limits.txt")
    )
    proc_text = scenario.evidence_files[proc_path]
    assert "RLIMIT_AS" in proc_text
    assert "limit_source: host_process_rlimit" in proc_text
    assert "Max address space 16777216 16777216 kB" in proc_text

    host_text = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("/environment_check/host-meminfo.txt")
    )
    hbm_text = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("/environment_check/npu-smi-memory.txt")
    )
    assert "MemFree: 199229440 kB" in host_text
    assert "HBM Free: 30.0GB" in hbm_text

    public_text = "\n".join(
        (
            scenario.causal_summary,
            json.dumps(scenario.symptom, sort_keys=True),
            *scenario.evidence_files.values(),
            *(
                json.dumps(entry, sort_keys=True)
                for entry in scenario.evidence_catalog
            ),
        )
    ).lower()
    assert "job-launcher" not in public_text
    assert "launch wrapper revision" not in public_text
    assert "ev.rank2.proc_limits" in scenario.gold_submission()["evidence_refs"]
