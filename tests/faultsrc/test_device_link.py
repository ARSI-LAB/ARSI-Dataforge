"""S1 second batch: device-link family on pinned cann/driver (design §3.5/§7.2).

Six scenarios over two verified driver entry codes (EL0020 device occupied by
multiple containers, EL0018 HDC host-memory allocation failure), four new
method-level root types plus the reused host_memory_exhausted. All source
anchors must resolve against the pinned driver clone; the combined S0+S1
catalog (31 scenarios) must pass the stage-aware budget gate and release entry.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from tests.faultsrc.pin_roots import pinned_repo

import pytest

from data_designer.pipelines.faultsrc import fd_layout, release
from data_designer.pipelines.faultsrc.error_sites import grade_for_anchor_kinds
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_FAMILIES,
    S0_VOCAB,
    S0_VERIFIED_CREDENTIALS,
    S1_ENVIRONMENTAL_ROOT_TYPES,
    S1_FAMILIES,
    S1_VOCAB,
    S1B2_ENVIRONMENTAL_ROOT_TYPES,
    S1B2_ERROR_ANCHORS,
    S1B2_FAMILIES,
    S1B2_ROOT_CAUSE_ANCHORS,
    S1B2_STRATEGIES,
    S1B2_VOCAB,
    make_s1b2_spec,
)
from data_designer.pipelines.faultsrc.scenarios.catalog import validate_s1_catalog
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import (
    inner_runtime_scenarios,
    validate_s1_batch,
)
from data_designer.pipelines.faultsrc.scenarios.device_link import device_link_scenarios
from data_designer.pipelines.faultsrc.split import build_split_plan
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.batch_manifest_expectations import expected_s1_count_through
from tests.faultsrc.fixtures import assert_logical_split_isolation

NEW_ROOT_TYPES = (
    "device_share_not_enabled",
    "stale_process_holding_device",
    "hdc_buffer_leak",
    "hdc_huge_page_exhaustion",
)


def test_s1b2_vocab_extends_s1_with_four_new_root_types():
    assert set(S1B2_VOCAB["root_cause_types"]) == set(S1_VOCAB["root_cause_types"]) | set(NEW_ROOT_TYPES)
    assert len(S1B2_VOCAB["root_cause_types"]) == 32
    assert S1B2_VOCAB["root_cause_targets"] == S0_VOCAB["root_cause_targets"]
    assert S1B2_VOCAB["locations"] == S0_VOCAB["locations"]


def test_s1b2_families_append_device_link():
    assert S1B2_FAMILIES == S1_FAMILIES + ("device-link",)


def test_s1b2_entry_codes_have_source_and_doc_anchors():
    for code in ("EL0020", "EL0018"):
        anchors = S1B2_ERROR_ANCHORS[code]
        kinds = [anchor.validate().kind for anchor in anchors]
        assert "source_anchor" in kinds, code
        assert "doc_anchor" in kinds, code
        assert grade_for_anchor_kinds(kinds) == "source-anchored", code


def test_s1b2_source_anchors_reference_verified_driver_repo():
    for code, anchors in S1B2_ERROR_ANCHORS.items():
        for anchor in anchors:
            if anchor.kind == "source_anchor":
                assert anchor.repo == "cann/driver", (code, anchor.repo)
                assert anchor.repo in S0_VERIFIED_CREDENTIALS
                assert isinstance(anchor.line, int) and anchor.line > 0, anchor.file
                assert anchor.function.strip(), anchor.file


def test_s1b2_root_cause_anchors_cover_new_types():
    assert set(NEW_ROOT_TYPES) <= set(S1B2_ROOT_CAUSE_ANCHORS)
    # host_memory_exhausted is reused from batch 1 but re-anchored on the driver
    # host-memory evidence site for this batch.
    assert "host_memory_exhausted" in S1B2_ROOT_CAUSE_ANCHORS
    for root_type, anchor in S1B2_ROOT_CAUSE_ANCHORS.items():
        anchor.validate()
        if root_type == "device_share_not_enabled":
            # Environmental root: the share-enable flag is a device config state,
            # not a single source line; the DCMI share-enable doc is the fallback.
            assert anchor.kind == "doc_anchor", root_type
        else:
            assert anchor.kind == "source_anchor", root_type
            assert anchor.repo == "cann/driver", root_type


def test_s1b2_environmental_allowlist_adds_only_device_share():
    assert set(S1B2_ENVIRONMENTAL_ROOT_TYPES) == set(S1_ENVIRONMENTAL_ROOT_TYPES) | {
        "device_share_not_enabled"
    }


def test_s1b2_scenarios_validate_against_s1b2_spec():
    scenarios = device_link_scenarios()
    assert len(scenarios) == 6
    spec = make_s1b2_spec()
    for scenario in scenarios:
        assert scenario.family == "device-link"
        assert scenario.track == "diagnosis-static"
        assert scenario.evidence_grade == "source-anchored"
        validate_scenario(scenario, spec)


def test_s1b2_batch_budget_per_code():
    scenarios = device_link_scenarios()
    validate_s1_batch(scenarios, make_s1b2_spec())
    by_code: dict[str, list] = {}
    for scenario in scenarios:
        for code in scenario.symptom["entry_codes"]:
            by_code.setdefault(code, []).append(scenario)
    assert {code: len(group) for code, group in by_code.items()} == {"EL0020": 3, "EL0018": 3}
    for code, group in by_code.items():
        roots = {
            root
            for scenario in group
            for root in scenario.root_cause.types
        }
        assert len(roots) >= 2, (code, roots)
    assert {s.difficulty for s in scenarios} >= {"L1", "L2", "L3"}


def test_combined_catalog_passes_s1_gate_through_b2():
    combined = (
        list(build_scenarios())
        + list(inner_runtime_scenarios())
        + list(device_link_scenarios())
    )
    assert len(combined) == len(build_scenarios()) + expected_s1_count_through("S1-B2")
    validate_s1_catalog(combined, make_s1b2_spec())


def test_s1b2_strategy_is_method_level():
    text = S1B2_STRATEGIES["device-link"]
    assert "EL0020" in text and "EL0018" in text
    assert "insufficient_evidence" in text
    for scenario in device_link_scenarios():
        assert scenario.scenario_id not in text


def test_s1b2_counterfactual_fixtures_all_pass():
    from data_designer.pipelines.faultsrc import counterfactual

    report = counterfactual.run_catalog(device_link_scenarios())
    assert report["summary"]["failed"] == 0, [
        (record["scenario_id"], fixture["fixture_id"], fixture.get("detail"))
        for record in report["records"]
        for fixture in record["fixtures"]
        if not fixture["passed"]
    ]
    assert report["summary"]["unexecuted"] == 0


def test_s1b2_anchors_resolve_against_pinned_clone():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    root = pinned_repo("driver")
    if not root.is_dir():
        pytest.skip("pinned driver clone is not configured or unavailable")
    anchors = [
        a
        for group in S1B2_ERROR_ANCHORS.values()
        for a in group
        if a.kind == 'source_anchor'
    ]
    anchors.extend(a for a in S1B2_ROOT_CAUSE_ANCHORS.values() if a.kind == "source_anchor")
    for anchor in anchors:
        resolve_source_anchor(anchor, root)


def test_intermediate_combined_split_uses_degraded_quota_policy():
    combined = (
        list(build_scenarios())
        + list(inner_runtime_scenarios())
        + list(device_link_scenarios())
    )
    plan = build_split_plan(
        combined,
        holdout_families=("execution-sync",),
        strict_quotas=False,
    )
    assert plan["quota_policy"] == "degraded"
    assert plan["quota_audit"]["status"] == "degraded"
    listed = [
        scenario_id
        for split in ("search_train", "validation", "holdout")
        for scenario_id in plan[split]
    ]
    assert len(listed) == len(set(listed)) == len(combined)
    assert set(listed) == {scenario.scenario_id for scenario in combined}
    device_link = {s.scenario_id for s in device_link_scenarios()}
    assert device_link <= set(plan["search_train"]) | set(plan["validation"])
    assert_logical_split_isolation(combined, plan)


def test_release_accepts_combined_catalog_validator_override(tmp_path):
    combined = (
        list(build_scenarios())
        + list(inner_runtime_scenarios())
        + list(device_link_scenarios())
    )
    spec = make_s1b2_spec()
    plan = build_split_plan(
        combined,
        holdout_families=("execution-sync",),
        strict_quotas=False,
    )
    evidence = {
        "schemaVersion": 1,
        "reviewer": "independent-test-reviewer",
        "reviewedAt": "2026-11-26",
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
        ref_id="faultsrc-s1b2-test",
        version=1,
        strategies=S1B2_STRATEGIES,
        split_plan=plan,
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=str(evidence_path),
        catalog_validator=validate_s1_catalog,
    )
    assert result["determinism"]["identical"] is True
    written = json.loads((target / "quality_report.json").read_text(encoding="utf-8"))
    coverage_gate = next(g for g in written["gates"] if g["gate"] == "Coverage")
    assert coverage_gate["passed"] == 1


# ---------------------------------------------------------------------------
# EL0018 reconstruction fidelity (expert review P1/P2/P3 on el0018.002/003)
# ---------------------------------------------------------------------------

# Every EL0018 report site in the pinned clone passes one of these function
# strings to hdc_report_out_of_mem_err_msg (hdc_server.c:51/:165,
# hdc_core.c:1510, hdc_client.c:86 __func__; the ub paths report small fixed
# structs and are not used by this batch).
REAL_EL0018_TRIGGERS = {
    "drvHdcServerCreate",
    "drvHdcSessionAccept",
    "halHdcRecvEx",
    "drvHdcClientCreate",
}

_EL0018_LINE = re.compile(r"\](\w+) failed\. Failed to allocate (\d+) bytes")
_TOTAL_STATS = re.compile(
    r"Get total mem_information\. \(alloc_count=(\d+); free_count=(\d+); "
    r"alloc_size=(\d+) B; free_size=(\d+) B\)"
)
_SYS_MEM = re.compile(r"MemTotal=(\d+); MemFree=(\d+); Buffers=(\d+); HugeFree=(\d+)")


def _scenario(tid: str):
    return next(s for s in device_link_scenarios() if s.scenario_id == tid)


def _file(scenario, basename: str) -> str:
    suffix = "/" + fd_layout.fd_relative_path(scenario.scenario_id, basename)
    return next(text for path, text in scenario.evidence_files.items()
                if path.endswith(suffix))


def _el0018_requests(scenario):
    return [
        (func, int(size))
        for name, text in scenario.evidence_files.items()
        if fd_layout.is_host_plog(name)
        for func, size in _EL0018_LINE.findall(text)
    ]


def test_el0018_entry_functions_are_real_trigger_points():
    for scenario in device_link_scenarios():
        if "EL0018" not in scenario.symptom["entry_codes"]:
            continue
        requests = _el0018_requests(scenario)
        assert requests, scenario.scenario_id
        for func, _size in requests:
            assert func in REAL_EL0018_TRIGGERS, (scenario.scenario_id, func)


def test_no_fabricated_hdc_api_names_in_any_scenario_text():
    for scenario in device_link_scenarios():
        text = "\n".join(scenario.evidence_files.values())
        text += "\n".join(scenario.removal.removed_content.values())
        text += scenario.causal_summary
        assert "drvHdcBufAlloc" not in text, scenario.scenario_id
        assert "drvHdcBufFree" not in text, scenario.scenario_id


def test_dl005_memfree_tracks_unfreed_buffer_accounting():
    scenario = _scenario("fault.driver.el0018.002")
    stats = _TOTAL_STATS.findall(_file(scenario, "hdc-mem-stats.txt"))
    meminfo = _SYS_MEM.findall(_file(scenario, "host-meminfo.txt"))
    assert len(stats) == len(meminfo) == 3
    baseline_free_mb = 180000
    for (ac, fc, asz, fsz), (mt, mf, _buf, _hf) in zip(stats, meminfo):
        ac, fc, asz, fsz, mt, mf = (int(v) for v in (ac, fc, asz, fsz, mt, mf))
        assert mt == 262144
        assert asz == ac * 2097152 and fsz == fc * 2097152
        # Each unfreed 2 MB HDC buffer removes 2 MB from system MemFree.
        assert mf == baseline_free_mb - (ac - fc) * 2, (ac, fc, mf)
    final_free_mb = int(meminfo[-1][1])
    _ = _el0018_requests(scenario)
    (_func, request_bytes), = _
    assert request_bytes // 1048576 > final_free_mb, (request_bytes, final_free_mb)


def test_el0018_002_chain_proves_allocation_free_accounting_and_el0018_report():
    scenario = _scenario("fault.driver.el0018.002")
    anchors = [
        (step.evidence.file, step.evidence.line, step.evidence.function)
        for step in scenario.chain.steps
    ]

    assert anchors[0] == (
        "src/ascend_hal/hdc/common/hdc_core.c",
        974,
        "drvHdcMallocEx",
    )
    assert anchors[1] == (
        "src/ascend_hal/hdc/common/hdc_core.c",
        1026,
        "drvHdcFreeEx",
    )
    assert anchors[2] == (
        "src/ascend_hal/hdc/common/hdc_core.c",
        659,
        "hdc_report_out_of_mem_err_msg",
    )
    removed = scenario.removal.removed_content["hdc-alloc-callsite"]
    assert "returns without drvHdcFreeEx" not in removed
    assert "alloc accounting" in removed


def test_dl006_el0018_request_exceeds_available_memory():
    scenario = _scenario("fault.driver.el0018.003")
    meminfo = _SYS_MEM.findall(_file(scenario, "host-meminfo.txt"))
    assert meminfo
    final_free_mb = int(meminfo[-1][1])
    _ = _el0018_requests(scenario)
    (_func, request_bytes), = _
    assert request_bytes // 1048576 > final_free_mb, (request_bytes, final_free_mb)


def test_dl006_no_success_log_at_el0018_report_site():
    scenario = _scenario("fault.driver.el0018.003")
    for name, text in scenario.evidence_files.items():
        for line in text.splitlines():
            if "hdc_core.c:659" in line:
                assert "[INFO]" not in line and "success" not in line, (name, line)


def test_dl006_huge_pool_accounting_explains_missing_ram():
    scenario = _scenario("fault.driver.el0018.003")
    assert any(p.endswith("/host-hugepage-info.txt") for p in scenario.evidence_files)
    huge = _file(scenario, "host-hugepage-info.txt")
    total = int(re.search(r"HugePages_Total:\s*(\d+)", huge).group(1))
    free = int(re.search(r"HugePages_Free:\s*(\d+)", huge).group(1))
    page_kb = int(re.search(r"Hugepagesize:\s*(\d+) kB", huge).group(1))
    pool_mb = total * page_kb // 1024
    mt, mf, buffers, _hf = (
        int(v)
        for v in _SYS_MEM.findall(_file(scenario, 'host-meminfo.txt'))[-1]
    )
    assert free == 0
    assert pool_mb >= mt * 9 // 10, (pool_mb, mt)
    # Outside the huge pool only a small remainder (kernel, buffers, job) is left.
    assert mt - pool_mb - mf - buffers < 2000, (mt, pool_mb, mf, buffers)
    # HDC's own accounting stays balanced: the leak hypothesis is excluded.
    for ac, fc, _asz, _fsz in _TOTAL_STATS.findall(_file(scenario, "hdc-mem-stats.txt")):
        assert ac == fc, (ac, fc)


def test_dl006_absence_rules_out_external_rss_process():
    scenario = _scenario("fault.driver.el0018.003")
    assert "no-large-rss-process" in scenario.removal.absence_signals
    assert "rank-2-normal-page-exhaustion" not in scenario.removal.absence_signals


def test_dl004_small_huge_pool_witness_rules_out_huge_lock():
    scenario = _scenario("fault.driver.el0018.001")
    assert any(p.endswith("/host-hugepage-info.txt") for p in scenario.evidence_files)
    huge = _file(scenario, "host-hugepage-info.txt")
    total = int(re.search(r"HugePages_Total:\s*(\d+)", huge).group(1))
    page_kb = int(re.search(r"Hugepagesize:\s*(\d+) kB", huge).group(1))
    pool_mb = total * page_kb // 1024
    mt, mf, buffers, _hf = (
        int(v)
        for v in _SYS_MEM.findall(_file(scenario, 'host-meminfo.txt'))[-1]
    )
    # A 1 GB pool cannot account for the ~256 GB of missing host RAM.
    assert pool_mb < (mt - mf - buffers) // 10, (pool_mb, mt, mf, buffers)
    assert any(clue.id == "ev.host.huge_pool_small" for clue in scenario.removal.retained_clues)


def test_dl001_public_evidence_exposes_disabled_share_flag():
    scenario = _scenario("fault.driver.el0020.001")
    share_evidence = _file(scenario, "device-share-config.txt")
    assert "enable_flag=0" in share_evidence
    assert "job-worker-0" in share_evidence
    assert "job-worker-0b" in share_evidence
    assert any(
        clue.id == "ev.rank0.share_disabled"
        for clue in scenario.removal.retained_clues
    )


def test_dl004_balanced_hdc_accounting_rules_out_buffer_leak():
    scenario = _scenario("fault.driver.el0018.001")
    stats = _TOTAL_STATS.findall(_file(scenario, "hdc-mem-stats.txt"))
    assert stats
    for alloc_count, free_count, alloc_size, free_size in stats:
        assert alloc_count == free_count
        assert alloc_size == free_size
    assert any(
        clue.id == "ev.rank0.hdc_stats_balanced"
        for clue in scenario.removal.retained_clues
    )


def test_halhdcrecvex_failures_carry_real_malloc_failed_precursor():
    for tid in ("fault.driver.el0018.002", "fault.driver.el0018.003"):
        scenario = _scenario(tid)
        plog = next(text for path, text in scenario.evidence_files.items()
                    if fd_layout.is_host_plog(path) and "EL0018" in text)
        lines = plog.splitlines()
        idx = next(i for i, line in enumerate(lines) if "EL0018" in line)
        assert idx > 0, tid
        precursor = lines[idx - 1]
        assert "hdc_core.c:1509" in precursor and "Call malloc failed. (sock=" in precursor, tid


def test_el0018_request_exceeds_memfree_plus_reclaimable_buffers():
    # Under heuristic overcommit the kernel may reclaim buffers; the request
    # must exceed MemFree+Buffers so the malloc failure is capacity-sound.
    for tid in ("fault.driver.el0018.002", "fault.driver.el0018.003"):
        scenario = _scenario(tid)
        _mt, mf, buffers, _hf = (
            int(v)
            for v in _SYS_MEM.findall(_file(scenario, 'host-meminfo.txt'))[-1]
        )
        _ = _el0018_requests(scenario)
        (_func, request_bytes), = _
        assert request_bytes // 1048576 > mf + buffers, (tid, request_bytes, mf, buffers)


def test_el0022_host_memory_accounting_is_consistent_and_supports_exhaustion():
    scenario = next(
        scenario
        for scenario in load_recipe("full").catalog_factory()
        if scenario.scenario_id == "fault.driver.el0022.001"
    )
    host_meminfo = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("host-meminfo.txt")
    )
    meminfo = _SYS_MEM.findall(host_meminfo)
    process_text = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("host-process-memory.txt")
    )
    by_minute = {}
    for line in process_text.splitlines()[1:]:
        minute = line.split(":", 1)[0]
        rss = [int(value) for value in re.findall(r"RSS=(\d+)", line)]
        by_minute[minute] = sum(rss)

    assert len(meminfo) == 3
    assert set(by_minute) == {"01", "02", "03"}
    for minute, (total, free, _buffers, _hugetlb) in zip(
        ("01", "02", "03"), meminfo
    ):
        total = int(total)
        free = int(free)
        assert by_minute[minute] <= total - free

    final_free_mb = int(meminfo[-1][1])
    assert final_free_mb <= 32
    assert "MemAvailable=0" in host_meminfo
