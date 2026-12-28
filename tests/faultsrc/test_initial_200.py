"""Initial 200-task catalog and 120/40/40 split contract."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import shutil
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import consistency, dedup, variants
from data_designer.pipelines.faultsrc.error_sites import (
    AnchorRef,
    validate_json_anchor_proof,
)
from data_designer.pipelines.faultsrc.package import project_task
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenarios.ascend import S0_ERROR_ANCHORS
from data_designer.pipelines.faultsrc.scenarios.initial_catalog import (
    _apply_spec_extension,
)
from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
    make_s2_combined_spec,
)
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor
from data_designer.pipelines.faultsrc.split import (
    _atomic_components,
    build_split_plan,
    validate_split_plan,
)
from data_designer.pipelines.faultsrc.trace import render_trace_markdown
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.pin_roots import configured_pin_root


EXPECTED_FAMILY_COUNTS = {
    "build-handshake": 15,
    "cluster-attach": 20,
    "device-link": 15,
    "execution-sync": 10,
    "fault-recovery": 75,
    "gang-partial-start": 5,
    "inference-runtime": 10,
    "inner-runtime": 20,
    "operator-exec": 10,
    "ranktable-config": 10,
    "train-infer-integration": 10,
}

EXPECTED_DIFFICULTY_COUNTS = {"L1": 50, "L2": 100, "L3": 50}
TARGET_DOMAINS = {"D1", "D2", "D3", "D4", "D5", "D6", "D7"}

PIN_REPOSITORIES = {
    "ascend-device-plugin": "mind-cluster",
    "ascend-operator": "mind-cluster",
    "cann/hcomm": "hcomm",
    "cann/runtime": "runtime",
    "clusterd": "mind-cluster",
    "MindSpeed-RL": "mindspeed-rl",
}


def _catalog() -> list:
    return list(load_recipe("full").catalog_factory())


def _by_id(catalog: list) -> dict:
    return {scenario.scenario_id: scenario for scenario in catalog}


def _family_counts(catalog: list, task_ids: list[str]) -> Counter[str]:
    by_id = _by_id(catalog)
    return Counter(by_id[task_id].family for task_id in task_ids)


def _pin_root() -> Path:
    root = configured_pin_root()
    if not root.is_dir():
        pytest.skip("source pin root is not configured or unavailable")
    return Path(root)


def _resolve_pinned_anchor(anchor: AnchorRef) -> None:
    pin = load_pin_entries()[anchor.repo]
    resolve_source_anchor(
        anchor,
        _pin_root() / PIN_REPOSITORIES[anchor.repo],
        commit=pin["commit"],
    )


def _pinned_source_text(anchor: AnchorRef) -> str:
    pin = load_pin_entries()[anchor.repo]
    result = subprocess.run(
        [
            shutil.which("git") or "git",
            "-C",
            str(_pin_root() / PIN_REPOSITORIES[anchor.repo]),
            "show",
            f"{pin['commit']}:{anchor.file}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _extension_anchors(entry_code: str) -> list[dict]:
    extension_path = (
        Path(__file__).resolve().parents[2]
        / "data_designer"
        / "pipelines"
        / "faultsrc"
        / "scenarios"
        / "initial_spec_extensions.json"
    )
    extensions = json.loads(extension_path.read_text(encoding="utf-8"))
    merged: list[dict] = []
    for extension in extensions:
        anchors = extension.get("entry_anchors", {}).get(entry_code)
        for anchor in anchors or ():
            if anchor not in merged:
                merged.append(anchor)
    if merged:
        return merged
    raise AssertionError(f"entry anchors not found for {entry_code}")


def test_repeated_entry_anchor_extensions_accumulate_without_overwriting():
    first = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/first.cc",
        line=10,
        function="first_anchor",
    )
    shared = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/shared.cc",
        line=20,
        function="shared_anchor",
    )
    second = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/second.cc",
        line=30,
        function="second_anchor",
    )
    spec = make_s2_combined_spec()
    spec = _apply_spec_extension(
        spec,
        {
            "entry_anchors": {
                "EE1013": [
                    dataclasses.asdict(first),
                    dataclasses.asdict(shared),
                ]
            }
        },
    )
    spec = _apply_spec_extension(
        spec,
        {
            "entry_anchors": {
                "EE1013": [
                    dataclasses.asdict(shared),
                    dataclasses.asdict(second),
                ]
            }
        },
    )

    assert spec.entry_anchors["EE1013"] == (first, shared, second)


def test_full_recipe_is_initial_200_without_expansion():
    catalog = _catalog()

    assert len(catalog) == 200
    assert len({scenario.scenario_id for scenario in catalog}) == 200
    assert Counter(scenario.family for scenario in catalog) == EXPECTED_FAMILY_COUNTS
    assert Counter(scenario.difficulty for scenario in catalog) == EXPECTED_DIFFICULTY_COUNTS
    assert sum(scenario.ambiguous for scenario in catalog) == 4

    assert importlib.util.find_spec(
        "data_designer.pipelines.faultsrc.expansion"
    ) is None
    package_root = Path(__file__).resolve().parents[2]
    assert not (
        package_root
        / "data_designer"
        / "pipelines"
        / "faultsrc"
        / "scenarios"
        / "data"
        / "expansion"
    ).exists()


def test_default_split_is_120_40_40_with_audited_family_and_domain_coverage():
    recipe = load_recipe("full")
    catalog = _catalog()
    _ = _by_id(catalog)
    by_id = _
    family_totals = Counter(scenario.family for scenario in catalog)
    difficulty_totals = Counter(scenario.difficulty for scenario in catalog)
    domain_totals = Counter(
        domain for scenario in catalog for domain in scenario.root_cause.domains
    )

    plan = build_split_plan(
        catalog,
        holdout_families=recipe.holdout_families,
        root_coverage_policy=recipe.root_coverage_policy,
    )
    validate_split_plan(
        plan,
        catalog,
        root_coverage_policy=recipe.root_coverage_policy,
    )

    assert {
        split: len(plan[split])
        for split in ("search_train", "validation", "holdout")
    } == {"search_train": 120, "validation": 40, "holdout": 40}
    assert len(_atomic_components(catalog)) == 91
    assert set(plan["views"]["ood_probe"]) <= set(plan["holdout"])
    assert set(plan["views"]["non_ood_holdout"]) == (
        set(plan["holdout"]) - set(plan["views"]["ood_probe"])
    )
    quota_audit = plan["quota_audit"]
    coverage_limits = {
        (item["dimension"], item["key"])
        for item in quota_audit["coverage_limits"]
    }
    assert quota_audit["status"] == "degraded"

    assert {
        item["dimension"] for item in quota_audit["coverage_limits"]
    } == {"root_cause", "confusion_pair"}
    for dimension, totals in (
        ("family", family_totals),
        ("domain", domain_totals),
        ("difficulty", difficulty_totals),
    ):
        for key in totals:
            item = quota_audit[dimension][key]
            assert item["status"] == "passed"
            assert all(
                item["counts"][split] > 0
                for split in ("search_train", "validation", "holdout")
            )
            assert (dimension, key) not in coverage_limits

    holdout = set(plan["holdout"])
    for family in family_totals:
        family_ids = {
            scenario.scenario_id
            for scenario in catalog
            if scenario.family == family
        }
        assert not family_ids <= holdout, (
            f"whole family {family!r} moved into holdout"
        )


def test_shipped_holdout_perturbation_keeps_all_200_tasks_distinct():
    recipe = load_recipe("full")
    catalog = _catalog()
    plan = build_split_plan(
        catalog,
        holdout_families=recipe.holdout_families,
        root_coverage_policy=recipe.root_coverage_policy,
    )

    effective = variants.perturb_holdout(catalog, plan)
    report = dedup.run_dedup(effective)

    assert report["duplicate_groups"] == []


def test_shipped_holdout_perturbation_preserves_split_independence():
    recipe = load_recipe("full")
    catalog = _catalog()
    plan = build_split_plan(
        catalog,
        holdout_families=recipe.holdout_families,
        root_coverage_policy=recipe.root_coverage_policy,
    )

    effective = variants.perturb_holdout(catalog, plan)

    validate_split_plan(
        plan,
        effective,
        root_coverage_policy=recipe.root_coverage_policy,
    )


def test_opctl_201_rank_evidence_matches_the_rank3_oracle():
    scenario = _by_id(_catalog())["fault.mindcluster.opctl.201"]

    assert (
        scenario.symptom["summary"]
        == "the training job remains Pending and no ranktable is generated"
    )
    assert scenario.root_cause.targets == ("rank-3",)
    public_text = "\n".join(scenario.evidence_files.values())
    assert "pod rank 3 has no device assignment" in public_text
    assert "pod rank 2 has no device assignment" not in public_text
    assert "rank-3 device assignment" in scenario.distinguishing_observables


def test_el0018_201_public_evidence_distinguishes_huge_pool_from_ordinary_oom():
    scenario = _by_id(_catalog())["fault.driver.el0018.201"]
    files = scenario.evidence_files

    reservation = next(
        text for path, text in files.items()
        if path.endswith("/hugepage-reservation-source.txt")
    )
    rss = next(
        text for path, text in files.items()
        if path.endswith("/process-rss.txt")
    )
    normal = next(
        text for path, text in files.items()
        if path.endswith("/normal-page-usage.txt")
    )

    assert "boot_reservation_pages=130000" in reservation
    assert "reclaimable_by_job=false" in reservation
    largest_rss = int(re.search(r"LARGEST_SINGLE_RSS_MB=(\d+)", rss).group(1))
    assert largest_rss < 2048
    assert "AnonPages=1024 MB" in normal
    assert "normal_page_demand_cannot_account_for_missing_host_ram=true" in normal
    assert {
        "ev.host.huge_reservation_source",
        "ev.host.rss_inventory",
        "ev.host.normal_pages_available",
    } <= {clue.id for clue in scenario.removal.retained_clues}
    assert scenario.root_cause.types == ("hdc_huge_page_exhaustion",)


def test_el0020_201_rank_device_and_stale_owner_evidence_are_consistent():
    scenario = _by_id(_catalog())["fault.driver.el0020.201"]
    public_text = "\n".join(scenario.evidence_files.values())

    assert scenario.symptom["summary"].endswith("on rank-2")
    assert scenario.root_cause.targets == ("rank-2",)
    assert scenario.root_cause.types == ("stale_process_holding_device",)
    assert '"rank_id":"2"' in public_text
    assert "Device 2 is occupied" in public_text
    assert "device-2 host_process_status: EOWNERDEAD" in public_text
    assert "orphan of exited master" in public_text


def test_el0020_202_rank_device_and_share_flag_evidence_are_consistent():
    scenario = _by_id(_catalog())["fault.driver.el0020.202"]
    public_text = "\n".join(scenario.evidence_files.values())

    assert scenario.symptom["summary"].endswith("on rank-1")
    assert scenario.root_cause.targets == ("rank-1",)
    assert scenario.root_cause.types == ("device_share_not_enabled",)
    assert '"rank_id":"1"' in public_text
    assert "Device 0 is occupied" in public_text
    assert "enable_flag=0" in public_text
    assert "host_process_status: normal (no EOWNERDEAD)" in public_text


def test_el0021_001_rank_device_collision_uses_share_disabled_mechanism():
    scenario = _by_id(_catalog())["fault.driver.el0021.001"]
    public_text = "\n".join(scenario.evidence_files.values())
    root_step = scenario.chain.steps[0]

    assert scenario.root_cause.types == ("device_share_not_enabled",)
    assert scenario.root_cause.targets == ("rank-6",)
    assert scenario.root_cause.domains == ("D5",)
    assert root_step.environmental_event is True
    assert root_step.evidence.kind == "doc_anchor"
    assert "dcmi_get_device_share_enable" in root_step.evidence.ref
    assert "device-5 share configuration: enable_flag=0" in public_text
    assert "ASCEND_DEVICE_ID=5" in public_text
    assert "device-6 (node-a): no bound container" in public_text


def test_cqe8608_201_public_policy_distinguishes_ha_switch_off():
    scenario = _by_id(_catalog())["fault.mindcluster.cqe8608.201"]
    public_text = "\n".join(scenario.evidence_files.values())

    assert scenario.root_cause.targets == ("rank-2",)
    assert scenario.root_cause.types == ("ha_switch_off",)
    assert "high_availability_switch: off" in public_text
    assert "readiness_timeout_seconds: 600" in public_text
    assert "recovery readiness wait elapsed 605s" in public_text
    assert "recovery policy high availability switch state" in (
        scenario.distinguishing_observables
    )


def test_opaq_c02_201_rank_and_convolution_contract_are_consistent():
    scenario = _by_id(_catalog())["fault.opaq.c02.201"]
    contract = next(
        json.loads(text)
        for path, text in scenario.evidence_files.items()
        if path.endswith("/tensor_contract.json")
    )
    replay_stdout = "\n".join(view["stdout"] for view in scenario.replay_views)

    assert "4D-input 2D convolution" in scenario.symptom["summary"]
    assert "worker rank-1" in scenario.symptom["summary"]
    assert contract["roles"]["input"]["rank"] == 4
    assert contract["roles"]["weight"]["rank"] == 4
    assert contract["attributes"]["stride"] == [2]
    assert contract["parameter_observations"]["stride_length"] == {
        "actual": 1,
        "expected": 2,
    }
    assert contract["parameter_observations"]["dilation_length"] == {
        "actual": 2,
        "expected": 2,
    }
    assert "stride length 1, expected 2" in replay_stdout


def test_opaq_c02_rank_contracts_do_not_invent_input_rank_6():
    catalog = _by_id(_catalog())
    spec = load_recipe("full").spec_factory()

    for scenario_id in (
        "fault.opaq.c02.005",
        "fault.opaq.c02.201",
    ):
        scenario = catalog[scenario_id]
        contract = next(
            json.loads(text)
            for path, text in scenario.evidence_files.items()
            if path.endswith("/tensor_contract.json")
        )
        public_text = json.dumps(
            {
                "symptom": scenario.symptom,
                "causal_summary": scenario.causal_summary,
                "evidence_files": scenario.evidence_files,
                "evidence_catalog": scenario.evidence_catalog,
                "replay_views": scenario.replay_views,
            },
            sort_keys=True,
        )
        removed_text = "\n".join(scenario.removal.removed_content.values())
        trace_text = render_trace_markdown(scenario, spec)

        assert contract["roles"]["input"]["rank"] == 4, scenario_id
        assert contract["roles"]["weight"]["rank"] == 4, scenario_id
        assert "input rank 6" not in public_text, scenario_id
        assert "input rank 6" not in removed_text, scenario_id
        assert "input rank 6" not in trace_text, scenario_id
        assert "input rank 4" in trace_text, scenario_id

        twin = variants.perturb_identifiers(scenario)
        twin_removed_text = "\n".join(twin.removal.removed_content.values())
        twin_trace_text = render_trace_markdown(twin, spec)
        assert "input rank 4" in twin_removed_text, scenario_id
        assert "input rank 6" not in twin_removed_text, scenario_id
        assert "input rank 4" in twin_trace_text, scenario_id
        assert "input rank 6" not in twin_trace_text, scenario_id


def test_ei0015_201_duplicate_device_anchors_rank_and_public_log_are_consistent():
    scenario = _by_id(_catalog())["fault.ic.ei0015.201"]
    steps = scenario.chain.steps
    expected_condition = (
        "bool isErr = (serverInfo[i].deviceInfo.devicePhyId == "
        "serverInfo[j].deviceInfo.devicePhyId);"
    )
    expected_report = (
        "RPT_INPUT_ERR(\n"
        '                    true, "EI0015", '
        'std::vector<std::string>({"error_reason"}),\n'
        '                    std::vector<std::string>({errormessage}));'
    )

    assert scenario.symptom["entry_codes"] == ["EI0015"]
    assert [steps[0].rank, steps[1].rank] == ["rank-2", "rank-2"]
    assert (
        steps[0].evidence.repo,
        steps[0].evidence.file,
        steps[0].evidence.line,
        steps[0].evidence.expected_text,
    ) == (
        "cann/hcomm",
        "src/legacy/ascend910/framework/common/src/topo/topoinfo_exchange_agent.cc",
        935,
        expected_condition,
    )
    assert (
        steps[1].evidence.repo,
        steps[1].evidence.file,
        steps[1].evidence.line,
        steps[1].evidence.expected_text,
    ) == (
        "cann/hcomm",
        "src/legacy/ascend910/framework/common/src/topo/topoinfo_exchange_agent.cc",
        941,
        expected_report,
    )
    assert steps[1].entry_code == "EI0015"
    assert steps[2].entry_code == ""
    assert (
        steps[2].evidence.line,
        steps[2].evidence.function,
    ) == (944, "TopoInfoExchangeAgent::VerifyServerDevicePhysicID")
    assert "has the same physical device ID" not in steps[2].evidence.expected_text
    assert "LOG_KEYWORDS_RANKTABLE_DETECT" in steps[2].evidence.expected_text
    assert scenario.root_cause.types == ("duplicate_device_id",)
    assert scenario.root_cause.targets == ("rank-2",)
    twin = variants.perturb_identifiers(scenario)
    assert [step.rank for step in twin.chain.steps[:2]] == ["rank-0", "rank-0"]
    _resolve_pinned_anchor(steps[0].evidence)
    _resolve_pinned_anchor(steps[1].evidence)
    _resolve_pinned_anchor(steps[2].evidence)

    ranktable = json.loads(
        scenario.evidence_files[
            "/data/evidence/fault.ic.ei0015.201/topology/ranktable.json"
        ]
    )
    devices = ranktable["server_list"][0]["device"]
    assert [(device["rank_id"], device["device_id"]) for device in devices] == [
        ("1", "0"),
        ("2", "0"),
    ]
    topology = json.loads(
        scenario.evidence_files[
            "/data/evidence/fault.ic.ei0015.201/topology/"
            "deployment-topology.json"
        ]
    )
    assignments = {
        device["rank_id"]: (server["server_id"], device.get("device_id"))
        for server in topology["server_list"]
        for device in server["device"]
    }
    assert assignments == {
        "1": ("node-c", "0"),
        "2": ("node-c", "1"),
    }
    plog = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0015.201/process_log/debug/plog/"
        "plog-17109_1763705249.log"
    ]
    assert "EI0015" in plog
    assert "[topoinfo_exchange_agent.cc:944]" in plog
    assert (
        "Rank 1 of node node-c has the same physical device ID 0 as the rank 2"
        in plog
    )
    assert "Rank 0 of node node-c" not in plog


def test_mem207001_201_huge_only_anchor_and_public_plog_match_pinned_branch():
    scenario = _by_id(_catalog())["fault.cann.mem207001.201"]
    step = scenario.chain.steps[0]

    assert scenario.symptom["entry_codes"] == ["207001"]
    assert scenario.chain.steps[1].entry_code == "207001"
    assert (
        step.evidence.repo,
        step.evidence.file,
        step.evidence.line,
        step.evidence.function,
        step.evidence.expected_text,
    ) == (
        "cann/runtime",
        "src/runtime/api/impl/api_impl_memory.cc",
        355,
        "ApiImpl::DevMalloc",
        "} else if (policy == RT_MEM_MALLOC_HUGE_ONLY) {",
    )
    _resolve_pinned_anchor(step.evidence)
    assert scenario.root_cause.types == ("huge_page_policy_misconfig",)
    assert scenario.root_cause.targets == ("rank-3",)

    plog = scenario.evidence_files[
        "/data/evidence/fault.cann.mem207001.201/process_log/debug/plog/"
        "plog-17390_1763675586.log"
    ]
    assert (
        "Failed to allocate device memory, device_id=2, "
        "size=1073741824, ret=207001. driver error:out of memory"
    ) in plog
    assert "[api_impl_memory.cc:356]" not in plog
    assert "DevMalloc policy flag: HUGE_PAGE_ONLY" not in plog
    assert "RT_MEMORY_POLICY_HUGE_PAGE_ONLY" not in plog
    assert "api_impl_memory.cc:348" not in plog
    assert "ev.rank3.malloc_type_flag" not in {
        clue.id for clue in scenario.removal.retained_clues
    }
    assert "ev.rank3.malloc_type_flag" not in {
        entry["id"] for entry in scenario.evidence_catalog
    }


def test_ei0016_006_invalid_rank_id_anchor_and_public_evidence_match_ei0014():
    scenario = _by_id(_catalog())["fault.ic.ei0016.006"]
    steps = scenario.chain.steps
    expected_parse = (
        "if (SalStrToULong(rankId, HCCL_BASE_DECIMAL, rankinfo.rankId) "
        "!= HCCL_SUCCESS) {"
    )
    expected_report = (
        "RPT_INPUT_ERR(\n"
        '            true, "EI0014", '
        'std::vector<std::string>({"value", "variable", "expect"}),\n'
        '            std::vector<std::string>({rankId, "rank_id", '
        '"is a non-negative integer"}));'
    )

    assert scenario.symptom["entry_codes"] == ["EI0014"]
    assert "rank_id -2" in scenario.symptom["summary"]
    assert [step.evidence.line for step in steps] == [459, 459, 460]
    assert [step.evidence.expected_text for step in steps] == [
        expected_parse,
        expected_parse,
        expected_report,
    ]
    assert steps[2].entry_code == "EI0014"
    assert scenario.root_cause.types == ("ranktable_value_invalid",)
    assert scenario.root_cause.targets == ("rank-2",)
    assert scenario.root_cause.locations == ("node-b/device-1/process",)
    report_anchors = [
        anchor
        for anchor in S0_ERROR_ANCHORS["EI0014"]
        if anchor.kind == "source_anchor"
        and anchor.file.endswith("topoinfo_ranktableConcise.cc")
        and anchor.line == 460
    ]
    assert len(report_anchors) == 1
    assert report_anchors[0].function == "TopoinfoRanktableConcise::GetSingleDevice"
    assert report_anchors[0].expected_text == expected_report
    _resolve_pinned_anchor(report_anchors[0])
    _resolve_pinned_anchor(steps[0].evidence)
    _resolve_pinned_anchor(steps[2].evidence)

    ranktable = json.loads(
        scenario.evidence_files[
            "/data/evidence/fault.ic.ei0016.006/topology/ranktable.json"
        ]
    )
    devices = [
        device
        for server in ranktable['server_list']
        for device in server['device']
    ]
    assert [(device["rank_id"], device["device_id"]) for device in devices] == [
        ("0", "0"),
        ("-2", "1"),
    ]
    rule = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0016.006/configs/ranktable-rule.txt"
    ]
    assert "rank_id=-2" in rule
    assert "is a non-negative integer" in rule
    topology = json.loads(
        scenario.evidence_files[
            "/data/evidence/fault.ic.ei0016.006/topology/deployment-topology.json"
        ]
    )
    topology_rank_nodes = {
        device["rank_id"]: (server["server_id"], device.get("device_id"))
        for server in topology["server_list"]
        for device in server["device"]
    }
    assert topology_rank_nodes == {
        "0": ("node-a", "0"),
        "2": ("node-b", "1"),
    }
    replay = scenario.replay_views[0]["stdout"]
    assert replay == "rank-0 ready\nrank-2 rank_id=-2 config-error\n"
    assert "rank-1" not in replay
    assert "rank-2" in replay
    plog = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0016.006/process_log/debug/plog/"
        "plog-17271_1763624902.log"
    ]
    assert "[topoinfo_ranktableConcise.cc:464]" in plog
    assert "rankid[-2] is invalid" in plog
    assert "device_id[9]" not in plog


def test_uce1805_005_fault_code_anchor_proves_json_membership():
    scenario = _by_id(_catalog())["fault.mindcluster.uce1805.005"]
    step = scenario.chain.steps[2]

    assert scenario.symptom["entry_codes"] == ["80E01805"]
    assert step.entry_code == "80E01805"
    assert (
        step.evidence.repo,
        step.evidence.file,
        step.evidence.line,
    ) == (
        "ascend-device-plugin",
        "component/ascend-device-plugin/build/faultCode.json",
        2,
    )
    assert step.evidence.expected_text.startswith('"NotHandleFaultCodes":[')
    assert '"80E01805"' in step.evidence.expected_text
    assert scenario.root_cause.types == ("fault_persistent",)
    assert scenario.root_cause.targets == ("rank-4",)

    coordinate = AnchorRef(
        kind=step.evidence.kind,
        repo=step.evidence.repo,
        file=step.evidence.file,
        line=step.evidence.line,
        function=step.evidence.function,
    )
    _resolve_pinned_anchor(coordinate)
    source = _pinned_source_text(coordinate)
    assert "80E01805" in json.loads(source)["NotHandleFaultCodes"]
    assert '"80E01805"' in source.splitlines()[4]

    shared_anchors = _extension_anchors("80E01805")
    assert len(shared_anchors) == 3
    assert all(anchor["expected_text"].strip() for anchor in shared_anchors)
    shared_json, shared_l1, shared_retry = (
        AnchorRef(**anchor)
        for anchor in shared_anchors
    )
    assert (
        shared_json.repo,
        shared_json.file,
        shared_json.line,
        shared_json.expected_text,
    ) == (
        "ascend-device-plugin",
        step.evidence.file,
        2,
        step.evidence.expected_text,
    )
    shared_json_coordinate = AnchorRef(
        kind=shared_json.kind,
        repo=shared_json.repo,
        file=shared_json.file,
        line=shared_json.line,
        function=shared_json.function,
    )
    _resolve_pinned_anchor(shared_json_coordinate)
    shared_source = _pinned_source_text(shared_json_coordinate)
    validate_json_anchor_proof(
        shared_source,
        shared_json.expected_text,
        shared_json.line,
    )
    assert (
        shared_l1.file,
        shared_l1.line,
        shared_l1.function,
        shared_l1.expected_text,
    ) == (
        "component/clusterd/pkg/domain/faultdomain/fault_utils.go",
        458,
        "IsL1Fault",
        "return faultLevel == constant.NotHandleFault",
    )
    _resolve_pinned_anchor(shared_l1)
    expected_retry = (
        "if !faultdomain.IsUceFault(fault.FaultCode) && "
        "!faultdomain.IsHcclRetryFault(fault.FaultCode) &&\n"
        "\t\t\t\tfaultdomain.IsL1Fault(fault.FaultLevel) {"
    )
    assert (
        shared_retry.file,
        shared_retry.line,
        shared_retry.function,
        shared_retry.expected_text,
    ) == (
        "component/clusterd/pkg/application/faultmanager/cmprocess/retry/"
        "retry_fault_processor.go",
        470,
        "getRetryFaultDevices",
        expected_retry,
    )
    _resolve_pinned_anchor(shared_retry)
    assert scenario.evidence_files[
        "/data/evidence/fault.mindcluster.uce1805.005/configs/fault-cm.yaml"
    ].count("80E01805 rank-4 device-4 NotHandleFault") == 5


def test_repaired_scenarios_complete_validation_and_projection_paths():
    recipe = load_recipe("full")
    spec = recipe.spec_factory()
    catalog = _by_id(list(recipe.catalog_factory()))
    scenario_ids = (
        "fault.ic.ei0016.006",
        "fault.cann.mem207001.201",
        "fault.mindcluster.uce1805.005",
    )

    for scenario_id in scenario_ids:
        scenario = catalog[scenario_id]
        validate_scenario(scenario, spec)
        task, anchor = project_task(scenario, spec)
        assert task["task_id"] == scenario_id
        assert anchor["anchor_id"] == task["anchor_id"]


def test_mindspeed_flow_203_traceback_anchors_real_weight_adaptor_raise():
    scenario = _by_id(_catalog())["fault.mindspeed.flow.203"]
    call_step, raise_step = scenario.chain.steps
    expected_raise = (
        'raise ValueError(f"Model architectures {arch} are not supported for now.")'
    )

    assert scenario.symptom["entry_codes"] == ["mindspeed.train_infer.sync"]
    assert (
        call_step.evidence.file,
        call_step.evidence.line,
        call_step.evidence.expected_text,
    ) == (
        "mindspeed_rl/workers/resharding/megatron_sharding_manager.py",
        74,
        "weight_adaptor = get_weight_adaptor("
        "self.inference_engine.model.__class__.__name__)",
    )
    assert (
        raise_step.evidence.repo,
        raise_step.evidence.file,
        raise_step.evidence.line,
        raise_step.evidence.function,
        raise_step.evidence.expected_text,
    ) == (
        "MindSpeed-RL",
        "mindspeed_rl/workers/resharding/weight_adaptor.py",
        730,
        "get_weight_adaptor",
        expected_raise,
    )
    assert raise_step.entry_code == "mindspeed.train_infer.sync"
    assert scenario.root_cause.types == (
        "megatron_weight_adaptor_unsupported_arch",
    )
    assert scenario.root_cause.targets == ("rank-3",)
    _resolve_pinned_anchor(call_step.evidence)
    _resolve_pinned_anchor(raise_step.evidence)

    traceback = scenario.evidence_files[
        "/data/evidence/fault.mindspeed.flow.203/pymotor_vllm_log/weight-adaptor.log"
    ]
    assert (
        'File "mindspeed_rl/workers/resharding/megatron_sharding_manager.py", '
        "line 74, in __init__"
    ) in traceback
    assert (
        'File "mindspeed_rl/workers/resharding/weight_adaptor.py", '
        "line 730, in get_weight_adaptor"
    ) in traceback
    assert "ValueError: Model architectures MixtralForCausalLM" in traceback
    assert "weight_adaptor.py\", line 717" not in traceback

    shared_anchor = next(
        anchor
        for anchor in _extension_anchors("mindspeed.train_infer.sync")
        if anchor["file"].endswith("/weight_adaptor.py")
    )
    assert shared_anchor["line"] == 730
    assert shared_anchor["function"] == "get_weight_adaptor"
    assert shared_anchor["expected_text"] == expected_raise
    _resolve_pinned_anchor(AnchorRef(**shared_anchor))


def _source_anchors(scenario):
    return [
        step.evidence
        for step in scenario.chain.steps
        if step.evidence.kind == "source_anchor"
    ]


def _source_anchor(anchors, *, file_suffix: str, line: int):
    matches = [
        anchor
        for anchor in anchors
        if anchor.file.endswith(file_suffix) and anchor.line == line
    ]
    assert len(matches) == 1
    return matches[0]


def test_wsub8605_002_subhealth_duration_replaces_network_story():
    scenario = _by_id(_catalog())["fault.mindcluster.wsub8605.002"]
    public_text = "\n".join(scenario.evidence_files.values())
    anchors = _source_anchors(scenario)

    assert scenario.root_cause.types == ("fault_persistent",)
    assert "fault duration 31.00 seconds > 30 seconds, timeout status true" in public_text
    assert "FaultDuration detected, event id: 81078605" in public_text
    assert "FaultHandling: SubHealthFault" in public_text

    threshold = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1524
    )
    transition = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1564
    )
    subhealth = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=923
    )
    assert threshold.expected_text == (
        "if duration <= timeoutThreshold*SecondMagnification {"
    )
    assert transition.expected_text == (
        "faultDurationData.TimeoutStatus = inputPara.timeoutStatus"
    )
    assert subhealth.expected_text == (
        "faultTypes = append(faultTypes, faultDurationCache.FaultHandling)"
    )
    assert all(anchor.line != 61 for anchor in anchors)
    assert all(step.domain == "D5" for step in scenario.chain.steps)
    for anchor in (threshold, transition, subhealth):
        _resolve_pinned_anchor(anchor)

    assert "network_degradation" not in scenario.root_cause.types
    assert "network_degradation" in scenario.competing_causes


def test_wsub8605_003_public_fault_time_reset_matches_pinned_mechanism():
    scenario = _by_id(_catalog())["fault.mindcluster.wsub8605.003"]
    anchors = _source_anchors(scenario)
    fault_cm = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("/configs/fault-cm.yaml")
    )

    assert scenario.root_cause.types == ("fault_persistent",)
    assert "alarmRaisedTime: 2026-03-25T16:07:00Z" in fault_cm
    assert "faultTime: 2026-03-25T16:07:31Z" in fault_cm
    assert "level: SubHealthFault" in fault_cm

    reset = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1663
    )
    assert "FaultTime:  time.Now().UnixMilli()," in reset.expected_text
    assert "FaultLevel: faultDurationCache.FaultHandling," in reset.expected_text
    _resolve_pinned_anchor(reset)

    assert "linkdown_duration_escalation" in scenario.competing_causes
    assert "linkdown_duration_escalation" not in scenario.root_cause.types


def test_wsub8605_004_window_timestamp_matches_recorded_duration():
    scenario = _by_id(_catalog())["fault.mindcluster.wsub8605.004"]
    public_text = "\n".join(scenario.evidence_files.values())
    fault_cm = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("/configs/fault-cm.yaml")
    )
    device_log = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("/devicePlugin-1763649249.log")
    )
    fault_windows = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("/configs/fault-windows.txt")
    )
    anchors = _source_anchors(scenario)

    assert scenario.root_cause.types == ("link_unstable",)
    assert "fault_persistent" in scenario.competing_causes
    assert "17:19:00 17:19:34" in fault_windows
    assert "timestamp: 2026-03-25T17:19:34Z" in fault_cm
    assert "2026-03-25T17:19:34Z 81078605 duration 34.00 seconds" in device_log
    assert "2026-03-25T17:20:34Z" not in public_text
    assert "FaultDuration detected, event id: 81078605" in device_log

    threshold = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1524
    )
    assert threshold.expected_text == (
        "if duration <= timeoutThreshold*SecondMagnification {"
    )
    assert all(anchor.line != 61 for anchor in anchors)
    _resolve_pinned_anchor(threshold)


def test_wsub8605_005_final_window_matches_22_second_log():
    scenario = _by_id(_catalog())["fault.mindcluster.wsub8605.005"]
    fault_windows = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("/configs/fault-windows.txt")
    )
    device_log = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("/devicePlugin-1763655349.log")
    )
    anchors = _source_anchors(scenario)

    assert scenario.root_cause.types == ("link_unstable",)
    assert "EventClass: Network" not in "\n".join(
        scenario.evidence_files.values()
    )
    assert any(
        entry["id"] == "ev.absence.no_rank_device_cqe"
        for entry in scenario.evidence_catalog
    )
    assert fault_windows.splitlines() == [
        "18:35:00 18:35:18",
        "18:37:00 18:37:24",
        "18:39:00 18:39:21",
        "18:41:00 18:41:26",
        "18:43:00 18:43:19",
        "18:44:38 18:45:00",
    ]
    assert "2026-03-25T18:45:00Z 81078605 duration 22.00 seconds <= 30 seconds" in (
        device_log
    )
    assert "FaultHandling: SubHealthFault" in "\n".join(
        scenario.evidence_files.values()
    )

    threshold = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1524
    )
    not_timeout = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1527
    )
    assert threshold.expected_text == (
        "if duration <= timeoutThreshold*SecondMagnification {"
    )
    assert "handleNotTimeoutCondition" in not_timeout.expected_text
    assert all(anchor.line != 61 for anchor in anchors)
    for anchor in (threshold, not_timeout):
        _resolve_pinned_anchor(anchor)


def test_wsub8605_006_dual_threshold_and_fault_time_reset_are_proven():
    scenario = _by_id(_catalog())["fault.mindcluster.wsub8605.006"]
    public_text = "\n".join(scenario.evidence_files.values())
    anchors = _source_anchors(scenario)

    assert scenario.root_cause.types == ("fault_persistent",)
    assert "alarmRaisedTime: 2026-03-25T19:50:00Z" in public_text
    assert "faultTime: 2026-03-25T19:50:31Z" in public_text
    assert "81078605 fault duration 31.00 seconds > 30 seconds" in public_text
    assert "81078605 fault recover duration 61.00 seconds > 60 seconds" in public_text

    reset = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1663
    )
    threshold = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1524
    )
    recover_threshold = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1559
    )
    transition = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=1564
    )
    subhealth = _source_anchor(
        anchors, file_suffix="/pkg/common/fault_code.go", line=923
    )

    assert "FaultTime:  time.Now().UnixMilli()," in reset.expected_text
    assert "FaultLevel: faultDurationCache.FaultHandling," in reset.expected_text
    assert threshold.expected_text == (
        "if duration <= timeoutThreshold*SecondMagnification {"
    )
    assert recover_threshold.expected_text == (
        "return faultDurationMap[eventId].FaultDuration.RecoverTimeout"
    )
    assert transition.expected_text == (
        "faultDurationData.TimeoutStatus = inputPara.timeoutStatus"
    )
    assert subhealth.expected_text == (
        "faultTypes = append(faultTypes, faultDurationCache.FaultHandling)"
    )
    assert all(anchor.line != 61 for anchor in anchors)
    assert all(step.domain == "D5" for step in scenario.chain.steps)
    assert any(
        step.entry_code == "81078605" and step.evidence.line == 923
        for step in scenario.chain.steps
    )
    for anchor in (
        reset,
        threshold,
        recover_threshold,
        transition,
        subhealth,
    ):
        _resolve_pinned_anchor(anchor)

    assert "network_degradation" in scenario.competing_causes
    assert "linkdown_duration_escalation" in scenario.competing_causes
    assert scenario.root_cause.types == ("fault_persistent",)


def test_ei0016_004_timeout_anchor_and_ei0015_report_are_complete():
    scenario = _by_id(_catalog())["fault.ic.ei0016.004"]
    steps = scenario.chain.steps

    assert scenario.symptom["entry_codes"] == ["EI0015"]
    assert [step.evidence.line for step in steps] == [195, 219, 456]
    assert steps[0].evidence.expected_text == (
        "if int(ji.totalReplicas) == 0 || "
        "len(allocatedPods) != int(ji.totalReplicas) {"
    )
    assert steps[1].evidence.expected_text == (
        "rtg.SetStatus(utils.CompletedRTStatus)"
    )
    assert 'true, "EI0015"' in steps[2].evidence.expected_text
    assert steps[2].entry_code == "EI0015"
    assert all(
        "if (IsReady()) {" != step.evidence.expected_text
        for step in steps
    )

    plog = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0016.004/process_log/debug/plog/"
        "plog-17020_1763696905.log"
    ]
    assert "EI0015" in plog
    assert "topoinfo_ranktableParser.cc:181" in plog
    assert "topoinfo_exchange_agent.cc:459" in plog
    for step in steps:
        _resolve_pinned_anchor(step.evidence)


def test_ei0014_201_report_anchor_topology_and_negative_control_are_consistent():
    scenario = _by_id(_catalog())["fault.ic.ei0014.201"]
    steps = scenario.chain.steps
    guard = (
        "if (clusterInfo.serverNum > 1 || "
        "(GetExternalInputIntraRoceSwitch() == 1)) {"
    )
    report = (
        "RPT_INPUT_ERR(\n"
        '            isDeviceIpError, "EI0014", '
        'std::vector<std::string>({"value", "variable", "expect"}),\n'
        '            std::vector<std::string>({deviceIp, "device_ip", '
        '"a valid IP address"}));'
    )
    rejection = (
        "CHK_PRT_RET(\n"
        "            isDeviceIpError,\n"
        "            HCCL_ERROR(\n"
        "                \"[%s][%s]'device_ip' is not set correctly, \"\n"
        "                \"must be set when multi Server or "
        "HCCL_INTRA_ROCE_ENABLE enabled\",\n"
        "                LOG_KEYWORDS_INIT_GROUP.c_str(), "
        "LOG_KEYWORDS_RANKTABLE_CHECK.c_str()),\n"
        "            HCCL_E_PARA);"
    )

    assert scenario.symptom["entry_codes"] == ["EI0014"]
    assert [
        (step.evidence.line, step.evidence.expected_text)
        for step in steps
    ] == [
        (513, guard),
        (522, report),
        (525, rejection),
    ]
    assert steps[1].entry_code == "EI0014"
    assert scenario.root_cause.targets == ("rank-2",)
    assert scenario.root_cause.locations == ("node-c/rank-2/process",)

    plog = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0014.201/process_log/debug/plog/"
        "plog-17206_1763687393.log"
    ]
    assert "EI0014" in plog
    assert "topoinfo_ranktableConcise.cc:527" in plog
    assert "'device_ip' is not set correctly" in plog
    topology = json.loads(
        scenario.evidence_files[
            "/data/evidence/fault.ic.ei0014.201/topology/"
            "deployment-topology.json"
        ]
    )
    rank_nodes = {
        device["rank_id"]: server["server_id"]
        for server in topology["server_list"]
        for device in server["device"]
    }
    assert rank_nodes == {
        "1": "node-c",
        "2": "node-c",
        "3": "node-d",
        "4": "node-d",
    }
    negative = scenario.negative_submission
    assert negative["root_cause_types"] == ["duplicate_device_id"]
    assert negative["root_cause_targets"] == ["rank-2"]
    assert negative["locations"] == ["node-c/rank-2/process"]
    for step in steps:
        _resolve_pinned_anchor(step.evidence)


def test_ei0016_001_missing_ifname_reports_ei0001_before_topo_exchange():
    scenario = _by_id(_catalog())["fault.ic.ei0016.001"]
    steps = scenario.chain.steps
    report = (
        "RPT_ENV_ERR(\n"
        '                true, "EI0001", '
        'std::vector<std::string>({"value", "env", "expect"}),\n'
        "                std::vector<std::string>(\n"
        '                    {hcclSocketIfnameStr, "HCCL_SOCKET_IFNAME",\n'
        '                     "a valid network interface name '
        '(e.g., eth0, bound0) present on this host"}));'
    )

    assert scenario.symptom["entry_codes"] == ["EI0001"]
    assert "EI0001" in scenario.symptom["summary"]
    assert [step.evidence.line for step in steps] == [494, 506, 508, 518]
    assert steps[0].evidence.expected_text == (
        "HcclResult ret = FindLocalHostIPByIfname(ifInfos, ip);"
    )
    assert steps[2].evidence.expected_text == report
    assert steps[2].entry_code == "EI0001"
    assert steps[3].evidence.expected_text == "return HCCL_E_NOT_FOUND;"
    assert all(
        not step.evidence.file.endswith("/topoinfo_exchange_agent.cc")
        for step in steps
    )
    assert scenario.root_cause.types == ("host_nic_misconfig",)
    assert scenario.root_cause.targets == ("rank-1",)
    assert scenario.root_cause.locations == ("node-b/rank-1/process",)

    plog = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0016.001/process_log/debug/plog/"
        "plog-17102_1763639192.log"
    ]
    assert "[sal.cc:503]" in plog
    assert "[sal.cc:508]" in plog
    assert "EI0001" in plog
    assert "EI0015" not in plog
    clue_ids = {clue.id for clue in scenario.removal.retained_clues}
    assert "ev.rank1.ei0001" in clue_ids
    assert "ev.rank1.ei0015" not in clue_ids
    for step in steps:
        _resolve_pinned_anchor(step.evidence)


def test_ei0016_002_public_evidence_isolates_rank_2_path_degradation():
    scenario = _by_id(_catalog())["fault.ic.ei0016.002"]

    assert scenario.root_cause.targets == ("rank-2",)
    assert scenario.root_cause.locations == ("node-b/rank-2/process",)
    ping = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0016.002/configs/ping-mesh.txt"
    ]
    assert "rank0->rank2 1801ms loss 6.1%" in ping
    assert "rank1->rank3 2ms loss 0.0%" in ping
    assert "1798ms" not in ping
    replay = scenario.replay_views[0]["stdout"]
    assert "rank-2 timeout" in replay
    assert "rank-3 timeout" not in replay
    clues = {clue.id: clue for clue in scenario.removal.retained_clues}
    assert "ev.rank2.timeout" in clues
    assert "ev.rank23.timeout" not in clues
    assert clues["ev.rank2.timeout"].expected == (
        "rank-2 times out while ranks 0, 1, and 3 complete"
    )
    removed = "\n".join(scenario.removal.removed_content.values())
    assert "rank-2" in removed
    assert "rank-2 and rank-3" not in removed
    assert "rank-2" in scenario.causal_summary
    assert "ranks 2 and 3" not in scenario.causal_summary
    assert scenario.negative_submission["evidence_refs"] == ["ev.rank2.timeout"]


def test_ei0016_003_removed_ledger_matches_public_timeline():
    scenario = _by_id(_catalog())["fault.ic.ei0016.003"]
    load = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0016.003/configs/node-c-load.txt"
    ]
    entry = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0016.003/process_log/run/entry-times.log"
    ]
    removed = "\n".join(scenario.removal.removed_content.values())

    assert "npu_modules: loading until 11:58:50" in load
    assert "rank-3 11:58:52" in entry
    assert "11:58:50" in removed
    assert "11:58:52" in removed
    assert "12:01:30" not in removed
    assert "peers reached their 120s connect timeout at 11:58:37" in removed
    assert "rank-0 11:56:37" in entry
    assert "rank-1 11:56:37" in entry
    assert "rank-2 11:56:37" in entry
    assert "rank-3 11:58:52" in entry
    assert scenario.root_cause.types == ("slow_node",)
    assert scenario.root_cause.targets == ("rank-3",)
    assert scenario.root_cause.locations == ("node-c/rank-3/process",)

    report_step = scenario.chain.steps[2]
    assert (report_step.evidence.line, report_step.entry_code) == (
        456,
        "EI0015",
    )
    assert 'true, "EI0015"' in report_step.evidence.expected_text
    plog = scenario.evidence_files[
        "/data/evidence/fault.ic.ei0016.003/process_log/debug/plog/"
        "plog-17065_1763647268.log"
    ]
    assert "EI0015" in plog
    assert "11:58:37" in plog
    assert "timeout[120 s]" in plog
    record = consistency.run_scenario(scenario)
    timeout_budget = next(
        check
        for check in record["checks"]
        if check["check_id"] == "timeout_budget"
    )
    assert timeout_budget["passed"] is True
    assert timeout_budget["detail"]["rank"] == 0
    assert timeout_budget["detail"]["budget_s"] == 120
    assert timeout_budget["detail"]["elapsed_ms"] == 120000.0
    assert record["not_applicable"] == []
    _resolve_pinned_anchor(report_step.evidence)


def test_ei0017_003_perturbed_tls_ledger_stays_consistent():
    base = _by_id(_catalog())["fault.ic.ei0017.003"]
    twin = variants.perturb_identifiers(base)

    assert [step.evidence.line for step in base.chain.steps] == [1057, 1070, 1146]
    assert base.chain.steps[1].evidence.expected_text == (
        "if (!tlsEnableRank.empty() && !tlsDisableRank.empty()) {"
    )
    tls_status = next(
        text
        for path, text in twin.evidence_files.items()
        if path.endswith("/tls-status.txt")
    )
    disabled = {
        line.split()[0]
        for line in tls_status.splitlines()
        if line.endswith("DISABLE")
    }
    assert disabled == {"rank-5"}
    ledger_key = next(
        key
        for key in twin.removal.removed_content
        if key.startswith("rank-5")
    )
    ledger = twin.removal.removed_content[ledger_key]
    assert "rank-5" in ledger
    assert "every other communicator rank reported ENABLE" in ledger
    assert "ranks 0-6 and 8" not in ledger
    assert "0-6" not in ledger


def _projected_family_vocab(family: str) -> dict[str, set[str]]:
    members = [scenario for scenario in _catalog() if scenario.family == family]
    return {
        "root_cause_types": {
            root for scenario in members for root in scenario.root_cause.types
        },
        "root_cause_targets": {
            target for scenario in members for target in scenario.root_cause.targets
        },
        "locations": {
            location
            for scenario in members
            for location in scenario.root_cause.locations
        },
    }


def test_repaired_ranktable_negative_controls_use_projected_vocab():
    vocab = _projected_family_vocab("ranktable-config")
    scenarios = _by_id(_catalog())

    for scenario_id in (
        "fault.ic.ei0016.004",
        "fault.ic.ei0016.006",
        "fault.ic.ei0015.201",
        "fault.ic.ei0014.201",
    ):
        scenario = scenarios[scenario_id]
        negative = scenario.negative_submission
        assert set(negative["root_cause_types"]) <= vocab["root_cause_types"]
        assert set(negative["root_cause_targets"]) <= vocab["root_cause_targets"]
        assert set(negative["locations"]) <= vocab["locations"]
        assert set(negative["root_cause_types"]) != set(scenario.root_cause.types)

    for scenario_id in (
        "fault.ic.ei0015.201",
        "fault.ic.ei0014.201",
    ):
        scenario = scenarios[scenario_id]
        negative = scenario.negative_submission
        assert negative["root_cause_targets"] == list(scenario.root_cause.targets)
        assert negative["locations"] == list(scenario.root_cause.locations)


def test_holdout_device_indices_are_frozen_and_consistent():
    scenarios = _by_id(_catalog())
    for scenario_id in (
        "fault.cann.mem207001.201",
        "fault.cann.rt1014.001",
        "fault.cann.rt1014.002",
        "fault.cann.rt1014.003",
    ):
        scenario = scenarios[scenario_id]
        twin = variants.perturb_identifiers(scenario)
        original_npu_path = next(
            path for path in scenario.evidence_files if path.endswith("npu-smi-memory.txt")
        )
        original_device_id = int(
            re.search(
                r"Device ID:\s*(\d+)",
                scenario.evidence_files[original_npu_path],
            ).group(1)
        )
        twin_npu_path = next(
            path for path in twin.evidence_files if path.endswith("npu-smi-memory.txt")
        )
        twin_device_id = int(
            re.search(
                r"Device ID:\s*(\d+)",
                twin.evidence_files[twin_npu_path],
            ).group(1)
        )
        assert twin_device_id == original_device_id, (
            scenario_id,
            original_device_id,
            twin_device_id,
        )
        for entry in twin.evidence_catalog:
            if entry.get("path") == twin_npu_path:
                assert "device-" not in entry.get("description", ""), (
                    scenario_id,
                    entry.get("description"),
                )


def test_rt1014_overcommit_and_map_count_evidence_close_the_claimed_limits():
    scenarios = _by_id(_catalog())

    overcommit = scenarios["fault.cann.rt1014.002"]
    meminfo = next(
        text
        for path, text in overcommit.evidence_files.items()
        if path.endswith("host-meminfo.txt")
    )
    commit_limit = int(re.search(r"CommitLimit:\s*(\d+) kB", meminfo).group(1))
    committed = int(re.search(r"Committed_AS:\s*(\d+) kB", meminfo).group(1))
    plog = next(
        text
        for path, text in overcommit.evidence_files.items()
        if path.endswith(".log")
    )
    request_bytes = int(re.search(r"allocate (\d+) bytes", plog).group(1))
    assert (commit_limit - committed) * 1024 < request_bytes

    map_count = scenarios["fault.cann.rt1014.003"]
    proc_maps = next(
        text
        for path, text in map_count.evidence_files.items()
        if path.endswith("proc-maps-count.txt")
    )
    entries = int(re.search(r"maps entries:\s*(\d+)", proc_maps).group(1))
    max_count = int(re.search(r"vm\.max_map_count\s*=\s*(\d+)", proc_maps).group(1))
    assert entries == max_count
    assert "previous limit 262144" in proc_maps
    assert "ENOMEM" in proc_maps


def test_initial_ei0015_holdout_rank_text_matches_ranktable_and_topology():
    scenario = _by_id(_catalog())["fault.ic.ei0015.201"]
    twin = variants.perturb_identifiers(scenario)
    plog = next(
        text
        for path, text in twin.evidence_files.items()
        if path.endswith(".log")
    )
    assert "Rank 3 of node node-d" in plog
    assert "as the rank 0" in plog
    assert "Rank 1" not in plog

    def rank_ids(suffix: str) -> set[str]:
        text = next(
            text
            for path, text in twin.evidence_files.items()
            if path.endswith(suffix)
        )
        payload = json.loads(text)
        return {
            str(device["rank_id"])
            for server in payload["server_list"]
            for device in server["device"]
        }

    assert rank_ids("ranktable.json") == {"3", "0"}
    assert rank_ids("deployment-topology.json") == {"3", "0"}


def test_initial_ei0016_tls_catalog_ids_and_anchor_match_their_evidence():
    scenario = _by_id(_catalog())["fault.ic.ei0016.201"]
    catalog = {entry["id"]: entry for entry in scenario.evidence_catalog}

    assert catalog["ev.tls.rank1_config"]["path"].endswith("rank-1.tls-config")
    assert catalog["ev.tls.rank2_config"]["path"].endswith("rank-2.tls-config")
    root = scenario.chain.steps[0].evidence
    assert root.line == 397
    assert "HrtRaGetTlsEnable" in root.expected_text


def test_initial_ei0017_chain_and_route_evidence_are_self_consistent():
    scenarios = _by_id(_catalog())

    peer_exit = scenarios["fault.ic.ei0017.001"]
    root = peer_exit.chain.steps[0]
    assert root.environmental_event is True
    assert root.evidence.kind == "doc_anchor"
    assert root.evidence.ref.endswith("link_timeout_EI0006.md")
    assert peer_exit.chain.steps[1].evidence.file.endswith("hccl_socket_manager.cc")
    assert peer_exit.chain.steps[1].evidence.line == 820

    unreachable = scenarios["fault.ic.ei0017.002"]
    route = next(
        text
        for path, text in unreachable.evidence_files.items()
        if path.endswith("route-table.txt")
    )
    probe = next(
        text
        for path, text in unreachable.evidence_files.items()
        if path.endswith("probe.log")
    )
    assert "policy lookup 100" in route
    assert "next-hop 10.20.0.7" in route
    assert "unreachable" in route.lower()
    assert "port 60000" in probe and "port 22" in probe
    assert "main lookup" in probe


def test_vfreq8005_005_peer_clear_evidence_moves_with_holdout_rank():
    scenario = _by_id(_catalog())["fault.mindcluster.vfreq8005.005"]
    twin = variants.perturb_identifiers(scenario)
    peer_log = next(
        text
        for path, text in twin.evidence_files.items()
        if path.endswith("peer-rank.log")
    )

    assert "rank-3" in peer_log
    assert "device-3" in peer_log
    assert "80E18005 clear" in peer_log


def test_early_cluster_attach_failures_target_job_and_control_plane():
    scenarios = _by_id(_catalog())
    expected_locations = {
        "fault.vc.queue01.001": "cluster/control-plane/volcano-scheduler",
        "fault.vc.queue01.002": "cluster/control-plane/volcano-webhook",
        "fault.vc.queue01.006": "cluster/control-plane/ascend-operator",
        "fault.vc.cfg.201": "cluster/control-plane/volcano-webhook",
        "fault.mindcluster.opctl.203": "cluster/control-plane/ascend-operator",
    }
    for scenario_id, location in expected_locations.items():
        scenario = scenarios[scenario_id]
        assert scenario.root_cause.targets == ("ascendjob/train-job",)
        assert scenario.root_cause.locations == (location,)
        evidence = "\n".join(scenario.evidence_files.values())
        evidence += "\n" + "\n".join(
            str(entry.get("description", "")) for entry in scenario.evidence_catalog
        )
        assert "ascendjob/train-job" in evidence.lower()
        assert location in evidence.lower()


def test_initial_retained_clue_kinds_match_their_catalog_entries():
    mismatches = []
    for scenario in _catalog():
        catalog_by_id = {
            entry["id"]: entry
            for entry in scenario.evidence_catalog
        }
        for clue in scenario.removal.retained_clues:
            entry = catalog_by_id.get(clue.id)
            if entry is not None and entry.get("kind") != clue.kind:
                mismatches.append(
                    (scenario.scenario_id, clue.id, clue.kind, entry.get("kind"))
                )

    assert mismatches == []


def test_initial_topology_evidence_is_accepted_only_for_root_rank_or_node_identity():
    no_root_identity = frozenset(
        {
            "fault.vc.gp.001",
            "fault.vc.cfg.001",
            "fault.mindcluster.opctl.001",
            "fault.mindcluster.opctl.003",
            "fault.mindcluster.opctl.004",
            "fault.mindcluster.opctl.005",
            "fault.vc.queue01.001",
            "fault.vc.queue01.002",
            "fault.vc.queue01.006",
            "fault.vc.cfg.201",
            "fault.vc.queue01.201",
            "fault.mindcluster.opctl.203",
        }
    )
    topology_scenarios = {}
    for scenario in _catalog():
        topology_ids = {
            entry["id"]
            for entry in scenario.evidence_catalog
            if entry.get("kind") == "deployment_topology"
        }
        if topology_ids:
            topology_scenarios[scenario.scenario_id] = topology_ids

    assert len(topology_scenarios) == 190
    assert no_root_identity <= set(topology_scenarios)
    assert len(set(topology_scenarios) - no_root_identity) == 178

    for scenario in _catalog():
        topology_ids = topology_scenarios.get(scenario.scenario_id, set())
        if not topology_ids:
            continue
        gold_refs = set(scenario.gold_submission()["evidence_refs"])
        if scenario.scenario_id in no_root_identity:
            assert topology_ids.isdisjoint(gold_refs), scenario.scenario_id
        else:
            assert topology_ids <= gold_refs, scenario.scenario_id


def test_opctl203_configmap_lookup_is_job_and_operator_scoped():
    scenario = _by_id(_catalog())["fault.mindcluster.opctl.203"]

    assert scenario.symptom["summary"] == (
        "AscendJob initialization stalls while retrieving ranktable state"
    )
    assert all(step.rank == "" for step in scenario.chain.steps)
    assert scenario.root_cause.targets == ("ascendjob/train-job",)
    assert scenario.root_cause.locations == (
        "cluster/control-plane/ascend-operator",
    )
    assert scenario.negative_submission["root_cause_targets"] == [
        "ascendjob/train-job",
    ]
    assert scenario.negative_submission["locations"] == [
        "cluster/control-plane/ascend-operator",
    ]
    assert scenario.removal.removed_artifacts == (
        "ascendjob-configmap-record",
    )
    assert set(scenario.removal.removed_content) == {
        "ascendjob-configmap-record",
    }
    assert {
        clue.target for clue in scenario.removal.retained_clues
    } == {"ascendjob/train-job"}

    state = next(
        text
        for path, text in scenario.evidence_files.items()
        if path.endswith("configmap-state.txt")
    )
    assert "job: ascendjob/train-job" in state
    assert "component: cluster/control-plane/ascend-operator" in state

    replay = "\n".join(
        str(view.get("stdout", ""))
        for view in scenario.replay_views
    )
    assert (
        "ascendjob/train-job rings-config-train-job not found at ascend-operator"
        in replay
    )

    catalog = {entry["id"]: entry for entry in scenario.evidence_catalog}
    for entry_id in ("ev.configmap.notfound", "ev.generator.present"):
        description = catalog[entry_id]["description"]
        assert "ascendjob/train-job" in description
        assert "ascend-operator" in description


def test_aic202_chain_root_and_clock_match_pinned_source_and_epoch():
    scenario = _by_id(_catalog())["fault.mindcluster.aic8009.202"]
    assert [step.node for step in scenario.chain.steps] == [
        "uce_time_cached",
        "aic_classified",
        "rc.accompany",
    ]
    assert [step.evidence.line for step in scenario.chain.steps] == [62, 447, 130]
    assert scenario.chain.root_step_index == 2
    assert scenario.chain.root_node == "rc.accompany"
    assert scenario.removal.removed_nodes == ("rc.accompany",)
    assert scenario.chain.clock.timezone == "UTC+08:00"
    assert "1773810000000" in "\n".join(scenario.evidence_files.values())


def test_cqe203_chain_root_is_ranktable_failure_not_cqe_reporter():
    scenario = _by_id(_catalog())["fault.mindcluster.cqe8608.203"]
    assert [step.node for step in scenario.chain.steps] == [
        "rc.cqe_fault_recovery_start",
        "rc.ranktable_false",
        "strategy_fallback_exit",
    ]
    assert [step.evidence.line for step in scenario.chain.steps] == [431, 164, 958]
    assert scenario.chain.root_step_index == 1
    assert scenario.chain.root_node == "rc.ranktable_false"
    assert scenario.removal.removed_nodes == ("rc.ranktable_false",)
