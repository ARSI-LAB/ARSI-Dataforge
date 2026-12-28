"""A2 expert-review regressions for the 20 MindCluster scenarios.

The write scope includes uce_retry.json only for fault.mindcluster.uce1801.003.
These tests reject duplicate file-backed evidence IDs and verify that semantic
clues are merged without losing either side of the causal story.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

import pytest

from tests.faultsrc.pin_roots import configured_pin_root

from data_designer.pipelines.envsynth.domains import faultsrc_profile
from data_designer.pipelines.faultsrc.package import CATALOG_PATH
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor


TARGET_IDS = (
    "fault.mindcluster.cqe8608.002",
    "fault.mindcluster.cqe8608.004",
    "fault.mindcluster.cqe8608.005",
    "fault.mindcluster.cqe8608.006",
    "fault.mindcluster.cqe8608.201",
    "fault.mindcluster.cqe8608.203",
    "fault.mindcluster.hccl860b.001",
    "fault.mindcluster.hccl860b.002",
    "fault.mindcluster.hccl860b.003",
    "fault.mindcluster.hccl860b.004",
    "fault.mindcluster.hccl860b.005",
    "fault.mindcluster.hccl860b.006",
    "fault.mindcluster.hccl860b.201",
    "fault.mindcluster.uce1801.003",
    "fault.mindcluster.uce1805.005",
    "fault.mindcluster.wsub8605.001",
    "fault.mindcluster.wsub8605.003",
    "fault.mindcluster.wsub8605.004",
    "fault.mindcluster.wsub8605.005",
    "fault.mindcluster.wsub8605.006",
)

PIN_REPOSITORIES = {
    "ascend-device-plugin": "mind-cluster",
    "clusterd": "mind-cluster",
    "taskd": "mind-cluster",
}

MERGE_CASES = (
    (
        "fault.mindcluster.cqe8608.002",
        "ev.rank1.recover_armed",
        "ev.rank1.ha_destroy",
        ("init process recover succeed", "readiness", "605", "destroy"),
    ),
    (
        "fault.mindcluster.cqe8608.004",
        "ev.rank0.ranktable_failed",
        "ev.rank0.strategy_exit",
        ("ranktable", "failed", "300", "choose strategy:exit"),
    ),
    (
        "fault.mindcluster.cqe8608.005",
        "ev.rank1.fault_cm",
        "ev.rank1.fault_persists",
        ("five", "3s", "fault-cm"),
    ),
    (
        "fault.mindcluster.cqe8608.005",
        "ev.rank1.disappear_timeout",
        "ev.rank1.recover_timeout",
        ("15", "disappear", "recover timeout", "exit"),
    ),
    (
        "fault.mindcluster.cqe8608.006",
        "ev.rank2.report_timeout",
        "ev.rank2.job_killed",
        ("900", "reset configmap", "kill", "without strategy"),
    ),
    (
        "fault.mindcluster.cqe8608.201",
        "ev.rank2.recover_armed",
        "ev.rank2.ha_destroy",
        ("init process recover succeed", "readiness", "605", "destroy"),
    ),
    (
        "fault.mindcluster.cqe8608.203",
        "ev.rank1.ranktable_failed",
        "ev.rank1.strategy_exit",
        ("ranktable", "failed", "300", "choose strategy:exit"),
    ),
    (
        "fault.mindcluster.hccl860b.001",
        "ev.rank0.grpc_type1",
        "ev.rank0.normal_exit",
        ("faults=rank-0:1", "choose strategy:exit"),
    ),
    (
        "fault.mindcluster.hccl860b.002",
        "ev.rank1.grpc_type1",
        "ev.rank1.normal_exit",
        ("faults=rank-1:1", "choose strategy:exit"),
    ),
    (
        "fault.mindcluster.hccl860b.003",
        "ev.rank2.grpc_type1",
        "ev.rank2.normal_exit",
        ("faults=rank-2:1", "choose strategy:exit"),
    ),
    (
        "fault.mindcluster.hccl860b.004",
        "ev.rank3.filter_then_cannot",
        "ev.rank3.recovery_dispatch",
        (
            "filter retry",
            "cannot filter",
            "fault upgrade  to restartbusiness",
            "add hccl error:",
        ),
    ),
    (
        "fault.mindcluster.hccl860b.005",
        "ev.rank0.ttl_delete",
        "ev.rank0.grpc_type1",
        ("61", "expired", "faults=rank-0:1", "choose strategy:exit"),
    ),
    (
        "fault.mindcluster.hccl860b.006",
        "ev.rank1.linkdown_map",
        "ev.rank1.add_linkdown",
        ("linkdowndevice", "forceadd=true", "restartbusiness"),
    ),
    (
        "fault.mindcluster.hccl860b.201",
        "ev.rank1.grpc_type1",
        "ev.rank1.normal_exit",
        ("faults=rank-1:1", "choose strategy:exit"),
    ),
    (
        "fault.mindcluster.uce1801.003",
        "ev.rank2.mixed_cache",
        "ev.rank2.demote_exit",
        ("rank-2:0,rank-3:2", "demot", "choose strategy:exit"),
    ),
    (
        "fault.mindcluster.uce1805.005",
        "ev.rank4.fault_cm",
        "ev.rank4.no_recovery",
        (
            "five",
            "80e01805",
            "rank-4",
            "device-4",
            "nothandlefault",
            "no recovery",
        ),
    ),
    (
        "fault.mindcluster.wsub8605.001",
        "ev.rank0.recovery_window",
        "ev.rank0.no_recovery_timeout",
        ("30", "recovery", "timeout"),
    ),
    (
        "fault.mindcluster.wsub8605.004",
        "ev.rank3.fault_cm",
        "ev.rank3.subhealth",
        ("17:19:34", "subhealth", "snapshot"),
    ),
    (
        "fault.mindcluster.wsub8605.006",
        "ev.rank5.fault_timeout",
        "ev.rank5.recover_timeout",
        ("31", "30", "61", "60", "timeout"),
    ),
)


def _by_id() -> dict:
    return {
        scenario.scenario_id: scenario
        for scenario in load_recipe("full").catalog_factory()
    }


def _catalog_entry(scenario, entry_id: str) -> dict:
    for entry in scenario.evidence_catalog:
        if entry["id"] == entry_id:
            return entry
    raise AssertionError(f"{entry_id} not cataloged in {scenario.scenario_id}")


def _clue(scenario, clue_id: str):
    for clue in scenario.removal.retained_clues:
        if clue.id == clue_id:
            return clue
    raise AssertionError(f"{clue_id} not retained in {scenario.scenario_id}")


def _entry_by_path_suffix(scenario, suffix: str) -> dict:
    matches = [
        entry
        for entry in scenario.evidence_catalog
        if str(entry.get("path", "")).endswith(suffix)
    ]
    assert len(matches) == 1, (scenario.scenario_id, suffix, matches)
    return matches[0]


def _assert_tokens(text: str, tokens: tuple[str, ...], label: str) -> None:
    lowered = text.lower()
    missing = [token for token in tokens if token.lower() not in lowered]
    assert not missing, (label, missing, text)


def _source_steps(scenario) -> list:
    return [
        step
        for step in scenario.chain.steps
        if step.evidence.kind == "source_anchor"
    ]


def _wsub_anchor_key(anchor) -> str:
    name = anchor.file.rsplit("/", 1)[-1]
    if name == "fault_code.go":
        return str(anchor.line)
    if name == "faultCustomization.json":
        return f"config{anchor.line}"
    return f"{name}:{anchor.line}"


def _pin_root() -> Path:
    root = configured_pin_root()
    if not root.is_dir():
        pytest.skip("source pin root is not configured or unavailable")
    return Path(root)


def _resolve_pinned_anchor(anchor) -> None:
    assert anchor.repo in PIN_REPOSITORIES, anchor.repo
    pin = load_pin_entries()[anchor.repo]
    resolve_source_anchor(
        anchor,
        _pin_root() / PIN_REPOSITORIES[anchor.repo],
        commit=pin["commit"],
    )


@pytest.mark.parametrize("scenario_id", TARGET_IDS)
def test_a2_review_target_evidence_has_no_duplicate_paths_and_closed_refs(
    scenario_id: str,
) -> None:
    scenario = _by_id()[scenario_id]
    catalog_ids = [entry["id"] for entry in scenario.evidence_catalog]
    clue_ids = [clue.id for clue in scenario.removal.retained_clues]

    assert len(catalog_ids) == len(set(catalog_ids)), scenario_id
    assert len(clue_ids) == len(set(clue_ids)), scenario_id

    paths = [
        entry["path"]
        for entry in scenario.evidence_catalog
        if entry.get("path")
    ]
    duplicates = sorted(
        path for path, count in Counter(paths).items() if count > 1
    )
    assert not duplicates, (scenario_id, duplicates)

    refs = scenario.negative_submission["evidence_refs"]
    assert refs, scenario_id
    assert len(refs) == len(set(refs)), (scenario_id, refs)
    assert set(refs) <= set(catalog_ids) | set(clue_ids), (
        scenario_id,
        set(refs) - (set(catalog_ids) | set(clue_ids)),
    )


@pytest.mark.parametrize(
    ("scenario_id", "first_id", "second_id", "tokens"),
    MERGE_CASES,
)
def test_a2_review_semantic_clues_merge_without_losing_meaning(
    scenario_id: str,
    first_id: str,
    second_id: str,
    tokens: tuple[str, ...],
) -> None:
    scenario = _by_id()[scenario_id]
    catalog = {entry["id"]: entry for entry in scenario.evidence_catalog}
    clues = {clue.id: clue for clue in scenario.removal.retained_clues}

    survivors = [entry_id for entry_id in (first_id, second_id) if entry_id in catalog]
    assert len(survivors) == 1, (scenario_id, first_id, second_id, survivors)

    surviving_id = survivors[0]
    removed_ids = {first_id, second_id} - {surviving_id}
    assert surviving_id in clues, (scenario_id, surviving_id)
    assert not (removed_ids & set(clues)), (scenario_id, removed_ids & set(clues))

    entry = catalog[surviving_id]
    clue = clues[surviving_id]
    path = entry.get("path")
    assert path and path in scenario.evidence_files, (scenario_id, surviving_id)
    _assert_tokens(
        str(entry.get("description", "")),
        tokens,
        f"{scenario_id}:{surviving_id}:description",
    )
    _assert_tokens(
        str(clue.expected),
        tokens,
        f"{scenario_id}:{surviving_id}:expected",
    )


def test_wsub8605_001_root_chain_uses_actual_duration_threshold_mechanism() -> None:
    scenario = _by_id()["fault.mindcluster.wsub8605.001"]
    source_steps = _source_steps(scenario)
    keys = [_wsub_anchor_key(step.evidence) for step in source_steps]

    assert "1494" not in keys
    expected = ("1524", "1527", "959", "config35")
    positions = []
    for key in expected:
        assert key in keys, (scenario.scenario_id, key, keys)
        positions.append(keys.index(key))
    assert positions == sorted(positions), keys

    anchors = {_wsub_anchor_key(step.evidence): step.evidence for step in source_steps}
    assert anchors["1524"].expected_text == (
        "if duration <= timeoutThreshold*SecondMagnification {"
    )
    assert "handleNotTimeoutCondition" in anchors["1527"].expected_text
    for step in source_steps:
        _resolve_pinned_anchor(step.evidence)


@pytest.mark.parametrize(
    ("scenario_id", "expected_keys"),
    (
        (
            "fault.mindcluster.wsub8605.003",
            (
                "1524",
                "1564",
                "923",
                "1663",
            ),
        ),
        (
            "fault.mindcluster.wsub8605.006",
            (
                "1524",
                "1557",
                "1559",
                "1564",
                "923",
                "1663",
            ),
        ),
    ),
)
def test_wsub8605_chains_follow_pinned_mechanism_order(
    scenario_id: str,
    expected_keys: tuple[str, ...],
) -> None:
    scenario = _by_id()[scenario_id]
    source_steps = _source_steps(scenario)
    assert [_wsub_anchor_key(step.evidence) for step in source_steps] == list(
        expected_keys
    )

    steps = scenario.chain.steps
    assert "threshold" in steps[0].node
    assert "reset" not in steps[0].node
    assert [step.step for step in steps] == list(
        range(steps[0].step, steps[0].step + len(steps))
    )
    assert all(
        later.timestamp_ms > earlier.timestamp_ms
        for earlier, later in zip(steps, steps[1:])
    )

    for step in source_steps:
        _resolve_pinned_anchor(step.evidence)


def test_wsub8605_004_separates_fault_cm_snapshot_from_window_duration() -> None:
    scenario = _by_id()["fault.mindcluster.wsub8605.004"]
    fault_cm = _entry_by_path_suffix(scenario, "/configs/fault-cm.yaml")
    windows = _entry_by_path_suffix(scenario, "/configs/fault-windows.txt")
    fault_cm_clue = _clue(scenario, fault_cm["id"])
    fault_cm_texts = (
        str(fault_cm.get("description", "")),
        str(fault_cm_clue.expected),
    )

    for text in fault_cm_texts:
        _assert_tokens(text, ("17:19:34", "subhealth", "snapshot"), fault_cm["id"])
        lowered = text.lower()
        assert "14 minutes" not in lowered, (fault_cm["id"], text)
        assert "five minutes" not in lowered, (fault_cm["id"], text)
        assert "four windows" not in lowered, (fault_cm["id"], text)

    windows_description = str(windows.get("description", "")).lower()
    assert "14 minutes" in windows_description
    assert "five minutes" not in windows_description

    fault_cm_public = scenario.evidence_files[fault_cm["path"]]
    assert "17:19:34" in fault_cm_public
    assert "SubHealth" in fault_cm_public


def test_wsub8605_005_attributes_short_windows_to_fault_windows_file() -> None:
    scenario = _by_id()["fault.mindcluster.wsub8605.005"]
    fault_cm = _entry_by_path_suffix(scenario, "/configs/fault-cm.yaml")
    windows = _entry_by_path_suffix(scenario, "/configs/fault-windows.txt")
    fault_cm_clue = _clue(scenario, fault_cm["id"])
    windows_clue = _clue(scenario, windows["id"])

    for text in (
        str(fault_cm.get("description", "")),
        str(fault_cm_clue.expected),
    ):
        _assert_tokens(text, ("18:45:00", "snapshot"), fault_cm["id"])
        lowered = text.lower()
        assert "six" not in lowered, (fault_cm["id"], text)
        assert "ten minutes" not in lowered, (fault_cm["id"], text)

    for text in (
        str(windows.get("description", "")),
        str(windows_clue.expected),
    ):
        _assert_tokens(text, ("six", "18", "26"), windows["id"])

    duration_config = _entry_by_path_suffix(
        scenario, "/configs/fault-duration-config.yaml"
    )
    no_timeout = _entry_by_path_suffix(
        scenario, "/dl_log/devicePlugin/devicePlugin-1763655349.log"
    )
    assert "EventClass: Network" not in scenario.evidence_files[duration_config["path"]]
    assert "FaultHandling: SubHealthFault" in scenario.evidence_files[
        duration_config["path"]
    ]
    assert (
        "22.00 seconds <= 30 seconds" in scenario.evidence_files[no_timeout["path"]]
    )
    assert all(step.evidence.line != 61 for step in scenario.chain.steps)

    catalog_ids = {entry["id"] for entry in scenario.evidence_catalog}
    assert "ev.absence.no_rank_device_cqe" in catalog_ids
    assert "no-error-cqe-or-task-termination" in scenario.removal.absence_signals
    assert (
        scenario.removal.absence_signals.count("no-error-cqe-or-task-termination")
        == 1
    )


def test_uce1805_005_retains_exactly_five_not_handle_fault_snapshots() -> None:
    scenario = _by_id()["fault.mindcluster.uce1805.005"]
    fault_cm = _entry_by_path_suffix(scenario, "/configs/fault-cm.yaml")
    public = scenario.evidence_files[fault_cm["path"]]

    assert public.count("80E01805") == 5
    assert public.count("rank-4") == 5
    assert public.count("device-4") == 5
    assert public.count("NotHandleFault") == 5


def test_cqe8608_201_preserves_ha_policy_public_contract() -> None:
    scenario = _by_id()["fault.mindcluster.cqe8608.201"]
    public_text = "\n".join(scenario.evidence_files.values())

    assert "high_availability_switch: off" in public_text
    assert "readiness_timeout_seconds: 600" in public_text
    assert "recovery readiness wait elapsed 605s" in public_text


def test_a2_incremental_uce1801_003_unique_catalog_paths():
    data_path = (
        Path(__file__).parents[2]
        / "data_designer"
        / "pipelines"
        / "faultsrc"
        / "scenarios"
        / "data"
        / "uce_retry.json"
    )
    scenarios = json.loads(data_path.read_text(encoding="utf-8"))
    target_id = "fault.mindcluster.uce1801.003"

    target = next(
        scenario
        for scenario in scenarios
        if isinstance(scenario, dict) and scenario.get("scenario_id") == target_id
    )
    catalog = target["evidence_catalog"]
    paths = [entry["path"] for entry in catalog if entry.get("path")]
    assert len(paths) == len(set(paths))


def test_hccl860b_201_uses_normal_fault_exit_anchors() -> None:
    scenario = _by_id()["fault.mindcluster.hccl860b.201"]
    steps = scenario.chain.steps

    assert [step.evidence.line for step in steps] == [517, 402, 106, 846, 1048]
    assert [step.node for step in steps[1:]] == [
        "hccl_code_classified",
        "grpc_type1_preserved",
        "normal_fault_case",
        "normal_exit_decision",
    ]
    assert steps[1].entry_code == "8C1F860B"
    assert steps[2].evidence.expected_text == (
        "fault.FaultType = constant.NormalFaultType"
    )
    assert all(
        step.domain == "D3" and step.component == "clusterd" for step in steps
    )


def test_uce1805_001_does_not_chain_static_not_handle_config() -> None:
    scenario = _by_id()["fault.mindcluster.uce1805.001"]
    steps = scenario.chain.steps

    assert [step.evidence.line for step in steps] == [936, 458]
    assert all(
        not step.evidence.file.endswith("/build/faultCode.json")
        for step in steps
    )
    assert steps[1].entry_code == "80E01805"
    assert steps[1].domain == "D3"
    assert scenario.root_cause.types == ("fault_persistent",)


def test_vfreq8005_003_uses_local_frequency_threshold() -> None:
    scenario = _by_id()["fault.mindcluster.vfreq8005.003"]
    steps = scenario.chain.steps

    assert scenario.root_cause.types == ("fault_persistent",)
    assert scenario.root_cause.domains == ("D5",)
    assert [step.evidence.line for step in steps] == [690, 21, 877, 184]
    assert steps[0].node == "rc.recurring_device_fault_rank2"
    assert steps[0].component == "ascend-device-plugin"
    assert scenario.negative_submission["root_cause_types"] == ["agent_report_lost"]


def test_vfreq8005_006_threshold_is_reached_only_on_third_occurrence() -> None:
    scenario = _by_id()["fault.mindcluster.vfreq8005.006"]
    fault_cm = _entry_by_path_suffix(scenario, "/configs/fault-cm.yaml")
    clusterd = _entry_by_path_suffix(
        scenario, "/clusterd-1763701215.log"
    )

    snapshots = scenario.evidence_files[fault_cm["path"]].split("- timestamp:")
    assert len(snapshots) == 4
    assert 'faultHandling: "NormalNPU"' in snapshots[1]
    assert 'faultHandling: "NormalNPU"' in snapshots[2]
    assert 'faultHandling: "ManuallySeparateNPU"' in snapshots[3]

    clusterd_text = scenario.evidence_files[clusterd["path"]]
    timestamps = re.findall(r"2026-03-24 \d{2}:\d{2}:\d{2}\.\d{3}", clusterd_text)
    assert timestamps == sorted(timestamps)
    assert timestamps[0] == "2026-03-24 01:33:46.000"


@pytest.mark.parametrize(
    "scenario_id",
    (
        "fault.mindcluster.aic8009.201",
        "fault.mindcluster.uce1805.005",
        "fault.mindcluster.vfreq8005.001",
    ),
)
def test_absence_signals_project_distinct_public_descriptions(
    scenario_id: str,
) -> None:
    recipe = load_recipe("full")
    scenario = _by_id()[scenario_id]
    domain = faultsrc_profile.build_domain([scenario], recipe.spec_factory())
    public_catalog = json.loads(
        domain["terminal"]["workspace"][CATALOG_PATH]
    )
    absences = [
        entry
        for entry in public_catalog["evidence"][scenario_id]
        if entry["kind"] == "absence_signal"
    ]

    assert len(absences) >= 2
    descriptions = [entry["description"] for entry in absences]
    assert len(descriptions) == len(set(descriptions))
    assert descriptions == [
        f"Expected absence for catalog entry {entry['id']}."
        for entry in absences
    ]
