"""Perturbation coverage assertion + S1 identifier-class extension (fix I4).

The operator must perturb EVERY identifier present in a holdout scenario's
evidence, not just the S0 rank/node/IP literals. These tests pin three things:

* S1 identifier classes outside the old S0 map (rank-4/5, node-c hostnames,
  device-N names, pod-uid-N pods, 10.20.0.x receiver IPs) are now perturbed.
* An identifier the map cannot perturb fails closed (UncoveredIdentifierError)
  instead of silently shipping an unperturbed memorization anchor with
  changed=True (the I4 defect).
* The four shipped execution-sync twins keep their exact S0 mapping, stay
  involutive and deterministic, and embedded lookalikes / node-local config
  indices are never touched.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.faultsrc import fd_layout, variants
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.hccl_retry import hccl_retry_scenarios
from data_designer.pipelines.faultsrc.scenarios.host_cqe import host_cqe_scenarios
from data_designer.pipelines.faultsrc.scenarios.inference_runtime import (
    inference_runtime_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.taskd_recovery import (
    taskd_recovery_scenarios,
)
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.split import build_split_plan
from data_designer.pipelines.faultsrc.variants import (
    _sub,
    perturb_holdout,
    perturb_identifiers,
)

from tests.faultsrc.fixtures import identifiable_scenario


def _by_id(scenarios, scenario_id):
    return next(sc for sc in scenarios if sc.scenario_id == scenario_id)


def _with_extra_evidence(scenario, name, text):
    path = fd_layout.evidence_path(scenario.scenario_id, name)
    return dataclasses.replace(
        scenario, evidence_files={**scenario.evidence_files, path: text}
    )


def _perturbed_strings(scenario):
    value = dataclasses.asdict(scenario)

    def walk(item):
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            for key, child in item.items():
                yield key
                yield from walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                yield from walk(child)

    return "\n".join(walk(value))


def _topology_mapping(scenario):
    entry = next(
        entry
        for entry in scenario.evidence_catalog
        if entry.get("kind") == "deployment_topology"
    )
    document = json.loads(scenario.evidence_files[entry["path"]])
    return {
        "rank-{}".format(device["rank_id"]): server["server_id"]
        for server in document["server_list"]
        for device in server["device"]
    }


_S1_BUILDERS = [
    taskd_recovery_scenarios,
    hccl_retry_scenarios,
    host_cqe_scenarios,
    inference_runtime_scenarios,
]


# --- (a) S1 identifier classes outside the old S0 map are now perturbed ---


@pytest.mark.parametrize(
    "text,expected",
    [
        ("rank-4", "rank-6"),
        ("rank-5", "rank-7"),
        ("rank-15", "rank-13"),
        ("rank[4]", "rank[6]"),
        ("rank4", "rank6"),
        ("job-worker-4", "job-worker-6"),
        ('"rank_id": "4"', '"rank_id": "6"'),
        ("node-c", "node-d"),
        ("device-0", "device-2"),
        ("device-1", "device-3"),
        ("Device 0 is occupied", "Device 2 is occupied"),
        ("Device 1 is occupied", "Device 3 is occupied"),
        ("pod-uid-1", "pod-uid-3"),
        ("10.20.0.8", "10.20.0.7"),
        ("10.20.0.7", "10.20.0.8"),
    ],
)
def test_s1_identifier_tokens_are_perturbed(text, expected):
    assert _sub(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("rank-2..rank-5", "rank-0..rank-1, rank-6..rank-7"),
        ("rank-1..rank-4", "rank-0..rank-1, rank-3, rank-6"),
        ("rank-0..rank-7", "rank-0..rank-7"),
        ("rank-0..rank-3", "rank-0..rank-3"),
        ("rank-0..rank-15", "rank-0..rank-15"),
        ("rank-1 and rank-2", "rank-3 and rank-0"),
    ],
)
def test_rank_expressions_are_permuted_as_sets_and_involutive(text, expected):
    once = _sub(text)
    assert once == expected
    assert _sub(once) == text


def test_perturbed_ei0002_204_rank_universe_is_consistent():
    base = _by_id(
        load_recipe("full").catalog_factory(), "fault.ic.ei0002.204"
    )
    twin = perturb_identifiers(base)
    base_entry = next(
        text
        for path, text in base.evidence_files.items()
        if path.endswith("entry-times.log")
    )
    twin_entry = next(
        text
        for path, text in twin.evidence_files.items()
        if path.endswith("entry-times.log")
    )
    base_sequence = next(
        text
        for path, text in base.evidence_files.items()
        if path.endswith("task-sequence-align.log")
    )
    twin_sequence = next(
        text
        for path, text in twin.evidence_files.items()
        if path.endswith("task-sequence-align.log")
    )

    assert [line.split()[0] for line in base_entry.splitlines()] == [
        "rank-2",
        "rank-3",
        "rank-4",
        "rank-5",
    ]
    assert [line.split()[0] for line in twin_entry.splitlines()] == [
        "rank-0",
        "rank-1",
        "rank-6",
        "rank-7",
    ]
    assert "present on rank-2..rank-5" in base_sequence
    assert (
        "present on rank-0..rank-1, rank-6..rank-7" in twin_sequence
    )
    assert "rank-0..rank-7" not in twin_sequence
    assert twin.root_cause.targets == ("rank-6",)
    assert twin.root_cause.locations == ("node-b/rank-6/process",)


def test_device_display_token_is_detected_and_perturbed_in_scenario():
    scenario = _with_extra_evidence(
        identifiable_scenario(),
        "device-display.log",
        "Device 1 is occupied by multiple containers\n",
    )

    twin = perturb_identifiers(scenario)
    evidence = "\n".join(twin.evidence_files.values())

    assert "Device 3 is occupied by multiple containers" in evidence
    assert "Device 1 is occupied by multiple containers" not in evidence


def test_taskd_rank4_target_and_location_move():
    sc = _by_id(taskd_recovery_scenarios(), "fault.mindcluster.taskdflow.005")
    twin = perturb_identifiers(sc)
    assert twin.root_cause.targets == ("rank-6",)
    assert twin.root_cause.locations == ("node-b/rank-6/process",)


def test_taskd_rank5_target_moves():
    sc = _by_id(taskd_recovery_scenarios(), "fault.mindcluster.taskdflow.006")
    twin = perturb_identifiers(sc)
    assert twin.root_cause.targets == ("rank-7",)


def test_host_cqe_node_c_hostname_moves():
    sc = _by_id(host_cqe_scenarios(), "fault.mindcluster.hostcqe4c1f.004")
    twin = perturb_identifiers(sc)
    assert twin.root_cause.targets == ("rank-1",)
    assert twin.root_cause.locations == ("node-d/rank-1/process",)


def test_hccl_retry_device_name_and_pod_uid_move():
    sc = _by_id(hccl_retry_scenarios(), "fault.mindcluster.hccl860b.002")
    twin = perturb_identifiers(sc)
    timing = twin.removal.removed_content["recover-timing-record"]
    assert "device-3" in timing
    assert "job-worker-3" in timing
    assert "device-1" not in timing
    evidence = "\n".join(twin.evidence_files.values())
    assert "pod-uid-3" in evidence
    assert "pod-uid-1" not in evidence


def test_inference_receiver_ip_moves():
    sc = _by_id(inference_runtime_scenarios(), "fault.mindie.flow.003")
    twin = perturb_identifiers(sc)
    base_line = next(
        text
        for text in sc.evidence_files.values()
        if "receiverAddr=10.20.0.8:1025 DECODE_TIME_OUT" in text
    )
    twin_line = next(
        text
        for text in twin.evidence_files.values()
        if "DECODE_TIME_OUT" in text
    )
    assert "receiverAddr=10.20.0.8:1025" in base_line
    assert "receiverAddr=10.20.0.7:1025" in twin_line
    assert "receiverAddr=10.20.0.8:1025" not in twin_line


def test_node_filename_suffix_moves_with_node_identity():
    scenarios = tuple(load_recipe("full").catalog_factory())
    sc = _by_id(scenarios, "fault.ic.ei0016.003")

    twin = perturb_identifiers(sc)

    assert twin.root_cause.targets == ("rank-1",)
    assert twin.root_cause.locations == ("node-d/rank-1/process",)
    twin_text = _perturbed_strings(twin)
    assert "node-d-load.txt" in twin_text
    assert "/logs/node-c-load.txt" not in twin_text
    assert "node-c" not in twin_text


def test_spaced_rank_log_token_moves_with_rank_identity():
    scenarios = tuple(load_recipe("full").catalog_factory())
    sc = _by_id(scenarios, "fault.mindcluster.opctl.002")

    twin = perturb_identifiers(sc)

    assert twin.root_cause.targets == ("rank-0",)
    assert twin.root_cause.locations == ("node-a/rank-0/process",)
    twin_text = _perturbed_strings(twin)
    assert "pod rank 0 has no device assignment" in twin_text
    assert "pod rank 2 has no device assignment" not in twin_text


def test_authored_slow_node_evidence_matches_gold_and_topology():
    sc = _by_id(
        tuple(load_recipe("full").catalog_factory()),
        "fault.ic.ei0016.003",
    )

    assert sc.root_cause.types == ("slow_node",)
    assert sc.root_cause.targets == ("rank-3",)
    assert sc.root_cause.locations == ("node-c/rank-3/process",)
    assert _topology_mapping(sc)["rank-3"] == "node-c"
    load_path = next(
        path for path in sc.evidence_files if path.endswith("node-c-load.txt")
    )
    assert "load1 14.2" in sc.evidence_files[load_path]
    assert "npu_modules: loading until 11:58:50" in sc.evidence_files[load_path]

    twin = perturb_identifiers(sc)
    assert twin.root_cause.targets == ("rank-1",)
    assert twin.root_cause.locations == ("node-d/rank-1/process",)
    assert _topology_mapping(twin)["rank-1"] == "node-d"
    twin_load_path = next(
        path for path in twin.evidence_files if path.endswith("node-d-load.txt")
    )
    assert "load1 14.2" in twin.evidence_files[twin_load_path]


def test_authored_jobinfo_failure_identity_is_consistent_across_evidence():
    sc = _by_id(
        tuple(load_recipe("full").catalog_factory()),
        "fault.mindcluster.opctl.002",
    )

    assert sc.root_cause.targets == ("rank-2",)
    assert sc.root_cause.locations == ("node-b/rank-2/process",)
    assert _topology_mapping(sc)["rank-2"] == "node-b"
    flattened = "\n".join(sc.evidence_files.values())
    assert "pod rank 2 has no device assignment" in flattened
    assert "rank-2 device_id=null" in flattened

    twin = perturb_identifiers(sc)
    assert twin.root_cause.targets == ("rank-0",)
    assert twin.root_cause.locations == ("node-a/rank-0/process",)
    assert _topology_mapping(twin)["rank-0"] == "node-a"
    twin_flattened = "\n".join(twin.evidence_files.values())
    assert "pod rank 0 has no device assignment" in twin_flattened
    assert "rank-0 device_id=null" in twin_flattened
    assert "pod rank 2 has no device assignment" not in twin_flattened


@pytest.mark.parametrize("builder", _S1_BUILDERS)
def test_s1_roundtrip_involution(builder):
    for sc in builder():
        once = perturb_identifiers(sc)
        assert perturb_identifiers(once) == sc, sc.scenario_id


@pytest.mark.parametrize("builder", _S1_BUILDERS)
def test_s1_supported_identifiers_all_covered(builder):
    # Every identifier these families ship is perturbable: no fail-closed raise.
    for sc in builder():
        perturb_identifiers(sc)


# --- (b) coverage assertion fails closed on an unperturbed identifier ---


def test_unsupported_ip_fails_closed():
    sc = _with_extra_evidence(
        identifiable_scenario(), "receiver.log", "receiverAddr=172.16.0.5:1025\n"
    )
    with pytest.raises(ValueError) as exc:
        perturb_identifiers(sc)
    assert "172.16.0.5" in str(exc.value)
    assert type(exc.value).__name__ == "UncoveredIdentifierError"


def test_unsupported_node_hostname_fails_closed():
    sc = _with_extra_evidence(
        identifiable_scenario(), "topo.log", "scheduler placed the pod on node-zeta\n"
    )
    with pytest.raises(ValueError) as exc:
        perturb_identifiers(sc)
    assert "node-zeta" in str(exc.value)
    assert type(exc.value).__name__ == "UncoveredIdentifierError"


def test_partial_coverage_fails_closed_even_when_ranks_move():
    # The I4 defect: ranks 0-3 perturb (changed=True) while an unsupported IP
    # rides along untouched. Coverage must reject the whole twin, not pass.
    sc = _with_extra_evidence(
        identifiable_scenario(), "receiver.log", "peer 172.16.0.5 unreachable\n"
    )
    with pytest.raises(ValueError):
        perturb_identifiers(sc)


def test_uncovered_error_reports_scenario_and_identifier():
    sc = _with_extra_evidence(
        identifiable_scenario(), "receiver.log", "peer 172.16.0.5 unreachable\n"
    )
    with pytest.raises(ValueError) as exc:
        perturb_identifiers(sc)
    err = exc.value
    assert err.scenario_id == sc.scenario_id
    assert ("ip", "172.16.0.5") in err.uncovered


def test_uncovered_error_is_value_error_subclass():
    assert issubclass(variants.UncoveredIdentifierError, ValueError)


# --- preserved S0 semantics, lookalikes and determinism (regression guards) ---


@pytest.mark.parametrize(
    "text,expected",
    [
        ("rank-0", "rank-2"),
        ("rank-1", "rank-3"),
        ("rank-2", "rank-0"),
        ("rank-3", "rank-1"),
        ("node-a", "node-b"),
        ("node-b", "node-a"),
        ("192.168.1.10", "192.168.2.10"),
        ("192.168.2.11", "192.168.1.11"),
        ("job-worker-3", "job-worker-1"),
    ],
)
def test_s0_mapping_is_unchanged(text, expected):
    assert _sub(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Rank 1 of node node-c has the same physical device ID 0 as the rank 2",
            "Rank 3 of node node-d has the same physical device ID 0 as the rank 0",
        ),
        (
            "rc.recurring_device_fault_rank0",
            "rc.recurring_device_fault_rank2",
        ),
    ],
)
def test_capitalized_rank_and_embedded_rank_tokens_are_perturbed(
    text, expected
):
    assert _sub(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "aclnn_convolution.cpp:753: input rank 4 is rejected",
        "output rank 4 and weight rank 4 match the input rank 4",
        "tensor rank 4",
        "the self tensor arrived with rank 0 and no K axis",
    ],
)
def test_tensor_rank_dimensions_are_not_perturbed(text):
    assert _sub(text) == text
    assert list(variants._detect_identifiers(text)) == []


def test_tensor_rank_context_does_not_mask_process_rank():
    text = "input rank 4; worker pod rank 0 failed"

    assert _sub(text) == "input rank 4; worker pod rank 2 failed"
    assert list(variants._detect_identifiers(text)) == [("rank", "0")]


@pytest.mark.parametrize(
    "text",
    [
        "node-alpha",
        "192.168.1.100",
        "10.192.168.1.10",
        "frank0",
        "node-level",
        "device_id=0",
        "deviceId=0",
        "deviceLogicId[0]",
        "Device ID: 2",
        "device_id=2",
    ],
)
def test_embedded_lookalikes_and_config_indices_untouched(text):
    assert _sub(text) == text


def test_device_id_display_label_is_frozen_like_config_device_index():
    scenario = _with_extra_evidence(
        identifiable_scenario(),
        "device-display.log",
        "Device ID: 2\nruntime failed with device_id=2\n",
    )

    twin = perturb_identifiers(scenario)
    evidence = "\n".join(twin.evidence_files.values())

    assert "Device ID: 2" in evidence
    assert "device_id=2" in evidence
    assert "Device ID: 0" not in evidence


def test_shipped_execution_sync_twins_preserved_and_deterministic():
    scenarios = build_scenarios()
    plan = build_split_plan(scenarios, holdout_families=["execution-sync"])
    holdout = set(plan["holdout"])
    assert len(holdout) == 4
    out = perturb_holdout(scenarios, plan)
    assert [sc.scenario_id for sc in out] == [sc.scenario_id for sc in scenarios]
    for base, new in zip(scenarios, out):
        if base.scenario_id in holdout:
            assert new != base
            assert perturb_identifiers(new) == base
        else:
            assert new is base
    # Determinism: a second pass yields byte-identical twins.
    assert perturb_holdout(scenarios, plan) == out


def test_active_catalog_identifiers_all_covered():
    recipe = load_recipe("full")
    scenarios = tuple(recipe.catalog_factory())
    for base in scenarios:
        twin = perturb_identifiers(base)
        assert perturb_identifiers(twin) == base


def test_es001_rank2_heartbeat_still_maps_to_rank0():
    scenarios = build_scenarios()
    plan = build_split_plan(scenarios, holdout_families=["execution-sync"])
    out = perturb_holdout(scenarios, plan)
    es001 = _by_id(out, "fault.hccl.ei0002.001")
    paths = set(es001.evidence_files)
    assert "/data/evidence/fault.hccl.ei0002.001/configs/rank-0.heartbeat" in paths
    assert "/data/evidence/fault.hccl.ei0002.001/configs/rank-2.heartbeat" not in paths
