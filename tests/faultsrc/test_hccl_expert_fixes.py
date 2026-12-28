"""Independent ExpertReview fixes (2026-11-25): es003 / rt004 / ca002.

The independent agent expert re-derived each scenario from the pinned source
and official EI docs and found three substantive defects. These tests pin the
corrected behavior so a regression fails the suite:

- es003 (fault.hccl.ei0002.003): cqe status[12] is a RoCE retransmit-timeout
  (network/interconnect) signal per error_cqe_report_EI0013.md, NOT a local
  device error. Root cause re-attributed to link_unstable (D6); the device
  error reading becomes the negative trap.
- rt004 (fault.hccl.ei0014.003): ParserClusterInfo sorts by rankId before the
  consistency check, so a pure 1<->2 swap sorts back to {0,1,2,3} and never
  fails. The ranktable must carry a duplicate/missing set {0,2,2,3} to trigger
  "check rankList[1] rankId[2] failed".
- ca002 (fault.adr.mnt.001): the fatal addDevice:580 error aborts spec write
  (container cannot run), contradicting the "running but no mount" clue. The
  faithful running-no-mount path is ASCEND_VISIBLE_DEVICES empty ->
  getValueByDeviceKey:403 warning, no fatal error.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from tests.faultsrc.pin_roots import configured_pin_root

import pytest

from data_designer.pipelines.faultsrc import fd_layout
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor


_TARGET_IDS = (
    "fault.hccl.ei0016.002",
    "fault.hccl.ei0002.004",
    "fault.hccl.ei0015.006",
    "fault.hccl.ei0014.001",
    "fault.hccl.ei0014.003",
    "fault.vc.gp.001",
    "fault.vc.gp.002",
    "fault.vc.gp.003",
    "fault.dp.lw.001",
    "fault.vc.cfg.001",
)
_ARCHIVE_DIRS = (
    "process_log/",
    "device_log/",
    "dl_log/",
    "environment_check/",
    "pymotor_vllm_log/",
    "topology/",
    "configs/",
)
_PIN_ROOT = configured_pin_root()
_PIN_REPO_DIRS = {
    "cann/hcomm": "hcomm",
    "cann/hccl": "hccl",
    "ascend-device-plugin": "mind-cluster",
    "volcano-sh/volcano": "volcano",
}


def _by_id():
    return {s.scenario_id: s for s in build_scenarios()}


def _text(scenario, name):
    suffix = "/" + fd_layout.fd_relative_path(scenario.scenario_id, name)
    for path, content in scenario.evidence_files.items():
        if path.endswith(suffix):
            return content
    raise AssertionError("{} not found in {}".format(name, scenario.scenario_id))


def _clue(scenario, cid):
    for clue in scenario.removal.retained_clues:
        if clue.id == cid:
            return clue
    raise AssertionError("{} not retained in {}".format(cid, scenario.scenario_id))


def _catalog_entry(scenario, cid):
    for entry in scenario.evidence_catalog:
        if entry["id"] == cid:
            return entry
    raise AssertionError("{} not cataloged in {}".format(cid, scenario.scenario_id))


def _evidence_file(scenario, cid):
    entry = _catalog_entry(scenario, cid)
    path = entry["path"]
    assert path in scenario.evidence_files
    return scenario.evidence_files[path]


def _assert_gold_evidence_refs_backed(scenario):
    catalog_by_id = {entry["id"]: entry for entry in scenario.evidence_catalog}
    clue_by_id = {clue.id: clue for clue in scenario.removal.retained_clues}
    gold = scenario.gold_submission()
    for ref in gold["evidence_refs"]:
        entry = catalog_by_id.get(ref)
        clue = clue_by_id.get(ref)
        assert entry is not None or clue is not None, (scenario.scenario_id, ref)
        if entry is not None and entry.get("path"):
            assert entry["path"] in scenario.evidence_files, (
                scenario.scenario_id,
                ref,
                entry["path"],
            )
        if entry is not None and not entry.get("path"):
            assert entry["kind"] == "absence_signal", (
                scenario.scenario_id,
                ref,
                entry["kind"],
            )
            assert clue is not None and clue.target.strip() and clue.expected.strip(), (
                scenario.scenario_id,
                ref,
            )
    for signal in scenario.removal.absence_signals:
        assert signal in catalog_by_id, (scenario.scenario_id, signal)
    prefix = "/data/evidence/{}/".format(scenario.scenario_id)
    for path in scenario.evidence_files:
        parts = path.split(prefix, 1)
        assert len(parts) == 2, (scenario.scenario_id, path)
        assert parts[1].startswith(_ARCHIVE_DIRS), (scenario.scenario_id, path)


# --- es003: network/interconnect root, not local device error --------------


def test_es003_root_cause_is_link_unstable_in_network_domain():
    sc = _by_id()["fault.hccl.ei0002.003"]
    assert sc.root_cause.types == ("link_unstable",)
    assert sc.root_cause.domains == ("D6",)
    assert sc.symptom["entry_codes"] == ["EI0002"]
    root = sc.chain.steps[0]
    assert root.environmental_event is True
    assert root.evidence.kind == "doc_anchor"
    assert "link_unstable" in ascend.S0_ENVIRONMENTAL_ROOT_TYPES


def test_es003_device_error_reading_is_the_negative_trap():
    sc = _by_id()["fault.hccl.ei0002.003"]
    assert sc.negative_submission["root_cause_types"] == ["rank_device_error"]
    assert "rank_device_error" in sc.competing_causes
    assert sc.ambiguous is False


def test_es003_retains_cqe_as_network_signal_plus_distinguishing_evidence():
    sc = _by_id()["fault.hccl.ei0002.003"]
    # cqe stays, but as the network retransmit-timeout signal it actually is.
    cqe = _text(sc, "rank-2.cqe")
    assert "rdma_resource_manager.cc:174" in cqe
    assert "Err Cqe status[12]" in cqe
    # Distinguishing evidence: link flap counters + peer liveness rule out
    # link_degradation ambiguity and peer_process_exit.
    link = _text(sc, "rank-2.link-counters")
    assert "flap" in link.lower()
    peers = _text(sc, "peers.heartbeat")
    assert "alive" in peers.lower()


# --- rt004: duplicate/missing rank_id, not a pure swap ---------------------


def test_rt004_ranktable_carries_duplicate_missing_not_swap():
    sc = _by_id()["fault.hccl.ei0014.003"]
    table = json.loads(_text(sc, "ranktable.json"))
    rank_ids = sorted(
        int(device["rank_id"])
        for server in table["server_list"]
        for device in server["device"]
    )
    # {0,2,2,3}: rank_id 1 missing, 2 duplicate. A pure swap {0,2,1,3} would
    # sort back to {0,1,2,3} and never fail the consistency check.
    assert rank_ids == [0, 2, 2, 3]
    node_b = next(s for s in table["server_list"] if s["server_id"] == "node-b")
    assert node_b["device"][0]["rank_id"] == "2"


def test_rt004_clue_describes_duplicate_missing_and_check_still_fails():
    sc = _by_id()["fault.hccl.ei0014.003"]
    clue = _clue(sc, "ev.config.ranktable")
    assert "swapped" not in clue.expected.lower()
    assert "duplicate" in clue.expected.lower() or "missing" in clue.expected.lower()
    assert sc.root_cause.types == ("ranktable_value_invalid",)
    assert sc.chain.steps[0].evidence.function == "TopoinfoRanktableConcise::ParserClusterInfo"
    assert sc.chain.steps[0].evidence.line == 155
    assert "EI0014" in sc.chain.steps[0].evidence.expected_text
    assert (
        "rankId != rankTable.rankList[rankId].rankId"
        in sc.chain.steps[0].evidence.expected_text
    )
    assert sc.chain.steps[1].evidence.line == 160
    assert (
        "check rankList[%u] rankId[%u] failed"
        in sc.chain.steps[1].evidence.expected_text
    )
    text = _text(sc, "rank-1.plog")
    assert "check rankList[1] rankId[2] failed" in text
    assert "topoinfo_ranktableConcise.cc:162" in text


# --- ca002: empty ASCEND_VISIBLE_DEVICES, not a fatal addDevice error ------


def test_ca002_root_anchor_is_empty_visible_devices_warning():
    sc = _by_id()["fault.adr.mnt.001"]
    root = sc.chain.steps[0].evidence
    assert root.function == "getValueByDeviceKey"
    assert root.line == 403
    assert root.kind == "source_anchor"
    assert sc.root_cause.types == ("docker_runtime_mount_failure",)
    assert sc.symptom["entry_codes"] == []


def test_ca002_hook_evidence_is_non_fatal_empty_device_warning():
    sc = _by_id()["fault.adr.mnt.001"]
    hook = _text(sc, "runtime-hook.log")
    assert "process.go:403" in hook
    assert "ASCEND_VISIBLE_DEVICES env variable is empty, will not mount any ascend device" in hook
    # The fatal addDevice:580 path aborts spec write (container cannot run);
    # it must not appear on the running-no-mount path.
    assert "failed to add manager device" not in hook
    assert "process.go:580" not in hook


def test_ca002_running_no_mount_clue_is_self_consistent():
    sc = _by_id()["fault.adr.mnt.001"]
    mounts = _text(sc, "container-mounts.log")
    assert "running" in mounts
    assert "NOT MOUNTED" in mounts
    # No chain step may anchor the fatal addDevice site as a causal witness.
    for step in sc.chain.steps:
        assert step.evidence.function != "addDevice", step.node


# --- bh002: EI0016 TLS-switch consistency, not EI0006 link timeout ---------


def test_bh002_entry_code_is_ei0016_with_device_switch_root():
    sc = _by_id()["fault.hccl.ei0016.002"]
    assert sc.symptom["entry_codes"] == ["EI0016"]
    assert sc.root_cause.types == ("tls_cert_mismatch",)
    root = sc.chain.steps[0].evidence
    # Root anchor is the device-NIC TLS switch read, not a host env var.
    assert root.function == "HcclNetDevGetTlsStatus"
    assert root.line == 397
    assert root.expected_text == (
        "HcclResult ret = HrtRaGetTlsEnable(&raInfo, &tlsEnable);"
    )
    disable = sc.chain.steps[1].evidence
    assert disable.function == "HcclNetDevGetTlsStatus"
    assert disable.line == 403
    assert disable.expected_text == (
        "pNetDevCtx->SetTlsStatus(TlsStatus::DISABLE);"
    )
    assert sc.chain.steps[2].entry_code == "EI0016"


def test_bh002_entry_logs_document_all_four_ranks_alive():
    sc = _by_id()["fault.hccl.ei0016.002"]
    entry = _text(sc, "entry-times.log")
    for rank in range(4):
        assert "Entry-HcclCommInitRootInfoInner:ranks[4], rank[{}]".format(
            rank
        ) in entry


def test_bh002_chain_anchors_verified_ei0016_emission_site():
    sc = _by_id()["fault.hccl.ei0016.002"]
    report = sc.chain.steps[-1]
    assert report.entry_code == "EI0016"
    sites = [(s.evidence.file, s.evidence.line, s.evidence.function) for s in sc.chain.steps]
    assert any(
        f.endswith("topoinfo_exchange_agent.cc") and line == 1146
        and fn == "TopoInfoExchangeAgent::ReportTlsConfigurationError"
        for f, line, fn in sites
    ), sites


def test_bh002_evidence_uses_device_tls_switch_not_host_env():
    sc = _by_id()["fault.hccl.ei0016.002"]
    rank0 = _text(sc, "rank-0.tls-config")
    rank1 = _text(sc, "rank-1.tls-config")
    assert "hccn_tool" in rank0 and "tls switch[1]" in rank0
    assert "hccn_tool" in rank1 and "tls switch[0]" in rank1
    # HCCL_TLS_ENABLE host env does not exist in pinned hcomm/src.
    joined = "\n".join(sc.evidence_files.values())
    assert "HCCL_TLS_ENABLE" not in joined


def test_bh002_ei0016_log_is_fast_config_rejection_not_link_timeout():
    sc = _by_id()["fault.hccl.ei0016.002"]
    plog = _text(sc, "rank-0.plog")
    assert "topoinfo_exchange_agent.cc:1146" in plog
    assert 'config "tls" is invalid' in plog
    assert "All ranks are consistent" in plog
    # EI0016 is rejected at init (before link establishment), not after a 120s
    # socket timeout. Init is at 10:31:40; rejection must be within seconds.
    assert "2026-03-18-10:31:4" in plog
    assert "wait socket establish timeout" not in plog


def test_bh002_singleton_exemption_is_explicit_and_bounded():
    from data_designer.pipelines.faultsrc.scenarios import catalog

    assert "EI0016" in catalog.S0_VERIFIED_SINGLETON_CODES
    scenarios = build_scenarios()
    spec = ascend.make_spec(
        pins=ascend.s0_pins(ascend.S0_VERIFIED_CREDENTIALS), vocab=ascend.S0_VOCAB
    )
    catalog.validate_s0_catalog(scenarios, spec)
    report = catalog.catalog_report(scenarios)
    assert report["by_entry_code"]["EI0016"] == 1
    assert report["by_entry_code"]["EI0006"] == 4
    # Every non-singleton code still honors the frozen >=3 / >=2 budget.
    for code, count in report["by_entry_code"].items():
        if code in catalog.S0_VERIFIED_SINGLETON_CODES:
            continue
        assert count >= 3, code
        assert len(report["root_causes_by_entry_code"][code]) >= 2, code


# --- Independent expert review fixes for the remaining failed tasks --------


def test_ei0002_004_requested_observations_distinguish_competing_causes():
    sc = _by_id()["fault.hccl.ei0002.004"]
    assert sc.ambiguous is True
    gold = sc.gold_submission()
    assert gold["status"] == "insufficient_evidence"
    assert gold["root_cause_types"] == []
    assert gold["root_cause_targets"] == []
    assert set(sc.competing_causes) == {
        "slow_node",
        "network_degradation",
        "link_unstable",
        "task_sequence_mismatch",
    }
    expected = {
        "per-rank device utilization",
        "link counter dump",
        "degraded network",
        "per-rank task sequence and operator order",
        "per-rank operator parameter dump",
        "per-rank operator issue timestamps",
    }
    assert set(sc.requested_observations) == expected
    assert set(sc.distinguishing_observables) == {
        "per-rank device utilization",
        "link counter dump",
        "degraded network",
        "per-rank task sequence alignment",
        "per-rank operator parameter comparison",
        "per-rank operator issue timestamps comparison",
    }
    assert "peer process state" not in sc.requested_observations
    public_text = "\n".join(sc.evidence_files.values())
    for observation in sc.requested_observations:
        assert observation not in public_text


def test_ei0015_006_authoritative_assignment_identifies_wrong_rank_entry():
    sc = _by_id()["fault.hccl.ei0015.006"]
    assignments = json.loads(_evidence_file(sc, "ev.device.assignments"))
    assert assignments["server_id"] == "node-a"
    assert assignments["device_assignments"] == [
        {"device_id": "0", "rank_id": "0"},
        {"device_id": "1", "rank_id": "1"},
    ]
    table = json.loads(_text(sc, "ranktable.json"))
    devices = table["server_list"][0]["device"]
    assert [(item["rank_id"], item["device_id"]) for item in devices] == [
        ("0", "0"),
        ("1", "0"),
    ]
    assert sc.root_cause.targets == ("rank-1",)
    assert sc.root_cause.locations == ("node-a/rank-1/process",)
    assert "ev.device.assignments" in sc.gold_submission()["evidence_refs"]
    _assert_gold_evidence_refs_backed(sc)


def test_vc_gp_002_alloc_failure_chain_uses_allocate_return():
    sc = _by_id()["fault.vc.gp.002"]
    root = sc.chain.steps[0].evidence
    member = sc.chain.steps[1].evidence
    assert root.file.endswith("pkg/server/plugin.go")
    assert root.function == "PluginServer.Allocate"
    assert (root.line, root.expected_text) == (
        863,
        "allNPUInfo, err := ps.manager.GetNPUs()",
    )
    assert member.file.endswith("pkg/server/plugin.go")
    assert member.function == "PluginServer.Allocate"
    assert (member.line, member.expected_text) == (866, "return nil, err")
    assert all(not step.evidence.file.endswith("gang.go") for step in sc.chain.steps)
    pod_status = _evidence_file(sc, "ev.pod.scheduled")
    assert 'rank: "2"' in pod_status
    assert "nodeName: node-b" in pod_status
    assert "type: PodScheduled" in pod_status
    assert 'status: "True"' in pod_status
    assert sc.root_cause.targets == ("rank-2",)
    assert sc.root_cause.locations == ("node-b/rank-2/process",)
    assert "ev.plugin.context" in sc.gold_submission()["evidence_refs"]
    _assert_gold_evidence_refs_backed(sc)


def test_dp_lw_001_discovery_restart_anchors_and_node_object():
    sc = _by_id()["fault.dp.lw.001"]
    steps = sc.chain.steps
    assert [(step.evidence.line, step.evidence.function) for step in steps[:3]] == [
        (240, "PluginServer.strategyForSendStats"),
        (279, "PluginServer.handleConsecutiveErrorStrategy"),
        (280, "PluginServer.handleConsecutiveErrorStrategy"),
    ]
    assert steps[0].evidence.expected_text == (
        "if ps.deviceSyncStat.GetConsecutiveFailures() >= "
        "common.FailureCountThresholdForRestart {"
    )
    assert steps[1].evidence.expected_text == (
        "if strategy == common.ReStartDevicePluginStrategy {"
    )
    assert steps[2].evidence.expected_text == (
        "if err := exitSelfProcess(); err != nil {"
    )
    assert sc.root_cause.targets == ("ascend-device-plugin/node-a",)
    assert sc.root_cause.locations == ("node-a/device-plugin",)
    context = _evidence_file(sc, "ev.plugin.context")
    assert "target: ascend-device-plugin/node-a" in context
    assert "location: node-a/device-plugin" in context
    assert "restart_times: 17" in context
    assert "ev.plugin.context" in sc.gold_submission()["evidence_refs"]
    _assert_gold_evidence_refs_backed(sc)


def test_gp001_quota_targets_job_and_uses_public_context():
    sc = _by_id()["fault.vc.gp.001"]
    assert sc.root_cause.targets == ("ascendjob/train-job",)
    assert sc.root_cause.locations == ("cluster/control-plane/volcano-scheduler",)
    assert "rank-2-pod-absent" not in sc.removal.absence_signals
    context = _evidence_file(sc, "ev.queue.context")
    assert "job: ascendjob/train-job" in context
    assert "scheduler: cluster/control-plane/volcano-scheduler" in context
    _assert_gold_evidence_refs_backed(sc)


def test_gp003_pinned_imagepull_doc_layout_and_no_gang_step():
    sc = _by_id()["fault.vc.gp.003"]
    root = sc.chain.steps[0]
    assert root.environmental_event is True
    assert root.evidence.kind == "doc_anchor"
    assert (
        "kubernetes/website@c28dcd8393562ddc6adf89b920ad3c396166a31b"
        in root.evidence.ref
    )
    assert root.evidence.expected_text.startswith(
        "The status `ImagePullBackOff` means that a container could not start"
    )
    assert "/dl_log/kubelet/" in _catalog_entry(sc, "ev.kubelet.pull_backoff")["path"]
    assert all(not step.evidence.file.endswith("gang.go") for step in sc.chain.steps)
    assert "ev.kubelet.pull_backoff" in sc.gold_submission()["evidence_refs"]
    _assert_gold_evidence_refs_backed(sc)


def test_vc_cfg_001_rejection_is_job_level_without_gang_chain():
    sc = _by_id()["fault.vc.cfg.001"]
    assert sc.root_cause.targets == ("ascendjob/train-job",)
    assert sc.root_cause.locations == ("cluster/control-plane/volcano-webhook",)
    assert len(sc.chain.steps) == 1
    assert all(not step.evidence.file.endswith("gang.go") for step in sc.chain.steps)
    assert sc.removal.absence_signals == ("ev.pods.absent",)
    context = _evidence_file(sc, "ev.job.context")
    assert "job: ascendjob/train-job" in context
    assert "location: cluster/control-plane/volcano-webhook" in context
    assert "pods_created: 0" in context
    _assert_gold_evidence_refs_backed(sc)


def test_expert_fix_evidence_refs_and_absence_signals_are_public_and_valid():
    scenarios = _by_id()
    for task_id in _TARGET_IDS:
        _assert_gold_evidence_refs_backed(scenarios[task_id])


def test_expert_fix_source_anchors_resolve_against_pinned_checkouts():
    if not _PIN_ROOT.is_dir():
        pytest.skip("pinned source checkouts not available")
    pins = load_pin_entries()
    scenarios = _by_id()
    for task_id in _TARGET_IDS:
        for step in scenarios[task_id].chain.steps:
            anchor = step.evidence
            if anchor.kind != "source_anchor":
                continue
            assert anchor.expected_text.strip(), (task_id, step.node)
            resolve_source_anchor(
                anchor,
                _PIN_ROOT / _PIN_REPO_DIRS[anchor.repo],
                commit=pins[anchor.repo]["commit"],
            )
