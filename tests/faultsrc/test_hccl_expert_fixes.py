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

from data_designer.pipelines.faultsrc import fd_layout
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios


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
    sc = _by_id()["fault.hccl.ei0006.002"]
    assert sc.symptom["entry_codes"] == ["EI0016"]
    assert sc.root_cause.types == ("tls_cert_mismatch",)
    root = sc.chain.steps[0].evidence
    # Root anchor is the device-NIC TLS switch read, not a host env var.
    assert root.function == "HcclNetDevGetTlsStatus"
    assert root.line == 379


def test_bh002_chain_anchors_verified_ei0016_emission_site():
    sc = _by_id()["fault.hccl.ei0006.002"]
    report = sc.chain.steps[-1]
    assert report.entry_code == "EI0016"
    sites = [(s.evidence.file, s.evidence.line, s.evidence.function) for s in sc.chain.steps]
    assert any(
        f.endswith("topoinfo_exchange_agent.cc") and line == 1146
        and fn == "TopoInfoExchangeAgent::ReportTlsConfigurationError"
        for f, line, fn in sites
    ), sites


def test_bh002_evidence_uses_device_tls_switch_not_host_env():
    sc = _by_id()["fault.hccl.ei0006.002"]
    rank0 = _text(sc, "rank-0.tls-config")
    rank1 = _text(sc, "rank-1.tls-config")
    assert "hccn_tool" in rank0 and "tls switch[1]" in rank0
    assert "hccn_tool" in rank1 and "tls switch[0]" in rank1
    # HCCL_TLS_ENABLE host env does not exist in pinned hcomm/src.
    joined = "\n".join(sc.evidence_files.values())
    assert "HCCL_TLS_ENABLE" not in joined


def test_bh002_ei0016_log_is_fast_config_rejection_not_link_timeout():
    sc = _by_id()["fault.hccl.ei0006.002"]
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
