"""S0 pre-review decisions H1/H3/H4: entry-code re-attribution and causal anchors.

Verified against pinned clones (2026-11-25):
- EI0004 covers ranktable path/JSON parse failures only; field/count/value
  validation reports EI0014 (topoinfo_ranktableConcise.cc) and duplicate
  device/rank/IP checks report EI0015 (topoinfo_exchange_agent.cc).
- Control-plane root causes must anchor at the causal site (proportion
  enqueue / admission webhook), not the downstream gang witness.
- Container-init mount failure never reaches EI0002 notify-wait execution.
"""

from __future__ import annotations

from data_designer.pipelines.faultsrc import fd_layout
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.catalog import (
    catalog_report,
    validate_s0_catalog,
)
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios


def _by_id():
    return {s.scenario_id: s for s in build_scenarios()}


def _plog_text(scenario):
    return "\n".join(
        text for path, text in scenario.evidence_files.items()
        if fd_layout.is_host_plog(path)
    )


def _catalog_entry(scenario, cid):
    for entry in scenario.evidence_catalog:
        if entry["id"] == cid:
            return entry
    raise AssertionError("{} not cataloged in {}".format(cid, scenario.scenario_id))


def _catalog_path(scenario, cid):
    return _catalog_entry(scenario, cid)["path"]


_EI0015_DUP_CONDITION = (
    "bool isErr = (serverInfo[i].deviceInfo.devicePhyId == "
    "serverInfo[j].deviceInfo.devicePhyId);"
)
_EI0015_DUP_REPORT = (
    "RPT_INPUT_ERR(\n"
    '                    true, "EI0015", '
    'std::vector<std::string>({"error_reason"}),\n'
    '                    std::vector<std::string>({errormessage}));'
)
_EI0014_DEVICE_IP_GUARD = (
    "if (clusterInfo.serverNum > 1 || "
    "(GetExternalInputIntraRoceSwitch() == 1)) {"
)
_EI0014_DEVICE_IP_REPORT = (
    "RPT_INPUT_ERR(\n"
    '            isDeviceIpError, "EI0014", '
    'std::vector<std::string>({"value", "variable", "expect"}),\n'
    '            std::vector<std::string>({deviceIp, "device_ip", '
    '"a valid IP address"}));'
)
_EI0014_DEVICE_IP_RETURN = (
    "CHK_PRT_RET(\n"
    "            isDeviceIpError,\n"
    "            HCCL_ERROR(\n"
    '                "[%s][%s]\'device_ip\' is not set correctly, "\n'
    '                "must be set when multi Server or HCCL_INTRA_ROCE_ENABLE enabled",\n'
    "                LOG_KEYWORDS_INIT_GROUP.c_str(), "
    "LOG_KEYWORDS_RANKTABLE_CHECK.c_str()),\n"
    "            HCCL_E_PARA);"
)
_EI0014_RANKID_REPORT = (
    "RPT_ENV_ERR(\n"
    '        rankId != rankTable.rankList[rankId].rankId, "EI0014",\n'
    '        std::vector<std::string>({"value", "variable", "expect"}),\n'
    "        std::vector<std::string>(\n"
    "            {std::to_string(rankId), \"rank_id\", "
    "std::to_string(rankTable.rankList[rankId].rankId)}));"
)
_EI0014_RANKID_CHECK = (
    "CHK_PRT_RET(\n"
    "        rankId != rankTable.rankList[rankId].rankId,\n"
    "        HCCL_ERROR(\n"
    '            "[%s][%s]check rankList[%u] rankId[%u] failed", '
    "LOG_KEYWORDS_INIT_GROUP.c_str(),\n"
    "            LOG_KEYWORDS_RANKTABLE_CHECK.c_str(), rankId, "
    "rankTable.rankList[rankId].rankId),\n"
    "        HCCL_E_UNAVAIL);"
)


def test_rt001_duplicate_device_reports_ei0015_at_verify_site():
    sc = _by_id()["fault.hccl.ei0015.006"]
    assert sc.symptom["entry_codes"] == ["EI0015"]
    assert sc.root_cause.types == ("duplicate_device_id",)
    root = sc.chain.steps[0].evidence
    assert root.function == "TopoInfoExchangeAgent::VerifyServerDevicePhysicID"
    assert (root.line, root.expected_text) == (935, _EI0015_DUP_CONDITION)
    report = sc.chain.steps[1].evidence
    assert (report.line, report.expected_text) == (941, _EI0015_DUP_REPORT)
    assert sc.chain.steps[2].entry_code == "EI0015"
    text = _plog_text(sc)
    assert "has the same physical device ID" in text
    assert "topoinfo_exchange_agent.cc:944" in text
    assert "[InitGroupStage][RanktableDetect]" in text


def test_rt002_missing_device_ip_reports_ei0014():
    sc = _by_id()["fault.hccl.ei0014.001"]
    assert sc.symptom["entry_codes"] == ["EI0014"]
    assert sc.root_cause.types == ("ranktable_field_missing",)
    root = sc.chain.steps[0].evidence
    assert root.function == "TopoinfoRanktableConcise::GetSingleDeviceIp"
    assert (root.line, root.expected_text) == (513, _EI0014_DEVICE_IP_GUARD)
    report = sc.chain.steps[1].evidence
    assert (report.line, report.expected_text) == (522, _EI0014_DEVICE_IP_REPORT)
    rejection = sc.chain.steps[2].evidence
    assert (rejection.line, rejection.expected_text) == (
        525,
        _EI0014_DEVICE_IP_RETURN,
    )
    assert sc.chain.steps[3].entry_code == "EI0014"
    text = _plog_text(sc)
    assert "'device_ip' is not set correctly" in text
    assert "topoinfo_ranktableConcise.cc:527" in text
    assert "[InitGroupStage][RanktableCheck]" in text
    table = next(t for p, t in sc.evidence_files.items() if p.endswith("ranktable.json"))
    assert '"server_count": "2"' in table


def test_rt003_server_count_mismatch_reports_ei0014_with_real_errno():
    sc = _by_id()["fault.hccl.ei0014.002"]
    assert sc.symptom["entry_codes"] == ["EI0014"]
    assert sc.root_cause.types == ("rank_topology_mismatch",)
    text = _plog_text(sc)
    assert "serverList size[1] neq server num[2]" in text
    assert "errNo[0x0000000005010001]" in text
    assert "topoinfo_ranktableConcise.cc:245" in text


def test_rt004_rank_id_value_mismatch_is_new_ei0014_scenario():
    sc = _by_id()["fault.hccl.ei0014.003"]
    assert sc.symptom["entry_codes"] == ["EI0014"]
    assert sc.root_cause.types == ("ranktable_value_invalid",)
    root = sc.chain.steps[0].evidence
    assert root.function == "TopoinfoRanktableConcise::ParserClusterInfo"
    assert (root.line, root.expected_text) == (155, _EI0014_RANKID_REPORT)
    report = sc.chain.steps[1].evidence
    assert (report.line, report.expected_text) == (160, _EI0014_RANKID_CHECK)
    text = _plog_text(sc)
    assert "check rankList[1] rankId[2] failed" in text
    assert "topoinfo_ranktableConcise.cc:162" in text
    assert "ranktable_value_invalid" in ascend.S0_VOCAB["root_cause_types"]


def test_no_scenario_declares_ei0004_and_budget_holds():
    scenarios = build_scenarios()
    assert all("EI0004" not in s.symptom["entry_codes"] for s in scenarios)
    report = catalog_report(scenarios)
    assert report["total"] == 19
    # bh002 re-attributed EI0006 -> EI0016 (verified TLS-switch consistency);
    # EI0016 is an explicit verified singleton code (1 scenario / 1 root).
    assert report["by_entry_code"] == {
        "EI0002": 4, "EI0006": 4, "EI0014": 3, "EI0015": 4, "EI0016": 1
    }
    spec = ascend.make_spec(
        pins=ascend.s0_pins(ascend.S0_VERIFIED_CREDENTIALS), vocab=ascend.S0_VOCAB
    )
    validate_s0_catalog(scenarios, spec)


def test_gp001_quota_root_anchors_at_proportion_enqueue():
    sc = _by_id()["fault.vc.gp.001"]
    root = sc.chain.steps[0].evidence
    assert root.file == "pkg/scheduler/plugins/proportion/proportion.go"
    assert root.line == 442
    assert "queue resource quota insufficient" in root.expected_text
    assert sc.root_cause.targets == ("ascendjob/train-job",)
    assert sc.root_cause.locations == ("cluster/control-plane/volcano-scheduler",)
    assert sc.chain.steps[0].rank == ""
    assert "rank-2-pod-absent" not in sc.removal.absence_signals
    context_path = _catalog_path(sc, "ev.queue.context")
    assert context_path in sc.evidence_files
    context = sc.evidence_files[context_path]
    assert "ascendjob/train-job" in context
    assert "cluster/control-plane/volcano-scheduler" in context
    assert "ev.queue.context" in sc.gold_submission()["evidence_refs"]


def test_ca003_admission_root_anchors_at_webhook_and_text_matches():
    sc = _by_id()["fault.vc.cfg.001"]
    root = sc.chain.steps[0].evidence
    assert root.file == "pkg/webhooks/admission/jobs/validate/admit_job.go"
    assert root.function == "validateJobQueue"
    text = "\n".join(sc.evidence_files.values())
    assert "invalid job queue reference" in text
    assert sc.root_cause.targets == ("ascendjob/train-job",)
    assert sc.root_cause.locations == ("cluster/control-plane/volcano-webhook",)
    assert len(sc.chain.steps) == 1
    assert all(not step.evidence.file.endswith("gang.go") for step in sc.chain.steps)
    assert sc.removal.absence_signals == ("ev.pods.absent",)
    context_path = _catalog_path(sc, "ev.job.context")
    assert context_path in sc.evidence_files
    context = sc.evidence_files[context_path]
    assert "ascendjob/train-job" in context
    assert "cluster/control-plane/volcano-webhook" in context
    assert "pods_created: 0" in context


def test_gp003_image_pull_root_is_declared_environmental():
    sc = _by_id()["fault.vc.gp.003"]
    root = sc.chain.steps[0]
    assert root.environmental_event is True
    assert root.evidence.kind == "doc_anchor"
    assert (
        "kubernetes/website@c28dcd8393562ddc6adf89b920ad3c396166a31b:"
        "content/en/docs/concepts/containers/images.md#imagepullbackoff"
    ) in root.evidence.ref
    assert "container could not start" in root.evidence.expected_text
    assert "Kubernetes" in root.evidence.expected_text
    assert "pull a container image" in root.evidence.expected_text
    assert "image_pull_failure" in ascend.S0_ENVIRONMENTAL_ROOT_TYPES
    kubelet_path = _catalog_path(sc, "ev.kubelet.pull_backoff")
    assert "/dl_log/kubelet/" in kubelet_path
    assert kubelet_path in sc.evidence_files
    assert all(not step.evidence.file.endswith("gang.go") for step in sc.chain.steps)
    assert len(sc.chain.steps) == 2
    pod_status = next(
        text for path, text in sc.evidence_files.items()
        if path.endswith("/topology/pod-status.yaml")
    )
    assert 'status: "True"' in pod_status
    assert 'rank: "3"' in pod_status
    assert sc.removal.absence_signals == ("ev.container.absent",)


def test_ca002_container_init_failure_carries_no_execution_entry_code():
    sc = _by_id()["fault.adr.mnt.001"]
    assert sc.symptom["entry_codes"] == []
    assert all(step.entry_code == "" for step in sc.chain.steps)
