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


def test_rt001_duplicate_device_reports_ei0015_at_verify_site():
    sc = _by_id()["fault.hccl.ei0015.006"]
    assert sc.symptom["entry_codes"] == ["EI0015"]
    assert sc.root_cause.types == ("duplicate_device_id",)
    root = sc.chain.steps[0].evidence
    assert root.function == "TopoInfoExchangeAgent::VerifyServerDevicePhysicID"
    text = _plog_text(sc)
    assert "has the same physical device ID" in text
    assert "topoinfo_exchange_agent.cc:944" in text
    assert "[InitGroupStage][RanktableDetect]" in text


def test_rt002_missing_device_ip_reports_ei0014():
    sc = _by_id()["fault.hccl.ei0014.001"]
    assert sc.symptom["entry_codes"] == ["EI0014"]
    assert sc.root_cause.types == ("ranktable_field_missing",)
    assert sc.chain.steps[0].evidence.function == "TopoinfoRanktableConcise::GetSingleDeviceIp"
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
    assert sc.chain.steps[0].evidence.function == "TopoinfoRanktableConcise::ParserClusterInfo"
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


def test_ca003_admission_root_anchors_at_webhook_and_text_matches():
    sc = _by_id()["fault.vc.cfg.001"]
    root = sc.chain.steps[0].evidence
    assert root.file == "pkg/webhooks/admission/jobs/validate/admit_job.go"
    assert root.function == "validateJobQueue"
    text = "\n".join(sc.evidence_files.values())
    assert "invalid job queue reference" in text


def test_gp003_image_pull_root_is_declared_environmental():
    sc = _by_id()["fault.vc.gp.003"]
    root = sc.chain.steps[0]
    assert root.environmental_event is True
    assert root.evidence.kind == "doc_anchor"
    assert "image_pull_failure" in ascend.S0_ENVIRONMENTAL_ROOT_TYPES


def test_ca002_container_init_failure_carries_no_execution_entry_code():
    sc = _by_id()["fault.adr.mnt.001"]
    assert sc.symptom["entry_codes"] == []
    assert all(step.entry_code == "" for step in sc.chain.steps)
