"""S0 formal acceptance: counterfactual fixtures, expert-gate wiring,
quality report, data card and deterministic release (design §3.8/§6/§7).

The release grade stays fail-closed: while any applicable counterfactual
fixture is unexecuted the public grade must not claim ``dataset-preview``.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.faultsrc import api, counterfactual, quality, release
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
)


def _pair():
    return [identifiable_scenario(), ambiguous_scenario()]


def _expert_evidence(tmp_path, scenarios, verdict="pass"):
    payload = {
        "schemaVersion": 1,
        "reviewer": "independent-test-reviewer",
        "reviewedAt": "2026-11-25",
        "sampleRate": 1.0,
        "verdicts": [
            {"taskId": s.scenario_id, "verdict": verdict} for s in scenarios
        ],
    }
    path = tmp_path / "expert_evidence.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


# --- counterfactual fixtures (§3.8) ---


def test_counterfactual_fixtures_pass_on_fixtures_and_s0():
    # Synthetic fixture evidence carries no timestamps, so noise perturbation
    # is legitimately not applicable there; the real S0 catalog executes the
    # other five fixtures on every scenario.
    for scenarios, full in ((_pair(), False), (list(build_scenarios()), True)):
        report = counterfactual.run_catalog(scenarios)
        assert report["summary"]["scenarios"] == len(scenarios)
        assert report["summary"]["failed"] == 0
        if full:
            # State/config-only evidence (device-plugin, container mounts,
            # webhook denial) carries no timestamps: noise is legitimately na.
            noise_na = sum(
                1
                for record in report["records"]
                if any(
                    n["fixture_id"] == "noise_perturbation"
                    for n in record["not_applicable"]
                )
            )
            # S0 preserves removed artifact text and exercises the identifier
            # perturbation operator, so root_reinsertion and
            # reference_consistency both execute.
            assert report["summary"]["executed"] == 6 * len(scenarios) - noise_na
            assert report["summary"]["passed"] == report["summary"]["executed"]
            assert report["summary"]["unexecuted"] == 0
        for record in report["records"]:
            ids = [f["fixture_id"] for f in record["fixtures"]]
            assert set(ids) <= set(counterfactual.EXECUTED_FIXTURES)
            assert all(f["passed"] for f in record["fixtures"])
            assert all(f["input_sha256"] for f in record["fixtures"])
            if not full:
                # Synthetic fixtures keep no preserved text: fail-closed exemplar.
                unexec = {u["fixture_id"]: u["reason"] for u in record["unexecuted"]}
                assert "root_reinsertion" in unexec and unexec["root_reinsertion"]
            na = {n["fixture_id"]: n["reason"] for n in record["not_applicable"]}
            assert "reference_consistency" not in na


def test_removal_boundary_fixture_detects_planted_leak():
    scenario = identifiable_scenario()
    removed = scenario.removal.removed_artifacts[0]
    leaked = dataclasses.replace(
        scenario,
        evidence_files={**scenario.evidence_files, removed: "root cause is here"},
    )
    record = counterfactual.run_fixtures(leaked)
    boundary = next(
        f for f in record["fixtures"] if f["fixture_id"] == "removal_boundary"
    )
    assert boundary["passed"] is False


def test_clue_necessity_fixture_detects_missing_backing_evidence():
    scenario = identifiable_scenario()
    gold = scenario.gold_submission()
    catalog_by_id = {e["id"]: e for e in scenario.evidence_catalog}
    backing = {
        catalog_by_id[ref]["path"]
        for ref in gold["evidence_refs"]
        if catalog_by_id[ref].get("path")
    }
    assert backing
    stripped = dataclasses.replace(
        scenario,
        evidence_files={
            p: c for p, c in scenario.evidence_files.items() if p not in backing
        },
    )
    record = counterfactual.run_fixtures(stripped)
    necessity = next(
        f for f in record["fixtures"] if f["fixture_id"] == "clue_necessity"
    )
    assert necessity["passed"] is False


def test_noise_perturbation_actually_changes_evidence_text():
    record = counterfactual.run_fixtures(build_scenarios()[0])
    noise = next(
        f for f in record["fixtures"] if f["fixture_id"] == "noise_perturbation"
    )
    assert noise["passed"] is True
    assert noise["detail"]["perturbed_timestamps"] > 0


# --- ExpertReview wiring (§6.1) ---


def test_expert_review_required_mode_passes_with_full_evidence(tmp_path):
    scenarios = _pair()
    evidence = _expert_evidence(tmp_path, scenarios)
    frozen = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-acceptance-test",
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=evidence,
    )
    expert = frozen.gate_report["expertReview"]
    assert expert["status"] == "passed"
    assert expert["reviewedTaskCount"] == 2


def test_expert_review_required_mode_is_recorded_in_gate_report(tmp_path):
    scenarios = _pair()
    evidence = _expert_evidence(tmp_path, scenarios)
    frozen = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-acceptance-test",
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=evidence,
    )

    audit_manifest = json.loads(frozen.files["audit/manifest.json"])
    assert set(audit_manifest) == {
        "schema_version",
        "ref_id",
        "generator",
        "clock",
        "task_count",
    }
    assert "expert_review" not in audit_manifest
    assert "gates" not in audit_manifest
    assert frozen.gate_report["expertReview"]["status"] == "passed"


def test_expert_review_fail_verdict_blocks_package(tmp_path):
    scenarios = _pair()
    evidence = _expert_evidence(tmp_path, scenarios, verdict="fail")
    with pytest.raises(api.FaultsrcPackageError):
        api.build_package(
            scenarios,
            make_spec(),
            ref_id="faultsrc-acceptance-test",
            expert_review={"mode": "required", "sampleRate": 1.0},
            expert_evidence_path=evidence,
        )


def test_expert_review_default_stays_waived():
    frozen = api.build_package(_pair(), make_spec(), ref_id="faultsrc-acceptance-test")
    assert frozen.gate_report["expertReview"]["status"] == "waived"


# --- quality report + data card (§6.1/§7.5) ---


def _acceptance_inputs(tmp_path):
    scenarios = _pair()
    evidence = _expert_evidence(tmp_path, scenarios)
    frozen = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-acceptance-test",
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=evidence,
    )
    cf = counterfactual.run_catalog(scenarios)
    determinism = {"builds": 2, "identical": True, "asset_sha256": frozen.asset_sha256}
    report = quality.build_quality_report(
        scenarios,
        make_spec(),
        frozen,
        None,
        counterfactual_report=cf,
        determinism=determinism,
    )
    return scenarios, frozen, report


def test_quality_report_gate_table_and_fail_closed_grade(tmp_path):
    scenarios, frozen, report = _acceptance_inputs(tmp_path)
    public = report["public"]
    assert public["schemaVersion"] == quality.QUALITY_REPORT_SCHEMA_VERSION
    gates = {g["gate"]: g for g in public["gates"]}
    for name in (
        "SourcePin",
        "AnchorValidity",
        "Leakage",
        "Schema/Completeness",
        "Determinism",
        "Counterfactual",
        "ExpertReview",
        "Coverage",
        "VersionDrift",
    ):
        assert name in gates
    for gate in gates.values():
        for key in (
            "input_total",
            "not_applicable",
            "applicable_total",
            "passed",
            "failed",
            "skipped_or_unexecuted",
            "pass_rate",
            "basis",
        ):
            assert key in gate
    cf_gate = gates["Counterfactual"]
    cf_summary = counterfactual.run_catalog(scenarios)["summary"]
    assert cf_gate["skipped_or_unexecuted"] == cf_summary["unexecuted"]
    assert cf_gate["applicable_total"] == cf_summary["applicable_total"]
    assert cf_gate["passed"] == cf_summary["passed"]
    assert cf_gate["pass_rate"] == pytest.approx(cf_summary["pass_rate"])
    assert cf_gate["pass_rate"] < 1.0
    assert gates["VersionDrift"]["applicable_total"] == 0
    assert gates["VersionDrift"]["pass_rate"] is None
    assert public["quality_levels"]["G1"] == "passed"
    assert public["quality_levels"]["G2"] == "conditional"
    assert public["quality_levels"]["G3"] == "not_claimed"
    assert public["release_grade"] == "preview-candidate"
    assert public["digests"]["asset_sha256"] == frozen.asset_sha256


def test_public_report_and_data_card_do_not_leak_root_causes(tmp_path):
    scenarios, _, report = _acceptance_inputs(tmp_path)
    public_text = json.dumps(report["public"], ensure_ascii=False)
    card = quality.build_data_card(report["public"], make_spec())
    for scenario in scenarios:
        for root_type in scenario.root_cause.types:
            assert root_type not in public_text
            assert root_type not in card
        assert scenario.causal_summary not in card
    assert "root_causes_by_entry_code" not in report["public"]["coverage"]
    assert "root_causes_by_entry_code" in report["private"]["coverage"]
    for section in (
        "目的",
        "来源",
        "许可",
        "分布",
        "根因移除",
        "质量",
        "已知缺口",
        "source-anchored",
        "访问",
        "摘要",
    ):
        assert section in card


def test_waived_expert_review_cannot_reach_g2(tmp_path):
    scenarios = _pair()
    frozen = api.build_package(
        scenarios, make_spec(), ref_id="faultsrc-acceptance-test"
    )
    report = quality.build_quality_report(
        scenarios,
        make_spec(),
        frozen,
        None,
        counterfactual_report=counterfactual.run_catalog(scenarios),
        determinism={"builds": 2, "identical": True, "asset_sha256": frozen.asset_sha256},
    )
    gates = {g["gate"]: g for g in report["public"]["gates"]}
    assert gates["ExpertReview"]["passed"] == 0
    assert report["public"]["quality_levels"]["G2"] == "conditional"


# --- gate reporting hygiene: Solvability coverage, VersionDrift signal ---


def _gate_table(*, strategy_files=None, version_drift=None):
    """Gate table from a real package; audit/strategies assets overridable.

    ``strategy_files`` replaces the shipped reference-strategy asset set so a
    mis-built package (extra or missing family files) can be reported on.
    """
    scenarios = _pair()
    frozen = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-acceptance-test",
        strategies=(
            {s.family: "reference strategy" for s in scenarios}
            if strategy_files is not None
            else None
        ),
    )
    bundle = frozen
    if strategy_files is not None:
        files = {
            path: raw
            for path, raw in frozen.files.items()
            if not path.startswith("audit/strategies/")
        }
        files.update(strategy_files)
        bundle = dataclasses.replace(frozen, files=files)
    drift_kwargs = {} if version_drift is None else {"version_drift": version_drift}
    report = quality.build_quality_report(
        scenarios,
        make_spec(),
        bundle,
        None,
        internal_bundle=bundle,
        counterfactual_report=counterfactual.run_catalog(scenarios),
        determinism={"builds": 2, "identical": True, "asset_sha256": frozen.asset_sha256},
        **drift_kwargs,
    )
    return {g["gate"]: g for g in report["public"]["gates"]}


def test_solvability_extra_unknown_family_file_does_not_inflate_passed():
    gates = _gate_table(
        strategy_files={
            "audit/strategies/build-handshake.md": b"reference strategy",
            "audit/strategies/execution-sync.md": b"reference strategy",
            "audit/strategies/unknown-family.md": b"reference strategy",
        }
    )
    gate = gates["Solvability"]
    assert gate["input_total"] == 2
    assert gate["applicable_total"] == 2
    assert gate["passed"] == 2
    assert gate["failed"] == 0
    assert gate["pass_rate"] == 1.0
    assert "audit/strategies/unknown-family.md" in gate["basis"]


def test_solvability_missing_family_strategy_stays_failed():
    gates = _gate_table(
        strategy_files={
            "audit/strategies/build-handshake.md": b"reference strategy",
            "audit/strategies/unknown-family.md": b"reference strategy",
        }
    )
    gate = gates["Solvability"]
    assert gate["input_total"] == 2
    assert gate["applicable_total"] == 2
    assert gate["passed"] == 1
    assert gate["failed"] == 1
    assert gate["pass_rate"] == 0.5


def test_version_drift_without_signal_cites_pinned_clone_anchor_resolution():
    gate = _gate_table()["VersionDrift"]
    assert gate["input_total"] == 1
    assert gate["not_applicable"] == 1
    assert gate["applicable_total"] == 0
    assert gate["pass_rate"] is None
    assert "verify_source_pins" in gate["basis"]
    assert "pinned" in gate["basis"]


def test_version_drift_unresolved_tag_change_fails():
    gate = _gate_table(version_drift={"tag_changed": True, "resolved": False})[
        "VersionDrift"
    ]
    assert gate["not_applicable"] == 0
    assert gate["applicable_total"] == 1
    assert gate["passed"] == 0
    assert gate["failed"] == 1
    assert gate["skipped_or_unexecuted"] == 0
    assert gate["pass_rate"] == 0.0


def test_version_drift_resolved_tag_change_passes():
    gate = _gate_table(version_drift={"tag_changed": True, "resolved": True})[
        "VersionDrift"
    ]
    assert gate["not_applicable"] == 0
    assert gate["applicable_total"] == 1
    assert gate["passed"] == 1
    assert gate["failed"] == 0
    assert gate["skipped_or_unexecuted"] == 0
    assert gate["pass_rate"] == 1.0


def test_version_drift_tag_change_without_resolution_flag_fails_closed():
    gate = _gate_table(version_drift={"tag_changed": True})["VersionDrift"]
    assert gate["applicable_total"] == 1
    assert gate["passed"] == 0
    assert gate["failed"] == 1
    assert gate["pass_rate"] == 0.0


def test_version_drift_verified_no_tag_change_passes():
    gate = _gate_table(version_drift={"tag_changed": False})["VersionDrift"]
    assert gate["not_applicable"] == 0
    assert gate["applicable_total"] == 1
    assert gate["passed"] == 1
    assert gate["failed"] == 0
    assert gate["pass_rate"] == 1.0


def test_version_drift_malformed_signal_stays_unexecuted():
    gate = _gate_table(version_drift={"resolved": True})["VersionDrift"]
    assert gate["not_applicable"] == 0
    assert gate["applicable_total"] == 1
    assert gate["passed"] == 0
    assert gate["failed"] == 0
    assert gate["skipped_or_unexecuted"] == 1
    assert gate["pass_rate"] == 0.0


# --- deterministic release (§7.3/§7.4) ---


def test_release_writes_immutable_bundle_with_report_and_card(tmp_path):
    scenarios = _pair()
    evidence = _expert_evidence(tmp_path, scenarios)
    target = tmp_path / "release"
    result = release.write_release(
        str(target),
        scenarios,
        make_spec(),
        ref_id="faultsrc-acceptance-test",
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=evidence,
        private_audit_dir=str(tmp_path / "audit"),
    )
    assert (target / "release.json").is_file()
    assert (target / "quality_report.json").is_file()
    assert (target / "data_card.md").is_file()
    assert (target / "package" / "tasks.jsonl").is_file()
    assert result["determinism"]["identical"] is True
    assert result["release_grade"] == "preview-candidate"
    assert (tmp_path / "audit" / "counterfactual_records.json").is_file()
    written = json.loads((target / "quality_report.json").read_text(encoding="utf-8"))
    assert written["release_grade"] == "preview-candidate"
    # Re-running with identical inputs is idempotent (F1 immutability).
    again = release.write_release(
        str(target),
        scenarios,
        make_spec(),
        ref_id="faultsrc-acceptance-test",
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=evidence,
    )
    assert again["release"]["assetSha256"] == result["release"]["assetSha256"]
