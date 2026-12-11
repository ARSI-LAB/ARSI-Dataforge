"""root_reinsertion counterfactual fixture (design §3.8/§6.2).

RemovalSpec.removed_content preserves the deleted root-cause artifact text so
the reinsertion control can run mechanically; scenarios without preserved
text keep the fixture explicitly unexecuted (fail-closed).
"""

from __future__ import annotations

import dataclasses

import pytest

from data_designer.pipelines.faultsrc import consistency, counterfactual, quality
from data_designer.pipelines.faultsrc.removal import RemovalSpec
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios

from tests.faultsrc.fixtures import identifiable_scenario, make_spec


def _with_content(scenario, content):
    removal = dataclasses.replace(scenario.removal, removed_content=content)
    return dataclasses.replace(scenario, removal=removal)


def _default_content(scenario):
    target = scenario.root_cause.targets[0]
    return {
        name: "root-cause diagnostic: {} first error expression\n".format(target)
        for name in scenario.removal.removed_artifacts
    }


def _reinsertion(record):
    return next(
        f for f in record["fixtures"] if f["fixture_id"] == "root_reinsertion"
    )


# --- RemovalSpec extension ---


def test_removal_spec_accepts_removed_content():
    scenario = identifiable_scenario()
    removal = dataclasses.replace(
        scenario.removal, removed_content=_default_content(scenario)
    )
    assert removal.validate(scenario.chain) is removal


def test_removal_spec_rejects_content_outside_removal_boundary():
    scenario = identifiable_scenario()
    removal = dataclasses.replace(
        scenario.removal, removed_content={"not-a-removed-artifact": "text"}
    )
    with pytest.raises(ValueError, match="removed_content"):
        removal.validate(scenario.chain)


def test_removal_spec_rejects_empty_content_text():
    scenario = identifiable_scenario()
    name = scenario.removal.removed_artifacts[0]
    removal = dataclasses.replace(scenario.removal, removed_content={name: "  "})
    with pytest.raises(ValueError, match="removed_content"):
        removal.validate(scenario.chain)


# --- fixture execution semantics ---


def test_reinsertion_executes_and_passes_with_preserved_text():
    scenario = identifiable_scenario()
    scenario = _with_content(scenario, _default_content(scenario))
    record = counterfactual.run_fixtures(scenario)
    fixture = _reinsertion(record)
    assert fixture["passed"] is True
    assert fixture["input_sha256"]
    assert record["unexecuted"] == []


def test_reinsertion_stays_unexecuted_without_preserved_text():
    record = counterfactual.run_fixtures(identifiable_scenario())
    unexec = {u["fixture_id"]: u["reason"] for u in record["unexecuted"]}
    assert "root_reinsertion" in unexec and unexec["root_reinsertion"]


def test_reinsertion_fails_when_text_does_not_name_a_root_target():
    scenario = identifiable_scenario()
    content = {
        name: "generic background noise without any target\n"
        for name in scenario.removal.removed_artifacts
    }
    record = counterfactual.run_fixtures(_with_content(scenario, content))
    assert _reinsertion(record)["passed"] is False


def test_reinsertion_fails_when_text_duplicates_public_evidence():
    scenario = identifiable_scenario()
    public_text = next(iter(scenario.evidence_files.values()))
    content = {
        name: public_text for name in scenario.removal.removed_artifacts
    }
    record = counterfactual.run_fixtures(_with_content(scenario, content))
    assert _reinsertion(record)["passed"] is False


# --- S0 catalog coverage ---


def test_s0_catalog_preserves_every_removed_artifact_text():
    for scenario in build_scenarios():
        content = scenario.removal.removed_content
        assert set(content) == set(scenario.removal.removed_artifacts), (
            scenario.scenario_id
        )
        for name, text in content.items():
            assert text.strip(), (scenario.scenario_id, name)
            assert any(t in text for t in scenario.root_cause.targets), (
                scenario.scenario_id, name
            )
        record = counterfactual.run_fixtures(scenario)
        assert record["unexecuted"] == [], scenario.scenario_id
        assert _reinsertion(record)["passed"] is True, scenario.scenario_id


def test_s0_catalog_counterfactual_summary_has_no_unexecuted():
    report = counterfactual.run_catalog(build_scenarios())
    assert report["summary"]["unexecuted"] == 0
    assert report["summary"]["failed"] == 0


# --- grade flip (§6.3) ---


def test_full_counterfactual_pass_flips_grade_to_dataset_preview(tmp_path):
    from data_designer.pipelines.faultsrc import api

    scenario = identifiable_scenario()
    scenario = _with_content(scenario, _default_content(scenario))
    scenarios = [scenario]
    evidence = tmp_path / "expert.json"
    evidence.write_text(
        '{"schemaVersion": 1, "reviewer": "r", "reviewedAt": "2026-11-25",'
        ' "sampleRate": 1.0, "verdicts": [{"taskId": "%s", "verdict": "pass"}]}'
        % scenario.scenario_id,
        encoding="utf-8",
    )
    frozen = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-reinsertion-test",
        strategies={scenario.family: "# reference strategy\n"},
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=str(evidence),
    )
    report = quality.build_quality_report(
        scenarios,
        make_spec(),
        frozen,
        None,
        counterfactual_report=counterfactual.run_catalog(scenarios),
        determinism={"builds": 2, "identical": True, "asset_sha256": frozen.asset_sha256},
        coverage={"passed": True, "basis": "test coverage budget"},
        consistency_report=consistency.run_catalog(scenarios),
    )
    public = report["public"]
    assert public["quality_levels"]["G2"] == "passed"
    assert public["release_grade"] == "dataset-preview"
    assert not any(
        "root_reinsertion" in gap for gap in public["known_gaps"]
    )
