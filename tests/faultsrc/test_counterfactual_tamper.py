"""Tamper tests for the noise_perturbation / root_reinsertion fixtures (I1).

The pre-fix fixtures compared gold against a fresh call of the same pure
function on the same scenario, so gold invariance passed by tautology. These
tests feed the fixtures scenarios whose gold derivation genuinely reads the
evidence text: timestamp noise and root reinsertion then change gold, and the
fixture must report passed=False. The exposed seams accept deliberately broken
views the same way check_reference_consistency does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

from data_designer.pipelines.faultsrc import counterfactual
from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios


class _EvidenceDerivedGold(FaultScenario):
    """Tamper variant whose sealed gold reads the evidence text.

    Any evidence edit (timestamp noise, reinserted root artifacts) changes the
    gold, so a meaningful invariance fixture must fail on this scenario.
    """

    def gold_submission(self):
        gold = super().gold_submission()
        digest = hashlib.sha256(
            json.dumps(
                sorted(self.evidence_files.items()), ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()
        gold["causal_summary"] = "{} [evidence:{}]".format(
            gold["causal_summary"], digest[:12]
        )
        return gold


def _evidence_derived(scenario):
    return _EvidenceDerivedGold(
        **{f.name: getattr(scenario, f.name) for f in dataclasses.fields(scenario)}
    )


def _fixture(record, fixture_id):
    return next(f for f in record["fixtures"] if f["fixture_id"] == fixture_id)


def test_noise_fixture_fails_when_perturbation_changes_gold():
    scenario = _evidence_derived(build_scenarios()[0])
    record = counterfactual.run_fixtures(scenario)
    noise = _fixture(record, "noise_perturbation")
    assert noise["passed"] is False
    assert noise["detail"]["gold_invariant"] is False


def test_reinsertion_fixture_fails_when_reinsertion_changes_gold():
    scenario = _evidence_derived(build_scenarios()[0])
    record = counterfactual.run_fixtures(scenario)
    reinsertion = _fixture(record, "root_reinsertion")
    assert reinsertion["passed"] is False
    assert reinsertion["detail"]["gold_invariant"] is False


def test_noise_seam_fails_on_gold_drift():
    base = build_scenarios()[0]
    view = counterfactual.perturb_timestamps(base)
    tampered = dataclasses.replace(
        view,
        root_cause=dataclasses.replace(view.root_cause, targets=("rank-9",)),
    )
    result = counterfactual.check_noise_perturbation(base, tampered)
    assert result["passed"] is False
    assert result["detail"]["gold_invariant"] is False


def test_noise_seam_fails_on_catalog_drift():
    base = build_scenarios()[0]
    view = counterfactual.perturb_timestamps(base)
    drifted = dataclasses.replace(
        view,
        evidence_catalog=tuple(
            {**entry, "description": str(entry.get("description", "")) + " (edited)"}
            for entry in view.evidence_catalog
        ),
    )
    result = counterfactual.check_noise_perturbation(base, drifted)
    assert result["passed"] is False
    assert result["detail"]["catalog_invariant"] is False


def test_noise_perturbation_rewrites_13_digit_epoch_milliseconds():
    base = build_scenarios()[0]
    scenario = dataclasses.replace(
        base,
        evidence_files={
            "epoch.log": (
                "aic event time 1773810000000 now time 1773810000001\n"
            )
        },
    )
    perturbed, count = counterfactual._perturb_evidence(scenario)
    assert count == 2
    assert "1773810000000" not in perturbed["epoch.log"]
    assert "1773810000001" not in perturbed["epoch.log"]
    assert perturbed["epoch.log"].count("4070908800000") == 2


def test_reinsertion_seam_fails_on_public_overwrite():
    base = build_scenarios()[0]
    merged = {**base.evidence_files, **base.removal.removed_content}
    path = sorted(base.evidence_files)[0]
    overwritten = dataclasses.replace(
        base, evidence_files={**merged, path: "overwritten public evidence"}
    )
    result = counterfactual.check_root_reinsertion(base, overwritten)
    assert result["passed"] is False
    assert result["detail"]["public_evidence_preserved"] is False


def test_canonical_fixture_semantics_unchanged():
    scenarios = build_scenarios()
    report = counterfactual.run_catalog(scenarios)
    summary = report["summary"]
    noise_na = sum(
        1
        for record in report["records"]
        if any(
            n["fixture_id"] == "noise_perturbation"
            for n in record["not_applicable"]
        )
    )
    assert summary["failed"] == 0
    assert summary["unexecuted"] == 0
    assert summary["executed"] == 6 * len(scenarios) - noise_na
    for record in report["records"]:
        noise = next(
            (f for f in record["fixtures"] if f["fixture_id"] == "noise_perturbation"),
            None,
        )
        if noise is not None:
            assert noise["detail"]["perturbed_timestamps"] > 0
