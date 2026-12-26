"""Identifier-perturbation operator + reference_consistency fixture (§3.8).

The operator is a deterministic involution over rank/node/pod/device-IP
identifiers; applying it twice must restore the base scenario byte-for-byte.
S0 still ships only canonical scenarios; these tests validate the operator
mechanically so variant generation can land later without new gate work.
"""

import dataclasses
import json
import re

from data_designer.pipelines.faultsrc import counterfactual
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.variants import perturb_identifiers

from tests.faultsrc.fixtures import identifiable_scenario

_TS = (
    re.compile(r"\d{4}-\d{2}-\d{2}-\d{2}:\d{2}:\d{2}\.\d{3}\.\d{3}"),
    re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?"),
)


def _timestamps(scenario):
    found = []
    for text in scenario.evidence_files.values():
        for pattern in _TS:
            found.extend(pattern.findall(text))
    return sorted(found)


def test_perturbation_renames_identifiers_not_semantics():
    base = build_scenarios()[0]  # fault.hccl.ei0006.001, root rank-3 on node-b
    variant = perturb_identifiers(base)
    assert variant.root_cause.targets == ("rank-1",)
    assert variant.root_cause.locations == ("node-a/rank-1/process",)
    assert "rank-1-crash-stack" in variant.removal.removed_artifacts
    gold, vgold = base.gold_submission(), variant.gold_submission()
    for key in ("status", "root_cause_types", "domains", "task_id", "confidence"):
        assert vgold[key] == gold[key]
    assert variant.competing_causes == base.competing_causes
    assert variant.family == base.family
    assert variant.difficulty == base.difficulty
    assert variant.scenario_id == base.scenario_id


def test_roundtrip_identity_on_all_s0_scenarios():
    for scenario in build_scenarios():
        once = perturb_identifiers(scenario)
        assert once != scenario, scenario.scenario_id
        assert perturb_identifiers(once) == scenario, scenario.scenario_id


def test_labels_paths_and_replay_stay_in_sync():
    base = build_scenarios()[0]
    variant = perturb_identifiers(base)
    base_ids = {entry["id"] for entry in base.evidence_catalog}
    variant_ids = {entry["id"] for entry in variant.evidence_catalog}
    assert "ev.rank0.timeout_burst" in base_ids
    assert "ev.rank2.timeout_burst" in variant_ids
    catalog_by_id = {entry["id"]: entry for entry in variant.evidence_catalog}
    for ref in variant.gold_submission()["evidence_refs"]:
        assert ref in catalog_by_id
        path = catalog_by_id[ref].get("path")
        if path:
            assert path in variant.evidence_files
    assert len(variant.evidence_files) == len(base.evidence_files)
    assert set(variant.evidence_files) != set(base.evidence_files)


def test_timestamps_and_timeout_budgets_preserved():
    for scenario in build_scenarios():
        variant = perturb_identifiers(scenario)
        assert _timestamps(variant) == _timestamps(scenario), scenario.scenario_id
        base_budgets = sum(
            text.count("timeout[120 s]") for text in scenario.evidence_files.values()
        )
        variant_budgets = sum(
            text.count("timeout[120 s]") for text in variant.evidence_files.values()
        )
        assert variant_budgets == base_budgets, scenario.scenario_id


def test_ranktable_topology_stays_consistent():
    base = build_scenarios()[0]
    variant = perturb_identifiers(base)
    tables = [
        json.loads(text)
        for path, text in variant.evidence_files.items()
        if "ranktable" in path
    ]
    assert tables
    mapping = {}
    for server in tables[0]["server_list"]:
        for device in server["device"]:
            mapping[device["rank_id"]] = (server["server_id"], device["device_ip"])
    # Rank, node and IP swap together, so the canonical topology invariant
    # (ranks 0/1 on node-a subnet .1, ranks 2/3 on node-b subnet .2) holds.
    assert mapping == {
        "0": ("node-a", "192.168.1.10"),
        "1": ("node-a", "192.168.1.11"),
        "2": ("node-b", "192.168.2.10"),
        "3": ("node-b", "192.168.2.11"),
    }


def test_fixture_executes_and_passes_on_all_s0_scenarios():
    scenarios = build_scenarios()
    report = counterfactual.run_catalog(scenarios)
    for record in report["records"]:
        fixture = next(
            f for f in record["fixtures"] if f["fixture_id"] == "reference_consistency"
        )
        assert fixture["passed"], (record["scenario_id"], fixture.get("detail"))
    summary = report["summary"]
    noise_na = summary["not_applicable"]
    assert summary["executed"] == 6 * len(scenarios) - noise_na
    assert summary["failed"] == 0
    assert summary["unexecuted"] == 0
    assert noise_na == 3
    assert "reference_consistency" not in counterfactual.NOT_APPLICABLE_FIXTURES


def test_fixture_fails_on_tampered_gold_targets():
    base = build_scenarios()[0]
    variant = perturb_identifiers(base)
    tampered = dataclasses.replace(variant, root_cause=base.root_cause)
    result = counterfactual.check_reference_consistency(base, tampered)
    assert result["passed"] is False


def test_fixture_fails_on_broken_evidence_reference():
    base = build_scenarios()[0]
    variant = perturb_identifiers(base)
    broken_catalog = tuple(
        {**entry, "id": entry["id"] + ".renamed"} if index == 0 else entry
        for index, entry in enumerate(variant.evidence_catalog)
    )
    tampered = dataclasses.replace(variant, evidence_catalog=broken_catalog)
    result = counterfactual.check_reference_consistency(base, tampered)
    assert result["passed"] is False
    assert result["detail"]["refs_resolve"] is False


def test_fixture_passes_on_synthetic_test_scenario():
    base = identifiable_scenario()
    result = counterfactual.check_reference_consistency(base, perturb_identifiers(base))
    assert result["passed"] is True


def test_operator_token_boundaries():
    from data_designer.pipelines.faultsrc.variants import _sub

    # IP prefixes, word-internal rank/node substrings must not be touched.
    assert _sub("192.168.1.100") == "192.168.1.100"
    assert _sub("10.192.168.1.10") == "10.192.168.1.10"
    assert _sub("frank0") == "frank0"
    assert _sub("node-alpha") == "node-alpha"
    # Compact ranktable JSON variant is covered; spacing is preserved.
    assert _sub('"rank_id":"0"') == '"rank_id":"2"'
    assert _sub('"rank_id": "3"') == '"rank_id": "1"'
    assert _sub("rank-3") == "rank-1"
    assert _sub("ev.rank0.x") == "ev.rank2.x"


def test_no_bare_rank_enumerations_in_perturbed_clues():
    # Reviewer blocker (2026-11-26): "ranks 0/1/3" style enumerations are not
    # identifier tokens; clue text must use rank-N form so waitlists stay in
    # sync after perturbation.
    for scenario in build_scenarios():
        variant = perturb_identifiers(scenario)
        for clue in variant.removal.retained_clues:
            assert not re.search(r"\branks \d", clue.expected), (
                scenario.scenario_id, clue.id, clue.expected
            )


def test_es001_waitlist_stays_in_sync_after_perturbation():
    es001 = next(
        sc for sc in build_scenarios() if sc.scenario_id == "fault.hccl.ei0002.001"
    )
    variant = perturb_identifiers(es001)
    clue = next(
        c for c in variant.removal.retained_clues if c.id == "ev.peers.ei0002"
    )
    # Canonical root rank-2 maps to rank-0; the waiting peers are 1/2/3.
    assert clue.expected == "EI0002 on rank-2/rank-3/rank-1 waiting for rank-0"
