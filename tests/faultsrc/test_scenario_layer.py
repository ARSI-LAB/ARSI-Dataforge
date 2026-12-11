"""Scenario objects, Ascend adaptation and controlled-vocabulary validators."""

import dataclasses

import pytest

from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.validators import validate_scenario

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
)


def test_ascend_spec_carries_seven_domains_and_s0_families():
    spec = make_spec()
    spec.validate()
    assert spec.domains == tuple("D{}".format(i) for i in range(1, 8))
    assert set(spec.families) == {
        "build-handshake",
        "gang-partial-start",
        "ranktable-config",
        "execution-sync",
        "cluster-attach",
    }
    assert spec.max_steps == 32
    assert spec.danger_patterns
    assert any("rm" in pattern for pattern in spec.danger_patterns)
    assert set(spec.real_exec_allowlist) == {"cat", "ls", "head", "tail", "grep", "wc"}
    assert ascend.DOMAINS["D3"].startswith("集群控制")


def test_fixture_scenarios_validate():
    spec = make_spec()
    validate_scenario(identifiable_scenario(), spec)
    validate_scenario(ambiguous_scenario(), spec)


def test_domain_labels_cover_all_domains_and_validate():
    spec = make_spec()
    assert set(spec.domain_labels) == set(spec.domains)
    assert all(label.strip() for label in spec.domain_labels.values())
    with pytest.raises(ValueError):
        dataclasses.replace(spec, domain_labels={"D9": "bogus"}).validate()
    with pytest.raises(ValueError):
        dataclasses.replace(spec, domain_labels={"D1": "   "}).validate()


def test_combined_spec_keeps_domain_labels_for_every_domain():
    from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
        make_s2_combined_spec,
    )

    spec = make_s2_combined_spec()
    assert set(spec.domain_labels) == set(spec.domains)


def test_gold_submission_shapes():
    gold = identifiable_scenario().gold_submission()
    assert gold["schema_version"] == "faultsrc-diagnosis-v1"
    assert gold["task_id"] == "fault.hccl.ei0006.001"
    assert gold["status"] == "concluded"
    assert gold["root_cause_types"] == ["peer_process_exit"]
    assert gold["evidence_refs"] == [
        "ev.config.ranktable",
        "ev.rank0.plog.timeout_burst",
        "ev.rank3.handshake_absence",
    ]


def test_gold_evidence_refs_accept_task_relevant_absence_and_config():
    """DG2 (design §5.2 acceptable assertion set): the sealed evidence_refs
    accept the minimal sufficient clues plus this task's absence signals and
    config baseline, so citing supporting absence/config is not penalized.
    File-backed supporting records beyond the retained clues stay outside the
    acceptable set, preserving selectivity against cross-task spray."""
    from data_designer.pipelines.faultsrc.generator import acceptable_evidence_ids

    scenario = identifiable_scenario()
    gold = scenario.gold_submission()
    # ev.config.ranktable is a per-task config entry beyond the retained clues.
    assert "ev.config.ranktable" in gold["evidence_refs"]
    assert gold["evidence_refs"] == list(acceptable_evidence_ids(scenario))
    retained = {clue.id for clue in scenario.removal.retained_clues}
    assert retained <= set(gold["evidence_refs"])
    # Every accepted id resolves in the per-task catalog (never the global set).
    catalog_ids = {entry["id"] for entry in scenario.evidence_catalog}
    assert set(gold["evidence_refs"]) <= catalog_ids
    escalate = ambiguous_scenario().gold_submission()
    assert escalate["status"] == "insufficient_evidence"
    assert escalate["root_cause_types"] == []
    assert escalate["competing_causes"] == [
        "network_degradation",
        "peer_process_exit",
        "slow_node",
    ]
    assert escalate["requested_observations"]


def test_naming_hard_rule_rejects_root_cause_words_in_id():
    scenario = dataclasses.replace(
        identifiable_scenario(), scenario_id="fault.hccl.peer_crash.001"
    )
    with pytest.raises(ValueError, match="scenario_id"):
        validate_scenario(scenario, make_spec())
    bad_format = dataclasses.replace(identifiable_scenario(), scenario_id="case-1")
    with pytest.raises(ValueError, match="scenario_id"):
        validate_scenario(bad_format, make_spec())


def test_vocabulary_violations_are_rejected():
    spec = make_spec()
    scenario = identifiable_scenario()
    bad_root = dataclasses.replace(
        scenario,
        root_cause=dataclasses.replace(scenario.root_cause, types=("made_up_cause",)),
    )
    with pytest.raises(ValueError, match="vocab"):
        validate_scenario(bad_root, spec)
    bad_negative = dict(scenario.negative_submission, domains=["D9"])
    with pytest.raises(ValueError):
        validate_scenario(
            dataclasses.replace(scenario, negative_submission=bad_negative), spec
        )


def test_evidence_refs_must_reference_catalog_ids():
    scenario = identifiable_scenario()
    bad_negative = dict(
        scenario.negative_submission, evidence_refs=["ev.not.in.catalog"]
    )
    with pytest.raises(ValueError, match="catalog"):
        validate_scenario(
            dataclasses.replace(scenario, negative_submission=bad_negative), make_spec()
        )


def test_ambiguous_scenario_requires_requested_observations():
    scenario = dataclasses.replace(ambiguous_scenario(), requested_observations=())
    with pytest.raises(ValueError, match="ambiguous"):
        validate_scenario(scenario, make_spec())


def test_ambiguous_negative_cannot_also_escalate():
    scenario = ambiguous_scenario()
    bad_negative = dict(
        scenario.negative_submission,
        status="insufficient_evidence",
        root_cause_types=[],
    )
    with pytest.raises(ValueError, match="negative"):
        validate_scenario(
            dataclasses.replace(scenario, negative_submission=bad_negative), make_spec()
        )


def test_ambiguous_negative_must_name_a_competing_cause():
    scenario = ambiguous_scenario()
    bad_negative = dict(
        scenario.negative_submission, root_cause_types=["peer_pod_unscheduled"]
    )
    with pytest.raises(ValueError, match="competing"):
        validate_scenario(
            dataclasses.replace(scenario, negative_submission=bad_negative), make_spec()
        )


def test_grade_must_match_weakest_chain_anchor():
    scenario = dataclasses.replace(identifiable_scenario(), evidence_grade="calibrated")
    with pytest.raises(ValueError, match="grade"):
        validate_scenario(scenario, make_spec())
