"""Single-oracle dual projection: DD artifact_compare + Gym rubric config (§5.4/§5.7)."""

import dataclasses
import json

from data_designer.pipelines.faultsrc.package import (
    ABSTAIN_FLOOR,
    OBSERVATION_MENU_SIZE,
    OUTPUT_PATH,
    PASS_SCORE,
    canonical_submission_text,
    observation_menu,
    project_task,
    rubric_config,
)
from data_designer.verifiers import run_verifier

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
)


def test_canonical_text_is_frozen_json():
    gold = identifiable_scenario().gold_submission()
    text = canonical_submission_text(gold)
    assert text.endswith("\n")
    assert text == json.dumps(gold, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    assert json.loads(text) == gold


def test_identifiable_rubric_matches_frozen_table():
    config = rubric_config(identifiable_scenario())
    assert config["pass_score"] == PASS_SCORE == 0.6
    assert config["required_fields"] == ["schema_version", "task_id"]
    assert config["fields"] == {
        "status": {"weight": 1, "type": "exact"},
        "root_cause_types": {"weight": 3, "type": "set"},
        "root_cause_targets": {"weight": 2, "type": "set"},
        "domains": {"weight": 1, "type": "set"},
        "locations": {"weight": 1, "type": "set"},
        "evidence_refs": {"weight": 2, "type": "set"},
    }
    assert config["abstain"] == {
        "field": "status",
        "value": "insufficient_evidence",
        "floor": ABSTAIN_FLOOR,
    }
    assert config["gate"] == {
        "if_zero": "root_cause_types",
        "then_zero": [
            "status",
            "root_cause_targets",
            "domains",
            "locations",
            "evidence_refs",
        ],
    }


def test_ambiguous_rubric_has_no_abstain_or_gate():
    config = rubric_config(ambiguous_scenario())
    assert "abstain" not in config
    assert "gate" not in config
    assert config["fields"] == {
        "status": {"weight": 2, "type": "exact"},
        "competing_causes": {"weight": 3, "type": "set"},
        "requested_observations": {"weight": 3, "type": "set"},
        "evidence_refs": {"weight": 2, "type": "set"},
    }


def test_dd_anchor_gate_gold_passes_negative_fails():
    spec = make_spec()
    for scenario in (identifiable_scenario(), ambiguous_scenario()):
        task, anchor = project_task(scenario, spec)
        positive = run_verifier(task["verifier_spec"], task["gold_solution"])
        negative = run_verifier(task["verifier_spec"], task["negative_solution"])
        assert positive["passed"], (scenario.scenario_id, positive)
        assert not negative["passed"], (scenario.scenario_id, negative)
        assert anchor["gold_solution"] == task["gold_solution"]
        assert anchor["negative_solution"] == task["negative_solution"]


def test_project_task_shape_and_metadata():
    task, anchor = project_task(identifiable_scenario(), make_spec())
    assert task["task_id"] == "fault.hccl.ei0006.001"
    assert task["anchor_id"] == anchor["anchor_id"] == "anchor-fault.hccl.ei0006.001"
    assert task["expected_files"][OUTPUT_PATH] == canonical_submission_text(
        task["gold_solution"]
    )
    assert task["max_steps"] == 32
    assert task["metadata"]["rubric"] == rubric_config(identifiable_scenario())
    assert task["metadata"]["family"] == "build-handshake"
    assert task["metadata"]["ambiguous"] is False
    assert task["verifier_spec"]["kind"] == "artifact_compare"
    negative = task["negative_solution"]
    assert negative["schema_version"] == "faultsrc-diagnosis-v1"
    assert negative["task_id"] == task["task_id"]
    assert negative["root_cause_types"] == ["peer_pod_unscheduled"]


def test_goal_discloses_contract_and_vocabulary():
    task, _ = project_task(identifiable_scenario(), make_spec())
    goal = task["instruction"]
    assert OUTPUT_PATH in goal
    assert "faultsrc-diagnosis-v1" in goal
    assert "peer_process_exit" in goal
    assert "/data/tools/catalog.json" in goal
    assert "root_cause_types" in goal
    assert task["gold_solution"]["causal_summary"] not in goal


def test_goal_uses_bare_domain_codes_and_rejects_labels():
    spec = make_spec()
    task, _ = project_task(identifiable_scenario(), spec)
    goal = task["instruction"]
    assert "- domains: D1, D2, D3, D4, D5, D6, D7" in goal
    assert (
        "Submissions must contain only the bare code, never a label or parenthesis."
        in goal
    )
    for label in spec.domain_labels.values():
        assert label not in goal


def test_goal_without_labels_keeps_plain_codes():
    spec = dataclasses.replace(make_spec(), domain_labels={})
    task, _ = project_task(identifiable_scenario(), spec)
    assert "- domains: D1, D2, D3, D4, D5, D6, D7" in task["instruction"]


def test_goal_concluded_requires_nonempty_fields():
    task, _ = project_task(identifiable_scenario(), make_spec())
    goal = task["instruction"]
    assert (
        "root_cause_types, root_cause_targets, domains and locations "
        "must all be non-empty" in goal
    )
    assert "competing_causes and requested_observations must be empty" in goal


def test_observation_menu_on_every_task_with_uniform_size():
    for scenario in (identifiable_scenario(), ambiguous_scenario()):
        task, _ = project_task(scenario, make_spec())
        goal = task["instruction"]
        menu = observation_menu(scenario)
        assert len(menu) == OBSERVATION_MENU_SIZE
        assert list(menu) == sorted(menu)
        for phrase in menu:
            assert "- {}".format(phrase) in goal


def test_ambiguous_menu_contains_gold_observation_phrases():
    scenario = ambiguous_scenario()
    menu = observation_menu(scenario)
    assert scenario.requested_observations
    for phrase in scenario.requested_observations:
        assert phrase in menu


def test_menu_is_per_task_not_union():
    ident_menu = observation_menu(identifiable_scenario())
    for phrase in ambiguous_scenario().requested_observations:
        assert phrase not in ident_menu
