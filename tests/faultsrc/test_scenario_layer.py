"""Scenario objects, Ascend adaptation and controlled-vocabulary validators."""

import dataclasses
import json

import pytest

from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenario_data import (
    DEPLOYMENT_TOPOLOGY_SCHEMA_VERSION,
    DEPLOYMENT_TOPOLOGY_SOURCE_KIND,
    DEPLOYMENT_TOPOLOGY_SOURCE_REVISION,
    attach_deployment_topology,
)
from data_designer.pipelines.faultsrc.validators import validate_scenario

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
)


def _topology_json(*servers):
    return (
        json.dumps(
            {
                "schema_version": DEPLOYMENT_TOPOLOGY_SCHEMA_VERSION,
                "source": {
                    "kind": DEPLOYMENT_TOPOLOGY_SOURCE_KIND,
                    "revision": DEPLOYMENT_TOPOLOGY_SOURCE_REVISION,
                },
                "server_list": list(servers),
            },
            separators=(",", ":"),
        )
        + "\n"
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


def test_gold_target_rank_must_appear_in_chain_steps():
    scenario = identifiable_scenario()
    steps = tuple(
        dataclasses.replace(step, rank="rank-0" if step.rank else "")
        for step in scenario.chain.steps
    )
    scenario = dataclasses.replace(
        scenario,
        chain=dataclasses.replace(scenario.chain, steps=steps),
    )

    with pytest.raises(ValueError, match="chain.*rank-3"):
        validate_scenario(scenario, make_spec())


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
        "ev.topology.deployment",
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


def test_rejects_retained_clue_kind_that_disagrees_with_catalog():
    scenario = identifiable_scenario()
    first, *rest = scenario.removal.retained_clues
    removal = dataclasses.replace(
        scenario.removal,
        retained_clues=(
            dataclasses.replace(first, kind="state_record"),
            *rest,
        ),
    )

    with pytest.raises(
        ValueError,
        match=r"retained clue.*ev\.rank0\.plog\.timeout_burst.*catalog kind",
    ):
        validate_scenario(
            dataclasses.replace(scenario, removal=removal),
            make_spec(),
        )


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


def test_validate_scenario_rejects_pinned_commit_in_public_evidence():
    scenario = identifiable_scenario()
    path = next(iter(scenario.evidence_files))
    evidence_files = {
        **scenario.evidence_files,
        path: scenario.evidence_files[path]
        + '{"pinned_commit":"d07537b8c8b9ec16c34a89ae5e122bda34e1e212"}\n',
    }

    with pytest.raises(ValueError, match="pinned_commit"):
        validate_scenario(
            dataclasses.replace(scenario, evidence_files=evidence_files),
            make_spec(),
        )


def test_validate_scenario_rejects_source_pin_commit_in_public_evidence():
    scenario = identifiable_scenario()
    spec = make_spec()
    commit = spec.pins[0].commit
    path = next(iter(scenario.evidence_files))
    evidence_files = {
        **scenario.evidence_files,
        path: scenario.evidence_files[path] + f"source commit {commit}\n",
    }

    with pytest.raises(ValueError, match="source pin commit"):
        validate_scenario(
            dataclasses.replace(scenario, evidence_files=evidence_files),
            spec,
        )


def test_validate_scenario_allows_source_pin_text_only_in_removed_content():
    scenario = identifiable_scenario()
    commit = make_spec().pins[0].commit
    removed_artifact = scenario.removal.removed_artifacts[0]
    removed_content = {
        **scenario.removal.removed_content,
        removed_artifact: (
            f'{{"pinned_commit":"{commit}"}}\n'
        ),
    }

    validate_scenario(
        dataclasses.replace(
            scenario,
            removal=dataclasses.replace(
                scenario.removal,
                removed_content=removed_content,
            ),
        ),
        make_spec(),
    )


def test_validate_scenario_rejects_duplicate_nonempty_evidence_path():
    scenario = identifiable_scenario()
    duplicate_path = next(
        entry["path"]
        for entry in scenario.evidence_catalog
        if entry.get("path")
    )
    evidence_catalog = scenario.evidence_catalog + (
        {
            "id": "ev.config.duplicate",
            "path": duplicate_path,
            "kind": "config",
            "description": "duplicate pointer to an existing evidence file",
        },
    )

    with pytest.raises(ValueError, match="duplicate evidence path"):
        validate_scenario(
            dataclasses.replace(scenario, evidence_catalog=evidence_catalog),
            make_spec(),
        )


def test_validate_scenario_rejects_malformed_json_evidence():
    scenario = identifiable_scenario()
    evidence_files = {
        **scenario.evidence_files,
        "/data/evidence/fault.hccl.ei0006.001/configs/bad.json": "not-json\n",
    }
    evidence_catalog = scenario.evidence_catalog + (
        {
            "id": "ev.config.bad_json",
            "path": "/data/evidence/fault.hccl.ei0006.001/configs/bad.json",
            "kind": "config",
            "description": "malformed json test fixture",
        },
    )
    with pytest.raises(ValueError, match="not valid JSON"):
        validate_scenario(
            dataclasses.replace(
                scenario,
                evidence_files=evidence_files,
                evidence_catalog=evidence_catalog,
            ),
            make_spec(),
        )


def test_validate_scenario_rejects_orphan_evidence_file():
    scenario = identifiable_scenario()
    orphan = "/data/evidence/fault.hccl.ei0006.001/configs/orphan.txt"
    evidence_files = {**scenario.evidence_files, orphan: "unreferenced\n"}
    with pytest.raises(ValueError, match="not covered"):
        validate_scenario(
            dataclasses.replace(scenario, evidence_files=evidence_files),
            make_spec(),
        )


def test_validate_scenario_keeps_pathless_absence_catalog_entry_legal():
    scenario = identifiable_scenario()
    pathless = [
        entry
        for entry in scenario.evidence_catalog
        if entry.get("kind") == "absence_signal" and not entry.get("path")
    ]
    assert pathless
    validate_scenario(scenario, make_spec())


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


def test_absence_catalog_entry_requires_path_or_structured_negative_fact():
    scenario = identifiable_scenario()
    removal = dataclasses.replace(
        scenario.removal,
        retained_clues=tuple(
            clue
            for clue in scenario.removal.retained_clues
            if clue.id != "ev.rank3.handshake_absence"
        ),
    )
    entries = tuple(
        {
            "id": "ev.absence.bare",
            "path": "",
            "kind": "absence_signal",
            "description": "a bare observation without target or expectation",
        }
        if entry["id"] == "ev.rank3.handshake_absence"
        else entry
        for entry in scenario.evidence_catalog
    )
    with pytest.raises(ValueError, match="absence"):
        validate_scenario(
            dataclasses.replace(
                scenario,
                removal=removal,
                evidence_catalog=entries,
            ),
            make_spec(),
        )


def test_absence_catalog_entry_rejects_missing_nonempty_path_even_with_fact():
    scenario = identifiable_scenario()
    entries = tuple(
        {
            **entry,
            "path": "/data/evidence/task-a/missing-absence.json",
            "target": "rank-3",
            "expected": "handshake absent",
        }
        if entry["id"] == "ev.rank3.handshake_absence"
        else entry
        for entry in scenario.evidence_catalog
    )

    with pytest.raises(ValueError, match="path not in evidence files"):
        validate_scenario(
            dataclasses.replace(scenario, evidence_catalog=entries),
            make_spec(),
        )


def test_gold_root_cause_target_must_be_supported_by_cited_evidence():
    scenario = identifiable_scenario()
    unsupported = dataclasses.replace(
        scenario.root_cause,
        targets=("rank-15",),
    )
    with pytest.raises(ValueError, match="target"):
        validate_scenario(
            dataclasses.replace(scenario, root_cause=unsupported), make_spec()
        )


def test_gold_rank_target_is_not_supported_by_a_longer_rank_token():
    scenario = identifiable_scenario()
    scenario = dataclasses.replace(
        scenario,
        evidence_files={
            path: content.replace("rank-3", "rank-10")
            for path, content in scenario.evidence_files.items()
        },
        evidence_catalog=tuple(
            {
                **entry,
                "description": str(entry.get("description", "")).replace(
                    "rank-3", "rank-10"
                ),
            }
            for entry in scenario.evidence_catalog
        ),
        removal=dataclasses.replace(
            scenario.removal,
            retained_clues=tuple(
                dataclasses.replace(
                    clue,
                    target=clue.target.replace("rank-3", "rank-10"),
                )
                for clue in scenario.removal.retained_clues
            ),
        ),
        root_cause=dataclasses.replace(
            scenario.root_cause,
            targets=("rank-1",),
            locations=("node-b/rank-1/process",),
        ),
    )
    scenario = attach_deployment_topology(
        scenario,
        server_list=(
            {"server_id": "node-b", "device": [{"rank_id": "1"}]},
        ),
    )

    with pytest.raises(ValueError, match="target|support"):
        validate_scenario(scenario, make_spec())


def test_gold_node_target_is_not_supported_by_a_longer_node_token():
    scenario = identifiable_scenario()
    scenario = dataclasses.replace(
        scenario,
        evidence_files={
            path: content.replace("node-b", "node-20")
            for path, content in scenario.evidence_files.items()
        },
        evidence_catalog=tuple(
            {
                **entry,
                "description": str(entry.get("description", "")).replace(
                    "node-b", "node-20"
                ),
            }
            for entry in scenario.evidence_catalog
        ),
        removal=dataclasses.replace(
            scenario.removal,
            retained_clues=tuple(
                dataclasses.replace(
                    clue,
                    target=clue.target.replace("node-b", "node-20"),
                )
                for clue in scenario.removal.retained_clues
            ),
        ),
        root_cause=dataclasses.replace(
            scenario.root_cause,
            targets=("node-2",),
            locations=("node-2/rank-3/process",),
        ),
    )
    scenario = attach_deployment_topology(
        scenario,
        server_list=(
            {"server_id": "node-2", "device": [{"rank_id": "3"}]},
        ),
    )
    spec = make_spec()
    vocab = {key: tuple(values) for key, values in spec.vocab.items()}
    vocab["root_cause_targets"] += ("node-2",)
    vocab["locations"] += ("node-2/rank-3/process",)
    spec = dataclasses.replace(spec, vocab=vocab)

    with pytest.raises(ValueError, match="target|support"):
        validate_scenario(scenario, spec)


def test_gold_root_cause_location_must_be_supported_by_cited_evidence():
    scenario = identifiable_scenario()
    unsupported = dataclasses.replace(
        scenario.root_cause,
        locations=("node-a/rank-15/process",),
    )
    with pytest.raises(ValueError, match="location"):
        validate_scenario(
            dataclasses.replace(scenario, root_cause=unsupported), make_spec()
        )


def test_gold_rank_node_mapping_cannot_contradict_location():
    scenario = identifiable_scenario()
    topology_path = "/data/evidence/fault.hccl.ei0006.001/topology/topology-a.json"
    topology_path_b = "/data/evidence/fault.hccl.ei0006.001/topology/topology-b.json"
    evidence_files = dict(scenario.evidence_files)
    evidence_files[topology_path] = _topology_json(
        {"server_id": "node-a", "device": [{"rank_id": "3"}]}
    )
    evidence_files[topology_path_b] = _topology_json(
        {"server_id": "node-b", "device": [{"rank_id": "3"}]}
    )
    evidence_catalog = scenario.evidence_catalog + (
        {
            "id": "ev.topology.a",
            "path": topology_path,
            "kind": "deployment_topology",
            "description": "authoritative topology A",
        },
        {
            "id": "ev.topology.b",
            "path": topology_path_b,
            "kind": "deployment_topology",
            "description": "authoritative topology B",
        },
    )
    with pytest.raises(ValueError, match="mapping"):
        validate_scenario(
            dataclasses.replace(
                scenario,
                evidence_files=evidence_files,
                evidence_catalog=evidence_catalog,
            ),
            make_spec(),
        )


def test_gold_target_rank_must_match_location_identity():
    scenario = identifiable_scenario()
    contradictory = dataclasses.replace(
        scenario.root_cause,
        targets=("rank-0",),
    )

    with pytest.raises(ValueError, match="targets conflict with gold locations"):
        validate_scenario(
            dataclasses.replace(scenario, root_cause=contradictory),
            make_spec(),
        )


def test_deployment_topology_combines_rank_and_node_from_separate_observations():
    scenario = identifiable_scenario()
    retained = []
    for clue in scenario.removal.retained_clues:
        if clue.id == "ev.rank3.handshake_absence":
            retained.append(
                dataclasses.replace(
                    clue,
                    target="rank-3",
                    expected="handshake absent",
                )
            )
        elif clue.id == "ev.rank0.plog.timeout_burst":
            retained.append(
                dataclasses.replace(
                    clue,
                    target="node-b",
                    expected="connect timeout",
                )
            )
        else:
            retained.append(clue)
    removal = dataclasses.replace(
        scenario.removal,
        retained_clues=tuple(retained),
    )
    evidence_files = {
        path: "connect timeout\n"
        if path.endswith("rank-0.plog")
        else content
        for path, content in scenario.evidence_files.items()
    }
    topology_path = "/data/evidence/fault.hccl.ei0006.001/topology/deployment.json"
    evidence_files[topology_path] = _topology_json(
        {"server_id": "node-b", "device": [{"rank_id": "3"}]}
    )
    evidence_catalog = scenario.evidence_catalog + (
        {
            "id": "ev.topology.separate",
            "path": topology_path,
            "kind": "deployment_topology",
            "description": "authoritative deployment topology",
        },
    )

    validate_scenario(
        dataclasses.replace(
            scenario,
            evidence_files=evidence_files,
            evidence_catalog=evidence_catalog,
            removal=removal,
        ),
        make_spec(),
    )


def test_gold_location_requires_each_rank_and_node_token_in_cited_evidence():
    scenario = identifiable_scenario()
    evidence_catalog = tuple(
        entry
        for entry in scenario.evidence_catalog
        if entry.get("kind") != "deployment_topology"
    )
    retained_paths = {
        entry["path"]
        for entry in evidence_catalog
        if entry.get("path")
    }
    evidence_files = {
        path: content.replace("rank-3 node=node-b\n", "")
        for path, content in scenario.evidence_files.items()
        if path in retained_paths
    }

    with pytest.raises(ValueError, match="without cited evidence"):
        validate_scenario(
            dataclasses.replace(
                scenario,
                evidence_files=evidence_files,
                evidence_catalog=evidence_catalog,
            ),
            make_spec(),
        )


def test_gold_location_accepts_authoritative_deployment_topology():
    scenario = identifiable_scenario()
    ranktable_path = next(
        path for path in scenario.evidence_files if path.endswith("ranktable.json")
    )
    topology_path = "/data/evidence/fault.hccl.ei0006.001/topology/deployment.json"
    evidence_files = {
        path: (
            '{"faulty_ranktable":true,"server_list":['
            '{"server_id":"node-a","device":[{"rank_id":"3"}]},'
            '{"server_id":"node-b","device":[{"rank_id":"3"}]}]}\n'
            if path == ranktable_path
            else content.replace("rank-3 node=node-b\n", "")
        )
        for path, content in scenario.evidence_files.items()
    }
    evidence_files[topology_path] = _topology_json(
        {"server_id": "node-b", "device": [{"rank_id": "3"}]}
    )
    evidence_catalog = scenario.evidence_catalog + (
        {
            "id": "ev.topology.authoritative",
            "path": topology_path,
            "kind": "deployment_topology",
            "description": "authoritative deployment topology",
        },
    )

    validate_scenario(
        dataclasses.replace(
            scenario,
            evidence_files=evidence_files,
            evidence_catalog=evidence_catalog,
        ),
        make_spec(),
    )


def test_deployment_topology_requires_auditable_provenance():
    scenario = identifiable_scenario()
    topology_entry = next(
        entry
        for entry in scenario.evidence_catalog
        if entry.get("kind") == "deployment_topology"
    )
    evidence_files = dict(scenario.evidence_files)
    evidence_files[topology_entry["path"]] = (
        '{"server_list":[{"server_id":"node-b","device":[{"rank_id":"3"}]}]}\n'
    )

    with pytest.raises(ValueError, match="schema_version"):
        validate_scenario(
            dataclasses.replace(scenario, evidence_files=evidence_files),
            make_spec(),
        )


def test_deployment_topology_provenance_requires_kind_and_revision():
    scenario = identifiable_scenario()
    topology_entry = next(
        entry
        for entry in scenario.evidence_catalog
        if entry.get("kind") == "deployment_topology"
    )
    evidence_files = dict(scenario.evidence_files)
    evidence_files[topology_entry["path"]] = (
        '{"schema_version":"deployment-topology/v1",'
        '"source":{"kind":"authored_deployment_snapshot"},'
        '"server_list":[{"server_id":"node-b","device":[{"rank_id":"3"}]}]}\n'
    )

    with pytest.raises(ValueError, match="source.revision"):
        validate_scenario(
            dataclasses.replace(scenario, evidence_files=evidence_files),
            make_spec(),
        )


def test_all_catalog_topology_evidence_has_auditable_provenance():
    scenarios = load_recipe("full").catalog_factory()
    topology_count = 0
    topology_scenario_ids = set()
    for scenario in scenarios:
        for entry in scenario.evidence_catalog:
            if entry.get("kind") != "deployment_topology":
                continue
            topology_count += 1
            topology_scenario_ids.add(scenario.scenario_id)
            document = json.loads(scenario.evidence_files[entry["path"]])
            assert document["schema_version"] == "deployment-topology/v1"
            assert document["source"]["kind"] == "authored_deployment_snapshot"
            assert document["source"]["revision"] == "faultsrc-scenario-data-v1"
    assert topology_count == 190
    assert "fault.mindcluster.opctl.005" in topology_scenario_ids


def test_control_plane_scenario_keeps_topology_catalog_without_accepting_it():
    recipe = load_recipe("full")
    scenario = next(
        scenario
        for scenario in recipe.catalog_factory()
        if scenario.scenario_id == "fault.mindcluster.opctl.005"
    )
    topology_ids = {
        entry["id"]
        for entry in scenario.evidence_catalog
        if entry.get("kind") == "deployment_topology"
    }

    assert topology_ids
    assert topology_ids.isdisjoint(scenario.gold_submission()["evidence_refs"])
    validate_scenario(scenario, recipe.spec_factory())


def test_structured_ranktable_is_not_authoritative_topology():
    scenario = identifiable_scenario()
    ranktable_path = next(
        path for path in scenario.evidence_files if path.endswith("ranktable.json")
    )
    evidence_catalog = tuple(
        entry
        for entry in scenario.evidence_catalog
        if entry.get("kind") != "deployment_topology"
    )
    retained_paths = {
        entry["path"]
        for entry in evidence_catalog
        if entry.get("path")
    }
    evidence_files = {
        path: (
            '{"server_list":[{"server_id":"node-b","device":[{"rank_id":"3"}]}]}\n'
            if path == ranktable_path
            else content.replace("rank-3 node=node-b\n", "")
        )
        for path, content in scenario.evidence_files.items()
        if path in retained_paths
    }

    with pytest.raises(ValueError, match="without cited evidence"):
        validate_scenario(
            dataclasses.replace(
                scenario,
                evidence_files=evidence_files,
                evidence_catalog=evidence_catalog,
            ),
            make_spec(),
        )


def test_spblock_control_failure_targets_job_operator_control_plane():
    recipe = load_recipe("full")
    scenario = next(
        scenario
        for scenario in recipe.catalog_factory()
        if scenario.scenario_id == "fault.mindcluster.opctl.005"
    )

    assert scenario.root_cause.types == ("ranktable_spblock_invalid_zero",)
    assert scenario.root_cause.targets == ("ascendjob/train-job",)
    assert scenario.root_cause.locations == (
        "cluster/control-plane/ascend-operator",
    )
    validate_scenario(scenario, recipe.spec_factory())


def test_source_directory_location_is_supported_by_sealed_root_anchor():
    recipe = load_recipe("full")
    scenario = next(
        scenario
        for scenario in recipe.catalog_factory()
        if scenario.scenario_id == "fault.opaq.m01.001"
    )

    assert scenario.root_cause.locations == (
        "cann/ops-nn/matmul/mat_mul_v3/op_host/op_api",
    )
    validate_scenario(scenario, recipe.spec_factory())


def test_source_directory_location_must_match_sealed_root_anchor():
    recipe = load_recipe("full")
    scenario = next(
        scenario
        for scenario in recipe.catalog_factory()
        if scenario.scenario_id == "fault.opaq.m01.001"
    )
    root = scenario.chain.steps[0]
    wrong_root = dataclasses.replace(
        root,
        evidence=dataclasses.replace(
            root.evidence,
            file="unrelated/op_host/op_api/aclnn_matmul.cpp",
        ),
    )
    scenario = dataclasses.replace(
        scenario,
        chain=dataclasses.replace(
            scenario.chain,
            steps=(wrong_root, *scenario.chain.steps[1:]),
        ),
    )

    with pytest.raises(ValueError, match="does not match sealed root anchor"):
        validate_scenario(scenario, recipe.spec_factory())


def test_rt1014_mapping_cap_is_not_a_host_allocation_limit():
    recipe = load_recipe("full")

    scenario = next(
        scenario
        for scenario in recipe.catalog_factory()
        if scenario.scenario_id == "fault.cann.rt1014.003"
    )
    assert scenario.root_cause.types == ("vm_max_map_count_misconfig",)
    validate_scenario(scenario, recipe.spec_factory())
