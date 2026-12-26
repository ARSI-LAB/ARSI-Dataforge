"""faultsrc -> envsynth wiring: profile, adapter, terminal rubric transport."""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.envsynth import gates, gym_contract, package
from data_designer.pipelines.envsynth.domain_adapters import (
    FaultsrcDomainAdapter,
    resolve_domain_adapter,
)
from data_designer.pipelines.envsynth.domains import faultsrc_profile
from data_designer.pipelines.faultsrc.package import CATALOG_PATH, rubric_config
from data_designer.pipelines.faultsrc.scenarios.ascend import make_s1b3_spec
from data_designer.pipelines.faultsrc.source_pins import canonical_repo
from data_designer.pipelines.faultsrc.scenarios.fault_recovery import (
    fault_recovery_scenarios,
)

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
)


_NEUTRAL_DESCRIPTIONS = {
    "config": "Configuration evidence.",
    "deployment_topology": "Authoritative rank-to-host deployment topology.",
    "error_report": "Error report evidence.",
    "log_record": "Log record evidence.",
    "process_record": "Process inventory evidence.",
    "state_record": "State record evidence.",
    "timing_signal": "Timing signal evidence.",
}


def _inputs():
    scenarios = [identifiable_scenario(), ambiguous_scenario()]
    return scenarios, make_spec(), faultsrc_profile.build_inputs(
        scenarios, make_spec()
    )


def _catalog_replay(domain):
    entries = [
        entry
        for entry in domain["terminal"]["replay"]["entries"]
        if entry["cmd"] == f"cat {CATALOG_PATH}"
    ]
    assert len(entries) == 1
    return entries[0]


def test_domain_shape_and_workspace():
    scenarios, spec, (domain, draft) = _inputs()
    assert domain["family"] == faultsrc_profile.FAMILY == "ascend-faultsrc"
    assert domain["schemaVersion"] == faultsrc_profile.DOMAIN_SCHEMA_VERSION
    terminal = domain["terminal"]
    assert terminal["verifier_kind"] == "answer_rubric"
    assert terminal["dynamics"] == "hybrid"
    assert terminal["real_exec_allowlist"] == list(spec.real_exec_allowlist)
    assert terminal["danger_patterns"] == list(spec.danger_patterns)
    assert terminal["write_action"] == "write_file"
    workspace = terminal["workspace"]
    for scenario in scenarios:
        for path, content in scenario.evidence_files.items():
            assert workspace[path] == content
    catalog = json.loads(workspace[CATALOG_PATH])
    assert [item["id"] for item in catalog["capabilities"]] == [
        "evidence.list",
        "evidence.read",
        "evidence.search",
        "fd.check",
        "fd.diagnose",
        "diagnosis.submit",
    ]
    assert "tools" not in catalog
    assert set(catalog["evidence"]) == {s.scenario_id for s in scenarios}
    assert len(draft["tasks"]) == len(draft["anchors"]) == 2


def test_public_catalog_has_uniform_domain_legend():
    _ = _inputs()
    scenarios, spec, (domain, _draft) = _
    catalog = json.loads(domain["terminal"]["workspace"][CATALOG_PATH])
    assert catalog["domains"] == spec.domain_labels
    assert set(catalog["domains"]) == set(spec.domains)


def test_public_catalog_capabilities_are_surface_neutral():
    _ = _inputs()
    _scenarios, _spec, (domain, _draft) = _
    catalog = json.loads(domain["terminal"]["workspace"][CATALOG_PATH])
    assert {item["id"] for item in catalog["capabilities"]} == {
        "evidence.list",
        "evidence.read",
        "evidence.search",
        "fd.check",
        "fd.diagnose",
        "diagnosis.submit",
    }
    text = json.dumps(catalog)
    for forbidden in ("execution", "write_file", "cat ", "/data/tools", "submit_diagnosis"):
        assert forbidden not in text


def test_public_readme_is_surface_neutral():
    _ = _inputs()
    _scenarios, _spec, (domain, _draft) = _
    readme = domain["terminal"]["workspace"]["/README.md"]
    assert "task input directory" in readme
    for forbidden in ("/data", "/out", "write_file", "bash", "diagnosis.json"):
        assert forbidden not in readme


def test_shipped_catalog_has_no_execution_recipes():
    _, _, (domain, draft) = _inputs()
    bundle = package.build_env_package(
        domain,
        draft,
        ref_id="faultsrc-redaction-test",
        version=1,
        profile="terminal",
        seed=42,
        mode="template",
    )
    rows = [
        json.loads(line)
        for line in bundle.files["fs/snapshot.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    catalog_text = next(row["content"] for row in rows if row["path"] == CATALOG_PATH)
    catalog = json.loads(catalog_text)
    assert "tools" not in catalog
    assert "execution" not in catalog_text
    assert all(item.get("id") for item in catalog["capabilities"])

    for path in ("fs/snapshot.jsonl", "replay/replay.jsonl", "audit/replay/trie.json"):
        text = bundle.files[path].decode("utf-8")
        assert "<redacted-path>" not in text, path


def test_public_projection_exposes_symptom_but_not_scenario_replay_answers():
    scenarios, _, (domain, draft) = _inputs()
    workspace = domain["terminal"]["workspace"]
    public_metadata = workspace["/README.md"] + "\n".join(
        chunk["text"] for chunk in domain["chunks"]
    )
    replay_commands = {
        entry['cmd']
        for entry in domain['terminal']['replay']['entries']
    }

    for scenario in scenarios:
        assert scenario.symptom["summary"] not in public_metadata
        for view in scenario.replay_views:
            assert str(view["cmd"]) not in replay_commands

    instructions = {task["task_id"]: task["instruction"] for task in draft["tasks"]}
    for scenario in scenarios:
        instruction = instructions[scenario.scenario_id]
        assert f"Symptom: {scenario.symptom['summary']}" in instruction
        assert f"Fault family: {scenario.family}" in instruction

    assert all(command.startswith("cat /") for command in replay_commands)


def test_grounding_projects_source_anchor_metadata_per_task():
    _ = _inputs()
    scenarios, spec, (domain, _draft) = _
    pin_commits = {canonical_repo(pin.repo): pin.commit for pin in spec.pins}
    chunks = domain["chunks"]
    for scenario in scenarios:
        source_steps = [
            step
            for step in scenario.chain.steps
            if step.evidence.kind == "source_anchor"
        ]
        assert source_steps, scenario.scenario_id
        source_chunks = [
            chunk
            for chunk in chunks
            if chunk.get("role") == "source_anchor"
            and chunk.get("source", {}).get("scenario_id") == scenario.scenario_id
        ]
        assert len(source_chunks) == len(source_steps), scenario.scenario_id
        for chunk in source_chunks:
            source = chunk["source"]
            assert source["repo"] in pin_commits
            assert source["commit"] == pin_commits[source["repo"]]
            assert source["file"]
            assert source.get("line") is not None or source.get("function")
            assert source["file"] in chunk["text"]
            assert source["commit"] in chunk["text"]
            assert "Inspect the evidence catalog" not in chunk["text"]
    seed_ids = {
        chunk["source"]["scenario_id"]
        for chunk in chunks
        if chunk.get("role") == "seed"
    }
    assert seed_ids == {scenario.scenario_id for scenario in scenarios}


def test_package_grounding_chunks_carry_source_anchor_metadata():
    scenarios, spec, (domain, draft) = _inputs()
    bundle = package.build_env_package(
        domain,
        draft,
        ref_id="faultsrc-grounding-test",
        version=1,
        profile="terminal",
        seed=42,
        mode="template",
    )
    pin_commits = {canonical_repo(pin.repo): pin.commit for pin in spec.pins}
    rows = [
        json.loads(line)
        for line in bundle.files["audit/grounding/chunks.jsonl"]
        .decode("utf-8")
        .splitlines()
        if line.strip()
    ]
    for scenario in scenarios:
        source_chunks = [
            row
            for row in rows
            if row.get("role") == "source_anchor"
            and row.get("source", {}).get("scenario_id") == scenario.scenario_id
        ]
        assert source_chunks, scenario.scenario_id
        for row in source_chunks:
            source = row["source"]
            assert source["repo"] in pin_commits
            assert source["commit"] == pin_commits[source["repo"]]
            assert source["file"]
            assert source.get("line") is not None or source.get("function")


def test_public_catalog_seals_authored_descriptions_and_extra_fields():
    scenarios = [identifiable_scenario(), ambiguous_scenario()]
    internal_descriptions = []
    sealed_scenarios = []
    for scenario in scenarios:
        catalog = []
        for entry in scenario.evidence_catalog:
            internal = f"SEALED ROOT CAUSE ANSWER for {entry['id']}"
            internal_descriptions.append(internal)
            catalog.append(
                {
                    **entry,
                    "description": internal,
                    "internal_rationale": internal,
                }
            )
        sealed_scenarios.append(
            dataclasses.replace(scenario, evidence_catalog=tuple(catalog))
        )

    domain = faultsrc_profile.build_domain(sealed_scenarios, make_spec())
    catalog_text = domain["terminal"]["workspace"][CATALOG_PATH]
    catalog = json.loads(catalog_text)
    replay = _catalog_replay(domain)

    assert replay["stdout"] == catalog_text
    for scenario in sealed_scenarios:
        public_entries = catalog["evidence"][scenario.scenario_id]
        assert len(public_entries) == len(scenario.evidence_catalog)
        for internal, public in zip(scenario.evidence_catalog, public_entries):
            assert set(public) == {"id", "path", "kind", "description"}
            assert public["id"] == internal["id"]
            assert public["path"] == internal["path"]
            assert public["kind"] == internal["kind"]
            if internal["kind"] == "absence_signal":
                assert public["description"] == (
                    f"Expected absence for catalog entry {internal['id']}."
                )
            else:
                assert public["description"] == _NEUTRAL_DESCRIPTIONS[internal["kind"]]
    for internal in internal_descriptions:
        assert internal not in catalog_text
        assert internal not in replay["stdout"]


def test_real_s1_b3_catalog_uses_neutral_public_projection():
    scenarios = fault_recovery_scenarios()
    domain = faultsrc_profile.build_domain(scenarios, make_s1b3_spec())
    catalog_text = domain["terminal"]["workspace"][CATALOG_PATH]
    catalog = json.loads(catalog_text)
    replay_text = "\n".join(
        f"{entry['cmd']}\n{entry['stdout']}"
        for entry in domain["terminal"]["replay"]["entries"]
    )

    for scenario in scenarios:
        for internal, public in zip(
            scenario.evidence_catalog, catalog["evidence"][scenario.scenario_id]
        ):
            if internal["kind"] == "absence_signal":
                assert public["description"] == (
                    f"Expected absence for catalog entry {internal['id']}."
                )
            else:
                assert public["description"] == _NEUTRAL_DESCRIPTIONS[internal["kind"]]
            assert internal["description"] not in catalog_text
            assert internal["description"] not in replay_text


@pytest.mark.parametrize("kind", ["root_cause_answer", None])
def test_public_catalog_rejects_unknown_or_missing_kind(kind):
    scenario = identifiable_scenario()
    entry = dict(scenario.evidence_catalog[0])
    if kind is None:
        del entry["kind"]
    else:
        entry["kind"] = kind
    scenario = dataclasses.replace(
        scenario,
        evidence_catalog=(entry, *scenario.evidence_catalog[1:]),
    )

    with pytest.raises(ValueError, match="evidence catalog kind"):
        faultsrc_profile.build_domain([scenario], make_spec())


def test_absence_signal_stays_visible_without_root_cause_description():
    scenario = identifiable_scenario()
    domain = faultsrc_profile.build_domain([scenario], make_spec())
    catalog_text = domain["terminal"]["workspace"][CATALOG_PATH]
    catalog = json.loads(catalog_text)
    absence = next(
        entry
        for entry in catalog["evidence"][scenario.scenario_id]
        if entry["kind"] == "absence_signal"
    )
    internal = next(
        entry
        for entry in scenario.evidence_catalog
        if entry["kind"] == "absence_signal"
    )

    assert absence["path"] == ""
    assert absence["description"] == (
        f"Expected absence for catalog entry {internal['id']}."
    )
    assert "rank-3" not in absence["description"]
    assert internal["description"] not in catalog_text


def test_public_absence_descriptions_are_unique_without_authored_text():
    entries = [
        {
            "id": "ev.absence.cannot_filter",
            "path": "",
            "kind": "absence_signal",
            "description": "SEALED cannot-filter rationale",
        },
        {
            "id": "ev.absence.dp_queuing",
            "path": "",
            "kind": "absence_signal",
            "description": "SEALED dp-queuing rationale",
        },
    ]

    public = [faultsrc_profile._public_evidence_entry(entry) for entry in entries]
    signatures = {
        (entry['path'], entry['kind'], entry['description'])
        for entry in public
    }

    assert len(signatures) == len(entries)
    assert public[0]["description"] == (
        "Expected absence for catalog entry ev.absence.cannot_filter."
    )
    assert public[1]["description"] == (
        "Expected absence for catalog entry ev.absence.dp_queuing."
    )
    assert all("SEALED" not in entry["description"] for entry in public)


def test_adapter_resolution_and_metadata_transport():
    _, _, (domain, draft) = _inputs()
    adapter = resolve_domain_adapter(domain, draft)
    assert isinstance(adapter, FaultsrcDomainAdapter)
    model = adapter.extract(domain, draft)
    by_id = {task.task_id: task for task in model.tasks}
    assert by_id["fault.hccl.ei0006.001"].metadata["rubric"] == rubric_config(
        identifiable_scenario()
    )
    assert by_id["fault.hccl.ei0002.001"].metadata["ambiguous"] is True


def test_gym_rows_carry_frozen_scoring_payload():
    _, _, (domain, draft) = _inputs()
    bundle = package.build_env_package(
        domain,
        draft,
        ref_id="faultsrc-wiring-test",
        version=1,
        profile="terminal",
        seed=42,
        mode="template",
    )
    report = gates.run_gates(bundle, quality_threshold=0.5)
    assert report["passed"], report["failedChecks"]
    gym_contract.validate_tasks(bundle.gym_tasks)
    rows = {row["task_id"]: row for row in bundle.gym_tasks}
    assert set(rows) == {"fault.hccl.ei0006.001", "fault.hccl.ei0002.001"}
    for scenario in (identifiable_scenario(), ambiguous_scenario()):
        row = rows[scenario.scenario_id]
        assert set(row) == set(gym_contract.TASK_FIELDS)
        spec = row["success_check"]["verifier_spec"]
        assert spec["kind"] == "answer_rubric"
        payload = spec["payload"]
        config = rubric_config(scenario)
        gold = scenario.gold_submission()
        assert payload["pass_score"] == config["pass_score"]
        assert payload["required"] == {
            name: gold[name] for name in config["required_fields"]
        }
        assert payload["fields"] == config["fields"]
        assert "reference" not in json.dumps(payload)
        for key in ("abstain", "gate"):
            if key in config:
                assert payload[key] == config[key]
            else:
                assert key not in payload
