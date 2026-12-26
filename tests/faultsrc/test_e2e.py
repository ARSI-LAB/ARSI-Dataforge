"""End-to-end: scenarios -> faultsrc.api -> frozen Gym terminal package.

Verifies the full S0 code path: anchor gate (gold pass / negative fail),
Gym contract acceptance of abstain/gate payloads, §5.7 scoring placement,
no sealed-oracle leakage into tasks.jsonl, and workspace/tool/danger config.
"""

from __future__ import annotations

import json
import hashlib

from data_designer.pipelines.envsynth import gym_contract
from data_designer.pipelines.faultsrc import api
from data_designer.pipelines.faultsrc.package import (
    CATALOG_PATH,
    OUTPUT_PATH,
    rubric_config,
)

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
    scenario_variant,
)


def _frozen():
    scenarios = [identifiable_scenario(), ambiguous_scenario()]
    return scenarios, api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-e2e-test",
        surface="terminal",
    )


def test_gates_pass_and_package_is_finalized():
    _, frozen = _frozen()
    assert frozen.gate_report["passed"], frozen.gate_report["failedChecks"]
    assert frozen.zip_bytes and frozen.asset_sha256
    for path in ("env_spec.json", "fs/snapshot.jsonl", "replay/replay.jsonl", "tasks.jsonl"):
        assert path in frozen.files


def test_surface_neutral_bundle_projects_public_surface():
    scenarios = [identifiable_scenario(), ambiguous_scenario()]
    strategies = {
        scenario.family: "write /out/diagnosis.json after reading /data/evidence/x"
        for scenario in scenarios
    }
    bundle = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-surface-neutral-test",
        strategies=strategies,
        surface_neutral=True,
    )
    for path in (
        "env_spec.json",
        "replay/replay.jsonl",
        "audit/replay/trie.json",
        "audit/gym_projection.json",
    ):
        assert path not in bundle.files
    task = json.loads(bundle.files["tasks.jsonl"].decode("utf-8").splitlines()[0])
    assert "path" not in task["success_check"]["verifier_spec"]["payload"]
    assert "audit/tasks.jsonl" not in bundle.files
    # The whole neutral core must stay surface-neutral: no absolute workspace
    # paths, tool names or output-file recipes in any shipped file.
    for name, content in bundle.files.items():
        text = content.decode("utf-8")
        for forbidden in ("write_file", "bash", "/data/", "/out/", "diagnosis.json"):
            assert forbidden not in text, (name, forbidden)


def test_public_goal_uses_family_scoped_root_vocabulary():
    build = scenario_variant(
        101,
        family="build-handshake",
        root_type="peer_process_exit",
    )
    ranktable = scenario_variant(
        102,
        code="EI0004",
        family="ranktable-config",
        root_type="duplicate_device_id",
    )
    bundle = api.build_package(
        [build, ranktable],
        make_spec(),
        ref_id="faultsrc-family-vocab-test",
    )
    goals = {
        row["task_id"]: row["goal"]
        for row in (
            json.loads(line)
            for line in bundle.files["tasks.jsonl"].decode("utf-8").splitlines()
            if line
        )
    }

    assert build.symptom["summary"] in goals[build.scenario_id]
    assert "EI0006" in goals[build.scenario_id]
    assert "duplicate_device_id" not in goals[build.scenario_id]
    assert "duplicate_device_id" in goals[ranktable.scenario_id]


def test_tasks_jsonl_contract_and_no_oracle_leak():
    scenarios, frozen = _frozen()
    text = frozen.files["tasks.jsonl"].decode("utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    gym_contract.validate_tasks(rows)
    assert "gold_solution" not in text
    assert "negative_solution" not in text
    for scenario in scenarios:
        assert scenario.causal_summary not in text
    by_id = {row["task_id"]: row for row in rows}
    for scenario in scenarios:
        row = by_id[scenario.scenario_id]
        assert (
            "Return the complete faultsrc-diagnosis-v1 JSON object as the "
            "final response."
            in row["goal"]
        )
        assert "result channel" not in row["goal"]
        assert "brief final response" not in row["goal"]
        assert "write_file" not in row["goal"]
        assert row["max_steps"] == 32
        payload = row["success_check"]["verifier_spec"]["payload"]
        config = rubric_config(scenario)
        assert row["success_check"]["verifier_spec"]["kind"] == "answer_rubric"
        assert "path" not in payload
        assert payload["pass_score"] == config["pass_score"]
        assert payload["fields"] == config["fields"]
        assert "reference" not in json.dumps(payload)
        for key in ("abstain", "gate"):
            assert (key in payload) == (key in config)


def test_host_only_oracle_sidecar_is_complete_and_pinned():
    scenarios, frozen = _frozen()
    sidecars = getattr(frozen, "sidecars", {})
    assert "oracle.jsonl" in sidecars
    assert "oracle.pin.json" in sidecars
    assert set(sidecars).isdisjoint(frozen.files)

    rows = [
        json.loads(line)
        for line in sidecars["oracle.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == len(scenarios)
    by_id = {row["task_id"]: row for row in rows}
    for scenario in scenarios:
        expected_fields = (
            ("status", "competing_causes", "requested_observations", "evidence_refs")
            if scenario.ambiguous
            else (
                "status",
                "root_cause_types",
                "root_cause_targets",
                "domains",
                "locations",
                "evidence_refs",
            )
        )
        gold = scenario.gold_submission()
        assert by_id[scenario.scenario_id] == {
            "task_id": scenario.scenario_id,
            "reference": {name: gold[name] for name in expected_fields},
        }

    pin = json.loads(sidecars["oracle.pin.json"])
    assert pin == {
        "tasks_sha256": hashlib.sha256(frozen.files["tasks.jsonl"]).hexdigest(),
        "oracle_sha256": hashlib.sha256(
            sidecars["oracle.jsonl"]
        ).hexdigest(),
    }


def test_workspace_catalog_and_danger_config_present():
    scenarios, frozen = _frozen()
    snapshot = {
        row["path"]: row["content"]
        for row in (
            json.loads(line)
            for line in frozen.files["fs/snapshot.jsonl"].decode("utf-8").splitlines()
            if line.strip()
        )
    }
    assert CATALOG_PATH in snapshot
    catalog = json.loads(snapshot[CATALOG_PATH])
    assert catalog["capabilities"]
    assert "tools" not in catalog
    for scenario in scenarios:
        for path, content in scenario.evidence_files.items():
            assert snapshot[path] == content
    env_spec = json.loads(frozen.files["env_spec.json"].decode("utf-8"))
    assert env_spec["danger_patterns"]
    assert env_spec["dynamics"] == "hybrid"
    assert env_spec["real_exec_allowlist"] == ["cat", "ls", "head", "tail", "grep", "wc"]
    assert env_spec["write_root"] == "/out"
    assert {action["name"] for action in env_spec["actions"]} == {"bash", "write_file"}
