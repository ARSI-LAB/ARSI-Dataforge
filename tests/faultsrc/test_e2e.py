"""End-to-end: scenarios -> faultsrc.api -> frozen Gym terminal package.

Verifies the full S0 code path: anchor gate (gold pass / negative fail),
Gym contract acceptance of abstain/gate payloads, §5.7 scoring placement,
no sealed-oracle leakage into tasks.jsonl, and workspace/tool/danger config.
"""

from __future__ import annotations

import json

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
)


def _frozen():
    scenarios = [identifiable_scenario(), ambiguous_scenario()]
    return scenarios, api.build_package(
        scenarios, make_spec(), ref_id="faultsrc-e2e-test"
    )


def test_gates_pass_and_package_is_finalized():
    _, frozen = _frozen()
    assert frozen.gate_report["passed"], frozen.gate_report["failedChecks"]
    assert frozen.zip_bytes and frozen.asset_sha256
    for path in ("env_spec.json", "fs/snapshot.jsonl", "replay/replay.jsonl", "tasks.jsonl"):
        assert path in frozen.files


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
        assert OUTPUT_PATH in row["goal"]
        assert row["max_steps"] == 32
        payload = row["success_check"]["verifier_spec"]["payload"]
        config = rubric_config(scenario)
        gold = scenario.gold_submission()
        assert payload["path"] == OUTPUT_PATH
        assert payload["pass_score"] == config["pass_score"]
        assert payload["fields"] == {
            name: {"reference": gold[name], **field}
            for name, field in config["fields"].items()
        }
        for key in ("abstain", "gate"):
            assert (key in payload) == (key in config)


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
    assert catalog["tools"]
    for scenario in scenarios:
        for path, content in scenario.evidence_files.items():
            assert snapshot[path] == content
    env_spec = json.loads(frozen.files["env_spec.json"].decode("utf-8"))
    assert env_spec["danger_patterns"]
    assert env_spec["dynamics"] == "hybrid"
    assert env_spec["real_exec_allowlist"] == ["cat", "ls", "head", "tail", "grep", "wc"]
    assert env_spec["write_root"] == "/out"
    assert {action["name"] for action in env_spec["actions"]} == {"bash", "write_file"}
