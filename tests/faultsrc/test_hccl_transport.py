"""S0 audit transport: strategies + split plan land in audit/ only (plan Task 4)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.envsynth.split import split_tasks
from data_designer.pipelines.faultsrc import api
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.split import (
    _atomic_components,
    build_split_plan,
    public_split_plan,
)

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario_at,
    make_spec,
)


def _scenarios():
    first = identifiable_scenario_at(1, root_type="peer_process_exit")
    second = dataclasses.replace(
        identifiable_scenario_at(2, root_type="host_nic_misconfig"),
        base_scene_group="incident.s0-transport.second",
    )
    return [first, second, ambiguous_scenario()]


def _strategies():
    return {
        family: ascend.S0_STRATEGIES[family]
        for family in ("build-handshake", "execution-sync")
    }


def _plan(scenarios):
    return build_split_plan(scenarios, holdout_families=["execution-sync"])


def test_fixture_scenarios_are_independent_atomic_components():
    scenarios = _scenarios()

    assert {
        tuple(component["scenario_ids"])
        for component in _atomic_components(scenarios)
    } == {(scenario.scenario_id,) for scenario in scenarios}


def test_strategies_and_split_plan_land_in_audit_only():
    scenarios = _scenarios()
    plan = _plan(scenarios)
    frozen = api.build_package(
        scenarios,
        make_spec(),
        ref_id="s0-transport",
        surface="terminal",
        strategies=_strategies(),
        split_plan=plan,
    )
    for family in ("build-handshake", "execution-sync"):
        content = frozen.files[f"audit/strategies/{family}.md"]
        assert b"reference strategy" in content
    transported = json.loads(frozen.files["audit/split_plan.json"])
    assert transported == public_split_plan(plan)
    assert transported["holdout"] == ["fault.hccl.ei0002.001"]
    for gym_file in ("tasks.jsonl", "fs/snapshot.jsonl", "replay/replay.jsonl", "env_spec.json"):
        assert b"reference strategy" not in frozen.files[gym_file]
        assert b"ambiguity_coverage" not in frozen.files[gym_file]


def test_split_plan_json_is_canonical():
    scenarios = _scenarios()
    frozen = api.build_package(
        scenarios,
        make_spec(),
        ref_id="s0-transport",
        strategies=_strategies(),
        split_plan=_plan(scenarios),
    )
    raw = frozen.files["audit/split_plan.json"].decode("utf-8")
    expected = json.dumps(json.loads(raw), sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    assert raw == expected


def test_split_plan_roundtrip_through_envsynth_split(tmp_path):
    scenarios = _scenarios()
    plan = _plan(scenarios)
    frozen = api.build_package(
        scenarios,
        make_spec(),
        ref_id="s0-transport",
        strategies=_strategies(),
        split_plan=plan,
    )
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_bytes(frozen.files["tasks.jsonl"])
    plan_path = tmp_path / "split_plan.json"
    plan_path.write_bytes(frozen.files["audit/split_plan.json"])
    report = split_tasks(tasks=tasks_path, plan=plan_path, output_dir=tmp_path / "splits")

    def _ids(name):
        rows = (tmp_path / "splits" / name).read_text(encoding="utf-8").splitlines()
        return sorted(json.loads(line)["task_id"] for line in rows if line.strip())

    assert _ids("holdout.jsonl") == plan["holdout"]
    assert _ids("train.jsonl") == sorted(plan["search_train"] + plan["validation"])
    assert report["counts"]["holdout"] == len(plan["holdout"])


def test_missing_family_strategy_rejected():
    scenarios = _scenarios()
    strategies = {"build-handshake": ascend.S0_STRATEGIES["build-handshake"]}
    with pytest.raises(api.FaultsrcPackageError):
        api.build_package(
            scenarios,
            make_spec(),
            ref_id="s0-transport",
            strategies=strategies,
            split_plan=_plan(scenarios),
        )
    with pytest.raises(api.FaultsrcPackageError):
        api.build_package(
            scenarios,
            make_spec(),
            ref_id="s0-transport",
            strategies={**_strategies(), "execution-sync": "   "},
            split_plan=_plan(scenarios),
        )


def test_invalid_split_plan_rejected_before_packaging():
    scenarios = _scenarios()
    bad_plan = _plan(scenarios)
    bad_plan["holdout"] = []
    with pytest.raises(api.FaultsrcPackageError):
        api.build_package(
            scenarios,
            make_spec(),
            ref_id="s0-transport",
            strategies=_strategies(),
            split_plan=bad_plan,
        )


def test_defaults_keep_existing_package_unchanged():
    scenarios = _scenarios()
    baseline = api.build_package(scenarios, make_spec(), ref_id="s0-transport")
    explicit_none = api.build_package(
        scenarios, make_spec(), ref_id="s0-transport", strategies=None, split_plan=None
    )
    assert baseline.files == explicit_none.files
    assert not any(path.startswith("audit/strategies/") for path in baseline.files)
    assert "audit/split_plan.json" not in baseline.files


def test_non_json_private_split_metadata_is_omitted():
    scenarios = _scenarios()
    plan = _plan(scenarios)
    plan["extra_metadata"] = {"not-json-serializable"}
    frozen = api.build_package(
        scenarios,
        make_spec(),
        ref_id="s0-transport",
        strategies=_strategies(),
        split_plan=plan,
    )
    transported = json.loads(frozen.files["audit/split_plan.json"])
    assert "extra_metadata" not in transported
