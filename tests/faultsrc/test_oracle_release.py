"""Faultsrc host-only oracle release artifact contract."""

from __future__ import annotations

import hashlib
import json

from data_designer.pipelines.faultsrc import release
from tests.faultsrc.fixtures import ambiguous_scenario, identifiable_scenario, make_spec


def test_release_writes_oracle_and_pin_beside_package(tmp_path):
    scenarios = [identifiable_scenario(), ambiguous_scenario()]
    target = tmp_path / "release"
    release.write_release(
        str(target),
        scenarios,
        make_spec(),
        ref_id="faultsrc-oracle-release-test",
    )

    oracle_path = target / "oracle.jsonl"
    pin_path = target / "oracle.pin.json"
    assert oracle_path.is_file()
    assert pin_path.is_file()
    assert not (target / "package" / "oracle.jsonl").exists()
    assert not (target / "package" / "oracle.pin.json").exists()

    rows = [
        json.loads(line)
        for line in oracle_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["task_id"] for row in rows] == [
        scenario.scenario_id for scenario in scenarios
    ]
    public_rows = [
        json.loads(line)
        for line in (target / "package" / "tasks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    public_by_id = {row["task_id"]: row for row in public_rows}
    oracle_by_id = {row["task_id"]: row for row in rows}
    for scenario in scenarios:
        gold = scenario.gold_submission()
        public_fields = public_by_id[scenario.scenario_id]["success_check"][
            "verifier_spec"
        ]["payload"]["fields"]
        assert oracle_by_id[scenario.scenario_id] == {
            "task_id": scenario.scenario_id,
            "reference": {name: gold[name] for name in public_fields},
        }
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    tasks = (target / "package" / "tasks.jsonl").read_bytes()
    assert pin == {
        "tasks_sha256": hashlib.sha256(tasks).hexdigest(),
        "oracle_sha256": hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
    }
