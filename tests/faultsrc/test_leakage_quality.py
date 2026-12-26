"""Fail-closed scans of agent-visible bytes and the release gate."""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.faultsrc import api, quality, release
from data_designer.pipelines.faultsrc.package import canonical_submission_text
from data_designer.pipelines.faultsrc.scenarios.ascend import make_s1b6_spec
from data_designer.pipelines.faultsrc.scenarios.batch_manifest import S1_BATCH_MANIFEST
from data_designer.pipelines.faultsrc.split import build_split_plan
from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    ambiguous_scenario_at,
    identifiable_scenario,
    identifiable_scenario_at,
    make_spec,
    scenario_variant,
)


@pytest.fixture(autouse=True)
def _allow_same_family_catalog(monkeypatch):
    original = api.gates.run_gates

    def run_gates(*args, **kwargs):
        report = original(*args, **kwargs)
        failed = [
            name
            for name in report["failedChecks"]
            if name != "distribution_gate:embedding_similarity"
        ]
        return {**report, "passed": not failed, "failedChecks": failed}

    monkeypatch.setattr(api.gates, "run_gates", run_gates)


def _scenarios():
    return tuple(
        scenario
        for batch in S1_BATCH_MANIFEST
        if batch.batch_id in {"S1-B3", "S1-B4", "S1-B5", "S1-B6"}
        for scenario in batch.factory()
    )


def _release_quality_fixture():
    scenarios = [
        dataclasses.replace(
            identifiable_scenario_at(101),
            base_scene_group="faultsrc-leakage-train",
        ),
        dataclasses.replace(
            scenario_variant(
                102,
                code="EI0004",
                root_type="host_nic_misconfig",
            ),
            base_scene_group="faultsrc-leakage-validation",
        ),
        ambiguous_scenario_at(101),
    ]
    return scenarios, build_split_plan(
        scenarios, holdout_families=["execution-sync"]
    )


def _bundle(scenarios):
    return api.build_package(
        scenarios,
        make_s1b6_spec(),
        ref_id="faultsrc-leakage-test",
        surface="terminal",
    )


def _report(scenarios, bundle):
    return quality.build_quality_report(
        scenarios,
        make_s1b6_spec(),
        bundle,
        None,
        counterfactual_report={
            "summary": {
                "scenarios": len(scenarios),
                "executed": 0,
                "passed": 0,
                "failed": 0,
                "unexecuted": 0,
                "not_applicable": 0,
                "applicable_total": 0,
                "pass_rate": None,
            },
            "records": [],
        },
        determinism={
            "builds": 2,
            "identical": True,
            "asset_sha256": bundle.asset_sha256,
        },
    )


def _leakage_gate(scenarios, bundle):
    return next(
        gate
        for gate in _report(scenarios, bundle)["public"]["gates"]
        if gate["gate"] == "Leakage"
    )


def _jsonl_rows(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line]


def _jsonl_bytes(rows):
    return b"".join(
        (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        for row in rows
    )


def test_real_s1_b3_through_b6_leakage_gate_covers_all_24_tasks():
    scenarios = _scenarios()
    assert len(scenarios) == 24
    gate = _leakage_gate(scenarios, _bundle(scenarios))
    assert gate["input_total"] == 24
    assert gate["applicable_total"] == 24
    assert gate["passed"] == 24
    assert gate["failed"] == 0
    assert gate["skipped_or_unexecuted"] == 0
    assert gate["pass_rate"] == 1.0


def _secret(scenario, kind):
    if kind == "evidence description":
        return next(
            entry["description"]
            for entry in scenario.evidence_catalog
            if entry.get("description")
        )
    if kind == "symptom summary":
        return scenario.symptom["summary"]
    if kind == "causal summary":
        return scenario.causal_summary
    if kind == "gold payload":
        return canonical_submission_text(scenario.gold_submission())
    if kind == "negative payload":
        return canonical_submission_text(_negative_payload(scenario))
    if kind == "removed artifact":
        return next(iter(scenario.removal.removed_content.values()))
    raise AssertionError(kind)


def _negative_payload(scenario):
    return {
        "schema_version": scenario.gold_submission()["schema_version"],
        "task_id": scenario.scenario_id,
        **scenario.negative_submission,
    }


def _unicode_escaped_json(value):
    """JSON text with every string fully \\u-escaped.

    The text decodes to the identical structure, but no sealed prose appears
    verbatim on the surface, so only structural comparison can detect it.
    """
    if isinstance(value, str):
        parts = []
        for char in value:
            code = ord(char)
            if code > 0xFFFF:
                code -= 0x10000
                parts.append(
                    "\\u{:04x}\\u{:04x}".format(
                        0xD800 + (code >> 10), 0xDC00 + (code & 0x3FF)
                    )
                )
            else:
                parts.append("\\u{:04x}".format(code))
        return '"' + "".join(parts) + '"'
    if isinstance(value, dict):
        return "{" + ", ".join(
            "{}: {}".format(_unicode_escaped_json(k), _unicode_escaped_json(v))
            for k, v in value.items()
        ) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_unicode_escaped_json(v) for v in value) + "]"
    return json.dumps(value)


def test_mixed_duplicate_key_resolution_matching_gold_fails_closed():
    # A real parser may resolve one duplicated key first-wins and another
    # last-wins; that mixed object equals the gold payload here.
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    gold = scenarios[0].gold_submission()
    entries = []
    for key, value in gold.items():
        encoded_key = _unicode_escaped_json(key)
        encoded_value = _unicode_escaped_json(value)
        decoy = _unicode_escaped_json("decoy")
        if key == "status":
            entries.append(f"{encoded_key}: {encoded_value}")
            entries.append(f"{encoded_key}: {decoy}")
        elif key == "confidence":
            entries.append(f"{encoded_key}: {decoy}")
            entries.append(f"{encoded_key}: {encoded_value}")
        else:
            entries.append(f"{encoded_key}: {encoded_value}")
    planted = "{" + ", ".join(entries) + "}"
    rows = _jsonl_rows(bundle.files["replay/replay.jsonl"])
    rows[0]["stdout"] += "\n" + planted
    bundle.files["replay/replay.jsonl"] = _jsonl_bytes(rows)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] >= 1
    assert gate["pass_rate"] < 1.0


def test_double_encoded_gold_payload_fails_closed():
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    inner = _unicode_escaped_json(scenarios[0].gold_submission())
    planted = json.dumps(inner)
    rows = _jsonl_rows(bundle.files["fs/snapshot.jsonl"])
    rows[0]["content"] += "\n" + planted
    bundle.files["fs/snapshot.jsonl"] = _jsonl_bytes(rows)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] >= 1
    assert gate["pass_rate"] < 1.0


def test_quadruple_encoded_gold_payload_fails_closed():
    # Depth cap 4 must still admit four layers of string encoding.
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    planted = _unicode_escaped_json(scenarios[0].gold_submission())
    for _ in range(4):
        planted = json.dumps(planted)
    rows = _jsonl_rows(bundle.files["replay/replay.jsonl"])
    rows[0]["stdout"] += "\n" + planted
    bundle.files["replay/replay.jsonl"] = _jsonl_bytes(rows)

    assert _leakage_gate(scenarios, bundle)["failed"] >= 1


def _over_cap_object():
    # 17 distinct values on each of two duplicated keys -> 289 > 256
    # combinations.
    entries = []
    for i in range(17):
        entries.append(f'"a": {i}')
        entries.append(f'"b": {i}')
    return "{" + ", ".join(entries) + "}"


_CAP_NOTE = (
    "task(s) failed closed: a public JSON object exceeded the "
    "256-combination duplicate-key cap"
)


def test_over_cap_duplicate_combinations_fail_closed():
    # The shared surface must fail every scenario closed, and the basis must
    # not claim any task exposed sealed text or lacked a goal.
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    rows = _jsonl_rows(bundle.files["fs/snapshot.jsonl"])
    rows[0]["content"] += "\n" + _over_cap_object()
    bundle.files["fs/snapshot.jsonl"] = _jsonl_bytes(rows)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] == 24
    assert gate["passed"] == 0
    assert gate["applicable_total"] == 24
    assert gate["basis"].endswith(
        "0 task(s) exposed sealed text or lacked a goal; 24 " + _CAP_NOTE
    )


def test_over_cap_goal_basis_reports_zero_exposed_tasks():
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    rows = _jsonl_rows(bundle.files["tasks.jsonl"])
    row = next(
        row for row in rows if row["task_id"] == scenarios[0].scenario_id
    )
    row["goal"] += "\n" + _over_cap_object()
    bundle.files["tasks.jsonl"] = _jsonl_bytes(rows)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] == 1
    assert gate["passed"] == 23
    assert gate["applicable_total"] == 24
    assert gate["basis"].endswith(
        "0 task(s) exposed sealed text or lacked a goal; 1 " + _CAP_NOTE
    )


def test_mixed_leak_and_cap_basis_reports_non_cap_count():
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    rows = _jsonl_rows(bundle.files["fs/snapshot.jsonl"])
    rows[0]["content"] += "\n" + scenarios[0].causal_summary
    bundle.files["fs/snapshot.jsonl"] = _jsonl_bytes(rows)
    rows = _jsonl_rows(bundle.files["tasks.jsonl"])
    row = next(
        row for row in rows if row["task_id"] == scenarios[1].scenario_id
    )
    row["goal"] += "\n" + _over_cap_object()
    bundle.files["tasks.jsonl"] = _jsonl_bytes(rows)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] == 2
    assert gate["passed"] == 22
    assert gate["basis"].endswith(
        "1 task(s) exposed sealed text or lacked a goal; 1 " + _CAP_NOTE
    )


@pytest.mark.parametrize(
    "dumps_kwargs",
    [
        {"sort_keys": True},
        {},
        {"separators": (",", ":")},
    ],
    ids=["default-separators-sorted", "default-separators-insertion", "compact-insertion"],
)
def test_snapshot_serialized_negative_payload_fails_closed(dumps_kwargs):
    # I1: a complete sealed payload must be detected under any JSON
    # whitespace/key-order serialization, not only the two canonical forms.
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    serialized = json.dumps(
        _negative_payload(scenarios[0]), ensure_ascii=False, **dumps_kwargs
    )
    rows = _jsonl_rows(bundle.files["fs/snapshot.jsonl"])
    rows[0]["content"] += "\n" + serialized
    bundle.files["fs/snapshot.jsonl"] = _jsonl_bytes(rows)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] >= 1
    assert gate["passed"] == 24 - gate["failed"]
    assert gate["applicable_total"] == 24
    assert gate["pass_rate"] < 1.0


@pytest.mark.parametrize("surface", ["replay stdout", "goal"])
def test_serialized_payload_on_replay_or_goal_fails_closed(surface):
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    serialized = json.dumps(_negative_payload(scenarios[0]), ensure_ascii=False)
    if surface == "replay stdout":
        rows = _jsonl_rows(bundle.files["replay/replay.jsonl"])
        rows[0]["stdout"] += "\n" + serialized
        bundle.files["replay/replay.jsonl"] = _jsonl_bytes(rows)
    else:
        rows = _jsonl_rows(bundle.files["tasks.jsonl"])
        row = next(
            row for row in rows if row["task_id"] == scenarios[0].scenario_id
        )
        row["goal"] += "\n" + serialized
        bundle.files["tasks.jsonl"] = _jsonl_bytes(rows)

    assert _leakage_gate(scenarios, bundle)["failed"] >= 1


@pytest.mark.parametrize(
    "kind",
    [
        "evidence description",
        "causal summary",
        "gold payload",
        "negative payload",
        "removed artifact",
    ],
)
def test_snapshot_secret_fails_closed(kind):
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    rows = _jsonl_rows(bundle.files["fs/snapshot.jsonl"])
    rows[0]["content"] += "\n" + _secret(scenarios[0], kind)
    bundle.files["fs/snapshot.jsonl"] = _jsonl_bytes(rows)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] >= 1
    assert gate["passed"] == 24 - gate["failed"]
    assert gate["applicable_total"] == 24
    assert gate["pass_rate"] < 1.0


def test_public_symptom_summary_is_not_treated_as_sealed_text():
    scenario = identifiable_scenario()

    assert scenario.symptom["summary"] not in quality._sealed_texts(scenario)


@pytest.mark.parametrize("field", ["cmd", "stdout"])
def test_replay_command_and_stdout_are_scanned(field):
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    rows = _jsonl_rows(bundle.files["replay/replay.jsonl"])
    rows[0][field] += "\n" + scenarios[0].causal_summary
    bundle.files["replay/replay.jsonl"] = _jsonl_bytes(rows)

    assert _leakage_gate(scenarios, bundle)["failed"] >= 1


def test_task_goal_is_scanned_but_sealed_success_check_is_not():
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    rows = _jsonl_rows(bundle.files["tasks.jsonl"])
    rows[0]["success_check"]["sealed_test_marker"] = scenarios[0].causal_summary
    bundle.files["tasks.jsonl"] = _jsonl_bytes(rows)
    assert _leakage_gate(scenarios, bundle)["failed"] == 0

    rows[0]["goal"] += "\n" + scenarios[0].causal_summary
    bundle.files["tasks.jsonl"] = _jsonl_bytes(rows)
    assert _leakage_gate(scenarios, bundle)["failed"] >= 1


@pytest.mark.parametrize(
    "surface",
    ["fs/snapshot.jsonl", "replay/replay.jsonl", "tasks.jsonl"],
)
def test_leakage_gate_rejects_pinned_commit_marker_on_public_surfaces(surface):
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    rows = _jsonl_rows(bundle.files[surface])
    if surface == "fs/snapshot.jsonl":
        rows[0]["content"] += (
            '\n{"pinned_commit":"d07537b8c8b9ec16c34a89ae5e122bda34e1e212"}\n'
        )
    elif surface == "replay/replay.jsonl":
        rows[0]["stdout"] += (
            '\n{"pinned_commit":"d07537b8c8b9ec16c34a89ae5e122bda34e1e212"}\n'
        )
    else:
        rows[0]["goal"] += "\npinned_commit"
    bundle.files[surface] = _jsonl_bytes(rows)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] >= 1
    assert gate["passed"] == 24 - gate["failed"]


@pytest.mark.parametrize(
    "surface",
    ["fs/snapshot.jsonl", "replay/replay.jsonl", "tasks.jsonl"],
)
def test_leakage_gate_rejects_source_pin_commit_on_public_surfaces(surface):
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    commit = make_s1b6_spec().pins[0].commit
    rows = _jsonl_rows(bundle.files[surface])
    if surface == "fs/snapshot.jsonl":
        rows[0]["content"] += f"\nsource commit {commit}\n"
    elif surface == "replay/replay.jsonl":
        rows[0]["stdout"] += f"\nsource commit {commit}\n"
    else:
        rows[0]["goal"] += f"\nsource commit {commit}\n"
    bundle.files[surface] = _jsonl_bytes(rows)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] >= 1
    assert gate["passed"] == 24 - gate["failed"]


def test_leakage_gate_allows_source_pin_marker_only_in_removed_content():
    scenarios = list(_scenarios())
    commit = make_s1b6_spec().pins[0].commit
    scenario = scenarios[0]
    removed_artifact = scenario.removal.removed_artifacts[0]
    removed_content = {
        **scenario.removal.removed_content,
        removed_artifact: f'{{"pinned_commit":"{commit}"}}\n',
    }
    scenarios[0] = dataclasses.replace(
        scenario,
        removal=dataclasses.replace(
            scenario.removal,
            removed_content=removed_content,
        ),
    )
    scenarios = tuple(scenarios)
    bundle = _bundle(scenarios)

    gate = _leakage_gate(scenarios, bundle)
    assert gate["failed"] == 0


@pytest.mark.parametrize(
    "path", ["fs/snapshot.jsonl", "replay/replay.jsonl", "tasks.jsonl"]
)
def test_missing_public_surface_fails_closed(path):
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    del bundle.files[path]
    # Probe the production scan directly: with tasks.jsonl missing, the
    # unrelated rubric-freeze block raises before the report is assembled.
    gate = quality._leakage_gate(scenarios, bundle)
    assert gate["failed"] == 24
    assert gate["passed"] == 0
    assert gate["applicable_total"] == 24


@pytest.mark.parametrize(
    "path", ["fs/snapshot.jsonl", "replay/replay.jsonl", "tasks.jsonl"]
)
def test_malformed_public_surface_fails_closed(path):
    scenarios = _scenarios()
    bundle = _bundle(scenarios)
    bundle.files[path] = b"{not valid jsonl\n"
    gate = quality._leakage_gate(scenarios, bundle)
    assert gate["failed"] == 24
    assert gate["passed"] == 0
    assert gate["applicable_total"] == 24
    assert gate["skipped_or_unexecuted"] == 0


@pytest.mark.parametrize(
    "mutation",
    [
        {"failed": 1, "passed": 1, "pass_rate": 0.5},
        {"skipped_or_unexecuted": 1, "passed": 1, "pass_rate": 0.5},
        {"applicable_total": 1},
        {"pass_rate": 0.999},
    ],
    ids=["failed", "skipped", "count-mismatch", "pass-rate"],
)
def test_release_rejects_invalid_leakage_gate_before_writing(tmp_path, monkeypatch, mutation):
    scenarios, split_plan = _release_quality_fixture()
    target = tmp_path / "release"
    original = quality.build_quality_report

    def invalid_report(*args, **kwargs):
        report = original(*args, **kwargs)
        gate = next(
            gate for gate in report["public"]["gates"] if gate["gate"] == "Leakage"
        )
        gate.update(mutation)
        return report

    monkeypatch.setattr(quality, "build_quality_report", invalid_report)

    def unexpected_write(release_dir, bundle):
        target.mkdir(parents=True)
        return {"assetSha256": bundle.asset_sha256}

    monkeypatch.setattr(release.env_package, "write_release", unexpected_write)
    with pytest.raises(api.FaultsrcPackageError, match="Leakage"):
        release.write_release(
            str(target),
            scenarios,
            make_spec(),
            ref_id="faultsrc-leakage-release-test",
            split_plan=split_plan,
        )
    assert not target.exists()


def test_release_rejects_missing_leakage_gate_before_writing(tmp_path, monkeypatch):
    scenarios, split_plan = _release_quality_fixture()
    target = tmp_path / "release"
    original = quality.build_quality_report

    def report_without_leakage(*args, **kwargs):
        report = original(*args, **kwargs)
        report["public"]["gates"] = [
            gate
            for gate in report["public"]["gates"]
            if gate["gate"] != "Leakage"
        ]
        return report

    monkeypatch.setattr(quality, "build_quality_report", report_without_leakage)

    def unexpected_write(release_dir, bundle):
        target.mkdir(parents=True)
        return {"assetSha256": bundle.asset_sha256}

    monkeypatch.setattr(release.env_package, "write_release", unexpected_write)
    with pytest.raises(api.FaultsrcPackageError, match="Leakage"):
        release.write_release(
            str(target),
            scenarios,
            make_spec(),
            ref_id="faultsrc-leakage-release-test",
            split_plan=split_plan,
        )
    assert not target.exists()
