"""Public release surface, oracle pin, provenance, and scoring contract."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import zipfile

import pytest

from data_designer.integrations.gym import env_publish
from data_designer.pipelines.envsynth.package_identity import compute_fingerprint
from data_designer.pipelines.faultsrc import api, provenance, release
from data_designer.pipelines.faultsrc.split import build_split_plan
from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
    scenario_variant,
)


PUBLIC_ZIP_MEMBERS = {
    "manifest.json",
    "tasks.jsonl",
    "fs/snapshot.jsonl",
    "audit/manifest.json",
    "audit/split_plan.json",
    "audit/task_metadata.json",
}


def _scenarios():
    return [identifiable_scenario(), ambiguous_scenario()]


def _release_scenarios_and_plan():
    scenarios = [
        identifiable_scenario(),
        dataclasses.replace(
            scenario_variant(
                2,
                code="EI0006",
                root_type="host_nic_misconfig",
                family="build-handshake",
            ),
            base_scene_group="incident.build-secondary",
        ),
        ambiguous_scenario(),
    ]
    return scenarios, build_split_plan(
        scenarios, holdout_families=["execution-sync"]
    )


def _inject_split_plan(bundle):
    bundle.files["audit/split_plan.json"] = (
        b'{"schemaVersion": "faultsrc-split-plan-v1"}\n'
    )


def test_surface_neutral_projection_is_whitelist_and_host_only():
    scenarios = _scenarios()
    spec = make_spec()
    prov = provenance.build_provenance(
        scenarios, spec, recipe_name="test", seed=42
    )
    bundle = api.build_package(
        scenarios,
        spec,
        ref_id="faultsrc-public-surface-test",
        strategies={scenario.family: "review evidence before concluding" for scenario in scenarios},
        provenance=prov,
        project_public=False,
    )
    # A formal release carries the split plan in the public audit surface.
    # Inject the already-validated shape here so this focused projection test
    # does not depend on the heavier catalog split planner.
    _inject_split_plan(bundle)

    api.project_public_surface(bundle)

    assert set(bundle.files) == PUBLIC_ZIP_MEMBERS
    assert bundle.manifest["result_contract"] == "faultsrc-diagnosis-v1"
    assert "surface_projection" not in bundle.manifest
    with zipfile.ZipFile(io.BytesIO(bundle.zip_bytes)) as archive:
        assert set(archive.namelist()) == PUBLIC_ZIP_MEMBERS
        for member in archive.infolist():
            content = archive.read(member)
            assert b"gold_solution" not in content
            assert b"negative_solution" not in content
            assert b"payload.gold" not in content
            assert b"/out/" not in content
            assert b"/data/" not in content
            assert b"mcp__" not in content


def test_surface_neutral_projection_strips_internal_catalog_tools():
    scenarios = _scenarios()
    bundle = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-public-catalog-tools-test",
        surface="terminal",
        project_public=False,
    )
    snapshot_rows = [
        json.loads(line)
        for line in bundle.files["fs/snapshot.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    catalog_row = next(
        row for row in snapshot_rows if row.get("path") == "/data/tools/catalog.json"
    )
    catalog = json.loads(catalog_row["content"])
    catalog["tools"] = [{"name": "internal-only", "execution": "bash internal"}]
    catalog_row["content"] = json.dumps(catalog, ensure_ascii=False)
    bundle.files["fs/snapshot.jsonl"] = (
        "\n".join(json.dumps(row, ensure_ascii=False) for row in snapshot_rows) + "\n"
    ).encode("utf-8")
    _inject_split_plan(bundle)

    api.project_public_surface(bundle)

    projected_rows = [
        json.loads(line)
        for line in bundle.files["fs/snapshot.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    projected_catalog = json.loads(
        next(
            row
            for row in projected_rows
            if row.get("path") == "data/tools/catalog.json"
        )["content"]
    )
    assert "tools" not in projected_catalog
    assert "domains" in projected_catalog
    assert "evidence" in projected_catalog
    assert "capabilities" in projected_catalog


def test_release_writes_oracle_sha256_in_pin_and_release_json(tmp_path):
    scenarios, split_plan = _release_scenarios_and_plan()
    target = tmp_path / "release"
    release.write_release(
        str(target),
        scenarios,
        make_spec(),
        ref_id="faultsrc-oracle-sha-test",
        split_plan=split_plan,
    )

    oracle_bytes = (target / "oracle.jsonl").read_bytes()
    expected = hashlib.sha256(oracle_bytes).hexdigest()
    pin = json.loads((target / "oracle.pin.json").read_text(encoding="utf-8"))
    record = json.loads((target / "release.json").read_text(encoding="utf-8"))
    assert pin["oracle_sha256"] == expected
    assert record["oracle_sha256"] == expected
    compile_result = env_publish.build_compile_result(str(target))
    assert compile_result["envRelease"]["oracle_sha256"] == expected


def test_validate_public_zip_fails_closed_on_forbidden_bytes():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        contents = {name: b"{}\n" for name in env_publish.PUBLIC_ZIP_MEMBERS}
        contents["tasks.jsonl"] = b"gold_solution /out/ mcp__"
        for name, data in contents.items():
            archive.writestr(name, data)
    with pytest.raises(env_publish.GymPublishError, match="forbidden content"):
        env_publish.validate_public_zip(buffer.getvalue())


def test_validate_public_zip_fails_closed_on_extra_members():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in env_publish.PUBLIC_ZIP_MEMBERS:
            archive.writestr(name, b"{}\n")
        archive.writestr("audit/tasks.jsonl", b"{}\n")
    with pytest.raises(env_publish.GymPublishError, match="non-public members"):
        env_publish.validate_public_zip(buffer.getvalue())


def test_validate_public_zip_fails_closed_on_missing_members():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("tasks.jsonl", b"{}\n")
    with pytest.raises(env_publish.GymPublishError, match="missing public members"):
        env_publish.validate_public_zip(buffer.getvalue())


def test_validate_public_zip_allows_generic_neutral_without_task_metadata():
    buffer = io.BytesIO()
    task = {
        "task_id": "neutral-task",
        "env_release": {"ref_id": "neutral-demo", "fingerprint": "0" * 16},
        "goal": "complete the task",
        "success_check": {
            "verifier_spec": {
                "kind": "state_assert",
                "payload": {
                    "checks": [
                        {
                            "collection": "state",
                            "match": {"id": "neutral-task"},
                            "expect": {"status": "done"},
                        }
                    ]
                },
            }
        },
        "max_steps": 1,
        "seed": 1,
    }
    tasks_bytes = (json.dumps(task) + "\n").encode("utf-8")
    files = {
        "tasks.jsonl": tasks_bytes,
        "fs/snapshot.jsonl": b'{"path":"/task.txt","content":"task"}\n',
        "audit/manifest.json": b"{}\n",
        "audit/split_plan.json": json.dumps(
            {
                "search_train": ["neutral-task"],
                "validation": [],
                "holdout": [],
                "views": {
                    "ood_probe": [],
                    "non_ood_holdout": [],
                },
            }
        ).encode("utf-8"),
    }
    fingerprint = compute_fingerprint("neutral-demo", 1, "neutral", files)
    task["env_release"]["fingerprint"] = fingerprint
    files["tasks.jsonl"] = (json.dumps(task) + "\n").encode("utf-8")
    manifest = {
        "ref_id": "neutral-demo",
        "fingerprint": fingerprint,
        "profile": "neutral",
    }
    files["manifest.json"] = json.dumps(manifest).encode("utf-8")
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)

    env_publish.validate_public_zip(buffer.getvalue())


def test_validate_public_zip_requires_task_metadata_for_faultsrc_contract():
    buffer = io.BytesIO()
    contents = {
        name: b'{}\n'
        for name in env_publish.PUBLIC_ZIP_BASE_MEMBERS
    }
    contents["manifest.json"] = (
        b'{"profile":"neutral","result_contract":"faultsrc-diagnosis-v1"}\n'
    )
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)

    with pytest.raises(env_publish.GymPublishError, match="task_metadata"):
        env_publish.validate_public_zip(buffer.getvalue())


def test_provenance_is_default_and_outside_zip(tmp_path):
    scenarios, split_plan = _release_scenarios_and_plan()
    spec = make_spec()
    target = tmp_path / "release"
    release.write_release(
        str(target),
        scenarios,
        spec,
        ref_id="faultsrc-default-provenance-test",
        split_plan=split_plan,
    )

    record = json.loads((target / "release.json").read_text(encoding="utf-8"))
    assert record["provenance"]["pins"] == {
        pin.repo: pin.commit for pin in spec.pins
    }
    assert not (target / "package" / "audit" / "provenance.json").exists()
    with zipfile.ZipFile(target / "package.zip") as archive:
        assert "audit/provenance.json" not in archive.namelist()


def test_pass_score_is_configurable_and_recorded_in_manifest():
    scenarios, split_plan = _release_scenarios_and_plan()
    bundle = api.build_package(
        scenarios,
        make_spec(),
        ref_id="faultsrc-pass-score-test",
        pass_score=0.65,
        split_plan=split_plan,
    )

    assert bundle.manifest["pass_score"] == 0.65
    rows = [
        json.loads(line)
        for line in bundle.files["tasks.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    assert {
        row["success_check"]["verifier_spec"]["payload"]["pass_score"]
        for row in rows
    } == {0.65}


def test_neutral_publish_prompt_has_no_terminal_transport_binding():
    prompt = env_publish._agent_prompt_for_manifest(
        {
            "profile": "neutral",
            "result_contract": "faultsrc-diagnosis-v1",
        },
        "synth-faultsrc-neutral",
    )
    text = "\n".join(prompt.values())

    assert "Ascend fault-diagnosis" in text
    for forbidden in (
        "bash",
        "write_file",
        "/out",
        "mcp__synth_env",
        "terminal",
        "replay",
        "allowlist",
    ):
        assert forbidden not in text
