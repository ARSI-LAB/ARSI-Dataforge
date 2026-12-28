"""Regression tests for I3/Q3: pass_score is fail-closed required everywhere.

Both gym_contract validators (build-side ``validate_tasks`` and the generated
prepare.py) must reject a missing or non-numeric pass_score instead of
defaulting to 0.65, and the terminal compiler's legacy implicit fuzzy rubric
path must fail closed. The faultsrc explicit 0.6 config must stay accepted.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import pytest

from data_designer.pipelines.envsynth import gym_contract
from data_designer.pipelines.envsynth.profile_compilers.terminal import (
    ProfileCompileError,
    _rubric_payload,
)
from data_designer.pipelines.envsynth.package_identity import compute_fingerprint
from data_designer.pipelines.faultsrc.package import (
    TASK_METADATA_FINGERPRINT_SCOPE,
    TASK_METADATA_SCHEMA_VERSION,
)


_MISSING = object()


def _rubric_payload_wire(pass_score=0.6):
    payload = {
        "path": "diagnosis.json",
        "required": {"schema_version": "faultsrc-diagnosis-v1"},
        "fields": {
            "status": {"reference": "concluded", "weight": 1, "type": "exact"},
            "root_cause_types": {
                "reference": ["peer_process_exit"], "weight": 3, "type": "set"
            },
        },
    }
    if pass_score is not _MISSING:
        payload["pass_score"] = pass_score
    return payload


def _rubric_task(pass_score=0.6):
    return {
        "task_id": "fault.hccl.ei0006.001",
        "env_release": {
            "ref_id": "synth-ascend-faultsrc", "fingerprint": "a" * 16
        },
        "goal": "diagnose the fault",
        "success_check": {
            "verifier_spec": {
                "kind": "artifact_rubric",
                "payload": _rubric_payload_wire(pass_score),
            }
        },
        "max_steps": 32,
        "seed": 42,
    }


def _generated_validator(tmp_path):
    script = gym_contract.prepare_script(
        "demo", zip_name="demo.zip", data_name="demo.jsonl"
    ).decode("utf-8")
    namespace = {"__name__": "prepare_under_test", "__file__": str(tmp_path / "prepare.py")}
    exec(compile(script, "prepare.py", "exec"), namespace)
    return namespace["_validate"]


# (pass_score value, accepted) hand-derived: only explicit numbers in [0, 1]
# may pass; a missing key must NOT silently default to 0.65.
PASS_SCORE_VARIANTS = [
    (_MISSING, False),
    (None, False),
    ("0.6", False),
    (True, False),
    (1.5, False),
    (-0.1, False),
    (0.6, True),
    (0, True),
    (1, True),
]


@pytest.mark.parametrize("pass_score,accepted", PASS_SCORE_VARIANTS)
def test_both_validators_fail_closed_on_pass_score(tmp_path, pass_score, accepted):
    row = _rubric_task(pass_score)
    build_ok = True
    try:
        gym_contract.validate_tasks([copy.deepcopy(row)])
    except gym_contract.GymContractError:
        build_ok = False
    prepare_ok = True
    try:
        _generated_validator(tmp_path)([copy.deepcopy(row)])
    except ValueError:
        prepare_ok = False
    assert build_ok == prepare_ok == accepted


def test_generated_prepare_script_rejects_missing_pass_score(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    assets = benchmark_dir / "assets"
    assets.mkdir(parents=True)
    zip_path = assets / "demo.zip"
    row = copy.deepcopy(_rubric_task(_MISSING))
    files = {
        "audit/manifest.json": (
            json.dumps(
                {
                    "schema_version": "gym-env-package-v1",
                    "ref_id": "demo",
                    "generator": {
                        "name": "faultsrc-test",
                        "code_hash": "a" * 64,
                        "seed": 42,
                    },
                    "clock": None,
                    "task_count": 1,
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8"),
        "audit/split_plan.json": json.dumps(
            {
                "search_train": [row["task_id"]],
                "validation": [],
                "holdout": [],
            }
        ).encode("utf-8"),
        "fs/snapshot.jsonl": (
            b'{"path":"/evidence.txt","content":"evidence"}\n'
        ),
    }
    tasks_bytes = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    files["tasks.jsonl"] = tasks_bytes
    manifest = {
        "ref_id": "demo",
        "version": 1,
        "profile": "neutral",
        "result_contract": "faultsrc-diagnosis-v1",
        "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(),
    }
    files["manifest.json"] = json.dumps(manifest, sort_keys=True).encode("utf-8")
    base_fingerprint = compute_fingerprint("demo", 1, "neutral", files)
    files["audit/task_metadata.json"] = (
        json.dumps(
            {
                "schema_version": TASK_METADATA_SCHEMA_VERSION,
                "fingerprint_scope": TASK_METADATA_FINGERPRINT_SCOPE,
                "package_fingerprint": base_fingerprint,
                "tasks": {
                    row["task_id"]: {
                        "family": "example-family",
                        "evidence_grade": "source-anchored",
                    }
                },
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    fingerprint = compute_fingerprint("demo", 1, "neutral", files)
    row["env_release"] = {"ref_id": "demo", "fingerprint": fingerprint}
    tasks_bytes = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    files["tasks.jsonl"] = tasks_bytes
    manifest["fingerprint"] = fingerprint
    manifest["tasks_sha256"] = hashlib.sha256(tasks_bytes).hexdigest()
    files["manifest.json"] = json.dumps(manifest, sort_keys=True).encode("utf-8")
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    prepare_path = benchmark_dir / "prepare.py"
    prepare_path.write_bytes(
        gym_contract.prepare_script("demo", zip_name="demo.zip", data_name="demo.jsonl")
    )
    result = subprocess.run(
        [sys.executable, str(prepare_path)], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "pass_score" in result.stderr
    assert not (benchmark_dir / "data" / "demo.jsonl").exists()


def _compiler_task(gold, metadata=None):
    return SimpleNamespace(task_id="t1", gold_solution=gold, metadata=metadata or {})


def test_legacy_no_config_rubric_path_fails_closed():
    gold = {
        "schema_version": "ascend-fault-diagnosis-v1",
        "case_id": "c1",
        "root_cause": "x",
        "checks": ["a"],
        "actions": ["b"],
    }
    with pytest.raises(ProfileCompileError, match="rubric"):
        _rubric_payload(_compiler_task(gold), {"/out/c1/diagnosis.json": "{}"})


def test_faultsrc_explicit_config_still_compiles_with_frozen_pass_score():
    gold = {
        "schema_version": "faultsrc-diagnosis-v1",
        "task_id": "t1",
        "status": "concluded",
        "root_cause_types": ["peer_process_exit"],
    }
    config = {
        "required_fields": ["schema_version", "task_id"],
        "fields": {
            "status": {"weight": 1, "type": "exact"},
            "root_cause_types": {"weight": 3, "type": "set"},
        },
        "pass_score": 0.6,
    }
    payload = _rubric_payload(
        _compiler_task(gold, {"rubric": config}), {"/out/diagnosis.json": "{}"}
    )
    assert payload["pass_score"] == 0.6
    assert payload["fields"]["status"] == {
        "reference": "concluded", "weight": 1, "type": "exact"
    }
    assert payload["fields"]["root_cause_types"] == {
        "reference": ["peer_process_exit"], "weight": 3, "type": "set"
    }
    gym_contract.validate_tasks([_rubric_task(0.6)])
