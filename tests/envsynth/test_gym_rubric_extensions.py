"""Contract tests for optional abstain/gate keys in artifact_rubric payloads.

Both validators must agree: the build-side ``validate_tasks`` and the
generated prepare.py embedded in ``prepare_script`` (design doc 5.5).
"""

import copy
import hashlib
import json
import subprocess
import sys
import zipfile

import pytest

from data_designer.pipelines.envsynth import gym_contract
from data_designer.pipelines.envsynth.package_identity import compute_fingerprint
from data_designer.pipelines.faultsrc.package import (
    TASK_METADATA_FINGERPRINT_SCOPE,
    TASK_METADATA_SCHEMA_VERSION,
)


ABSTAIN = {"field": "status", "value": "insufficient_evidence", "floor": 0.25}
GATE = {"if_zero": "root_cause_types", "then_zero": ["status"]}


def _public_audit_manifest() -> bytes:
    return (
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
    ).encode("utf-8")


def _rubric_payload(**extra):
    payload = {
        "path": "diagnosis.json",
        "required": {"schema_version": "faultsrc-diagnosis-v1"},
        "fields": {
            "status": {"reference": "concluded", "weight": 1, "type": "exact"},
            "root_cause_types": {
                "reference": ["peer_process_exit"], "weight": 3, "type": "set"
            },
        },
        "pass_score": 0.6,
    }
    payload.update(extra)
    return payload


def _rubric_task(**extra):
    return {
        "task_id": "fault.hccl.ei0006.001",
        "env_release": {
            "ref_id": "synth-ascend-faultsrc", "fingerprint": "a" * 16
        },
        "goal": "diagnose the fault",
        "success_check": {
            "verifier_spec": {"kind": "artifact_rubric", "payload": _rubric_payload(**extra)}
        },
        "max_steps": 32,
        "seed": 42,
    }


def _answer_rubric_task():
    row = _rubric_task()
    payload = row["success_check"]["verifier_spec"]["payload"]
    payload.pop("path")
    payload["fields"] = {
        "status": {"weight": 1, "type": "exact"},
        "root_cause_types": {"weight": 3, "type": "set"},
    }
    row["success_check"]["verifier_spec"]["kind"] = "answer_rubric"
    return row


def test_rubric_accepts_abstain():
    gym_contract.validate_tasks([_rubric_task(abstain=copy.deepcopy(ABSTAIN))])


def test_rubric_rejects_bad_abstain_shapes():
    bad_variants = [
        "not-a-dict",
        {"field": "status", "value": "insufficient_evidence"},  # missing floor
        dict(ABSTAIN, extra=1),  # unknown key
        dict(ABSTAIN, field="missing_field"),  # dangling reference
        dict(ABSTAIN, field=""),
        dict(ABSTAIN, value=""),
        dict(ABSTAIN, floor=True),  # bool is not a number here
        dict(ABSTAIN, floor=1.5),
        dict(ABSTAIN, floor=-0.1),
    ]
    for variant in bad_variants:
        with pytest.raises(gym_contract.GymContractError, match="payload.abstain"):
            gym_contract.validate_tasks([_rubric_task(abstain=variant)])


def test_rubric_unknown_payload_keys_still_rejected():
    with pytest.raises(gym_contract.GymContractError, match="unknown"):
        gym_contract.validate_tasks([_rubric_task(bogus=1)])


def test_answer_rubric_is_reference_free_in_both_validators(tmp_path):
    row = _answer_rubric_task()
    gym_contract.validate_tasks([row])
    generated = _generated_validator(tmp_path)
    generated([row])


def test_answer_rubric_rejects_reference_in_both_validators(tmp_path):
    row = _answer_rubric_task()
    row["success_check"]["verifier_spec"]["payload"]["fields"]["status"][
        "reference"
    ] = "concluded"
    with pytest.raises(gym_contract.GymContractError, match="reference"):
        gym_contract.validate_tasks([row])
    generated = _generated_validator(tmp_path)
    with pytest.raises(ValueError, match="reference"):
        generated([row])


def test_rubric_accepts_gate_and_abstain_together():
    gym_contract.validate_tasks(
        [_rubric_task(abstain=copy.deepcopy(ABSTAIN), gate=copy.deepcopy(GATE))]
    )


def test_rubric_rejects_bad_gate_shapes():
    bad_variants = [
        "not-a-dict",
        {"if_zero": "root_cause_types"},  # missing then_zero
        dict(GATE, extra=1),
        dict(GATE, if_zero="missing_field"),
        dict(GATE, if_zero=""),
        dict(GATE, then_zero=[]),
        dict(GATE, then_zero="status"),  # not a list
        dict(GATE, then_zero=["missing_field"]),
        dict(GATE, then_zero=[""]),
        dict(GATE, then_zero=[1]),
    ]
    for variant in bad_variants:
        with pytest.raises(gym_contract.GymContractError, match="payload.gate"):
            gym_contract.validate_tasks([_rubric_task(gate=variant)])


def _run_prepare(tmp_path, row):
    benchmark_dir = tmp_path / "benchmark"
    assets = benchmark_dir / "assets"
    assets.mkdir(parents=True)
    zip_path = assets / "demo.zip"
    row = copy.deepcopy(row)
    files = {
        "audit/manifest.json": _public_audit_manifest(),
        "audit/split_plan.json": json.dumps(
            {
                "search_train": [row["task_id"]],
                "validation": [],
                "holdout": [],
                "views": {
                    "ood_probe": [],
                    "non_ood_holdout": [],
                },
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
    return subprocess.run(
        [sys.executable, str(prepare_path)], capture_output=True, text=True
    )


def test_generated_prepare_accepts_abstain_and_gate(tmp_path):
    row = _rubric_task(abstain=copy.deepcopy(ABSTAIN), gate=copy.deepcopy(GATE))
    result = _run_prepare(tmp_path, row)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "benchmark" / "data" / "demo.jsonl").exists()


def test_generated_prepare_rejects_bad_abstain(tmp_path):
    row = _rubric_task(abstain=dict(ABSTAIN, floor=True))
    result = _run_prepare(tmp_path, row)
    assert result.returncode != 0
    assert "abstain" in result.stderr


def test_generated_prepare_rejects_bad_gate(tmp_path):
    row = _rubric_task(gate=dict(GATE, then_zero=["missing_field"]))
    result = _run_prepare(tmp_path, row)
    assert result.returncode != 0
    assert "gate" in result.stderr


def _generated_validator(tmp_path):
    script = gym_contract.prepare_script(
        "demo", zip_name="demo.zip", data_name="demo.jsonl"
    ).decode("utf-8")
    namespace = {"__name__": "prepare_under_test", "__file__": str(tmp_path / "prepare.py")}
    exec(compile(script, "prepare.py", "exec"), namespace)
    return namespace["_validate"]


PARITY_VARIANTS = [
    ({}, True),  # baseline backward compat
    ({"abstain": copy.deepcopy(ABSTAIN)}, True),
    ({"gate": copy.deepcopy(GATE)}, True),
    ({"abstain": copy.deepcopy(ABSTAIN), "gate": copy.deepcopy(GATE)}, True),
    ({"abstain": dict(ABSTAIN, floor=True)}, False),
    ({"abstain": dict(ABSTAIN, field="missing_field")}, False),
    ({"abstain": {"field": "status", "value": "insufficient_evidence"}}, False),
    ({"gate": dict(GATE, then_zero=[])}, False),
    ({"gate": dict(GATE, if_zero="missing_field")}, False),
    ({"gate": dict(GATE, then_zero=["missing_field"])}, False),
    ({"bogus": 1}, False),
]


@pytest.mark.parametrize("extra,accepted", PARITY_VARIANTS)
def test_validators_agree(tmp_path, extra, accepted):
    validate_b = _generated_validator(tmp_path)
    row = _rubric_task(**copy.deepcopy(extra))
    a_ok = True
    try:
        gym_contract.validate_tasks([row])
    except gym_contract.GymContractError:
        a_ok = False
    b_ok = True
    try:
        validate_b([row])
    except ValueError:
        b_ok = False
    assert a_ok == b_ok == accepted
