"""Validation and registration helpers for Gym-native environment packages.

Gym is the authoritative schema owner. Task rows, verifier kinds and benchmark
registration follow the loader/registry implementation in Gym PR #7;
DataForge no longer projects an opaque ``package_task_ref`` row.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Mapping


GYM_TASK_SCHEMA = "synth-env-task-v1"
GYM_CONTRACT_DESIGN = "Gym:合成环境接入设计_v0.2.md"
GYM_CONTRACT_SECTIONS = ("3.5", "3.6")
DEFAULT_MAX_STEPS = 40
SUPPORTED_VERIFIER_KINDS = frozenset(
    {"state_assert", "artifact_compare", "artifact_rubric"}
)
FORBIDDEN_TASK_KEYS = frozenset({"gold", "gold_solution", "negative_solution"})

TASK_FIELDS = (
    "task_id",
    "env_release",
    "goal",
    "success_check",
    "max_steps",
    "seed",
)


class GymContractError(RuntimeError):
    """A package task row or benchmark registration is not Gym-compatible."""


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _reject_private_answers(value: Any, path: str = "task") -> None:
    if isinstance(value, dict):
        leaked = sorted(FORBIDDEN_TASK_KEYS & set(value))
        if leaked:
            raise GymContractError("{} leaks internal answer field {}".format(path, leaked))
        for key, item in value.items():
            _reject_private_answers(item, "{}.{}".format(path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_private_answers(item, "{}[{}]".format(path, index))


def _validate_verifier_payload(kind: str, payload: Mapping[str, Any]) -> None:
    if kind == "state_assert":
        if set(payload) != {"checks"}:
            raise GymContractError("state_assert payload may contain only checks")
        checks = payload.get("checks")
        if not isinstance(checks, list) or not checks:
            raise GymContractError("state_assert payload.checks must be a non-empty array")
        for index, check in enumerate(checks):
            if not isinstance(check, dict):
                raise GymContractError(
                    "state_assert.checks[{}] must be an object".format(index)
                )
            if set(check) != {"collection", "match", "expect"}:
                raise GymContractError(
                    "state_assert.checks[{}] fields must be collection/match/expect".format(
                        index
                    )
                )
            if not _non_empty_string(check["collection"]):
                raise GymContractError(
                    "state_assert.checks[{}].collection must be a non-empty string".format(index)
                )
            if not isinstance(check["match"], dict) or not check["match"]:
                raise GymContractError(
                    "state_assert.checks[{}].match must be a non-empty object".format(index)
                )
            if not isinstance(check["expect"], dict) or not check["expect"]:
                raise GymContractError(
                    "state_assert.checks[{}].expect must be a non-empty object".format(index)
                )
        return
    if kind == "artifact_compare":
        if set(payload) != {"expect_files"}:
            raise GymContractError("artifact_compare payload may contain only expect_files")
        expected = payload.get("expect_files")
        if not isinstance(expected, dict) or not expected:
            raise GymContractError(
                "artifact_compare payload.expect_files must be a non-empty object"
            )
        for path, content in expected.items():
            if not _non_empty_string(path) or not isinstance(content, str):
                raise GymContractError(
                    "artifact_compare payload.expect_files must be path -> string"
                )
        return
    if kind == "artifact_rubric":
        allowed = {"path", "required", "fields", "pass_score", "abstain", "gate"}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise GymContractError(
                "artifact_rubric payload contains unknown fields {}".format(unknown)
            )
        if not _non_empty_string(payload.get("path")):
            raise GymContractError("artifact_rubric payload.path must be a non-empty string")
        required = payload.get("required") or {}
        if not isinstance(required, dict):
            raise GymContractError("artifact_rubric payload.required must be an object")
        fields = payload.get("fields")
        if not isinstance(fields, dict) or not fields:
            raise GymContractError("artifact_rubric payload.fields must be a non-empty object")
        for name, spec in fields.items():
            if not _non_empty_string(name) or not isinstance(spec, dict):
                raise GymContractError("artifact_rubric.fields must map names to objects")
            if "reference" not in spec:
                raise GymContractError(
                    "artifact_rubric.fields.{} is missing reference".format(name)
                )
            weight = spec.get("weight", 1.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise GymContractError(
                    "artifact_rubric.fields.{}.weight must be a number".format(name)
                )
        # Fail closed: a missing pass_score must not silently default (I3/Q3).
        pass_score = payload.get("pass_score")
        if (
            isinstance(pass_score, bool)
            or not isinstance(pass_score, (int, float))
            or not 0 <= float(pass_score) <= 1
        ):
            raise GymContractError(
                "artifact_rubric payload.pass_score must be an explicit number in [0, 1]"
            )
        abstain = payload.get("abstain")
        if abstain is not None:
            if not isinstance(abstain, dict) or set(abstain) != {"field", "value", "floor"}:
                raise GymContractError(
                    "artifact_rubric payload.abstain must be an object with field/value/floor"
                )
            if not _non_empty_string(abstain["field"]) or abstain["field"] not in fields:
                raise GymContractError(
                    "artifact_rubric payload.abstain.field must reference a declared field"
                )
            if not _non_empty_string(abstain["value"]):
                raise GymContractError(
                    "artifact_rubric payload.abstain.value must be a non-empty string"
                )
            floor = abstain["floor"]
            if (
                isinstance(floor, bool)
                or not isinstance(floor, (int, float))
                or not 0 <= float(floor) <= 1
            ):
                raise GymContractError(
                    "artifact_rubric payload.abstain.floor must be in [0, 1]"
                )
        gate = payload.get("gate")
        if gate is not None:
            if not isinstance(gate, dict) or set(gate) != {"if_zero", "then_zero"}:
                raise GymContractError(
                    "artifact_rubric payload.gate must be an object with if_zero/then_zero"
                )
            if not _non_empty_string(gate["if_zero"]) or gate["if_zero"] not in fields:
                raise GymContractError(
                    "artifact_rubric payload.gate.if_zero must reference a declared field"
                )
            then_zero = gate["then_zero"]
            if not isinstance(then_zero, list) or not then_zero:
                raise GymContractError(
                    "artifact_rubric payload.gate.then_zero must be a non-empty array"
                )
            for name in then_zero:
                if not _non_empty_string(name) or name not in fields:
                    raise GymContractError(
                        "artifact_rubric payload.gate.then_zero must reference declared fields"
                    )


def validate_tasks(tasks: Iterable[Mapping[str, Any]]) -> None:
    seen: set = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise GymContractError("task[{}] must be an object".format(index))
        _reject_private_answers(task, "task[{}]".format(index))
        if set(task) != set(TASK_FIELDS):
            raise GymContractError(
                "task[{}] fields must be exactly {}; received {}".format(
                    index, list(TASK_FIELDS), sorted(task)
                )
            )
        task_id = task["task_id"]
        if not _non_empty_string(task_id):
            raise GymContractError("task[{}].task_id must be a non-empty string".format(index))
        if task_id in seen:
            raise GymContractError("Duplicate task_id: {}".format(task_id))
        seen.add(task_id)
        if not _non_empty_string(task["goal"]):
            raise GymContractError("{}: goal must be a non-empty string".format(task_id))

        release = task["env_release"]
        if not isinstance(release, dict) or set(release) != {
            "ref_id",
            "version",
            "fingerprint",
        }:
            raise GymContractError("{}: invalid env_release field".format(task_id))
        if not _non_empty_string(release["ref_id"]):
            raise GymContractError("{}: invalid env_release.ref_id".format(task_id))
        if (
            not isinstance(release["version"], int)
            or isinstance(release["version"], bool)
            or release["version"] < 1
        ):
            raise GymContractError("{}: env_release.version must be a positive integer".format(task_id))
        fingerprint = release["fingerprint"]
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 16
            or any(char not in "0123456789abcdef" for char in fingerprint)
        ):
            raise GymContractError(
                "{}: env_release.fingerprint must be 16 lowercase hex characters".format(task_id)
            )

        success_check = task["success_check"]
        if not isinstance(success_check, dict) or set(success_check) != {
            "verifier_spec"
        }:
            raise GymContractError(
                "{}: success_check may contain only verifier_spec".format(task_id)
            )
        verifier = success_check["verifier_spec"]
        if not isinstance(verifier, dict) or set(verifier) != {"kind", "payload"}:
            raise GymContractError(
                "{}: verifier_spec may contain only kind/payload".format(task_id)
            )
        if verifier["kind"] not in SUPPORTED_VERIFIER_KINDS:
            raise GymContractError(
                "{}: Gym does not support verifier kind {!r}".format(task_id, verifier["kind"])
            )
        if not isinstance(verifier["payload"], dict) or not verifier["payload"]:
            raise GymContractError("{}: verifier payload must be a non-empty object".format(task_id))
        _validate_verifier_payload(verifier["kind"], verifier["payload"])

        if (
            not isinstance(task["max_steps"], int)
            or isinstance(task["max_steps"], bool)
            or task["max_steps"] < 1
        ):
            raise GymContractError("{}: max_steps must be a positive integer".format(task_id))
        if not isinstance(task["seed"], int) or isinstance(task["seed"], bool):
            raise GymContractError("{}: seed must be an integer".format(task_id))


def benchmark_config(
    name: str,
    *,
    data_name: str,
    prompt_name: str,
) -> Dict[str, Any]:
    dataset = {
        "name": name,
        "type": "benchmark",
        "jsonl_fpath": "benchmarks/{}/data/{}".format(name, data_name),
        "prompt_config": "benchmarks/prompts/{}/agent.yaml".format(prompt_name),
        "prepare_script": "benchmarks/{}/prepare.py".format(name),
    }
    agent_key = "{}_agent".format(name.replace("-", "_"))
    return {
        "config_paths": [
            "resources_servers/synth_env/configs/synth_env.yaml",
            "responses_api_agents/synth_env_agent/configs/synth_env_agent.yaml",
            "responses_api_models/openai_model/configs/openai_model.yaml",
        ],
        agent_key: {
            "_inherit_from": "synth_env_agent",
            "responses_api_agents": {"synth_env_agent": {"datasets": [dataset]}},
        },
    }


def benchmark_config_dsh(
    name: str,
    *,
    data_name: str,
    prompt_name: str,
) -> Dict[str, Any]:
    """Return the Gym config that binds the same dataset to the dsh harness."""
    dataset = {
        "name": name,
        "type": "benchmark",
        "jsonl_fpath": "benchmarks/{}/data/{}".format(name, data_name),
        "prompt_config": "benchmarks/prompts/{}/agent_dsh.yaml".format(prompt_name),
        "prepare_script": "benchmarks/{}/prepare.py".format(name),
    }
    agent_key = "{}_dsh_agent".format(name.replace("-", "_"))
    environment_key = "{}_environment_server".format(name.replace("-", "_"))
    return {
        "config_paths": [
            "resources_servers/synth_env/configs/synth_env.yaml",
        ],
        "synth_env": {
            "resources_servers": {
                "synth_env": {"allowed_agents": ["synth_env_agent", "dsh_agent"]}
            }
        },
        agent_key: {
            "responses_api_agents": {
                "dsh_agent": {
                    "entrypoint": "app.py",
                    "resources_server": {
                        "type": "resources_servers",
                        "name": "synth_env",
                    },
                    "concurrency": 4,
                    "timeout": 900,
                    "datasets": [dataset],
                }
            }
        },
        environment_key: {
            "environment_servers": {
                "legacy_agent": {
                    "entrypoint": "app.py",
                    "agent_server": {
                        "type": "responses_api_agents",
                        "name": agent_key,
                    },
                }
            }
        },
    }


def dsh_agent_prompt(
    name: str, *, profile: str, base: Mapping[str, Any]
) -> Dict[str, str]:
    """Project a profile prompt onto the MCP/DSH harness without changing goals."""
    system = str(base.get("system") or "").strip()
    if profile == "terminal":
        action_hint = (
            "Use mcp__synth_env__bash only for evidence reads. Submit the final "
            "artifact with mcp__synth_env__write_file; do not use shell "
            "redirection. Commands outside the recorded replay trie return 127."
        )
    else:
        action_hint = (
            "Use only the mcp__synth_env__* action tools declared by the seed "
            "response. Never call seed_session or verify yourself."
        )
    return {
        "system": (
            "{}\n\nThe environment is attached as MCP server \"synth_env\" for "
            "benchmark '{}'. {} Never call seed_session or verify yourself."
        ).format(system, name, action_hint).strip(),
        "user": (
            "Goal: {goal}\n\nCall one environment action per tool call. Read the "
            "evidence before concluding, submit the required artifact through the "
            "declared action, then stop and reply with a one-line summary."
        ),
    }


def benchmark_manifest(
    name: str,
    *,
    data_name: str,
    description: str,
) -> Dict[str, Any]:
    return {
        "name": name,
        "version": "0.1.0",
        "experimental": True,
        "kind": "benchmark",
        "integration_profile": "custom-gym-agent-loop",
        "domain": "agent",
        "description": description,
        "modality": "text",
        "licensing": "Apache-2.0",
        "authors": ["DataForge"],
        "reward": {"range": [0.0, 1.0], "higher_is_better": True},
        "determinism": "seeded",
        "resources_server": "synth_env",
        "agent_server": "synth_env_agent",
        "model_server": "policy_model",
        "datasets": [
            {
                "name": name,
                "type": "benchmark",
                "jsonl_fpath": "benchmarks/{}/data/{}".format(name, data_name),
                "prepare_script": "benchmarks/{}/prepare.py".format(name),
                "num_repeats": 1,
            }
        ],
        "prompt_source": "prepared",
        "canonical_split": "benchmark",
        "lifecycle": "active",
    }


def prepare_script(name: str, *, zip_name: str, data_name: str) -> bytes:
    """Generate the Gym benchmark's thin prepare.py.

    The package zip is the single source of truth; ``data/`` is generated on
    demand and never committed.
    """
    required = json.dumps(list(TASK_FIELDS), ensure_ascii=False)
    text = '''"""Materialize the __NAME__ synth_env benchmark from its package zip."""

import argparse
import json
import sys
import zipfile
from pathlib import Path


BENCHMARK_DIR = Path(__file__).resolve().parent
PACKAGE_ZIP = BENCHMARK_DIR / "assets" / "__ZIP__"
OUTPUT_JSONL = BENCHMARK_DIR / "data" / "__DATA__"
REQUIRED_FIELDS = __REQUIRED__
SUPPORTED_VERIFIERS = ("state_assert", "artifact_compare", "artifact_rubric")
FORBIDDEN_KEYS = ("gold", "gold_solution", "negative_solution")


def _reject(index, message):
    raise ValueError("row {}: {}".format(index, message))


def _non_empty_string(value):
    return isinstance(value, str) and bool(value.strip())


def _reject_private(value, path="task"):
    if isinstance(value, dict):
        leaked = sorted(set(FORBIDDEN_KEYS) & set(value))
        if leaked:
            raise ValueError("{} leaks private answer fields {}".format(path, leaked))
        for key, item in value.items():
            _reject_private(item, "{}.{}".format(path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_private(item, "{}[{}]".format(path, index))


def _validate_payload(kind, payload):
    if kind == "state_assert":
        if set(payload) != {"checks"}:
            raise ValueError("state_assert payload must contain only checks")
        checks = payload.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError("state_assert checks must be a non-empty list")
        for index, check in enumerate(checks):
            if not isinstance(check, dict) or set(check) != {"collection", "match", "expect"}:
                raise ValueError("state_assert check {} fields are invalid".format(index))
            if not _non_empty_string(check["collection"]):
                raise ValueError("state_assert check {} collection is invalid".format(index))
            if not isinstance(check["match"], dict) or not check["match"]:
                raise ValueError("state_assert check {} match is invalid".format(index))
            if not isinstance(check["expect"], dict) or not check["expect"]:
                raise ValueError("state_assert check {} expect is invalid".format(index))
        return
    if kind == "artifact_compare":
        if set(payload) != {"expect_files"}:
            raise ValueError("artifact_compare payload must contain only expect_files")
        expected = payload.get("expect_files")
        if not isinstance(expected, dict) or not expected:
            raise ValueError("artifact_compare expect_files must be a non-empty object")
        for key, value in expected.items():
            if not _non_empty_string(key) or not isinstance(value, str):
                raise ValueError("artifact_compare expect_files must map paths to strings")
        return
    if kind == "artifact_rubric":
        allowed = {"path", "required", "fields", "pass_score", "abstain", "gate"}
        if set(payload) - allowed:
            raise ValueError("artifact_rubric payload has unknown fields")
        if not _non_empty_string(payload.get("path")):
            raise ValueError("artifact_rubric path must be a non-empty string")
        required = payload.get("required") or {}
        if not isinstance(required, dict):
            raise ValueError("artifact_rubric required must be an object")
        fields = payload.get("fields")
        if not isinstance(fields, dict) or not fields:
            raise ValueError("artifact_rubric fields must be a non-empty object")
        for name, spec in fields.items():
            if not _non_empty_string(name) or not isinstance(spec, dict) or "reference" not in spec:
                raise ValueError("artifact_rubric fields must map names to rubrics")
            weight = spec.get("weight", 1.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ValueError("artifact_rubric field weights must be numbers")
        pass_score = payload.get("pass_score")
        if isinstance(pass_score, bool) or not isinstance(pass_score, (int, float)) or not 0 <= pass_score <= 1:
            raise ValueError("artifact_rubric pass_score must be an explicit number in [0, 1]")
        abstain = payload.get("abstain")
        if abstain is not None:
            if not isinstance(abstain, dict) or set(abstain) != {"field", "value", "floor"}:
                raise ValueError("artifact_rubric abstain must have field/value/floor")
            if not _non_empty_string(abstain["field"]) or abstain["field"] not in fields:
                raise ValueError("artifact_rubric abstain field must reference a declared field")
            if not _non_empty_string(abstain["value"]):
                raise ValueError("artifact_rubric abstain value must be a non-empty string")
            floor = abstain["floor"]
            if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0 <= floor <= 1:
                raise ValueError("artifact_rubric abstain floor must be in [0, 1]")
        gate = payload.get("gate")
        if gate is not None:
            if not isinstance(gate, dict) or set(gate) != {"if_zero", "then_zero"}:
                raise ValueError("artifact_rubric gate must have if_zero/then_zero")
            if not _non_empty_string(gate["if_zero"]) or gate["if_zero"] not in fields:
                raise ValueError("artifact_rubric gate if_zero must reference a declared field")
            then_zero = gate["then_zero"]
            if not isinstance(then_zero, list) or not then_zero:
                raise ValueError("artifact_rubric gate then_zero must be a non-empty list")
            for name in then_zero:
                if not _non_empty_string(name) or name not in fields:
                    raise ValueError("artifact_rubric gate then_zero must reference declared fields")


def _validate(rows):
    if not rows:
        raise ValueError("package contains no tasks")
    seen = set()
    pins = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            _reject(index, "task must be an object")
        try:
            _reject_private(row, "row {}".format(index))
        except ValueError as error:
            _reject(index, str(error))
        if set(row) != set(REQUIRED_FIELDS):
            _reject(index, "fields must be exactly {}".format(REQUIRED_FIELDS))
        task_id = row["task_id"]
        if not _non_empty_string(task_id):
            _reject(index, "task_id must be a non-empty string")
        if task_id in seen:
            _reject(index, "duplicate task_id: {}".format(task_id))
        seen.add(task_id)
        if not _non_empty_string(row["goal"]):
            _reject(index, "goal must be a non-empty string")
        release = row["env_release"]
        if not isinstance(release, dict) or set(release) != {"ref_id", "version", "fingerprint"}:
            _reject(index, "env_release fields are invalid")
        if not _non_empty_string(release["ref_id"]):
            _reject(index, "env_release.ref_id is invalid")
        if not isinstance(release["version"], int) or isinstance(release["version"], bool) or release["version"] < 1:
            _reject(index, "env_release.version must be a positive integer")
        fingerprint = release["fingerprint"]
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 16
            or any(char not in "0123456789abcdef" for char in fingerprint)
        ):
            _reject(index, "env_release.fingerprint must be 16 lowercase hex chars")
        pins.add((release["ref_id"], release["version"], fingerprint))
        success_check = row["success_check"]
        if not isinstance(success_check, dict) or set(success_check) != {"verifier_spec"}:
            _reject(index, "success_check fields are invalid")
        verifier = success_check["verifier_spec"]
        if not isinstance(verifier, dict) or set(verifier) != {"kind", "payload"}:
            _reject(index, "verifier fields are invalid")
        if verifier["kind"] not in SUPPORTED_VERIFIERS:
            _reject(index, "unsupported verifier kind: {}".format(verifier["kind"]))
        if not isinstance(verifier["payload"], dict) or not verifier["payload"]:
            _reject(index, "verifier payload must be a non-empty object")
        try:
            _validate_payload(verifier["kind"], verifier["payload"])
        except ValueError as error:
            _reject(index, str(error))
        for field in ("max_steps", "seed"):
            if not isinstance(row[field], int) or isinstance(row[field], bool):
                _reject(index, "{} must be an integer".format(field))
        if row["max_steps"] < 1:
            _reject(index, "max_steps must be >= 1")
    if len(pins) != 1:
        raise ValueError("package tasks pin {} different releases".format(len(pins)))
    return rows, next(iter(pins))


def prepare(package_zip: Path = PACKAGE_ZIP, output_jsonl: Path = OUTPUT_JSONL) -> Path:
    with zipfile.ZipFile(package_zip) as archive:
        raw = archive.read("tasks.jsonl").decode("utf-8")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    rows, pin = _validate(rows)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8", newline="\\n") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\\n")
    print("wrote {} ({} tasks, pin {})".format(output_jsonl, len(rows), pin))
    return output_jsonl


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-zip", type=Path, default=PACKAGE_ZIP)
    parser.add_argument("--output", type=Path, default=OUTPUT_JSONL)
    args = parser.parse_args()
    try:
        prepare(args.package_zip, args.output)
    except (FileNotFoundError, ValueError, zipfile.BadZipFile) as error:
        print("prepare failed: {}".format(error), file=sys.stderr)
        raise SystemExit(1)
'''
    return (
        text.replace("__NAME__", name)
        .replace("__ZIP__", zip_name)
        .replace("__DATA__", data_name)
        .replace("__REQUIRED__", required)
        .encode("utf-8")
    )


__all__ = [
    "DEFAULT_MAX_STEPS",
    "GYM_CONTRACT_DESIGN",
    "GYM_CONTRACT_SECTIONS",
    "GYM_TASK_SCHEMA",
    "GymContractError",
    "SUPPORTED_VERIFIER_KINDS",
    "TASK_FIELDS",
    "benchmark_config",
    "benchmark_config_dsh",
    "benchmark_manifest",
    "dsh_agent_prompt",
    "prepare_script",
    "validate_tasks",
]
