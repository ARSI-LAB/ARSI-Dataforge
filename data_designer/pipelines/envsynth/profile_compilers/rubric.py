"""Shared answer-rubric compilation for Gym profile projections.

The rubric wire shape is independent of terminal execution. Both neutral and
terminal compilers use this module so the portable result contract does not
accidentally depend on a command allowlist or submission path.
"""

from __future__ import annotations

from typing import Any, Mapping

from data_designer.pipelines.envsynth.profile_compilers.base import ProfileCompileError


_RUBRIC_CONFIG_KEYS = frozenset(
    {"required_fields", "fields", "pass_score", "abstain", "gate"}
)
_RUBRIC_FIELD_TYPES = frozenset({"exact", "set"})


def _virtual_path(value: Any, label: str, *, context: str) -> str:
    if not isinstance(value, str) or not value.startswith("/"):
        raise ProfileCompileError(
            f"{context} {label} must be an absolute virtual path"
        )
    if value != "/" and any(
        part in ("", ".", "..") for part in value.split("/")[1:]
    ):
        raise ProfileCompileError(
            f"{context} {label} must not contain empty or .. components"
        )
    return value


def _rubric_payload(
    task: Any,
    expected: Mapping[str, str],
    *,
    context: str = "terminal",
) -> dict[str, Any]:
    if len(expected) != 1:
        raise ProfileCompileError(
            f"{context} rubric task {task.task_id!r} requires exactly one expected file"
        )
    gold = task.gold_solution
    if not isinstance(gold, Mapping) or not gold:
        raise ProfileCompileError(
            f"{context} rubric task {task.task_id!r} requires gold_solution"
        )
    path = next(iter(expected))
    config = task.metadata.get("rubric")
    if config is None:
        raise ProfileCompileError(
            f"{context} rubric task {task.task_id!r} requires an explicit "
            "metadata.rubric config with typed fields and pass_score; "
            "the legacy implicit fuzzy rubric path has been retired"
        )
    return _rubric_payload_from_config(
        task.task_id, path, gold, config, context=context
    )


def _rubric_payload_from_config(
    task_id: str,
    path: str,
    gold: Mapping[str, Any],
    config: Any,
    *,
    context: str = "terminal",
) -> dict[str, Any]:
    """Compile a neutral per-task rubric config into the Gym wire payload."""

    def _fail(reason: str) -> ProfileCompileError:
        return ProfileCompileError(f"{context} rubric task {task_id!r}: {reason}")

    if not isinstance(config, Mapping):
        raise _fail("metadata.rubric must be an object")
    unknown = sorted(set(config) - _RUBRIC_CONFIG_KEYS)
    if unknown:
        raise _fail(f"metadata.rubric has unknown keys {unknown}")

    required_fields = config.get("required_fields")
    if (
        not isinstance(required_fields, list)
        or not required_fields
        or any(not isinstance(name, str) or not name for name in required_fields)
    ):
        raise _fail("metadata.rubric.required_fields must be a non-empty string list")
    for name in required_fields:
        if name not in gold:
            raise _fail(f"required field {name!r} is missing from gold_solution")

    raw_fields = config.get("fields")
    if not isinstance(raw_fields, Mapping) or not raw_fields:
        raise _fail("metadata.rubric.fields must be a non-empty object")
    fields: dict[str, Any] = {}
    for name, spec in raw_fields.items():
        if not isinstance(name, str) or not name or not isinstance(spec, Mapping):
            raise _fail("metadata.rubric.fields must map names to objects")
        if set(spec) != {"weight", "type"}:
            raise _fail(f"rubric field {name!r} must declare exactly weight/type")
        weight = spec["weight"]
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0:
            raise _fail(f"rubric field {name!r} weight must be a positive number")
        if spec["type"] not in _RUBRIC_FIELD_TYPES:
            raise _fail(
                f"rubric field {name!r} type must be one of {sorted(_RUBRIC_FIELD_TYPES)}"
            )
        if name not in gold:
            raise _fail(f"rubric field {name!r} is missing from gold_solution")
        fields[name] = {
            "reference": gold[name],
            "weight": weight,
            "type": spec["type"],
        }

    pass_score = config.get("pass_score")
    if (
        isinstance(pass_score, bool)
        or not isinstance(pass_score, (int, float))
        or not 0 <= float(pass_score) <= 1
    ):
        raise _fail("metadata.rubric.pass_score must be an explicit number in [0, 1]")

    payload: dict[str, Any] = {
        "path": path,
        "required": {name: gold[name] for name in required_fields},
        "fields": fields,
        "pass_score": pass_score,
    }

    abstain = config.get("abstain")
    if abstain is not None:
        if not isinstance(abstain, Mapping) or set(abstain) != {"field", "value", "floor"}:
            raise _fail("metadata.rubric.abstain must have field/value/floor")
        if abstain["field"] not in fields:
            raise _fail("metadata.rubric.abstain.field must reference a declared field")
        if not isinstance(abstain["value"], str) or not abstain["value"]:
            raise _fail("metadata.rubric.abstain.value must be a non-empty string")
        floor = abstain["floor"]
        if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0 <= floor <= 1:
            raise _fail("metadata.rubric.abstain.floor must be in [0, 1]")
        payload["abstain"] = dict(abstain)

    gate = config.get("gate")
    if gate is not None:
        if not isinstance(gate, Mapping) or set(gate) != {"if_zero", "then_zero"}:
            raise _fail("metadata.rubric.gate must have if_zero/then_zero")
        if gate["if_zero"] not in fields:
            raise _fail("metadata.rubric.gate.if_zero must reference a declared field")
        then_zero = gate["then_zero"]
        if not isinstance(then_zero, list) or not then_zero:
            raise _fail("metadata.rubric.gate.then_zero must be a non-empty list")
        for name in then_zero:
            if name not in fields:
                raise _fail("metadata.rubric.gate.then_zero must reference declared fields")
        payload["gate"] = {"if_zero": gate["if_zero"], "then_zero": list(then_zero)}
    return payload


def _validate_expected_files(
    task_id: str,
    expected: Mapping[str, str],
    *,
    context: str = "terminal",
) -> None:
    if not expected:
        raise ProfileCompileError(
            f"{context} task {task_id!r} requires expected_files "
            "(or verifier_spec.payload.expect_files)"
        )
    for path, content in expected.items():
        _ = _virtual_path(path, f"task {task_id!r} expected path", context=context)
        if not isinstance(content, str):
            raise ProfileCompileError(
                f"{context} task {task_id!r} expected file {path!r} must be text"
            )


__all__ = ["_rubric_payload", "_rubric_payload_from_config", "_validate_expected_files"]
