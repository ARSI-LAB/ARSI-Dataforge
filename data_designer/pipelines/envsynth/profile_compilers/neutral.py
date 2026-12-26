"""Surface-neutral profile compiler.

The neutral profile carries only the task material and answer rubric that are
common to every consumer. Execution-specific files such as replay entries,
allowlists, terminal actions and submission paths are supplied by a consumer
projection and never become part of the neutral package contract.
"""

from __future__ import annotations

from typing import Any

from data_designer.pipelines.envsynth.environment_model import EnvironmentModel
from data_designer.pipelines.envsynth.profile_compilers.base import (
    CompileContext,
    ProfileCompileError,
)
from data_designer.pipelines.envsynth.profile_compilers.rubric import (
    _rubric_payload,
    _validate_expected_files,
)
from data_designer.pipelines.envsynth.redaction import redact_text
from data_designer.pipelines.envsynth.serialization import jsonl_bytes


class NeutralProfileCompiler:
    profile = "neutral"

    def agent_prompt(self, name: str) -> dict[str, str]:
        return {
            "system": (
                "Diagnose the synthetic Ascend environment {} from its public "
                "task evidence. Use only the capabilities projected by the "
                "consumer and return the declared diagnosis object."
            ).format(name),
            "user": (
                "Read the task evidence, explain the most supported root cause, "
                "and submit the final diagnosis in the declared result contract."
            ),
        }

    def build_files(
        self, model: EnvironmentModel, context: CompileContext
    ) -> dict[str, bytes]:
        del context
        snapshot_rows = [
            {'path': item.path, 'content': item.content}
            for item in model.workspace
        ]
        return {"fs/snapshot.jsonl": jsonl_bytes(snapshot_rows)}

    def build_tasks(
        self,
        model: EnvironmentModel,
        context: CompileContext,
        *,
        fingerprint: str,
    ) -> list[dict[str, Any]]:
        allowed_paths = tuple(sorted(item.path for item in model.workspace))
        rows: list[dict[str, Any]] = []
        for task in model.tasks:
            expected = dict(task.expected_files)
            _validate_expected_files(task.task_id, expected, context="neutral")
            goal = task.instruction.strip()
            if not goal:
                goal = str(task.metadata.get("goal") or "").strip()
            if not goal:
                raise ProfileCompileError(
                    f"neutral task {task.task_id!r} requires a non-empty goal/instruction"
                )
            payload = _rubric_payload(task, expected, context="neutral")
            payload.pop("path", None)
            for spec in payload["fields"].values():
                spec.pop("reference", None)
            rows.append(
                {
                    "task_id": task.task_id,
                    "env_release": {
                        "ref_id": context.ref_id,
                        "fingerprint": fingerprint,
                    },
                    "goal": redact_text(goal, allowed_paths=allowed_paths),
                    "success_check": {
                        "verifier_spec": {
                            "kind": "answer_rubric",
                            "payload": payload,
                        }
                    },
                    "max_steps": (
                        context.max_steps if task.max_steps is None else task.max_steps
                    ),
                    "seed": context.seed if task.seed is None else task.seed,
                }
            )
        return rows

    def projection_report(self, model: EnvironmentModel) -> dict[str, Any]:
        return {
            "schemaVersion": "gym-projection-report-v1",
            "profile": self.profile,
            "projected": {
                "workspace": "fs/snapshot.jsonl",
                "verifier": "answer_rubric",
            },
            "auditOnly": [
                "terminal_projection",
                "replay",
                "write_action",
                "command_allowlist",
            ],
            "details": {"workspaceFiles": len(model.workspace)},
        }


__all__ = ["NeutralProfileCompiler"]
