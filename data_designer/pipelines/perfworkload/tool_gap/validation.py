"""Verify tool-gap fixtures, coverage and deterministic rebuilds."""

from __future__ import annotations

import re

from base.provenance import canonical_json, content_digest

from .._common import JOB_SCHEMA, _require, _seconds, _text
from ..swebench_seed_data import issue_source, validate_snapshot
from ..tokenization import (
    validate_profile,
)
from .corpus import cell_key, coverage_report, normalize_plan
from .package import (
    SCENARIO,
    _compile,
    _compile_grid,
    _compile_swebench,
    _latency_class,
    tool_arguments,
)
from .tool_gap import sampled_cells


def _check_tool(tool, tool_id, files, referenced):
    """Validate a tool fixture and record the resource it references."""
    _require(
        tool["schema_version"] == "agent-workload-tool-v1"
        and tool["tool_id"] == tool_id
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", tool["name"])
        and tool["independence"] == {"depends_on": []},
        "invalid tool declaration",
    )
    _text(tool["description"], "tool description")
    delay = _seconds(tool["latency"]["seconds"], "latency_seconds", 120)
    _require(
        tool["latency"]
        == {
            "mode": "fixed",
            "class": _latency_class(delay),
            "seconds": delay,
            "p50_seconds": delay,
            "p99_seconds": delay,
        }
        and tool["timeout_seconds"] == delay + 5,
        "invalid tool timing",
    )
    result = tool["result"]
    _require(
        result["kind"] == "fixture_set" and len(result["fixtures"]) == 1,
        "invalid tool result",
    )
    fixture = result["fixtures"][0]
    digest = fixture["content_ref"]
    path = f"resources/{digest.removeprefix('sha256:')}.json"
    if path not in referenced:
        resource = files[path]
        _require(
            resource.keys() == {"content"} and content_digest(resource) == digest,
            "invalid fixture digest",
        )
        _text(resource["content"], "tool result")
        referenced.add(path)
    tool_arguments(tool)
    return delay, fixture.get("token_count")


def _verify_structure(manifest, files):
    """Check the stored graph and its coverage without generating text or counting tokens."""
    scenario_key = "tool_gap"
    _text(manifest["set_id"], "set_id")
    _require(type(manifest["seed"]) is int, "invalid seed")
    referenced = {"coverage.json"}
    plan = None
    profiles = manifest.get("tokenizer_profiles", [])
    recipe = files.get(f"generation/{SCENARIO}.json", {})
    harbor = "swebench_verified" in recipe
    if harbor:
        issues = validate_snapshot(recipe)
        _require(
            isinstance(profiles, list) and len(profiles) == 1,
            "expected one tokenizer profile",
        )
        profile = _text(profiles[0], "tokenizer profile")
        profile_path = f"tokenizers/{profile}.json"
        _require(profile_path in files, "missing tokenizer asset")
        validate_profile(files[profile_path])
        _require(
            files[profile_path]["profile"]["profile_id"] == profile,
            "invalid tokenizer reference",
        )
        referenced.update([f"generation/{SCENARIO}.json", profile_path])
        expected_cells = {
            row["workload_id"]: dict(row, source=issue_source(issue))
            for row, issue in sampled_cells(issues, manifest["seed"])
        }
        seen = set()
    elif profiles:
        _require(
            isinstance(profiles, list) and len(profiles) == 1,
            "expected one tokenizer profile",
        )
        recipe_path = f"generation/{scenario_key.lower()}.json"
        profile_path = f"tokenizers/{profiles[0]}.json"
        recipe = files[recipe_path]
        _require(
            recipe["scenarios"].keys() == {scenario_key},
            "inconsistent generation recipe",
        )
        plan = normalize_plan(recipe["scenarios"], recipe["coverage"])
        validate_profile(files[profile_path])
        _require(
            files[profile_path]["profile"]["profile_id"] == profiles[0],
            "invalid tokenizer reference",
        )
        referenced.update([recipe_path, profile_path])
    allow_fast = (
        plan["scenarios"]["tool_gap"]["allow_fast_baseline"]
        if plan
        else manifest.get("allow_fast_baseline", False)
    )
    _require(type(allow_fast) is bool, "allow_fast_baseline must be boolean")
    counts, gaps = {}, []
    for path, work in files.items():
        if not path.startswith("workloads/"):
            continue
        case_id = work["workload_id"]
        _require(
            path == f"workloads/{case_id}.json"
            and work["scenario"] == scenario_key
            and work["schema_version"] == "agent-workload-v1"
            and work["sampling"] == {"seed": manifest["seed"]}
            and work["content_digest"]
            == content_digest({k: v for k, v in work.items() if k != "content_digest"}),
            "invalid workload identity",
        )
        referenced.add(path)
        task = work["task"]
        messages = task["initial_messages"]
        _require(
            task["task_id"] == case_id
            and [msg["role"] for msg in messages] == ["system", "user"]
            and messages[1]["content"] == task["task_text"],
            "invalid initial messages",
        )
        for msg in messages:
            _text(msg["content"], "message content")
        names, durations, sizes = [], [], {}
        for ref in work["tools"]:
            tool_id = ref["tool_ref"]
            tool_path = f"tools/{tool_id}.json"
            tool = files[tool_path]
            _require(
                tool_id == f"{case_id}.{tool['name']}" and tool_path not in referenced,
                "invalid tool reference",
            )
            referenced.add(tool_path)
            delay, size = _check_tool(tool, tool_id, files, referenced)
            names.append(tool["name"])
            durations.append(delay)
            if size is not None:
                _require(type(size) is int and size > 0, "invalid result token count")
                sizes[tool_id] = size
        width = len(names)
        _require(
            width >= 2 and names == task["tools_available"], "invalid available tools"
        )
        gap = _latency_class(max(durations))
        _require(gap != "fast" or allow_fast, "fast gaps require allow_fast_baseline")
        structure = work["structure"]
        rounds = structure["rounds"]
        _require(
            type(rounds) is int
            and rounds >= 1
            and structure["kind"] == "tool_gap"
            and structure["gap_class"] == gap
            and structure["parallel_intent"]
            == {
                "min_parallel_calls": width,
                "max_parallel_calls": width,
                "independent": True,
            },
            "invalid parallel tool group",
        )
        hypothesis = {"parallel_calls": width, "gap_class": gap, "turns": rounds}
        if harbor:
            _require(
                case_id in expected_cells and case_id not in seen,
                "unexpected tool_gap case",
            )
            seen.add(case_id)
            row = expected_cells[case_id]
            meta = work["metadata"]
            _require(isinstance(meta, dict), "invalid tool_gap metadata")
            initial, result = meta.get("initial_tokens"), meta.get("result_tokens")
            _require(
                type(initial) is int and initial > 0 and type(result) is int,
                "invalid token counts",
            )
            row.update(initial_tokens=initial, result_tokens=result)
            expected_meta = {k: v for k, v in row.items() if k != "workload_id"}
            _require(
                (width, max(durations), rounds)
                == (row["parallel_width"], row["gap_seconds"], row["rounds"])
                and canonical_json(meta) == canonical_json(expected_meta)
                and 0.95 * row["result_token_target"]
                <= meta["result_tokens"]
                <= row["result_token_target"]
                and work["tokenizer_profile"] == profile,
                "invalid tool_gap parameters",
            )
            cell = case_id
        elif plan:
            target = work["metadata"]["result_token_target"]
            scenario = plan["scenarios"]["tool_gap"]
            grid = scenario["grid"]
            _require(
                width in grid["parallel_width"]
                and gap in grid["latency_class"]
                and rounds in grid["rounds"]
                and target in grid["result_tokens"],
                "workload outside coverage grid",
            )
            cell = cell_key(width, gap, rounds, target)
            context_size = work["load_hypothesis"]["context_tokens"]
            _require(
                type(context_size) is int
                and scenario["context_tokens"] * 0.95
                <= context_size
                <= scenario["context_tokens"]
                and work["metadata"]["cell"] == cell
                and work["tokenizer_profile"] == profiles[0]
                and len(sizes) == width
                and structure["result_tokens"] == sizes
                and target * 0.95 <= max(sizes.values()) <= target,
                "invalid workload token declarations",
            )
            hypothesis["context_tokens"] = context_size
        else:
            cell = f"width={width},gap={gap},rounds={rounds}"
        _require(work["load_hypothesis"] == hypothesis, "invalid load hypothesis")
        counts[cell] = counts.get(cell, 0) + 1
        gaps.append(gap)
    _require(
        bool(gaps) and manifest["counts"] == {scenario_key: len(gaps)},
        "invalid workload counts",
    )
    expected = (
        coverage_report(plan, manifest["set_id"], counts, gaps)
        if plan
        else {scenario_key: counts}
    )
    if harbor:
        _require(seen == expected_cells.keys(), "incomplete tool_gap grid")
        expected = {
            "count": len(expected_cells),
            "cells": list(expected_cells.values()),
        }
    _require(
        canonical_json(files["coverage.json"]) == canonical_json(expected),
        "invalid tool_gap generated data or coverage",
    )
    _require(referenced == files.keys(), "unreferenced package files")


def _verify_rebuild(manifest, files):
    """Recompile the tool-gap package and compare its contents and coverage."""
    scenario_key = "tool_gap"
    profiles = manifest.get("tokenizer_profiles", [])
    recipe_path = f"generation/{scenario_key.lower()}.json"
    if "swebench_verified" in files.get(recipe_path, {}):
        expected, _, checked_profiles, _ = _compile_swebench(
            files[recipe_path],
            files[f"tokenizers/{profiles[0]}.json"],
            manifest["seed"],
            manifest["set_id"],
        )
        _require(
            profiles == checked_profiles and expected == files,
            "tool_gap package differs from deterministic rebuild",
        )
        return
    if profiles or recipe_path in files:
        _require(
            isinstance(profiles, list) and len(profiles) == 1,
            "expected one tool_gap tokenizer profile",
        )
        expected, count, checked_profiles = _compile_grid(
            manifest["set_id"],
            manifest["seed"],
            files[recipe_path],
            files[f"tokenizers/{profiles[0]}.json"],
        )
        _require(
            profiles == checked_profiles
            and canonical_json(expected) == canonical_json(files)
            and manifest.get("counts") == {scenario_key: count},
            "invalid tool_gap generated data or coverage",
        )
        return
    # Recompile the verified fixtures to check all references and derived fields.
    cases = []
    for name, work in files.items():
        if not name.startswith("workloads/"):
            continue
        tools = []
        for ref in work["tools"]:
            tool = files[f"tools/{ref['tool_ref']}.json"]
            digest = tool["result"]["fixtures"][0]["content_ref"].removeprefix(
                "sha256:"
            )
            tools.append(
                {
                    "name": tool["name"],
                    "description": tool["description"],
                    "latency_seconds": tool["latency"]["seconds"],
                    "parameters": tool["parameters"],
                    "sample_arguments": tool["sample_arguments"],
                    "result": files[f"resources/{digest}.json"]["content"],
                }
            )
        cases.append(
            {
                "workload_id": work["workload_id"],
                "rounds": work["structure"]["rounds"],
                "context": work["task"]["initial_messages"][0]["content"],
                "task_text": work["task"]["task_text"],
                "tools": tools,
            }
        )
    expected, count = _compile(
        {
            "schema_version": JOB_SCHEMA,
            "set_id": manifest["set_id"],
            "seed": manifest["seed"],
            "cases": cases,
            "allow_fast_baseline": manifest.get("allow_fast_baseline", False),
        }
    )
    _require(
        canonical_json(expected) == canonical_json(files)
        and manifest.get("counts") == {scenario_key: count},
        "invalid tool_gap structure or coverage",
    )


def verify(manifest, files, *, deep=False):
    _verify_structure(manifest, files)
    if deep:
        _verify_rebuild(manifest, files)
