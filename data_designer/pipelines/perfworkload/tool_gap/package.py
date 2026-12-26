"""Assemble tool definitions, resources and workloads for each input format."""

from __future__ import annotations

import re

from base.provenance import content_digest

from .._common import JOB_SCHEMA, _check_fields, _only_keys, _require, _seconds, _text
from ..swebench_seed_data import load_swebench_snapshot
from ..tokenization import (
    load_profile,
)
from .corpus import (
    MAX_WORKLOAD_ID_LENGTH,
    cell_key,
    coverage_report,
    generate_cases,
    load_corpus,
    normalize_plan,
)
from .tool_gap import generate

SCENARIO = "tool_gap"
CAPABILITIES = ["parallel_tool_execution", "tool_latency_honoring"]
REALIZATION = "data_induced"


def _latency_class(seconds):
    if seconds < 1:
        return "fast"
    return "medium" if seconds < 10 else "slow"


def _compile(job, plan=None):
    """Compile explicit cases into workload, tool, resource, and coverage files."""
    scenario_key = "tool_gap"
    _only_keys(job, "schema_version set_id seed cases environment allow_fast_baseline", "job")
    _require(job.get("schema_version") == JOB_SCHEMA, "unsupported job schema")
    _require(type(job.get("allow_fast_baseline", False)) is bool, "allow_fast_baseline must be boolean")
    _text(job.get("set_id"), "set_id")
    seed = job.get("seed")
    _require(type(seed) is int, "seed must be an integer")
    cases = job.get("cases")
    _require(isinstance(cases, list) and cases, "cases must be a nonempty list")
    files, coverage, ids = {}, {}, set()
    latency_classes = []
    for case in cases:
        _require(isinstance(case, dict), "expected case object")
        case_keys = "workload_id task_text context context_repetitions rounds tools"
        if plan is not None:
            case_keys += " tokenizer_profile context_tokens result_token_target source"
        _only_keys(case, case_keys, "case")
        case_id = case.get("workload_id")
        _require(
            isinstance(case_id, str)
            and len(case_id) <= MAX_WORKLOAD_ID_LENGTH
            and re.fullmatch(r"[a-z0-9][a-z0-9._-]*", case_id),
            "invalid workload_id",
        )
        _require(case_id not in ids, f"duplicate workload_id: {case_id}")
        ids.add(case_id)
        rounds = case.get("rounds", 1)
        _require(type(rounds) is int and rounds >= 1, "rounds must be a positive integer")
        tools = case.get("tools")
        _require(isinstance(tools, list) and len(tools) >= 2, "tool_gap requires at least two tools")
        names, durations, refs = [], [], []
        fixture_sizes = {}
        for tool in tools:
            _require(isinstance(tool, dict), "expected tool object")
            tool_keys = "name description latency_seconds result parameters sample_arguments"
            if plan is not None:
                tool_keys += " result_tokens"
            _only_keys(tool, tool_keys, "tool")
            name = tool.get("name")
            _require(
                isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", name),
                "invalid tool name",
            )
            _require(name not in names, f"duplicate tool name: {name}")
            delay = _seconds(tool.get("latency_seconds"), "latency_seconds", 120)
            fixture = {"content": _text(tool.get("result"), "tool result")}
            digest = content_digest(fixture)
            files[f"resources/{digest.removeprefix('sha256:')}.json"] = fixture
            tool_id = f"{case_id}.{name}"
            tool_path = f"tools/{tool_id}.json"
            _require(tool_path not in files, f"duplicate tool_id: {tool_id}")
            result_fixture = {"content_ref": digest}
            parameters = tool.get(
                "parameters", {"type": "object", "properties": {}, "additionalProperties": False}
            )
            if plan is not None:
                fixture_sizes[tool_id] = result_fixture["token_count"] = tool["result_tokens"]
            files[tool_path] = {
                "schema_version": "agent-workload-tool-v1",
                "tool_id": tool_id,
                "name": name,
                "description": _text(tool.get("description"), "tool description"),
                "parameters": parameters,
                "latency": {
                    "mode": "fixed",
                    "seconds": delay,
                    "class": _latency_class(delay),
                    "p50_seconds": delay,
                    "p99_seconds": delay,
                },
                "timeout_seconds": delay + 5,
                "independence": {"depends_on": []},
                "result": {"kind": "fixture_set", "fixtures": [result_fixture]},
            }
            files[tool_path]["sample_arguments"] = tool.get("sample_arguments", {})
            tool_arguments(files[tool_path])
            names.append(name)
            durations.append(delay)
            refs.append({"tool_ref": tool_id})
        width = len(names)
        gap = _latency_class(max(durations))
        _require(
            gap != "fast" or job.get("allow_fast_baseline") is True, "fast gaps require allow_fast_baseline"
        )
        task = _text(case.get("task_text"), "task_text")
        context = _text(case.get("context"), "context")
        repetitions = case.get("context_repetitions", 1)
        _require(
            type(repetitions) is int and 1 <= repetitions <= 2048,
            "context_repetitions must be an integer between 1 and 2048",
        )
        if repetitions > 1:
            context = "\n\n".join(f"Archive entry {i + 1}\n{context}" for i in range(repetitions))
        workload = {
            "schema_version": "agent-workload-v1",
            "workload_id": case_id,
            "scenario": scenario_key,
            "task": {
                "task_id": case_id,
                "task_text": task,
                "tools_available": names,
                "initial_messages": [
                    {"role": "system", "content": context},
                    {"role": "user", "content": task},
                ],
            },
            "tools": refs,
            "structure": {
                "kind": "tool_gap",
                "gap_class": gap,
                "rounds": rounds,
                "parallel_intent": {
                    "min_parallel_calls": width,
                    "max_parallel_calls": width,
                    "independent": True,
                },
            },
            "load_hypothesis": {"parallel_calls": width, "gap_class": gap, "turns": rounds},
            "sampling": {"seed": seed},
        }
        if plan is None:
            cell = f"width={width},gap={gap},rounds={rounds}"
        else:
            target = case["result_token_target"]
            _require(
                target * 0.95 <= max(fixture_sizes.values()) <= target, "token_budget_mismatch: tool results"
            )
            cell = cell_key(width, gap, rounds, target)
            workload["tokenizer_profile"] = case["tokenizer_profile"]
            workload["structure"]["result_tokens"] = fixture_sizes
            workload["structure"]["induction"] = {
                "task_phrasing": "simultaneous_independent_lookups",
                "tool_description_phrasing": "independent_of_other_tools",
                "no_shared_parameters": True,
            }
            workload["load_hypothesis"]["context_tokens"] = case["context_tokens"]
            workload["metadata"] = {"cell": cell, "source": case["source"], "result_token_target": target}
        workload["content_digest"] = content_digest(workload)
        files[f"workloads/{case_id}.json"] = workload
        coverage[cell] = coverage.get(cell, 0) + 1
        latency_classes.append(gap)
    files["coverage.json"] = (
        {scenario_key: coverage}
        if plan is None
        else coverage_report(plan, job["set_id"], coverage, latency_classes)
    )
    return files, len(ids)


def _compile_grid(set_id, seed, generation, tokenizer):
    """Expand a seeded generation plan and embed the assets needed to rebuild it."""
    _only_keys(generation, "scenarios coverage corpus", "generation")
    plan = normalize_plan(generation["scenarios"], generation["coverage"])
    _text(set_id, "set_id")
    _require(type(seed) is int, "seed must be an integer")
    try:
        cases = generate_cases(plan, generation["corpus"], tokenizer, seed)
    except (KeyError, IndexError) as error:
        raise ValueError(f"invalid tool_gap corpus field or template placeholder: {error}") from error
    files, count = _compile(
        {
            "schema_version": JOB_SCHEMA,
            "set_id": set_id,
            "seed": seed,
            "cases": cases,
            "allow_fast_baseline": plan["scenarios"]["tool_gap"]["allow_fast_baseline"],
        },
        plan,
    )
    profile_id = tokenizer["profile"]["profile_id"]
    files["generation/tool_gap.json"] = {
        **plan,
        "corpus": generation["corpus"],
    }
    files[f"tokenizers/{profile_id}.json"] = tokenizer
    for value in files.values():
        _check_fields(value)
    return files, count, [profile_id]


def _compile_swebench(recipe, asset, seed, set_id):
    """Package all issue workloads with a shared tokenizer and resource inventory."""
    cases, cells = zip(*generate(recipe["swebench_verified"], seed, asset))
    job = {"schema_version": JOB_SCHEMA, "set_id": set_id, "seed": seed, "cases": list(cases)}
    files, count = _compile(job)
    profile = asset["profile"]["profile_id"]
    files[f"generation/{SCENARIO}.json"] = recipe
    files[f"tokenizers/{profile}.json"] = asset
    files["coverage.json"] = {"count": count, "cells": list(cells)}
    for cell in cells:
        work = files[f"workloads/{cell['workload_id']}.json"]
        work["metadata"] = {k: v for k, v in cell.items() if k != "workload_id"}
        work["tokenizer_profile"] = profile
        work.pop("content_digest")
        work["content_digest"] = content_digest(work)
    return files, count, [profile], {}


def build_files(job, root):
    if "harbor_repo" in job.get("input", {}):
        _require(
            job["schema_version"] == JOB_SCHEMA and job["scenarios"] == {SCENARIO: {"enabled": True}},
            "expected a single enabled tool_gap scenario",
        )
        recipe = load_swebench_snapshot(job["input"], root)
        return _compile_swebench(
            recipe, load_profile(job["tokenizer_profiles"], root), job["seed"], job["set_id"]
        )

    if "scenarios" not in job:
        files, count = _compile(job)
        fields = {"allow_fast_baseline": True} if job.get("allow_fast_baseline") is True else {}
        return files, count, [], fields
    _only_keys(
        job, "schema_version set_id seed environment scenarios input tokenizer_profiles coverage", "job"
    )
    _require(job.get("schema_version") == JOB_SCHEMA, "unsupported job schema")
    plan = normalize_plan(job["scenarios"], job.get("coverage", {}))
    corpus = load_corpus(job.get("input"), root)
    tokenizer = load_profile(job.get("tokenizer_profiles"), root)
    generation = {**plan, "corpus": corpus}
    files, count, profiles = _compile_grid(job.get("set_id"), job.get("seed"), generation, tokenizer)
    return files, count, profiles, {}


def tool_arguments(tool):
    """Validate and return the tool inputs stored in the package."""
    schema = tool["parameters"]
    _require(isinstance(schema, dict), "invalid tool parameters")
    required = schema.get("required", [])
    properties = schema.get("properties")
    _require(
        schema.get("type") == "object"
        and schema.get("additionalProperties") is False
        and isinstance(required, list)
        and isinstance(properties, dict)
        and all(isinstance(key, str) for key in required)
        and set(required) == properties.keys()
        and all(isinstance(prop, dict) and prop.get("type") == "string" for prop in properties.values()),
        "invalid tool parameters",
    )
    arguments = tool.get("sample_arguments")
    _require(
        isinstance(arguments, dict)
        and arguments.keys() == properties.keys()
        and all(isinstance(value, str) and value for value in arguments.values()),
        "invalid sample_arguments",
    )
    return arguments
