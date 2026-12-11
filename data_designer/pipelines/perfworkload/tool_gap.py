"""Generate, package, and verify A1 tool-gap workloads."""

from __future__ import annotations

import itertools
import json
import random
import re
from collections import Counter

from base.provenance import canonical_json, content_digest

from ._common import JOB_SCHEMA, _check_fields, _only_keys, _require, _seconds, _text
from .tokenization import load_profile, local_path, text_digest, token_counter, validate_profile


SCENARIO = "tool_gap"
CAPABILITIES = ["parallel_tool_execution", "tool_latency_honoring"]
REALIZATION = "data_induced"
GENERATOR_VERSION = 3  # Derives grid case IDs from the corpus manifest.

GRID = {
    "parallel_width": (2, 4, 8),
    "latency_class": ("medium", "slow"),
    "rounds": (2,),
    "result_tokens": (1024, 8192),
}
ALLOWED_GRID = {**GRID, "latency_class": ("fast", "medium", "slow"),
                "rounds": (1, 2, 4), "result_tokens": (1024, 8192, 32768)}
LATENCIES = (0.3, 0.5, 2.0, 3.0, 1.5, 2.5, 0.4, 1.2)
LONGEST = {"fast": 0.8, "medium": 6.0, "slow": 20.0}
MAX_WORKLOAD_ID_LENGTH = 80


def _keys(value, required, optional=()):
    _require(isinstance(value, dict) and set(required) <= value.keys()
             and value.keys() <= set(required) | set(optional), f"invalid tool_gap configuration, expected {required}")


def load_corpus(input_config, root):
    """Load the corpus text and its provenance from a local manifest."""
    _keys(input_config, ("corpus_manifest",))
    manifest_path = local_path(root, input_config["corpus_manifest"])
    manifest = json.loads(manifest_path.read_bytes())
    _keys(manifest, ("schema_version", "documents"))
    _require(manifest["schema_version"] == "agent-workload-content-v1", "unsupported corpus schema")
    documents = manifest["documents"]
    _require(isinstance(documents, list) and len(documents) == 1,
             "tool_gap requires one corpus document")
    document = documents[0]
    _keys(document, ("content_id", "path", "sha256", "license", "source"))
    text = local_path(manifest_path.parent, document["path"]).read_bytes().decode("utf-8")
    asset = {key: value for key, value in document.items() if key != "path"}
    return {**asset, "text": text}


def normalize_plan(scenarios, coverage):
    """Validate the tool-gap grid and resolve its coverage defaults."""
    _keys(scenarios, ("tool_gap",))
    scenario = scenarios["tool_gap"]
    _keys(scenario, ("enabled",), ("grid", "context_tokens", "allow_fast_baseline"))
    _require(scenario["enabled"] is True, "tool_gap must be enabled")
    requested = scenario.get("grid", {})
    _keys(requested, (), GRID)
    grid = {}
    for key, default in GRID.items():
        values = requested.get(key, list(default))
        allowed = ALLOWED_GRID[key]
        _require(isinstance(values, list) and values
                 and all(type(value) is type(allowed[0]) and value in allowed for value in values)
                 and len(set(values)) == len(values), f"invalid tool_gap grid axis: {key}")
        grid[key] = sorted(values, key=allowed.index)
    allow_fast = scenario.get("allow_fast_baseline", False)
    _require(type(allow_fast) is bool and (allow_fast or "fast" not in grid["latency_class"]),
             "fast gaps require allow_fast_baseline")
    context_tokens = scenario.get("context_tokens", 4096)
    _require(type(context_tokens) is int and 1024 <= context_tokens <= 32768,
             "context_tokens must be an integer between 1024 and 32768")
    _keys(coverage, (), ("require_complete", "min_per_cell"))
    complete = coverage.get("require_complete", True)
    minimum = coverage.get("min_per_cell", 1)
    _require(type(complete) is bool and type(minimum) is int and minimum >= 1,
             "invalid tool_gap coverage configuration")
    return {
        "scenarios": {"tool_gap": {"enabled": True, "grid": grid, "context_tokens": context_tokens,
                             "allow_fast_baseline": allow_fast}},
        "coverage": {"require_complete": complete, "min_per_cell": minimum},
    }


def cell_key(width, gap, rounds, result_tokens):
    return f"width={width}|latency={gap}|rounds={rounds}|result_tokens={result_tokens}"


def _cells(plan):
    grid = plan["scenarios"]["tool_gap"]["grid"]
    return itertools.product(*(grid[key] for key in GRID))


def coverage_report(plan, set_id, actual, latency):
    """Summarize generated cases against the requested grid and latency classes."""
    minimum = plan["coverage"]["min_per_cell"]
    expected = {cell_key(*cell): minimum for cell in _cells(plan)}
    missing = sorted(key for key, count in expected.items() if actual.get(key, 0) < count)
    _require(not (plan["coverage"]["require_complete"] and missing), f"coverage_gap: {missing}")
    return {
        "schema_version": "agent-workload-coverage-v1",
        "set_id": set_id,
        "scenarios": {"tool_gap": {"planned_cells": expected, "cells": dict(actual), "missing": missing,
                             "status": "incomplete" if missing else "complete"}},
        "realization": {"tool_gap": "data_induced"},
        "latency_bins": {"tool_gap": dict(Counter(latency))},
    }


def _read_corpus(asset):
    _keys(asset, ("content_id", "sha256", "license", "source", "text"))
    _require(all(isinstance(asset[key], str) and asset[key].strip() for key in asset),
             "corpus provenance must be nonempty")
    _require(text_digest(asset["text"]) == asset["sha256"], "corpus_digest_mismatch")
    corpus = json.loads(asset["text"])
    _keys(corpus, ("task_template", "context_template", "history_templates", "tools"))
    for key in ("task_template", "context_template"):
        _require(isinstance(corpus[key], str) and corpus[key].strip(), f"invalid corpus {key}")
    history = corpus["history_templates"]
    _require(isinstance(history, list) and history and all(isinstance(line, str) and line.strip() for line in history),
             "corpus requires nonempty history templates")
    tools = corpus["tools"]
    _require(isinstance(tools, list) and len(tools) == len(LATENCIES), "corpus requires eight tools")
    parameters = set()
    for tool in tools:
        _keys(tool, ("name", "description", "parameter", "parameter_description", "title", "details"))
        for key in ("name", "description", "parameter", "parameter_description", "title"):
            _require(isinstance(tool[key], str) and tool[key].strip(), f"invalid corpus tool {key}")
        _require(tool["parameter"] not in parameters, "tool_gap tool parameter names must be distinct")
        parameters.add(tool["parameter"])
        details = tool["details"]
        _require(isinstance(details, list) and details
                 and all(isinstance(detail, str) and detail.strip() for detail in details),
                 "corpus tool requires fixture details")
    return corpus


def _fit(render, count, target, minimum_ratio=0.95):
    """Choose complete records and verify the resulting text against the token budget."""
    lower = 0
    upper = 1
    while upper < 32768 and count(render(upper)) <= target:
        lower = upper
        upper *= 2
    while lower + 1 < upper:
        middle = (lower + upper) // 2
        if count(render(middle)) <= target:
            lower = middle
        else:
            upper = middle
    text = render(lower)
    size = count(text)
    _require(target * minimum_ratio <= size <= target, f"token_budget_mismatch: target={target}, actual={size}")
    return text, size


def _make_tool(tool, identifier, delay, target, count, rng):
    """Build a fixed tool fixture, fitting its result text when a token target is set."""
    parameter = tool["parameter"]
    details = tool["details"]
    offset = rng.randrange(len(details))

    def render(size):
        return canonical_json({
            parameter: identifier,
            "report": tool["title"],
            "observations": [
                {
                    "check_id": f"CHK-{index + 1:05d}",
                    "outcome": "needs_review" if (index + offset) % 11 == 0 else "passed",
                    "detail": details[(index + offset) % len(details)],
                }
                for index in range(size)
            ],
        })

    result, result_tokens = _fit(render, count, target, minimum_ratio=0.90 if target == 512 else 0.95)
    return {
        "name": tool["name"],
        "description": f'{tool["description"]} This source is independent of the other tools.',
        "latency_seconds": delay,
        "result": result,
        "sample_arguments": {parameter: identifier},
        "parameters": {
            "type": "object",
            "properties": {parameter: {"type": "string", "description": tool["parameter_description"]}},
            "required": [parameter],
            "additionalProperties": False,
        },
        "result_tokens": result_tokens,
    }


def _case_suffix(width, gap, rounds, result_tokens, number):
    seconds = LONGEST[gap]
    wait = f"{seconds:g}s" if seconds >= 1 else f"{seconds * 1000:g}ms"
    round_unit = "round" if rounds == 1 else "rounds"
    return (f"_{width}-tools_wait-{wait}_{rounds}-{round_unit}"
            f"_result-{result_tokens}-tokens_case-{number:03d}")


def _corpus_prefix(content_id, limit):
    if len(content_id) <= limit and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", content_id):
        return content_id
    # Preserve the original ID in metadata. Distinguish IDs that shorten to the same filename.
    slug = re.sub(r"[^a-z0-9]+", "-", content_id.lower()).strip("-") or "corpus"
    digest = text_digest(content_id).removeprefix("sha256:")[:10]
    return f"{slug[:limit - len(digest) - 1].rstrip('-')}-{digest}"


def generate_cases(plan, corpus_asset, tokenizer_asset, seed):
    """Expand the tool-gap grid into deterministic cases from a corpus and seed."""
    corpus = _read_corpus(corpus_asset)
    count = token_counter(tokenizer_asset)
    profile_id = tokenizer_asset["profile"]["profile_id"]
    scenario = plan["scenarios"]["tool_gap"]
    last = plan["coverage"]["min_per_cell"]
    longest_suffix = max(len(_case_suffix(*cell, last)) for cell in _cells(plan))
    prefix = _corpus_prefix(corpus_asset["content_id"], MAX_WORKLOAD_ID_LENGTH - longest_suffix)
    cases = []
    for width, gap, rounds, result_tokens in _cells(plan):
        cell = cell_key(width, gap, rounds, result_tokens)
        for instance in range(plan["coverage"]["min_per_cell"]):
            rng = random.Random(f"{seed}:tool_gap:{cell}:{instance}")
            release = f"REL-{rng.randrange(100000, 1000000)}"
            project = f"Atlas-{rng.randrange(100, 1000)}"
            version = f"v{rng.randrange(2, 6)}.{rng.randrange(1, 9)}.0"
            tools = corpus["tools"][:width]
            inputs = [f'{tool["parameter"]}={release}-{index + 1}' for index, tool in enumerate(tools)]
            parameters = ", ".join(inputs)
            context_header = corpus["context_template"].format(project=project, release=release, version=version,
                                                        inputs=parameters)
            history = corpus["history_templates"]
            offset = rng.randrange(len(history))

            def render_context(size):
                return "\n".join([context_header, *(
                    history[(offset + index) % len(history)].format(
                        project=project, release=release, item=index + 1, version=version
                    ) for index in range(size)
                )])

            context, context_size = _fit(render_context, count, scenario["context_tokens"])
            specs = []
            for index, tool in enumerate(tools):
                delay = LONGEST[gap] if index == 1 else LATENCIES[index]
                if gap == "fast" and index != 1:
                    delay = min(delay, 0.7)
                specs.append(_make_tool(tool, inputs[index].split("=", 1)[1], delay,
                                        result_tokens if index == 1 else 512, count, rng))
            task_text = corpus["task_template"].format(
                project=project, release=release, version=version, inputs=parameters,
                sources=", ".join(tool["name"] for tool in specs), rounds=rounds,
            )
            number = instance + 1
            workload_id = prefix + _case_suffix(width, gap, rounds, result_tokens, number)
            cases.append({
                "workload_id": workload_id,
                "task_text": task_text,
                "context": context,
                "context_tokens": context_size,
                "rounds": rounds,
                "tools": specs,
                "tokenizer_profile": profile_id,
                "result_token_target": result_tokens,
                "source": {key: corpus_asset[key] for key in ("content_id", "source", "license", "sha256")},
            })
    return cases


def _latency_class(seconds):
    if seconds < 1:
        return "fast"
    return "medium" if seconds < 10 else "slow"


def _compile(job, plan=None):
    """Compile explicit cases into workload, tool, resource, and coverage files."""
    scenario_key = "tool_gap"
    _only_keys(job, "schema_version generator_version set_id seed cases environment allow_fast_baseline", "job")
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
        _require(isinstance(case_id, str) and len(case_id) <= MAX_WORKLOAD_ID_LENGTH
                 and re.fullmatch(r"[a-z0-9][a-z0-9._-]*", case_id),
                 "invalid workload_id")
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
            _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", name),
                     "invalid tool name")
            _require(name not in names, f"duplicate tool name: {name}")
            delay = _seconds(tool.get("latency_seconds"), "latency_seconds", 120)
            fixture = {"content": _text(tool.get("result"), "tool result")}
            digest = content_digest(fixture)
            files[f"resources/{digest.removeprefix('sha256:')}.json"] = fixture
            tool_id = f"{case_id}.{name}"
            tool_path = f"tools/{tool_id}.json"
            _require(tool_path not in files, f"duplicate tool_id: {tool_id}")
            result_fixture = {"content_ref": digest}
            parameters = tool.get("parameters", {"type": "object", "properties": {}, "additionalProperties": False})
            if plan is not None:
                fixture_sizes[tool_id] = result_fixture["token_count"] = tool["result_tokens"]
            files[tool_path] = {
                "schema_version": "agent-workload-tool-v1", "tool_id": tool_id, "name": name,
                "description": _text(tool.get("description"), "tool description"),
                "parameters": parameters,
                "latency": {"mode": "fixed", "seconds": delay, "class": _latency_class(delay),
                            "p50_seconds": delay, "p99_seconds": delay},
                "timeout_seconds": delay + 5, "independence": {"depends_on": []},
                "result": {"kind": "fixture_set", "fixtures": [result_fixture]},
            }
            files[tool_path]["sample_arguments"] = tool.get("sample_arguments", {})
            tool_arguments(files[tool_path])
            names.append(name)
            durations.append(delay)
            refs.append({"tool_ref": tool_id})
        width = len(names)
        gap = _latency_class(max(durations))
        _require(gap != "fast" or job.get("allow_fast_baseline") is True,
                 "fast gaps require allow_fast_baseline")
        task = _text(case.get("task_text"), "task_text")
        context = _text(case.get("context"), "context")
        repetitions = case.get("context_repetitions", 1)
        _require(type(repetitions) is int and 1 <= repetitions <= 2048,
                 "context_repetitions must be an integer between 1 and 2048")
        if repetitions > 1:
            context = "\n\n".join(f"Archive entry {i + 1}\n{context}" for i in range(repetitions))
        workload = {
            "schema_version": "agent-workload-v1", "workload_id": case_id, "scenario": scenario_key,
            "task": {"task_id": case_id, "task_text": task, "tools_available": names,
                     "initial_messages": [{"role": "system", "content": context},
                                          {"role": "user", "content": task}]},
            "tools": refs,
            "structure": {"kind": "tool_gap", "gap_class": gap, "rounds": rounds,
                          "parallel_intent": {"min_parallel_calls": width,
                                              "max_parallel_calls": width, "independent": True}},
            "load_hypothesis": {"parallel_calls": width, "gap_class": gap, "turns": rounds},
            "sampling": {"seed": seed},
        }
        if plan is None:
            cell = f"width={width},gap={gap},rounds={rounds}"
        else:
            target = case["result_token_target"]
            _require(target * 0.95 <= max(fixture_sizes.values()) <= target, "token_budget_mismatch: tool results")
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
        files[f"workloads/{scenario_key}/{case_id}.json"] = workload
        coverage[cell] = coverage.get(cell, 0) + 1
        latency_classes.append(gap)
    files["coverage.json"] = (
        {scenario_key: coverage} if plan is None else coverage_report(
            plan, job["set_id"], coverage, latency_classes)
    )
    return files, len(ids)


def _compile_grid(set_id, seed, generation, tokenizer):
    """Expand a seeded generation plan and embed the assets needed to rebuild it."""
    _only_keys(generation, "scenarios coverage corpus workload_id_version generator_version", "generation")
    plan = normalize_plan(generation["scenarios"], generation["coverage"])
    _text(set_id, "set_id")
    _require(type(seed) is int, "seed must be an integer")
    try:
        cases = generate_cases(plan, generation["corpus"], tokenizer, seed)
    except (KeyError, IndexError) as error:
        raise ValueError(f"invalid tool_gap corpus field or template placeholder: {error}") from error
    files, count = _compile({
        "schema_version": JOB_SCHEMA, "set_id": set_id, "seed": seed, "cases": cases,
        "allow_fast_baseline": plan["scenarios"]["tool_gap"]["allow_fast_baseline"],
    }, plan)
    profile_id = tokenizer["profile"]["profile_id"]
    files["generation/tool_gap.json"] = {
        **plan, "corpus": generation["corpus"],
        "workload_id_version": GENERATOR_VERSION, "generator_version": GENERATOR_VERSION,
    }
    files[f"tokenizers/{profile_id}.json"] = tokenizer
    for value in files.values():
        _check_fields(value)
    return files, count, [profile_id]


def build_files(job, root):
    version = job.get("generator_version", GENERATOR_VERSION)
    _require(type(version) is int and version == GENERATOR_VERSION, "unsupported job generator_version")
    if "scenarios" not in job:
        files, count = _compile(job)
        fields = {"allow_fast_baseline": True} if job.get("allow_fast_baseline") is True else {}
        return files, count, [], fields
    _only_keys(job, "schema_version generator_version set_id seed environment scenarios input tokenizer_profiles coverage", "job")
    _require(job.get("schema_version") == JOB_SCHEMA, "unsupported job schema")
    plan = normalize_plan(job["scenarios"], job.get("coverage", {}))
    corpus = load_corpus(job.get("input"), root)
    tokenizer = load_profile(job.get("tokenizer_profiles"), root)
    generation = {**plan, "corpus": corpus, "workload_id_version": version, "generator_version": version}
    files, count, profiles = _compile_grid(job.get("set_id"), job.get("seed"), generation, tokenizer)
    return files, count, profiles, {}


def tool_arguments(tool):
    """Validate and return the tool inputs stored in the package."""
    schema = tool["parameters"]
    _require(isinstance(schema, dict), "invalid tool parameters")
    required = schema.get("required", [])
    properties = schema.get("properties")
    _require(schema.get("type") == "object" and schema.get("additionalProperties") is False
             and isinstance(required, list) and isinstance(properties, dict)
             and all(isinstance(key, str) for key in required) and set(required) == properties.keys()
             and all(isinstance(prop, dict) and prop.get("type") == "string" for prop in properties.values()),
             "invalid tool parameters")
    arguments = tool.get("sample_arguments")
    _require(isinstance(arguments, dict) and arguments.keys() == properties.keys()
             and all(isinstance(value, str) and value for value in arguments.values()), "invalid sample_arguments")
    return arguments


def _check_tool(tool, tool_id, files, referenced):
    """Validate a tool fixture and record the resource it references."""
    _require(tool["schema_version"] == "agent-workload-tool-v1" and tool["tool_id"] == tool_id
             and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", tool["name"])
             and tool["independence"] == {"depends_on": []}, "invalid tool declaration")
    _text(tool["description"], "tool description")
    delay = _seconds(tool["latency"]["seconds"], "latency_seconds", 120)
    _require(tool["latency"] == {"mode": "fixed", "class": _latency_class(delay), "seconds": delay,
                                 "p50_seconds": delay, "p99_seconds": delay}
             and tool["timeout_seconds"] == delay + 5, "invalid tool timing")
    result = tool["result"]
    _require(result["kind"] == "fixture_set" and len(result["fixtures"]) == 1, "invalid tool result")
    fixture = result["fixtures"][0]
    digest = fixture["content_ref"]
    path = f"resources/{digest.removeprefix('sha256:')}.json"
    if path not in referenced:
        resource = files[path]
        _require(resource.keys() == {"content"} and content_digest(resource) == digest, "invalid fixture digest")
        _text(resource["content"], "tool result")
        referenced.add(path)
    tool_arguments(tool)
    return delay, fixture.get("token_count")


def _verify_structure(manifest, files):
    """Check the stored graph and its coverage without generating text or counting tokens."""
    scenario_key = "tool_gap"
    version = manifest.get("generator_version")
    _require(type(version) is int and version == GENERATOR_VERSION, "unsupported tool_gap generator_version")
    _text(manifest["set_id"], "set_id")
    _require(type(manifest["seed"]) is int, "invalid seed")
    referenced = {"coverage.json"}
    plan = None
    profiles = manifest.get("tokenizer_profiles", [])
    if profiles:
        _require(isinstance(profiles, list) and len(profiles) == 1, "expected one tokenizer profile")
        recipe_path = f"generation/{scenario_key.lower()}.json"
        profile_path = f"tokenizers/{profiles[0]}.json"
        recipe = files[recipe_path]
        _require(recipe["scenarios"].keys() == {scenario_key} and recipe.get("generator_version") == GENERATOR_VERSION
                 and recipe.get("workload_id_version") == GENERATOR_VERSION,
                 "inconsistent generation recipe")
        plan = normalize_plan(recipe["scenarios"], recipe["coverage"])
        validate_profile(files[profile_path])
        _require(files[profile_path]["profile"]["profile_id"] == profiles[0], "invalid tokenizer reference")
        referenced.update([recipe_path, profile_path])
    allow_fast = (plan["scenarios"]["tool_gap"]["allow_fast_baseline"] if plan
                  else manifest.get("allow_fast_baseline", False))
    _require(type(allow_fast) is bool, "allow_fast_baseline must be boolean")
    counts, gaps = {}, []
    for path, work in files.items():
        if not path.startswith("workloads/"):
            continue
        case_id = work["workload_id"]
        _require(path == f"workloads/{scenario_key}/{case_id}.json" and work["scenario"] == scenario_key
                 and work["schema_version"] == "agent-workload-v1" and work["sampling"] == {"seed": manifest["seed"]}
                 and work["content_digest"] == content_digest({k: v for k, v in work.items() if k != "content_digest"}),
                 "invalid workload identity")
        referenced.add(path)
        task = work["task"]
        messages = task["initial_messages"]
        _require(task["task_id"] == case_id and [msg["role"] for msg in messages] == ["system", "user"]
                 and messages[1]["content"] == task["task_text"], "invalid initial messages")
        for msg in messages:
            _text(msg["content"], "message content")
        names, durations, sizes = [], [], {}
        for ref in work["tools"]:
            tool_id = ref["tool_ref"]
            tool_path = f"tools/{tool_id}.json"
            tool = files[tool_path]
            _require(tool_id == f"{case_id}.{tool['name']}" and tool_path not in referenced, "invalid tool reference")
            referenced.add(tool_path)
            delay, size = _check_tool(tool, tool_id, files, referenced)
            names.append(tool["name"])
            durations.append(delay)
            if size is not None:
                _require(type(size) is int and size > 0, "invalid result token count")
                sizes[tool_id] = size
        width = len(names)
        _require(width >= 2 and names == task["tools_available"], "invalid available tools")
        gap = _latency_class(max(durations))
        _require(gap != "fast" or allow_fast, "fast gaps require allow_fast_baseline")
        structure = work["structure"]
        rounds = structure["rounds"]
        _require(type(rounds) is int and rounds >= 1 and structure["kind"] == "tool_gap"
                 and structure["gap_class"] == gap and structure["parallel_intent"] == {
                     "min_parallel_calls": width, "max_parallel_calls": width, "independent": True
                 }, "invalid parallel tool group")
        hypothesis = {"parallel_calls": width, "gap_class": gap, "turns": rounds}
        if plan:
            target = work["metadata"]["result_token_target"]
            scenario = plan["scenarios"]["tool_gap"]
            grid = scenario["grid"]
            _require(width in grid["parallel_width"] and gap in grid["latency_class"] and rounds in grid["rounds"]
                     and target in grid["result_tokens"], "workload outside coverage grid")
            cell = cell_key(width, gap, rounds, target)
            context_size = work["load_hypothesis"]["context_tokens"]
            _require(type(context_size) is int and scenario["context_tokens"] * .95 <= context_size <= scenario["context_tokens"]
                     and work["metadata"]["cell"] == cell and work["tokenizer_profile"] == profiles[0]
                     and len(sizes) == width and structure["result_tokens"] == sizes
                     and target * .95 <= max(sizes.values()) <= target, "invalid workload token declarations")
            hypothesis["context_tokens"] = context_size
        else:
            cell = f"width={width},gap={gap},rounds={rounds}"
        _require(work["load_hypothesis"] == hypothesis, "invalid load hypothesis")
        counts[cell] = counts.get(cell, 0) + 1
        gaps.append(gap)
    _require(bool(gaps) and manifest["counts"] == {scenario_key: len(gaps)}, "invalid workload counts")
    expected = (coverage_report(plan, manifest["set_id"], counts, gaps)
                if plan else {scenario_key: counts})
    _require(files["coverage.json"] == expected, "invalid tool_gap generated data or coverage")
    _require(referenced == files.keys(), "unreferenced package files")


def _verify_rebuild(manifest, files):
    """Recompile the tool-gap package and compare its contents and coverage."""
    scenario_key = "tool_gap"
    profiles = manifest.get("tokenizer_profiles", [])
    recipe_path = f"generation/{scenario_key.lower()}.json"
    if profiles or recipe_path in files:
        _require(isinstance(profiles, list) and len(profiles) == 1, "expected one tool_gap tokenizer profile")
        expected, count, checked_profiles = _compile_grid(
            manifest["set_id"], manifest["seed"], files[recipe_path],
            files[f"tokenizers/{profiles[0]}.json"],
        )
        _require(profiles == checked_profiles and canonical_json(expected) == canonical_json(files)
                 and manifest.get("counts") == {scenario_key: count}, "invalid tool_gap generated data or coverage")
        return
    # Recompile the verified fixtures to check all references and derived fields.
    cases = []
    for name, work in files.items():
        if not name.startswith(f"workloads/{scenario_key}/"):
            continue
        tools = []
        for ref in work["tools"]:
            tool = files[f"tools/{ref['tool_ref']}.json"]
            digest = tool["result"]["fixtures"][0]["content_ref"].removeprefix("sha256:")
            tools.append({"name": tool["name"], "description": tool["description"],
                          "latency_seconds": tool["latency"]["seconds"],
                          "parameters": tool["parameters"], "sample_arguments": tool["sample_arguments"],
                          "result": files[f"resources/{digest}.json"]["content"]})
        cases.append({"workload_id": work["workload_id"], "rounds": work["structure"]["rounds"],
                      "context": work["task"]["initial_messages"][0]["content"],
                      "task_text": work["task"]["task_text"], "tools": tools})
    expected, count = _compile({"schema_version": JOB_SCHEMA, "set_id": manifest["set_id"],
                                "seed": manifest["seed"], "cases": cases,
                                "allow_fast_baseline": manifest.get("allow_fast_baseline", False)})
    _require(canonical_json(expected) == canonical_json(files) and manifest.get("counts") == {scenario_key: count},
             "invalid tool_gap structure or coverage")


def verify(manifest, files, *, deep=False):
    _verify_structure(manifest, files)
    if deep:
        _verify_rebuild(manifest, files)
