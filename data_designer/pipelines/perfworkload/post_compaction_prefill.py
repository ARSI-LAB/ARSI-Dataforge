"""Generate and validate A3 long-context workloads."""

from __future__ import annotations

import io
import itertools
import json
import math
import random
import re
import subprocess
from pathlib import Path, PurePosixPath

from base.provenance import content_digest

from ._common import JOB_SCHEMA, _only_keys, _require, _text, _truncate
from .tokenization import load_profile, token_counter, validate_profile


SCENARIO = "post_compaction_prefill"
GENERATOR_VERSION = 3
CAPABILITIES = ["long_context_window >= max(budget_tokens)", "configurable_compaction"]
REALIZATION = "harness_behavior"
CONTENT_FORMS = ("chat_history", "workspace_docs", "mixed")
DEFAULT_GRID = {
    "budget_tokens": [32000, 128000, 256000],
    "obsolete_ratio": [0.25, 0.5],
    "segment_count": [16],
    "content_form": ["mixed"],
    "per_budget_instance_cap": {"256000": 1},
}


def require(condition, message):
    if not condition:
        raise ValueError(f"{SCENARIO}: {message}")


def normalize_grid(grid):
    require(isinstance(grid, dict) and grid.keys() <= DEFAULT_GRID.keys(), "invalid grid")
    # A partial grid keeps default caps for budgets it still selects; a full grid
    # or an explicit per_budget_instance_cap selects its own caps.
    if not grid:
        dimensions = {**DEFAULT_GRID}
    else:
        dimensions = {**DEFAULT_GRID, **grid}
        if "per_budget_instance_cap" in grid:
            dimensions["per_budget_instance_cap"] = grid["per_budget_instance_cap"]
        elif set(grid) == {"budget_tokens", "obsolete_ratio", "segment_count", "content_form"}:
            dimensions["per_budget_instance_cap"] = {}
        else:
            budgets = dimensions["budget_tokens"]
            dimensions["per_budget_instance_cap"] = {
                key: value for key, value in DEFAULT_GRID["per_budget_instance_cap"].items()
                if isinstance(budgets, list) and int(key) in budgets
            }
    for key, valid in (
        ("budget_tokens", lambda n: type(n) is int and n >= 32000),
        ("obsolete_ratio", lambda n: type(n) in (int, float) and 0 <= n <= 0.9),
        ("segment_count", lambda n: type(n) is int and 2 <= n <= 64),
    ):
        values = dimensions[key]
        require(isinstance(values, list) and values and all(map(valid, values)), f"invalid {key}")
    caps = dimensions["per_budget_instance_cap"]
    budgets = dimensions["budget_tokens"]
    require(isinstance(caps, dict) and all(
        key in {str(budget) for budget in budgets} and type(value) is int and value > 0
        for key, value in caps.items()
    ), "invalid per_budget_instance_cap")
    normalized = {
        "budget_tokens": sorted(set(budgets)),
        "obsolete_ratio": sorted({float(value) for value in dimensions["obsolete_ratio"]}),
        "segment_count": sorted(set(dimensions["segment_count"])),
        "per_budget_instance_cap": caps,
    }
    forms = dimensions["content_form"]
    require(isinstance(forms, list) and forms and all(form in CONTENT_FORMS for form in forms),
            "invalid content_form")
    normalized["content_form"] = [form for form in CONTENT_FORMS if form in forms]
    return normalized


def cells(grid):
    combinations = list(itertools.product(grid["obsolete_ratio"], grid["segment_count"], grid["content_form"]))
    for budget in grid["budget_tokens"]:
        cap = grid["per_budget_instance_cap"].get(str(budget), len(combinations))
        for index, (ratio, segments, form) in enumerate(combinations[:cap], 1):
            yield budget, ratio, segments, form, f"{SCENARIO}.{budget}.{index:04d}"


def load_swebench_issues(config, root):
    """Read issue records directly from an external Harbor Git snapshot."""
    require(isinstance(config, dict) and config.keys() == {"harbor_repo", "revision"},
            "expected input.harbor_repo and input.revision")
    repo_path, revision = config["harbor_repo"], config["revision"]
    require(isinstance(repo_path, str) and repo_path.strip(), "invalid Harbor repository path")
    require(isinstance(revision, str) and revision.strip(), "invalid Harbor revision")
    repo = (root / Path(repo_path).expanduser()).resolve()
    require(repo.is_dir(), f"Harbor repository not found: {repo}")

    def git(*args, input_bytes=None):
        try:
            return subprocess.check_output(["git", "-C", str(repo), *args], input=input_bytes, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as error:
            raise ValueError(f"{SCENARIO}: cannot read Harbor snapshot: {error.stderr.decode(errors='replace').strip()}") from error
        except OSError as error:
            raise ValueError(f"{SCENARIO}: cannot run git: {error}") from error

    commit = git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()
    dataset = "datasets/swebench-verified"
    paths = git("ls-tree", "-r", "--name-only", "-z", commit, "--", dataset).decode().split("\0")
    fields = ("instance_id", "repo", "base_commit", "problem_statement")
    paths = [path for path in paths
             if re.fullmatch(r"datasets/swebench-verified/[A-Za-z0-9_.-]+/tests/config\.json", path)]
    requests = "".join(f"{commit}:{path}\n" for path in paths).encode()
    blob_stream = io.BytesIO(git("cat-file", "--batch", input_bytes=requests))
    issues = []
    for path in paths:
        try:
            _, kind, size = blob_stream.readline().split()
            require(kind == b"blob", f"expected a Harbor issue blob: {path}")
            row = json.loads(blob_stream.read(int(size)))
            require(blob_stream.read(1) == b"\n", f"incomplete Harbor issue blob: {path}")
            issue = {field: row[field] for field in fields}
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{SCENARIO}: invalid issue record: {path}") from error
        require(issue["instance_id"] == PurePosixPath(path).parts[-3], f"Harbor instance ID mismatch: {path}")
        issues.append(issue)
    return _normalize_issues(issues)


def _normalize_issues(issues):
    require(isinstance(issues, list) and issues, "expected nonempty SWE-bench Verified corpus")
    ids = set()
    for issue in issues:
        require(isinstance(issue, dict) and issue.keys() == {
            "instance_id", "repo", "base_commit", "problem_statement"
        } and all(isinstance(value, str) and value.strip() for value in issue.values()),
                "invalid SWE-bench Verified issue")
        repo = issue["repo"]
        instance = issue["instance_id"]
        require(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
                and re.fullmatch(re.escape(repo.replace("/", "__")) + r"-[0-9]+", instance)
                and re.fullmatch(r"[0-9a-f]{40}", issue["base_commit"])
                and instance not in ids, "invalid or duplicate SWE-bench Verified checkout")
        ids.add(instance)
    return sorted(issues, key=lambda issue: issue["instance_id"])


def _issue_source(issue):
    return {"dataset": "SWE-bench Verified",
            **{key: issue[key] for key in ("instance_id", "repo", "base_commit")}}


def _issue_material(issue):
    title = issue["problem_statement"].strip().splitlines()[0][:120]
    return (
        "Using the checkout record and the current issue report, identify the repository and "
        "base commit, then summarize the reported behavior and requested change.",
        f"Checkout record for {issue['instance_id']}. Repository: {issue['repo']}. "
        f"Base commit: {issue['base_commit']}.",
        f"Withdrawn preliminary triage note: {title}. See the current issue report.",
        f"\nIssue index: {issue['instance_id']}",
    )


def _issue_tail(issue, budget, count, prefix=""):
    header = prefix + (
        f"Current SWE-bench Verified issue report for {issue['instance_id']}. "
        "This report supersedes the preliminary triage note.\n\n"
    )
    require(count(header) <= budget, "working tail budget is too small for its header")
    marker = "\n[issue report truncated]"
    require(count(header + marker) <= budget, "working tail budget is too small for truncation")
    return _truncate(header + issue["problem_statement"], budget, count, marker=marker)


def _fit(header, target, count, filler):
    """Keep the semantic header and fit append-only material using measured tokens."""
    header_tokens = count(header)
    require(header_tokens <= target, "segment target is too small for its content")
    unit = count(filler * 8) / 8
    if unit > 0:
        size = max(0, int((target - header_tokens) / unit))
        for _ in range(4):
            actual = count(header + filler * size)
            if actual <= target:
                step = int((target - actual) / unit)
                if step <= 0:
                    return header + filler * size, actual
            else:
                step = math.ceil((actual - target) / unit)
            size = max(0, size + step)
    # Fall back to the exact search for pathological tokenizers or filler units.
    low, high = 0, 1
    while count(header + filler * high) <= target:
        low, high = high, high * 2
        require(high <= 2 * (target + 1), "tokenizer cannot size segment padding")
    while high - low > 1:
        middle = (low + high) // 2
        if count(header + filler * middle) <= target:
            low = middle
        else:
            high = middle
    content = header + filler * low
    return content, count(content)


def _resource_path(ref):
    require(isinstance(ref, str) and ref.startswith("sha256:"), "invalid content_ref")
    return f"resources/{ref.removeprefix('sha256:')}.json"


def _cell_metadata(budget, ratio, segment_count, form):
    key = f"budget={budget};obsolete={ratio};segments={segment_count}"
    return {"cell": f"{key};content_form={form}", "content_form": form}


def _coverage(records):
    bins = {}
    counts = {}
    for record in records:
        counts[record["metadata"]["cell"]] = 1
        budget = record["structure"]["budget_tokens"]
        label = f"{budget // 1000}k" if budget % 1000 == 0 else str(budget)
        bins[label] = bins.get(label, 0) + 1
    return {"counts": {SCENARIO: len(records)}, "realization": {SCENARIO: REALIZATION},
            "scenarios": {SCENARIO: {"cells": counts, "missing": [], "status": "complete"}},
            "token_bins": {SCENARIO: bins}}


def build_files(job, root):
    version = job.get("generator_version", GENERATOR_VERSION)
    _require(type(version) is int and version == GENERATOR_VERSION, "unsupported job generator_version")
    _only_keys(job, "schema_version generator_version set_id seed environment scenarios input tokenizer_profiles coverage", "job")
    _require(job.get("schema_version") == JOB_SCHEMA, "unsupported job schema")
    scenarios = job["scenarios"]
    _require(scenarios.keys() == {SCENARIO},
             "post_compaction_prefill requires a single-scenario job")
    scenario = scenarios[SCENARIO]
    _require(isinstance(scenario, dict), "expected post_compaction_prefill scenario object")
    _only_keys(scenario, "enabled grid", "post_compaction_prefill scenario")
    _require(scenario.get("enabled", True) is True, "post_compaction_prefill must be enabled")
    _require(not job.get("coverage"), "post_compaction_prefill coverage is defined by its grid")
    _text(job.get("set_id"), "set_id")
    _require(type(job.get("seed")) is int, "seed must be an integer")
    tokenizer = load_profile(job.get("tokenizer_profiles"), root)
    grid = normalize_grid(scenario.get("grid", {}))
    issues = load_swebench_issues(job.get("input"), root)
    files, count, profiles = compile_grid(grid, job["seed"], tokenizer, issues)
    return files, count, profiles, {}


def compile_grid(grid, seed, asset, issues):
    count = token_counter(asset)
    profile = asset["profile"]["profile_id"]
    recipe = {"grid": grid, "swebench_verified": _normalize_issues(issues)}
    files = {f"generation/{SCENARIO}.json": recipe, f"tokenizers/{profile}.json": asset}
    records = []
    for budget, ratio, segment_count, form, workload_id in cells(grid):
        rng = random.Random(f"{seed}:{SCENARIO}:{workload_id}:{ratio}:{segment_count}")
        metadata = _cell_metadata(budget, ratio, segment_count, form)
        issue = rng.choice(recipe["swebench_verified"])
        task_text, stable_header, archive_header, filler = _issue_material(issue)
        metadata["source"] = _issue_source(issue)
        tail_prefix = ""
        if form == "chat_history":
            stable_header = f"[Maintainer | checkout]\n{stable_header}"
            archive_header = f"[Triage bot | withdrawn message]\n{archive_header}"
            tail_prefix = "[Reporter | current issue]\n"
        elif form == "workspace_docs":
            stable_header = f"# checkout.md\n\n{stable_header}"
            archive_header = f"# archive/preliminary-triage.md\n\n{archive_header}"
            tail_prefix = "# issues/current.md\n\n"
        elif form == "mixed":
            stable_header = f"# checkout.md\n\n{stable_header}"
            archive_header = f"[Triage bot | withdrawn message]\n{archive_header}"
            tail_prefix = "# issues/current.md\n\n"
        tolerance = budget // 50
        target = budget + tolerance // 2 - count(task_text)
        two_segments = segment_count == 2
        archive_count = 1 if two_segments else segment_count - 2
        archive_tokens = max(count(archive_header) * archive_count, round(target * ratio))
        stable_tokens = max(128, (target - archive_tokens) // 4)
        archive_base, remainder = divmod(archive_tokens, archive_count)
        specs = [] if two_segments else [("stable_head", stable_header, stable_tokens)]
        if two_segments:
            tail_prefix = f"{stable_header}\n\n{tail_prefix}"
        specs.extend(("obsolete_head", archive_header, archive_base + (i < remainder))
                     for i in range(archive_count))
        fitted = {}

        def segment(role, header, size, index):
            key = (header, size)
            if key not in fitted:
                fitted[key] = _fit(header, size, count, filler)
            content, tokens = fitted[key]
            resource = {"content": content}
            ref = content_digest(resource)
            files[_resource_path(ref)] = resource
            item = {"segment_id": f"s{index}", "role": role, "content_ref": ref, "token_count": tokens}
            if role == "obsolete_head":
                item["superseded_by"] = [f"s{segment_count}"]
            return item

        segments = [segment(*spec, index) for index, spec in enumerate(specs, 1)]
        tail_size = target - sum(item["token_count"] for item in segments)
        tail_header = _issue_tail(issue, tail_size, count, prefix=tail_prefix)
        segments.append(segment("working_tail", tail_header, tail_size, segment_count))
        total = sum(item["token_count"] for item in segments) + count(task_text)
        record = {
            "schema_version": "agent-workload-v1", "scenario": SCENARIO, "workload_id": workload_id,
            "task": {"task_id": workload_id, "task_text": task_text,
                     "tools_available": [], "initial_messages": []},
            "structure": {"kind": "long_context", "budget_tokens": budget, "tolerance_tokens": tolerance,
                          "obsolete_ratio": ratio, "segments": segments,
                          "required_segment_ids": [f"s{segment_count}"] if two_segments else ["s1", f"s{segment_count}"]},
            "load_hypothesis": {"parallel_calls": 0, "turns": 1, "context_tokens": total, "prefix_tokens": 0},
            "tokenizer_profile": profile, "sampling": {"seed": seed},
            "metadata": metadata,
        }
        record["content_digest"] = content_digest(record)
        files[f"workloads/{SCENARIO}/{workload_id}.json"] = record
        records.append(record)
    files["coverage.json"] = _coverage(records)
    verify({"generator_version": GENERATOR_VERSION, "seed": seed, "counts": {SCENARIO: len(records)}, "tokenizer_profiles": [profile]}, files)
    return files, len(records), [profile]


def verify(manifest, files, *, deep=False):
    version = manifest.get("generator_version")
    _require(type(version) is int and version == GENERATOR_VERSION, "unsupported A3 generator_version")
    profiles = manifest["tokenizer_profiles"]
    require(isinstance(profiles, list) and len(profiles) == 1, "expected one tokenizer profile")
    profile = profiles[0]
    tokenizer_path = f"tokenizers/{profile}.json"
    asset = files[tokenizer_path]
    validate_profile(asset)
    require(profile == asset["profile"]["profile_id"], "tokenizer profile mismatch")
    recipe = files[f"generation/{SCENARIO}.json"]
    grid = normalize_grid(recipe["grid"])
    issues = _normalize_issues(recipe["swebench_verified"])
    require(recipe == {"grid": grid, "swebench_verified": issues}, "invalid generation recipe")
    require(type(manifest["seed"]) is int, "seed must be an integer")
    referenced = {"coverage.json", f"generation/{SCENARIO}.json", tokenizer_path}
    records = []
    for budget, ratio, segment_count, form, workload_id in cells(grid):
        path = f"workloads/{SCENARIO}/{workload_id}.json"
        referenced.add(path)
        record = files[path]
        records.append(record)
        body = dict(record)
        require(body.pop("content_digest") == content_digest(body), "content_digest_mismatch")
        require(record["workload_id"] == workload_id and record["scenario"] == SCENARIO
                and record["schema_version"] == "agent-workload-v1"
                and record["tokenizer_profile"] == profile
                and record["sampling"] == {"seed": manifest["seed"]}, "invalid workload identity")
        expected_metadata = _cell_metadata(budget, ratio, segment_count, form)
        rng = random.Random(f"{manifest['seed']}:{SCENARIO}:{workload_id}:{ratio}:{segment_count}")
        issue = rng.choice(issues)
        expected_metadata["source"] = _issue_source(issue)
        require(record["metadata"] == expected_metadata,
                "invalid workload metadata")
        task = record["task"]
        require(isinstance(task["task_text"], str) and task["task_text"].strip()
                and task["task_id"] == workload_id and task["tools_available"] == []
                and task["initial_messages"] == [], "invalid task")
        structure = record["structure"]
        tolerance = budget // 50
        segments = structure["segments"]
        require(structure["kind"] == "long_context" and structure["budget_tokens"] == budget
                and structure["tolerance_tokens"] == tolerance and structure["obsolete_ratio"] == ratio
                and isinstance(segments, list) and len(segments) == segment_count, "invalid structure")
        positions = {item["segment_id"]: index for index, item in enumerate(segments)}
        roles = [item["role"] for item in segments]
        allowed_roles = ("stable_head", "obsolete_head", "working_tail")
        require(len(positions) == len(segments) and all(isinstance(key, str) and key for key in positions)
                and all(role in allowed_roles for role in roles)
                and roles == sorted(roles, key=allowed_roles.index)
                and "working_tail" in roles, "invalid segment IDs or roles")
        required = structure["required_segment_ids"]
        require(isinstance(required, list) and required and len(set(required)) == len(required)
                and all(key in positions and roles[positions[key]] != "obsolete_head" for key in required),
                "invalid required_segment_ids")
        obsolete_tokens = total_tokens = 0
        for index, item in enumerate(segments):
            tokens = item["token_count"]
            require(type(tokens) is int and tokens > 0, "invalid segment token_count")
            total_tokens += tokens
            if roles[index] == "obsolete_head":
                obsolete_tokens += tokens
                targets = item.get("superseded_by")
                require(isinstance(targets, list) and targets and all(
                    key in positions and positions[key] > index and roles[positions[key]] != "obsolete_head"
                    for key in targets
                ), "invalid superseded_by")
            resource_path = _resource_path(item["content_ref"])
            referenced.add(resource_path)
            resource = files[resource_path]
            require(resource.keys() == {"content"} and isinstance(resource["content"], str)
                    and resource["content"].strip()
                    and item["content_ref"] == content_digest(resource), "invalid segment resource")
        require(math.isclose(obsolete_tokens / total_tokens, ratio, abs_tol=0.05), "obsolete ratio mismatch")
        total = record["load_hypothesis"]["context_tokens"]
        require(type(total) is int and total > total_tokens and abs(total - budget) <= tolerance,
                "token budget mismatch")
    require(files.keys() == referenced and manifest["counts"] == {SCENARIO: len(records)}
            and files["coverage.json"] == _coverage(records), "invalid inventory or coverage")
    if deep:
        rebuilt, _, _ = compile_grid(grid, manifest["seed"], asset, issues)
        require(files == rebuilt, "deterministic rebuild mismatch")
