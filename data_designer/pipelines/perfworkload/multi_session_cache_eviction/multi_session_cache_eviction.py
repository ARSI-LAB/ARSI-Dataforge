"""Generate multi-session eviction workloads from SWE-bench Verified issues."""

import random

from base.provenance import content_digest

from .._common import JOB_SCHEMA, _require
from ..swebench_seed_data import load_swebench_snapshot
from ..tokenization import load_profile, load_tokenizer, text_digest

SCENARIO = "multi_session_cache_eviction"
REALIZATION = "harness_behavior"
CAPABILITIES = ["session eviction receipts", "prefix caching", "session continuation"]
COMPACT_TOKENS = 21504
TARGET_TOKENS = (2048, 4096, 8192, 16384)
PRESSURE_TOKENS = {"low": 32000, "high": 50000}

PRESSURE_COUNTS = {
    3: {"low": 8, "high": 5},
    5: {"low": 6, "high": 4},
    6: {"low": 5, "high": 4},
    8: {"low": 4, "high": 4},
}


def _schedule(initial, pressure):
    names = [f"Q{i + 1}" for i in range(initial + pressure)]
    return {
        "target": names[initial - 1],
        "fill": names[:initial][::-1],
        "compact": names[: initial - 1],
        "pressure": names[initial:],
    }


def _cells():
    """Derive the public identifier from the actual scheduled sessions."""
    for initial, counts in PRESSURE_COUNTS.items():
        for target in TARGET_TOKENS:
            for level, count in counts.items():
                schedule = _schedule(initial, count)
                n, p = len(schedule["fill"]), len(schedule["pressure"])
                cell = {
                    "workload_id": f"init{n}.pressure{p}.target{target}.{level}",
                    "initial": n,
                    "pressure_sessions": p,
                    "target_tokens": target,
                    "pressure": level,
                }
                yield cell, schedule


def _material(tokenizer, case_id, name, issue, budget):
    """Repeat the issue and cut at a tokenizer boundary."""
    header = f"{case_id} / {name}\n{issue['repo']} @ {issue['base_commit']}\n"
    passage = issue["problem_statement"] + "\n"
    size = max(1, len(tokenizer.encode(passage, add_special_tokens=False).ids))
    text = header + passage * (budget // size + 2)
    while True:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        missing = budget - len(encoded.ids)
        if missing <= 0:
            # Several byte tokens may share a single Unicode character offset.
            prefix = text[: encoded.offsets[budget - 1][1]]
            while prefix:
                measured = len(tokenizer.encode(prefix, add_special_tokens=False).ids)
                if 0 < measured <= budget:
                    return prefix, measured
                prefix = prefix[:-1]
            raise ValueError("no nonempty material fits the token budget")
        text += passage * (missing // size + 1)


def session_plan(cell, schedule, issues, seed):
    """Use distinct issues and keep the same sample across target lengths."""
    names = schedule["fill"][::-1] + schedule["pressure"]
    _require(len(issues) >= len(names), "not enough independent SWE-bench issues")
    rng = random.Random(f"{seed}:{cell['initial']}:{cell['pressure']}")
    sampled = rng.sample(issues, len(names))
    for name, issue in zip(names, sampled):
        if name == schedule["target"]:
            role, budget = "target", cell["target_tokens"]
        elif name in schedule["compact"]:
            role, budget = "compact", COMPACT_TOKENS
        else:
            role, budget = "new", PRESSURE_TOKENS[cell["pressure"]]
        yield name, issue, role, budget


def _sessions(cell, schedule, issues, seed, tokenizer, files):
    for name, issue, role, budget in session_plan(cell, schedule, issues, seed):
        text, measured = _material(tokenizer, cell["workload_id"], name, issue, budget)
        ref = text_digest(text)
        files[f"resources/{ref[7:]}.json"] = {"content": text}
        yield {
            "session": name,
            "role": role,
            "instance_id": issue["instance_id"],
            "budget_tokens": budget,
            "text_tokens": measured,
            "content_ref": ref,
        }


def case_fields(case_id, seed, profile, metadata, schedule, sessions):
    """Canonical case fields shared by generation and shallow validation."""
    return {
        "schema_version": "agent-workload-v1",
        "scenario": SCENARIO,
        "workload_id": case_id,
        "sampling": {"seed": seed},
        "tokenizer_profile": profile,
        "metadata": metadata,
        "task": {
            "task_text": "Reply with exactly OK and finish.",
            "resume_text": "Reply with OK.",
        },
        "structure": {"sessions": sessions, **schedule},
    }


def compile_cases(recipe, asset, seed):
    """Build all schedules with the same verified tokenizer."""
    tokenizer = load_tokenizer(asset)
    profile = asset["profile"]["profile_id"]
    files = {f"tokenizers/{profile}.json": asset, f"generation/{SCENARIO}.json": recipe}
    cells = []
    for cell, schedule in _cells():
        cells.append(cell)
        metadata = cell.copy()
        case_id = metadata.pop("workload_id")
        sessions = list(
            _sessions(
                cell, schedule, recipe["swebench_verified"], seed, tokenizer, files
            )
        )
        record = case_fields(case_id, seed, profile, metadata, schedule, sessions)
        record["content_digest"] = content_digest(record)
        files[f"workloads/{case_id}.json"] = record
    files["coverage.json"] = {"cells": cells, "count": len(cells)}
    return files, len(cells), [profile], {}


def build_files(job, root):
    _require(
        job["schema_version"] == JOB_SCHEMA
        and job["scenarios"] == {SCENARIO: {"enabled": True}},
        "expected a single enabled eviction scenario",
    )
    source = job["input"]
    recipe = load_swebench_snapshot(source, root)
    return compile_cases(
        recipe, load_profile(job["tokenizer_profiles"], root), job["seed"]
    )
