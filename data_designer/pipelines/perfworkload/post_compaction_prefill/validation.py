"""Verify post_compaction_prefill coverage, content and deterministic rebuilds."""

from __future__ import annotations

import math

from base.provenance import content_digest

from ..swebench_seed_data import (
    issue_source,
    validate_snapshot,
)
from ..tokenization import validate_profile
from .post_compaction_prefill import (
    SCENARIO,
    _cell_metadata,
    _coverage,
    _grid_rows,
    _resource_path,
    _sample_rng,
    compile_grid,
    normalize_grid,
    require,
)


def verify(manifest, files, *, deep=False):
    profiles = manifest["tokenizer_profiles"]
    require(isinstance(profiles, list) and len(profiles) == 1, "expected one tokenizer profile")
    profile = profiles[0]
    tokenizer_path = f"tokenizers/{profile}.json"
    asset = files[tokenizer_path]
    validate_profile(asset)
    require(profile == asset["profile"]["profile_id"], "tokenizer profile mismatch")
    recipe = files[f"generation/{SCENARIO}.json"]
    grid = normalize_grid(recipe["grid"])
    issues = validate_snapshot(recipe, extra_keys=("grid",))
    require(grid == recipe["grid"], "invalid generation recipe")
    require(type(manifest["seed"]) is int, "seed must be an integer")
    referenced = {"coverage.json", f"generation/{SCENARIO}.json", tokenizer_path}
    records = []
    for budget, ratio, segment_count, form, workload_id, index in _grid_rows(grid):
        path = f"workloads/{workload_id}.json"
        referenced.add(path)
        record = files[path]
        records.append(record)
        body = dict(record)
        require(body.pop("content_digest") == content_digest(body), "content_digest_mismatch")
        require(
            record["workload_id"] == workload_id
            and record["scenario"] == SCENARIO
            and record["schema_version"] == "agent-workload-v1"
            and record["tokenizer_profile"] == profile
            and record["sampling"] == {"seed": manifest["seed"]},
            "invalid workload identity",
        )
        expected_metadata = _cell_metadata(budget, ratio, segment_count, form)
        rng = _sample_rng(manifest["seed"], budget, index, ratio, segment_count)
        issue = rng.choice(issues)
        expected_metadata["source"] = issue_source(issue)
        require(record["metadata"] == expected_metadata, "invalid workload metadata")
        task = record["task"]
        require(
            isinstance(task["task_text"], str)
            and task["task_text"].strip()
            and task["task_id"] == workload_id
            and task["tools_available"] == []
            and task["initial_messages"] == [],
            "invalid task",
        )
        structure = record["structure"]
        tolerance = budget // 50
        segments = structure["segments"]
        require(
            structure["kind"] == "long_context"
            and structure["budget_tokens"] == budget
            and structure["tolerance_tokens"] == tolerance
            and structure["obsolete_ratio"] == ratio
            and isinstance(segments, list)
            and len(segments) == segment_count,
            "invalid structure",
        )
        positions = {item["segment_id"]: index for index, item in enumerate(segments)}
        roles = [item["role"] for item in segments]
        allowed_roles = ("stable_head", "obsolete_head", "working_tail")
        require(
            len(positions) == len(segments)
            and all(isinstance(key, str) and key for key in positions)
            and all(role in allowed_roles for role in roles)
            and roles == sorted(roles, key=allowed_roles.index)
            and "working_tail" in roles,
            "invalid segment IDs or roles",
        )
        required = structure["required_segment_ids"]
        require(
            isinstance(required, list)
            and required
            and len(set(required)) == len(required)
            and all(key in positions and roles[positions[key]] != "obsolete_head" for key in required),
            "invalid required_segment_ids",
        )
        obsolete_tokens = total_tokens = 0
        for index, item in enumerate(segments):
            tokens = item["token_count"]
            require(type(tokens) is int and tokens > 0, "invalid segment token_count")
            total_tokens += tokens
            if roles[index] == "obsolete_head":
                obsolete_tokens += tokens
                targets = item.get("superseded_by")
                require(
                    isinstance(targets, list)
                    and targets
                    and all(
                        key in positions
                        and positions[key] > index
                        and roles[positions[key]] != "obsolete_head"
                        for key in targets
                    ),
                    "invalid superseded_by",
                )
            resource_path = _resource_path(item["content_ref"])
            referenced.add(resource_path)
            resource = files[resource_path]
            require(
                resource.keys() == {"content"}
                and isinstance(resource["content"], str)
                and resource["content"].strip()
                and item["content_ref"] == content_digest(resource),
                "invalid segment resource",
            )
        require(math.isclose(obsolete_tokens / total_tokens, ratio, abs_tol=0.05), "obsolete ratio mismatch")
        total = record["load_hypothesis"]["context_tokens"]
        require(
            type(total) is int and total > total_tokens and abs(total - budget) <= tolerance,
            "token budget mismatch",
        )
    require(
        files.keys() == referenced
        and manifest["counts"] == {SCENARIO: len(records)}
        and files["coverage.json"] == _coverage(records),
        "invalid inventory or coverage",
    )
    if deep:
        rebuilt, _, _ = compile_grid(grid, manifest["seed"], asset, issues, revision=recipe.get("revision"))
        require(files == rebuilt, "deterministic rebuild mismatch")
