"""Prepare Agent Hint workload packages through DataForge."""

import json
import os
import tempfile
from pathlib import Path

from ._common import DEFAULT_SEED, JOB_SCHEMA
from .api import build_workload_set, load_workload_set
from .api import _SCENARIOS as SCENARIOS
from .post_compaction_prefill import SCENARIO as POST_COMPACTION_PREFILL
from .subagent_cache_priority import profile as priority_profile
from .tokenization import local_path
from .tool_gap import SCENARIO as TOOL_GAP, build_job


def add_prepare_arguments(parser):
    parser.add_argument("--scenario", choices=tuple(SCENARIOS), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokenizer", type=Path, help="Qwen3 tokenizer.json for controlled subagent cache priority inputs")
    source.add_argument("--repo", type=Path, help="Local Harbor Git checkout")
    source.add_argument("--instance-dir", type=Path, help="Single Harbor instance for a Tool Gap job")
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer-job", type=Path, help="JSON file defining the tokenizer profile for a package build")
    parser.add_argument("--full-grid", action="store_true", help="Build all post-compaction prefill combinations")


def prepare(args):
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"output already exists: {output}")
    if args.full_grid and args.scenario != POST_COMPACTION_PREFILL:
        raise ValueError("--full-grid requires post_compaction_prefill")
    if args.instance_dir and args.scenario != TOOL_GAP:
        raise ValueError("--instance-dir requires tool_gap")
    tokenizer = getattr(args, "tokenizer", None)
    if args.scenario == priority_profile.SCENARIO:
        if not tokenizer or args.tokenizer_job:
            raise ValueError("subagent_cache_priority requires --tokenizer only")
        return prepare_controlled(output, tokenizer)
    if tokenizer:
        raise ValueError("--tokenizer is only supported for subagent_cache_priority")
    if not args.instance_dir and args.tokenizer_job is None:
        raise ValueError("--tokenizer-job is required with --repo")

    output.parent.mkdir(parents=True, exist_ok=True)
    if args.instance_dir:
        job = build_job(args.instance_dir)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(job, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        return {"job": str(output), "scenario": TOOL_GAP, "cases": len(job["cases"])}

    repo = args.repo.resolve(strict=True)

    return _prepare_grid(repo, args.revision, output, args.tokenizer_job, args.scenario, args.full_grid)


def _prepare_grid(repo, revision, output, tokenizer_job, scenario_name, full_grid):
    """Publish only after deterministic reconstruction succeeds."""
    profiles = json.loads(tokenizer_job.read_bytes())["tokenizer_profiles"]
    scenario = {"enabled": True, **getattr(SCENARIOS[scenario_name], "PREPARE_OPTIONS", {})}

    if full_grid and "grid" not in scenario:
        scenario["grid"] = {
            "budget_tokens": [32000, 64000, 128000, 256000],
            "obsolete_ratio": [0.25, 0.5, 0.75],
            "segment_count": [4, 16, 64],
            "content_form": ["chat_history", "workspace_docs", "mixed"],
        }

    with tempfile.TemporaryDirectory(prefix=".workload-", dir=output.parent) as staging:
        stage = Path(staging)
        for profile in profiles.values():
            for key in ("tokenizer_file", "tokenizer_config"):
                profile[key] = os.path.relpath(
                    local_path(tokenizer_job.parent, profile[key]).resolve(), stage
                )
        set_id = scenario_name.replace("_", "-")
        job = {
            "schema_version": JOB_SCHEMA,
            "set_id": set_id,
            "seed": DEFAULT_SEED,
            "scenarios": {scenario_name: scenario},
            "tokenizer_profiles": profiles,
            "input": {"harbor_repo": str(repo), "revision": revision},
        }
        return _publish(job, stage, output)


def prepare_controlled(output, tokenizer, seed=priority_profile.DEFAULT_SEED):
    scenario = priority_profile.SCENARIO
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".workload-", dir=output.parent) as staging:
        stage = Path(staging)
        job = {
            "schema_version": JOB_SCHEMA,
            "set_id": scenario.replace("_", "-"),
            "seed": seed,
            "scenarios": {scenario: {"enabled": True}},
            "input": {"tokenizer_file": os.path.relpath(tokenizer.resolve(strict=True), staging)},
        }
        return _publish(job, stage, output)


def _publish(job, stage, output):
    """Only publish a package once its generated content passes deep validation."""
    config, package = stage / "job.json", stage / "package"
    config.write_text(json.dumps(job), encoding="utf-8")
    build_workload_set(config, package)
    manifest, _ = load_workload_set(package, deep=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    package.rename(output)
    return {
        "package": str(output),
        "scenario": next(iter(job["scenarios"])),
        "counts": manifest["counts"],
        "workload_digest": manifest["workload_digest"],
    }
