"""Prepare SWE-bench Verified workload packages through DataForge."""

import json
import os
from pathlib import Path
import tempfile

from ._common import DEFAULT_SEED, JOB_SCHEMA
from ._prepare_tool_gap_collection import REVISION, build_collection, git
from ._prepare_tool_gap_job import build_job
from .api import build_workload_set, load_workload_set
from .post_compaction_prefill import CONTENT_FORMS, SCENARIO as POST_COMPACTION_PREFILL
from .tokenization import local_path
from .tool_gap import SCENARIO as TOOL_GAP


def add_prepare_arguments(parser):
    parser.add_argument("--scenario", choices=(TOOL_GAP, POST_COMPACTION_PREFILL), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", type=Path, help="Local Harbor Git checkout")
    source.add_argument("--instance-dir", type=Path, help="Single Harbor instance for a Tool Gap job")
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer-job", type=Path, help="JSON file defining the tokenizer profile for a package build")
    parser.add_argument("--count", type=int, help="Number of issues for the Tool Gap batch")
    parser.add_argument("--long-resume", action="store_true", help="Use the Tool Gap long-resume cases")
    parser.add_argument("--full-grid", action="store_true", help="Build all post-compaction prefill combinations")


def prepare(args):
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"output already exists: {output}")
    if args.full_grid and args.scenario != POST_COMPACTION_PREFILL:
        raise ValueError("--full-grid requires post_compaction_prefill")
    if (args.count is not None or args.long_resume or args.instance_dir) and args.scenario != TOOL_GAP:
        raise ValueError("--count, --long-resume and --instance-dir require tool_gap")
    if args.instance_dir and (args.count is not None or args.long_resume):
        raise ValueError("--count and --long-resume require --repo")
    if not args.instance_dir and args.tokenizer_job is None:
        raise ValueError("--tokenizer-job is required with --repo")
    if args.count is not None and args.count < 1:
        raise ValueError("--count must be positive")

    output.parent.mkdir(parents=True, exist_ok=True)
    if args.instance_dir:
        job = build_job(args.instance_dir)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(job, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        return {"job": str(output), "scenario": TOOL_GAP, "cases": len(job["cases"])}

    repo = args.repo.resolve(strict=True)
    revision = git(repo, "rev-parse", "--verify", "--end-of-options", args.revision + "^{commit}").decode().strip()
    if args.scenario == TOOL_GAP:
        count = args.count if args.count is not None else 64
        build_collection(repo, revision, output, count, args.tokenizer_job, long_resume=args.long_resume)
        return {"collection": str(output), "scenario": TOOL_GAP, "package_count": count}

    return _prepare_post_compaction_prefill(repo, revision, output, args.tokenizer_job, args.full_grid)


def _prepare_post_compaction_prefill(repo, revision, output, tokenizer_job, full_grid):
    profiles = json.loads(tokenizer_job.read_bytes())["tokenizer_profiles"]
    scenario = {"enabled": True}
    if full_grid:
        scenario["grid"] = {
            "budget_tokens": [32000, 64000, 128000, 256000],
            "obsolete_ratio": [0.25, 0.5, 0.75],
            "segment_count": [4, 16, 64],
            "content_form": list(CONTENT_FORMS),
        }

    with tempfile.TemporaryDirectory(prefix=".post-compaction-prefill-", dir=output.parent) as staging:
        stage = Path(staging)
        for profile in profiles.values():
            for key in ("tokenizer_file", "tokenizer_config"):
                profile[key] = os.path.relpath(local_path(tokenizer_job.parent, profile[key]).resolve(), stage)
        job = {
            "schema_version": JOB_SCHEMA,
            "set_id": "post-compaction-prefill-full-grid-v1" if full_grid else "post-compaction-prefill-v1",
            "seed": DEFAULT_SEED,
            "scenarios": {POST_COMPACTION_PREFILL: scenario},
            "tokenizer_profiles": profiles,
            "input": {"harbor_repo": str(repo), "revision": revision},
        }
        config, package = stage / "job.json", stage / "package"
        config.write_text(json.dumps(job), encoding="utf-8")
        build_workload_set(config, package)
        manifest, _ = load_workload_set(package)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        package.rename(output)
    return {"package": str(output), "scenario": POST_COMPACTION_PREFILL,
            "counts": manifest["counts"], "workload_digest": manifest["workload_digest"]}
