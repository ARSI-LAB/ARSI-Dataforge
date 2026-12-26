"""Read only task inputs from a selected Harbor snapshot."""

import io
import json
import re
import subprocess
import shutil
from pathlib import Path, PurePosixPath

from ._common import _require as require


def load_swebench_snapshot(config, root):
    """Read issue records directly from an external Harbor Git snapshot."""
    require(
        isinstance(config, dict) and "harbor_repo" in config and config.keys() <= {"harbor_repo", "revision"},
        "expected input.harbor_repo and optional input.revision",
    )
    repo_path, revision = config["harbor_repo"], config.get("revision", "HEAD")
    require(isinstance(repo_path, str) and repo_path.strip(), "invalid Harbor repository path")
    require(isinstance(revision, str) and revision.strip(), "invalid Harbor revision")
    repo = (root / Path(repo_path).expanduser()).resolve()
    require(repo.is_dir(), f"Harbor repository not found: {repo}")

    def git(*args, input_bytes=None):
        try:
            return subprocess.check_output(
                [shutil.which("git") or "git", "-C", str(repo), *args], input=input_bytes, stderr=subprocess.PIPE
            )
        except subprocess.CalledProcessError as error:
            raise ValueError(
                f"Harbor: cannot read Harbor snapshot: {error.stderr.decode(errors='replace').strip()}"
            ) from error
        except OSError as error:
            raise ValueError(f"Harbor: cannot run git: {error}") from error

    commit = git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()
    dataset = "datasets/swebench-verified"
    paths = git("ls-tree", "-r", "--name-only", "-z", commit, "--", dataset).decode().split("\0")
    fields = ("instance_id", "repo", "base_commit", "problem_statement")
    paths = [
        path
        for path in paths
        if re.fullmatch(r"datasets/swebench-verified/[A-Za-z0-9_.-]+/tests/config\.json", path)
    ]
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
            raise ValueError(f"Harbor: invalid issue record: {path}") from error
        require(issue["instance_id"] == PurePosixPath(path).parts[-3], f"Harbor instance ID mismatch: {path}")
        issues.append(issue)
    return {"revision": commit, "swebench_verified": normalize_issues(issues)}


def validate_snapshot(recipe, *, extra_keys=()):
    """Check a packaged Harbor snapshot, including older records without a revision."""
    require(isinstance(recipe, dict), "invalid generation recipe")
    keys = {"swebench_verified", *extra_keys}
    require(recipe.keys() in (keys, keys | {"revision"}), "invalid generation recipe")
    if "revision" in recipe:
        revision = recipe["revision"]
        require(
            isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", revision),
            "invalid Harbor commit",
        )
    issues = normalize_issues(recipe["swebench_verified"])
    require(issues == recipe["swebench_verified"], "issues must be ordered by instance ID")
    return issues


def normalize_issues(issues):
    require(isinstance(issues, list) and issues, "expected nonempty SWE-bench Verified corpus")
    ids = set()
    for issue in issues:
        require(
            isinstance(issue, dict)
            and issue.keys() == {"instance_id", "repo", "base_commit", "problem_statement"}
            and all(isinstance(value, str) and value.strip() for value in issue.values()),
            "invalid SWE-bench Verified issue",
        )
        repo = issue["repo"]
        instance = issue["instance_id"]
        require(
            re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
            and re.fullmatch(re.escape(repo.replace("/", "__")) + r"-[0-9]+", instance)
            and re.fullmatch(r"[0-9a-f]{40}", issue["base_commit"])
            and instance not in ids,
            "invalid or duplicate SWE-bench Verified checkout",
        )
        ids.add(instance)
    return sorted(issues, key=lambda issue: issue["instance_id"])


def issue_source(issue):
    return {
        "dataset": "SWE-bench Verified",
        **{key: issue[key] for key in ("instance_id", "repo", "base_commit")},
    }
