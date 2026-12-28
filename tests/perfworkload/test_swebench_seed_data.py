import json
import subprocess
import tempfile
import unittest
import shutil
from pathlib import Path

from data_designer.pipelines.perfworkload.swebench_seed_data import (
    load_swebench_snapshot,
    validate_snapshot,
)


class HarborSnapshotTest(unittest.TestCase):
    def test_default_head_and_explicit_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output([shutil.which("git") or "git", "-C", directory, *args], text=True).strip()

            _ = git("init", "-q")
            path = root / "datasets/swebench-verified/org__project-1/tests/config.json"
            path.parent.mkdir(parents=True)
            commits = {}
            for message in ("first", "second", "uncommitted"):
                path.write_text(
                    json.dumps(
                        {
                            "instance_id": "org__project-1",
                            "repo": "org/project",
                            "base_commit": "a" * 40,
                            "problem_statement": message,
                        }
                    ),
                    encoding="utf-8",
                )
                if message != "uncommitted":
                    _ = git("add", ".")
                    _ = git(
                        "-c",
                        "user.name=test",
                        "-c",
                        "user.email=test@example.org",
                        "commit",
                        "-q",
                        "-m",
                        message,
                    )
                    commits[message] = git("rev-parse", "HEAD")

            _ = git("tag", "snapshot", commits["first"])
            for config, expected in [({}, "second"), ({"revision": "snapshot"}, "first")]:
                snapshot = load_swebench_snapshot({"harbor_repo": ".", **config}, root)
                self.assertEqual(snapshot["revision"], commits[expected])
                self.assertEqual(snapshot["swebench_verified"][0]["problem_statement"], expected)

    def test_snapshot_revision_and_issue_integrity(self):
        issue = {
            "instance_id": "org__project-1",
            "repo": "org/project",
            "base_commit": "a" * 40,
            "problem_statement": "First issue",
        }
        recipe = {"swebench_verified": [issue]}
        self.assertEqual(validate_snapshot(recipe), [issue])
        for length in (40, 64):
            self.assertEqual(validate_snapshot(dict(recipe, revision="a" * length)), [issue])
        for revision in ("HEAD", "a" * 39, "z" * 40, None):
            with self.subTest(revision=revision), self.assertRaisesRegex(ValueError, "invalid Harbor commit"):
                validate_snapshot(dict(recipe, revision=revision))
        with self.assertRaisesRegex(ValueError, "duplicate SWE-bench Verified checkout"):
            validate_snapshot({"swebench_verified": [issue, issue]})
