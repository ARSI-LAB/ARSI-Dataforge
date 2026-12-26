import json
import tempfile
import unittest
from argparse import ArgumentParser
from pathlib import Path

from data_designer.pipelines.perfworkload.api import _SCENARIOS
from data_designer.pipelines.perfworkload.prepare import add_prepare_arguments, prepare


class PrepareInstanceTest(unittest.TestCase):
    def test_instance_dir_dispatch(self):
        parser = ArgumentParser()
        add_prepare_arguments(parser)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            issue = {
                "instance_id": "org__project-1",
                "repo": "org/project",
                "base_commit": "a" * 40,
                "problem_statement": "First issue",
            }
            (root / "tests/config.json").write_text(json.dumps(issue), encoding="utf-8")
            output = root / "job.json"
            common = ["--instance-dir", tmp, "--output", str(output), "--scenario"]
            for name in set(_SCENARIOS) - {"tool_gap"}:
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "--instance-dir"):
                    prepare(parser.parse_args([*common, name]))
                self.assertFalse(output.exists())
            result = prepare(parser.parse_args([*common, "tool_gap"]))
            self.assertEqual(result["scenario"], "tool_gap")
            self.assertEqual(result["cases"], len(json.loads(output.read_bytes())["cases"]))
