import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from base.provenance import content_digest
from data_designer.pipelines.perfworkload import api
from data_designer.pipelines.perfworkload.tool_gap import package, tool_gap, validation


class ToolGapGenerationTest(unittest.TestCase):
    def test_issue_package_rebuild(self):
        issue = {
            "instance_id": "org__repo-1",
            "repo": "org/repo",
            "base_commit": "a" * 40,
            "problem_statement": "A repeatable problem.",
        }
        recipe = {"swebench_verified": [issue]}
        asset = {"profile": {"profile_id": "test"}}
        with (
            patch.multiple(
                tool_gap, WIDTHS=(2,), GAPS=(12,), ROUNDS=(2,), RESULT_BUDGETS=(8000,)
            ),
            patch.object(tool_gap, "token_counter", return_value=len),
            patch.object(validation, "validate_profile"),
        ):
            files, count, profiles, _ = package._compile_swebench(
                recipe, asset, 42, "test"
            )
            manifest = {
                "seed": 42,
                "set_id": "test",
                "tokenizer_profiles": profiles,
                "counts": {"tool_gap": count},
            }
            validation.verify(manifest, files, deep=True)

            for profiles in ("x", {"x": True}, [], ["test", "test"]):
                with (
                    self.subTest(profiles=profiles),
                    self.assertRaisesRegex(ValueError, "one tokenizer"),
                ):
                    validation.verify(
                        dict(manifest, tokenizer_profiles=profiles), files
                    )
            bad = deepcopy(files)
            bad["tokenizers/test.json"]["profile"]["profile_id"] = "other"
            with self.assertRaisesRegex(ValueError, "tokenizer reference"):
                validation.verify(manifest, bad)
            for key, value in (
                ("source", {}),
                ("extra", 1),
                ("initial_tokens", True),
                ("result_tokens", 8000.0),
            ):
                bad = deepcopy(files)
                cell = bad["coverage.json"]["cells"][0]
                work = bad[f"workloads/{cell['workload_id']}.json"]
                cell[key] = work["metadata"][key] = value
                work.pop("content_digest")
                work["content_digest"] = content_digest(work)
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(ValueError, "parameters|token counts"),
                ):
                    validation.verify(manifest, bad)

            bad = deepcopy(files)
            cell = bad["coverage.json"]["cells"][0]
            case = bad[f"workloads/{cell['workload_id']}.json"]
            cell["source"] = case["metadata"]["source"] = {}
            case.pop("content_digest")
            case["content_digest"] = content_digest(case)
            # Republish the changed payload so all inventory and envelope digests are valid.
            with tempfile.TemporaryDirectory() as tmp:
                config = Path(tmp) / "job.json"
                output = Path(tmp) / "package"
                job = {"set_id": "test", "seed": 42, "scenarios": {"tool_gap": {}}}
                config.write_text(json.dumps(job), encoding="utf-8")
                handler = api._SCENARIOS["tool_gap"]
                with patch.object(
                    handler, "build_files", return_value=(bad, 1, ["test"], {})
                ):
                    built = api.build_workload_set(config, output)
                self.assertNotIn("generator_version", built)
                with self.assertRaisesRegex(ValueError, "invalid tool_gap parameters"):
                    api.load_workload_set(output, deep=False)

    def test_grid_has_one_name_per_configuration(self):
        cells = list(tool_gap.grid())
        self.assertEqual(len(cells), 180)
        names = {row["workload_id"] for row in cells}
        self.assertEqual(len(names), 180)
        self.assertIn("tools8.gap45s.round4.result38k", names)

    def test_round_budget_is_shared_by_all_parallel_calls(self):
        issues = [
            {
                "instance_id": f"org__repo-{i}",
                "repo": "org/repo",
                "base_commit": "a" * 40,
                "problem_statement": "A repeatable problem.",
            }
            for i in range(180)
        ]
        with patch.object(tool_gap, "token_counter", return_value=len):
            for case, cell in tool_gap.generate(issues, 42, None):
                tools = case["tools"]
                self.assertEqual(len(tools), cell["parallel_width"])
                self.assertEqual(sum(len(t["result"]) for t in tools), cell["result_token_target"])
                self.assertEqual(max(t["latency_seconds"] for t in tools), cell["gap_seconds"])
                self.assertNotIn(cell["source"]["instance_id"], case["workload_id"])

    def test_incomplete_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct issues"):
            list(tool_gap.generate([], 42, None))
