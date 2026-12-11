import unittest

from data_designer.pipelines.perfworkload._prepare_tool_gap_collection import (
    MIN_RESULT_TOKENS,
    _long_resume_result_budget,
    build_case,
)


class ToolGapCollectionTest(unittest.TestCase):
    def test_build_case_clips_raw_results_to_target(self):
        issue = "\n\n".join(["opening " * 2000, "middle " * 2000, "closing " * 2000])
        record = {
            "instance_id": "pydata__xarray-3993",
            "repo": "pydata/xarray",
            "base_commit": "a" * 40,
            "problem_statement": issue,
        }
        count = lambda text: len(text.split())
        calibrated = "fragment " * 1000
        case, actual = build_case(record, (8, 1, 1024), 1.0, calibrated, count)
        self.assertLessEqual(max(actual.values()), 1024)
        self.assertGreaterEqual(actual["get_issue_excerpt"], 0.95 * 1024)
        for tool in case["tools"]:
            self.assertLessEqual(count(tool["result"]), 1024)

    def test_long_resume_budget_has_a_floor(self):
        self.assertEqual(_long_resume_result_budget(50_000), MIN_RESULT_TOKENS)
        self.assertEqual(_long_resume_result_budget(10_000), 29_000)


if __name__ == "__main__":
    unittest.main()
