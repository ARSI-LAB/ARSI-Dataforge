import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from base.provenance import content_digest
from data_designer.pipelines.perfworkload import api
from data_designer.pipelines.perfworkload.multi_session_cache_eviction import (
    multi_session_cache_eviction as eviction,
)
from data_designer.pipelines.perfworkload.multi_session_cache_eviction import verify
from data_designer.pipelines.perfworkload.tokenization import text_digest


class EvictionPressureTest(unittest.TestCase):
    def test_unicode_budget_boundary(self):
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers
        except ImportError:
            self.skipTest("tokenizers is unavailable")
        alphabet = pre_tokenizers.ByteLevel.alphabet()
        tokenizer = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        for symbol in ("龘", "😀", "👩‍💻"):
            with self.subTest(symbol=symbol):
                issue = {
                    "repo": "r",
                    "base_commit": "a",
                    "problem_statement": symbol * 2048,
                }
                text, measured = eviction._material(tokenizer, "c", "Q1", issue, 2048)
                self.assertEqual(measured, len(tokenizer.encode(text).ids))
                self.assertLessEqual(measured, 2048)
                self.assertGreater(measured, 2040)

    def test_grid_counts(self):
        cells = [cell for cell, _ in eviction._cells()]
        self.assertEqual(len(cells), 32)
        self.assertEqual(len({cell["workload_id"] for cell in cells}), 32)
        for initial, low, high in [(3, 8, 5), (5, 6, 4), (6, 5, 4), (8, 4, 4)]:
            for level, count in [("low", low), ("high", high)]:
                group = [
                    c
                    for c in cells
                    if c["initial"] == initial and c["pressure"] == level
                ]
                self.assertEqual({c["pressure_sessions"] for c in group}, {count})
                self.assertEqual(
                    {c["target_tokens"] for c in group}, {2048, 4096, 8192, 16384}
                )

    def test_schedule_identity_and_independent_issues(self):
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers
        except ImportError:
            self.skipTest("tokenizers is unavailable")
        tokenizer = Tokenizer(models.WordLevel({"unk": 0}, unk_token="unk"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        asset = {
            "tokenizer_json": tokenizer.to_str(),
            "chat_template": "",
            "profile": {
                "profile_id": "test",
                "schema_version": "agent-workload-tokenizer-v1",
                "tokenizer_id": "hf:test",
                "tokenizer_sha256": text_digest(tokenizer.to_str()),
                "chat_template_sha256": text_digest(""),
                "add_special_tokens": False,
                "normalization": "none",
                "tool_serialization": "canonical-json",
                "tokenizers_version": "0.22.2",
            },
        }
        recipe = {
            "swebench_verified": [
                {
                    "repo": "org/repo",
                    "base_commit": "a" * 40,
                    "instance_id": f"org__repo-{i:02d}",
                    "problem_statement": "issue",
                }
                for i in range(11)
            ]
        }
        counts = {5: {"low": 6}}
        with (
            patch.object(eviction, "COMPACT_TOKENS", 64),
            patch.object(eviction, "PRESSURE_COUNTS", counts),
            patch.object(eviction, "TARGET_TOKENS", (2048,)),
            patch.object(eviction, "PRESSURE_TOKENS", {"low": 32}),
        ):
            files, *_ = eviction.compile_cases(recipe, asset, 1)
            manifest = {
                "counts": {eviction.SCENARIO: 1},
                "seed": 1,
                "tokenizer_profiles": ["test"],
            }
            verify(manifest, files, deep=True)
            (cell,) = files["coverage.json"]["cells"]
            self.assertEqual(cell["workload_id"], "init5.pressure6.target2048.low")
            self.assertEqual((cell["initial"], cell["pressure_sessions"]), (5, 6))
            path = f"workloads/{cell['workload_id']}.json"
            layout = files[path]["structure"]
            self.assertEqual(layout["pressure"], ["Q6", "Q7", "Q8", "Q9", "Q10", "Q11"])
            sources = [s["instance_id"] for s in layout["sessions"]]
            self.assertEqual(len(set(sources)), 11)
            self.assertEqual(len({s["content_ref"] for s in layout["sessions"]}), 11)
            for change in (
                "extra",
                "missing",
                "recipe",
                "asset",
                "resource",
                "profile",
            ):
                bad = deepcopy(files)
                if change == "extra":
                    bad["workloads/extra.json"] = {}
                elif change == "missing":
                    del bad["tokenizers/test.json"]
                elif change == "recipe":
                    for issue in bad[f"generation/{eviction.SCENARIO}.json"][
                        "swebench_verified"
                    ]:
                        issue["instance_id"] += "0"
                elif change == "resource":
                    bad[next(k for k in bad if k.startswith("resources/"))]["extra"] = 1
                elif change == "profile":
                    bad["tokenizers/test.json"]["profile"]["profile_id"] = "other"
                else:
                    bad["tokenizers/test.json"]["tokenizer_json"] += " "
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify(manifest, bad)
            with self.assertRaisesRegex(ValueError, "one tokenizer"):
                verify(dict(manifest, tokenizer_profiles="x"), files)
            for field, value in (
                ("schema_version", "other"),
                ("scenario", "other"),
                ("tokenizer_profile", "other"),
                ("sampling.seed", True),
                ("task.resume_text", "other"),
                ("metadata.initial", 5.0),
                ("session.extra", True),
                ("session.text_tokens", 65),
                ("session.text_tokens", False),
                ("session.instance_id", "other"),
            ):
                bad = deepcopy(files)
                case = bad[path]
                group, _, key = field.rpartition(".")
                target = (
                    case["structure"]["sessions"][0]
                    if group == "session"
                    else case.get(group, case)
                )
                target[key] = value
                case.pop("content_digest")
                case["content_digest"] = content_digest(case)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    verify(manifest, bad)
            bad = deepcopy(files)
            case = bad[path]
            case["structure"]["sessions"][0]["text_tokens"] -= 1
            case.pop("content_digest")
            case["content_digest"] = content_digest(case)
            verify(manifest, bad)
            with self.assertRaisesRegex(ValueError, "deterministic rebuild"):
                verify(manifest, bad, deep=True)
            bad = deepcopy(files)
            bad["workloads/extra.json"] = {}
            # Republish the changed payload so all inventory and envelope digests are valid.
            with tempfile.TemporaryDirectory() as tmp:
                config = Path(tmp) / "job.json"
                output = Path(tmp) / "package"
                job = {
                    "set_id": "test",
                    "seed": 1,
                    "scenarios": {"multi_session_cache_eviction": {}},
                }
                config.write_text(json.dumps(job), encoding="utf-8")
                handler = api._SCENARIOS["multi_session_cache_eviction"]
                with patch.object(
                    handler, "build_files", return_value=(bad, 1, ["test"], {})
                ):
                    built = api.build_workload_set(config, output)
                self.assertNotIn("generator_version", built)
                with self.assertRaisesRegex(ValueError, "unreferenced package files"):
                    api.load_workload_set(output, deep=False)

            cell["pressure_sessions"] = 4
            with self.assertRaisesRegex(ValueError, "invalid coverage"):
                verify(manifest, files)
