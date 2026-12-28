import json
import subprocess
import tempfile
import unittest
import shutil
from pathlib import Path

from base.provenance import content_digest
from data_designer.pipelines.perfworkload.api import (
    build_workload_set,
    load_workload_set,
)
from data_designer.pipelines.perfworkload.post_compaction_prefill import verify
from data_designer.pipelines.perfworkload.post_compaction_prefill.post_compaction_prefill import (
    _fit,
    cells,
    compile_grid,
    normalize_grid,
)
from data_designer.pipelines.perfworkload.tokenization import (
    load_profile,
    text_digest,
    token_counter,
)


class PostCompactionPrefillTest(unittest.TestCase):
    def test_precise_case_names(self):
        grid = normalize_grid(
            {
                "budget_tokens": [32000, 32001],
                "obsolete_ratio": [0.25, 0.251],
                "segment_count": [16],
                "content_form": ["mixed"],
            }
        )
        self.assertEqual(
            {row[-1] for row in cells(grid)},
            {
                "budget32k.obsolete25.seg16.mixed",
                "budget32k.obsolete25.1.seg16.mixed",
                "budget32001.obsolete25.seg16.mixed",
                "budget32001.obsolete25.1.seg16.mixed",
            },
        )

    def test_full_grid_and_deterministic_cap(self):
        config = (
            Path(__file__).resolve().parents[2]
            / "examples/perfworkload/post_compaction_prefill/job-full-grid.json"
        )
        grid = json.loads(config.read_text(encoding="utf-8"))["scenarios"]["post_compaction_prefill"]["grid"]
        full = list(cells(normalize_grid(grid)))
        self.assertEqual(len(full), 108)
        self.assertEqual(len({cell[-1] for cell in full}), 108)
        self.assertEqual(full[0][:4], (32000, 0.25, 4, "chat_history"))
        self.assertEqual(full[-1][:4], (256000, 0.75, 64, "mixed"))
        grid["content_form"].reverse()
        grid["per_budget_instance_cap"] = {"256000": 1}
        self.assertEqual(list(cells(normalize_grid(grid))), full[:82])

    def test_partial_grid_keeps_default_cap(self):
        partial = normalize_grid({"segment_count": [16]})
        self.assertEqual(partial["per_budget_instance_cap"], {"256000": 1})
        self.assertEqual(len(list(cells(partial))), 5)
        explicit = normalize_grid({"segment_count": [16], "per_budget_instance_cap": {}})
        self.assertEqual(explicit["per_budget_instance_cap"], {})
        self.assertEqual(len(list(cells(explicit))), 6)

    def test_fit_uses_measured_filler_rate(self):
        content, tokens = _fit("head", 100, len, "x")
        self.assertEqual(len(content), 100)
        self.assertEqual(tokens, 100)
        self.assertGreater(len(content + "x"), 100)

    def test_long_issue_is_truncated_to_tail_budget(self):
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers
        except ImportError:
            self.skipTest("tokenizers is unavailable")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
            tokenizer_json = tokenizer.to_str()
            template = "{{ messages }}"
            (root / "tokenizer.json").write_text(tokenizer_json, encoding="utf-8")
            (root / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": template}), encoding="utf-8"
            )
            asset = load_profile(
                {
                    "test": {
                        "tokenizer_id": "hf:offline-test-fixture",
                        "tokenizer_file": "tokenizer.json",
                        "tokenizer_config": "tokenizer_config.json",
                        "tokenizer_sha256": text_digest(tokenizer_json),
                        "chat_template_sha256": text_digest(template),
                    }
                },
                root,
            )
            issue = {
                "instance_id": "pydata__xarray-3993",
                "repo": "pydata/xarray",
                "base_commit": "a" * 40,
                "problem_statement": "long issue body " * 10000,
            }
            grid = normalize_grid(
                {
                    "budget_tokens": [32000],
                    "obsolete_ratio": [0.75],
                    "segment_count": [16],
                    "content_form": ["mixed"],
                }
            )
            files, count, profiles = compile_grid(grid, 7, asset, [issue])
            record = files["workloads/budget32k.obsolete75.seg16.mixed.json"]
            tail = record["structure"]["segments"][-1]
            digest = tail["content_ref"].removeprefix("sha256:")
            content = files[f"resources/{digest}.json"]["content"]
            self.assertIn("[issue report truncated]", content)
            self.assertLessEqual(token_counter(asset)(content), tail["token_count"])
            self.assertLess(token_counter(asset)(content), token_counter(asset)(issue["problem_statement"]))
            verify(
                {"seed": 7, "counts": {"post_compaction_prefill": count}, "tokenizer_profiles": profiles},
                files,
                deep=True,
            )

    def test_default_grid_package_round_trip(self):
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers
        except ImportError:
            self.skipTest("tokenizers is unavailable")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
            tokenizer_json = tokenizer.to_str()
            template = "{{ messages }}"
            (root / "tokenizer.json").write_text(tokenizer_json, encoding="utf-8")
            (root / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": template}), encoding="utf-8"
            )
            issue = {
                "instance_id": "pydata__xarray-3993",
                "repo": "pydata/xarray",
                "base_commit": "a" * 40,
                "problem_statement": "Preserve coordinate names when selecting a subset.",
            }
            repo = root / "harbor"
            row = repo / "datasets/swebench-verified/pydata__xarray-3993/tests/config.json"
            row.parent.mkdir(parents=True)
            row.write_text(json.dumps({**issue, "extra_dataset_field": []}), encoding="utf-8")
            subprocess.run([shutil.which("git") or "git", "init", "-q", str(repo)], check=True)
            subprocess.run([shutil.which("git") or "git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                [
                    shutil.which("git") or "git",
                    "-C",
                    str(repo),
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.invalid",
                    "commit",
                    "-qm",
                    "Add issue",
                ],
                check=True,
            )
            # Generation must read the pinned revision, even if the worktree differs.
            row.unlink()
            job = {
                "input": {"harbor_repo": "harbor", "revision": "HEAD"},
                "schema_version": "dataforge-workload-job-v1",
                "set_id": "post-compaction-prefill-test",
                "seed": 123,
                "scenarios": {"post_compaction_prefill": {"enabled": True}},
                "tokenizer_profiles": {
                    "test": {
                        "tokenizer_id": "hf:offline-test-fixture",
                        "tokenizer_file": "tokenizer.json",
                        "tokenizer_config": "tokenizer_config.json",
                        "tokenizer_sha256": text_digest(tokenizer_json),
                        "chat_template_sha256": text_digest(template),
                    }
                },
            }
            config = root / "job.json"
            config.write_text(json.dumps(job), encoding="utf-8")
            package = root / "package"
            built = build_workload_set(config, package)
            repo.rename(root / "harbor-moved")
            manifest, files = load_workload_set(package, deep=True)
            self.assertEqual(built, manifest)
            self.assertNotIn("generator_version", manifest)
            self.assertEqual(manifest["counts"], {"post_compaction_prefill": 5})
            self.assertEqual(manifest["realization"], {"post_compaction_prefill": "harness_behavior"})
            self.assertEqual(
                files["coverage.json"]["token_bins"],
                {"post_compaction_prefill": {"32k": 2, "128k": 2, "256k": 1}},
            )

            record = files["workloads/budget256k.obsolete25.seg16.mixed.json"]
            self.assertEqual(record["metadata"]["source"]["instance_id"], "pydata__xarray-3993")
            self.assertEqual(record["metadata"]["source"]["dataset"], "SWE-bench Verified")
            self.assertEqual(record["metadata"]["content_form"], "mixed")
            structure = record["structure"]
            segments = structure["segments"]
            tail_digest = segments[-1]["content_ref"].removeprefix("sha256:")
            self.assertIn(issue["problem_statement"], files[f"resources/{tail_digest}.json"]["content"])
            obsolete = [item for item in segments if item["role"] == "obsolete_head"]
            self.assertLess(len({item["content_ref"] for item in obsolete}), len(obsolete))
            self.assertTrue(all(item["superseded_by"] == ["s16"] for item in obsolete))
            count = token_counter(files["tokenizers/test.json"])
            total = count(record["task"]["task_text"])
            for item in segments:
                digest = item["content_ref"].removeprefix("sha256:")
                actual = count(files[f"resources/{digest}.json"]["content"])
                self.assertEqual(actual, item["token_count"])
                total += actual
            self.assertEqual(total, record["load_hypothesis"]["context_tokens"])
            self.assertGreater(total, structure["budget_tokens"])
            self.assertLessEqual(total, structure["budget_tokens"] + structure["tolerance_tokens"])

            structure["required_segment_ids"].append(obsolete[0]["segment_id"])
            del record["content_digest"]
            record["content_digest"] = content_digest(record)
            with self.assertRaisesRegex(ValueError, "required_segment_ids"):
                verify(manifest, files)

            structure["required_segment_ids"].pop()
            obsolete[0]["superseded_by"] = ["s1"]
            del record["content_digest"]
            record["content_digest"] = content_digest(record)
            with self.assertRaisesRegex(ValueError, "superseded_by"):
                verify(manifest, files)

            boundary_grid = normalize_grid(
                {
                    "budget_tokens": [300000],
                    "obsolete_ratio": [0.25],
                    "segment_count": [2],
                }
            )
            boundary, _, _ = compile_grid(
                boundary_grid,
                job["seed"],
                files["tokenizers/test.json"],
                files["generation/post_compaction_prefill.json"]["swebench_verified"],
            )
            record = boundary["workloads/budget300k.obsolete25.seg2.mixed.json"]
            structure = record["structure"]
            self.assertEqual(
                [part["role"] for part in structure["segments"]], ["obsolete_head", "working_tail"]
            )
            self.assertEqual(structure["required_segment_ids"], ["s2"])
            self.assertEqual(structure["segments"][0]["superseded_by"], ["s2"])
            tail_digest = structure["segments"][1]["content_ref"].removeprefix("sha256:")
            tail = boundary[f"resources/{tail_digest}.json"]["content"]
            self.assertIn("Repository: pydata/xarray", tail)
            self.assertIn(issue["problem_statement"], tail)
