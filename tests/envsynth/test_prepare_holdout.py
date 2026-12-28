"""Generated prepare.py must materialize benchmark and holdout datasets."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

from data_designer.pipelines.envsynth import gym_contract


def _task(task_id: str) -> dict:
    return {
        "task_id": task_id,
        "env_release": {"ref_id": "demo", "fingerprint": "0" * 16},
        "goal": "complete the task",
        "success_check": {
            "verifier_spec": {
                "kind": "state_assert",
                "payload": {
                    "checks": [
                        {
                            "collection": "state",
                            "match": {"id": task_id},
                            "expect": {"status": "done"},
                        }
                    ]
                },
            }
        },
        "max_steps": 8,
        "seed": 42,
    }


def _write_package(
    benchmark_dir: Path,
    tasks: list[dict],
    split: dict,
    *,
    extra_member: str | None = None,
    result_contract: str | None = None,
) -> None:
    assets = benchmark_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    ref_id = "demo"
    profile = "neutral"
    files = {
        "fs/snapshot.jsonl": b'{"path":"/README.md","content":"evidence"}\n',
        "audit/manifest.json": b"{}\n",
        "audit/split_plan.json": (
            json.dumps(split, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8"),
    }
    if extra_member is not None:
        files[extra_member] = b"unexpected\n"
    fingerprint = gym_contract.compute_fingerprint(
        ref_id,
        1,
        profile,
        files,
    )
    for task in tasks:
        task["env_release"] = {
            "ref_id": ref_id,
            "fingerprint": fingerprint,
        }
    files["tasks.jsonl"] = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in tasks
    ).encode("utf-8")
    files["manifest.json"] = (
        json.dumps(
            {
                "ref_id": ref_id,
                "version": 1,
                "profile": profile,
                "fingerprint": fingerprint,
                **(
                    {"result_contract": result_contract}
                    if result_contract is not None
                    else {}
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    with zipfile.ZipFile(assets / "demo.zip", "w") as archive:
        for path, content in files.items():
            archive.writestr(path, content)


def test_generated_prepare_script_splits_train_and_holdout(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    tasks = [_task("train-1"), _task("validation-1"), _task("holdout-1")]
    split = {
        "search_train": ["train-1"],
        "validation": ["validation-1"],
        "holdout": ["holdout-1"],
        "views": {
            "ood_probe": [],
            "non_ood_holdout": ["holdout-1"],
        },
    }
    _write_package(benchmark_dir, tasks, split)
    prepare_path = benchmark_dir / "prepare.py"
    prepare_path.write_bytes(
        gym_contract.prepare_script(
            "demo", zip_name="demo.zip", data_name="demo.jsonl"
        )
    )

    first = subprocess.run(
        [sys.executable, str(prepare_path)],
        capture_output=True,
        text=True,
    )
    assert first.returncode == 0, first.stderr

    train_path = benchmark_dir / "data" / "demo.jsonl"
    holdout_path = benchmark_dir / "data" / "demo-holdout.jsonl"
    assert [json.loads(line)["task_id"] for line in train_path.read_text().splitlines()] == [
        "train-1",
        "validation-1",
    ]
    assert [
        json.loads(line)["task_id"] for line in holdout_path.read_text().splitlines()
    ] == ["holdout-1"]

    for path in (train_path, holdout_path):
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            assert row['responses_create_params'] == {'input': row['goal']}

    before = (train_path.read_bytes(), holdout_path.read_bytes())
    second = subprocess.run(
        [sys.executable, str(prepare_path)],
        capture_output=True,
        text=True,
    )
    assert second.returncode == 0, second.stderr
    assert (train_path.read_bytes(), holdout_path.read_bytes()) == before


def test_generated_prepare_script_rejects_non_public_zip_members(tmp_path):
    benchmark_dir = tmp_path / "benchmark"
    tasks = [_task("train-1")]
    split = {
        "search_train": ["train-1"],
        "validation": [],
        "holdout": [],
        "views": {
            "ood_probe": [],
            "non_ood_holdout": [],
        },
    }
    _write_package(
        benchmark_dir,
        tasks,
        split,
        extra_member="ignored/private.json",
    )
    prepare_path = benchmark_dir / "prepare.py"
    prepare_path.write_bytes(
        gym_contract.prepare_script(
            "demo", zip_name="demo.zip", data_name="demo.jsonl"
        )
    )

    prepared = subprocess.run(
        [sys.executable, str(prepare_path)],
        capture_output=True,
        text=True,
    )

    assert prepared.returncode != 0
    assert "non-public members" in prepared.stderr
    assert not (benchmark_dir / "data" / "demo.jsonl").exists()
    assert not (benchmark_dir / "data" / "demo-holdout.jsonl").exists()


def test_generated_prepare_script_allows_legacy_extra_members_when_disabled(
    tmp_path,
):
    benchmark_dir = tmp_path / "benchmark"
    tasks = [_task("train-1")]
    split = {
        "search_train": ["train-1"],
        "validation": [],
        "holdout": [],
        "views": {
            "ood_probe": [],
            "non_ood_holdout": [],
        },
    }
    _write_package(
        benchmark_dir,
        tasks,
        split,
        extra_member="legacy/extension.json",
    )
    prepare_path = benchmark_dir / "prepare.py"
    prepare_path.write_bytes(
        gym_contract.prepare_script(
            "demo",
            zip_name="demo.zip",
            data_name="demo.jsonl",
            enforce_whitelist=False,
        )
    )

    prepared = subprocess.run(
        [sys.executable, str(prepare_path)],
        capture_output=True,
        text=True,
    )

    assert prepared.returncode == 0, prepared.stderr
    assert (benchmark_dir / "data" / "demo.jsonl").is_file()


def test_generated_prepare_script_always_rejects_faultsrc_extra_members(
    tmp_path,
):
    benchmark_dir = tmp_path / "benchmark"
    tasks = [_task("train-1")]
    split = {
        "search_train": ["train-1"],
        "validation": [],
        "holdout": [],
        "views": {
            "ood_probe": [],
            "non_ood_holdout": [],
        },
    }
    _write_package(
        benchmark_dir,
        tasks,
        split,
        extra_member="ignored/private.json",
        result_contract=gym_contract.FAULTSRC_RESULT_CONTRACT,
    )
    prepare_path = benchmark_dir / "prepare.py"
    prepare_path.write_bytes(
        gym_contract.prepare_script(
            "demo",
            zip_name="demo.zip",
            data_name="demo.jsonl",
            enforce_whitelist=False,
        )
    )

    prepared = subprocess.run(
        [sys.executable, str(prepare_path)],
        capture_output=True,
        text=True,
    )

    assert prepared.returncode != 0
    assert "non-public members" in prepared.stderr
    assert not (benchmark_dir / "data" / "demo.jsonl").exists()


def test_benchmark_configs_register_holdout_dataset_path():
    config = gym_contract.benchmark_config(
        "demo", data_name="demo.jsonl", prompt_name="demo"
    )
    manifest = gym_contract.benchmark_manifest(
        "demo", data_name="demo.jsonl", description="demo"
    )

    expected = "benchmarks/demo/data/demo-holdout.jsonl"
    assert config["demo_agent"]["responses_api_agents"]["synth_env_agent"]["datasets"][0][
        "holdout_dataset_fpath"
    ] == expected
    assert manifest["datasets"][0]["holdout_dataset_fpath"] == expected
