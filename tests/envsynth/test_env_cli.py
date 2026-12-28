"""CLI coverage for ``dataforge env`` package-boundary commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from data_designer.cli.main import main
from data_designer.pipelines.envsynth.build_api import EnvBuildError, build_env
from data_designer.pipelines.envsynth.package import deterministic_zip_bytes
from data_designer.pipelines.envsynth.package_identity import compute_fingerprint


REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_MODULE = "tests.envsynth.test_env_cli"
REF_ID = "ascend-faultsrc-cli-test"
BENCHMARK = "synth-ascend-faultsrc-cli-test"
DATASET = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "envsynth"
    / "ascend_fault"
    / "cases.jsonl"
)
SPLIT_PLAN = REPO_ROOT / "tests" / "fixtures" / "envsynth" / "ascend_fault" / "split.json"


def load_records(path: Path):
    """Load the fixture JSONL through the public build-profile contract."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def select_for_build(records, selection):
    """Expose the records covered by the checked-in split plan."""
    if selection not in ("all", "default", "verified-with-signatures"):
        raise ValueError("unsupported test selection: {}".format(selection))
    plan = json.loads(SPLIT_PLAN.read_text(encoding="utf-8"))
    selected_ids = {
        task_id
        for partition in plan.values()
        for task_id in partition
    }
    return [record for record in records if record["id"] in selected_ids]


def selection_summary(records, cases):
    return {
        "selectedRecords": len(cases),
        "sourceRecords": len(records),
        "selection": "verified-with-signatures",
    }


def build_inputs(cases, *, max_steps: int = 24):
    """Compile fixture IDs into a valid terminal-profile build input."""
    report = "release checklist\n"
    tasks = []
    anchors = []
    chunks = []
    for case in cases:
        task_id = str(case["id"])
        anchor_id = "anchor-{}".format(task_id)
        instruction = "Read /README.md and create /report.md for {}.".format(task_id)
        gold = {"report": report}
        negative = {"report": "wrong content\n"}
        tasks.append(
            {
                "task_id": task_id,
                "anchor_id": anchor_id,
                "instruction": instruction,
                "initial_state": {"env": {"cwd": "/"}},
                "gold_solution": dict(gold),
                "negative_solution": dict(negative),
                "verifier_spec": {
                    "kind": "artifact_compare",
                    "payload": {
                        "artifact": {"path": "/report.md", "format": "text"},
                        "gold": dict(gold),
                    },
                    "generator_ref": "envsynth@test#seed=42",
                },
                "expected_files": {"/report.md": report},
                "max_steps": max_steps,
            }
        )
        anchors.append(
            {
                "anchor_id": anchor_id,
                "text": instruction,
                "gold_solution": dict(gold),
                "negative_solution": dict(negative),
            }
        )
        chunks.append(
            {
                "chunk_id": "chunk-{}".format(task_id),
                "text": instruction,
                "role": "seed",
            }
        )
    domain = {
        "family": "terminal",
        "schemaVersion": "domain-terminal-v1",
        "glossary": ["report"],
        "chunks": chunks,
        "terminal": {
            "workspace": {"/README.md": report},
            "replay": {
                "entries": [
                    {
                        "cwd": "/",
                        "cmd": "cat README.md > report.md",
                        "stdout": "",
                        "fs_writes": {"/report.md": report},
                        "done": True,
                    }
                ]
            },
            "danger_patterns": ["rm -rf /"],
            "command_max_length": 2000,
            "dynamics": "replay",
        },
    }
    draft = {"tasks": tasks, "anchors": anchors, "rules": []}
    return domain, draft


def _legal_package_zip() -> bytes:
    ref_id = "cli-stage-package"
    base_files = {
        "tasks.jsonl": b'{"task_id":"task-1"}\n',
        "fs/snapshot.jsonl": b'{"path":"/README.md","content":"evidence\\n"}\n',
    }
    manifest = {
        "ref_id": ref_id,
        "version": 1,
        "profile": "neutral",
        "fingerprint": compute_fingerprint(ref_id, "1", "neutral", base_files),
    }
    files = dict(base_files)
    files["manifest.json"] = (
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    return deterministic_zip_bytes(files)


def _write_yaml(path: Path, value: dict) -> None:
    path.write_text(
        yaml.safe_dump(value, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _fake_gym(tmp_path: Path, *, agent_bin: Path | None = None) -> Path:
    gym = tmp_path / "gym"
    overlay = gym / "overlay"
    (overlay / "resources_servers/synth_env/configs").mkdir(parents=True)
    (overlay / "responses_api_agents/dsh_agent/configs").mkdir(parents=True)
    (overlay / "overlay-manifest.yaml").write_text(
        yaml.safe_dump({"components": {}}, sort_keys=False), encoding="utf-8"
    )
    (overlay / "resources_servers/synth_env/configs/synth_env.yaml").write_text(
        yaml.safe_dump(
            {"synth_env": {"resources_servers": {"synth_env": {"package_paths": []}}}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (overlay / "responses_api_agents/dsh_agent/configs/rsi_ascend_dsh_candidate.yaml").write_text(
        yaml.safe_dump(
            {
                "synth_env": {
                    "resources_servers": {"synth_env": {"package_paths": []}}
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    tool = gym / "scripts/refactor/update_overlay_manifest.py"
    tool.parent.mkdir(parents=True)
    tool.write_text(
        "import hashlib, sys\n"
        "from pathlib import Path\n"
        "import yaml\n"
        "overlay = Path(sys.argv[sys.argv.index('--overlay') + 1])\n"
        "path = overlay / 'overlay-manifest.yaml'\n"
        "manifest = yaml.safe_load(path.read_text(encoding='utf-8'))\n"
        "for node, item in (manifest.get('components') or {}).items():\n"
        "    item['tree_sha256'] = hashlib.sha256(node.encode()).hexdigest()\n"
        "path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding='utf-8')\n",
        encoding="utf-8",
    )
    if agent_bin is not None:
        agent_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "from pathlib import Path\n"
            "args = dict(item[1:].split('=', 1) for item in sys.argv[1:] if item.startswith('+'))\n"
            "source = Path(args['input_jsonl_fpath'])\n"
            "target = Path(args['output_jsonl_fpath'])\n"
            "target.write_text(source.read_text(encoding='utf-8') + '\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        agent_bin.chmod(0o755)
    return gym


def _build_config(tmp_path: Path, *, name: str = "build.yaml") -> Path:
    path = tmp_path / name
    _write_yaml(
        path,
        {
            "schema_version": "env-build-v1",
            "domain": PROFILE_MODULE,
            "profile": "terminal",
            "data": str(DATASET),
            "work_dir": str(tmp_path / "build"),
            "ref_id": REF_ID,
            "version": 1,
            "seed": 42,
            "max_steps": 24,
            "selection": "verified-with-signatures",
            "quality_threshold": 0.5,
            "summary_name": "example_summary.json",
            "verify_gym": False,
        },
    )
    return path


def test_env_build_cli_writes_immutable_package(tmp_path, capsys):
    config = _build_config(tmp_path)
    assert main(["env", "build", "--config", str(config)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "ok"
    assert output["selection"]["selectedRecords"] == 19
    assert output["dataDesigner"]["taskCount"] == 19
    assert output["dataDesigner"]["replayEntries"] == 1
    assert output["dataDesigner"]["gatePassed"] is True
    summary = tmp_path / "build" / "example_summary.json"
    assert summary.is_file()
    assert json.loads(summary.read_text(encoding="utf-8"))["status"] == "ok"
    assert (tmp_path / "build" / "release" / "package" / "manifest.json").is_file()


def test_env_split_cli_refuses_non_partition(tmp_path, capsys):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        "\n".join(json.dumps({"task_id": task_id}) for task_id in ("a", "b", "c"))
        + "\n",
        encoding="utf-8",
    )
    plan = tmp_path / "split.json"
    plan.write_text(
        json.dumps({"search_train": ["a"], "validation": ["b"], "holdout": []}),
        encoding="utf-8",
    )
    assert main(
        [
            "env",
            "split",
            "--tasks",
            str(tasks),
            "--plan",
            str(plan),
            "--output",
            str(tmp_path / "split"),
            "--prefix",
            "case_",
        ]
    ) == 1
    assert "partition" in capsys.readouterr().err


def test_env_build_rejects_reused_work_dir(tmp_path, capsys):
    config = _build_config(tmp_path)
    assert main(["env", "build", "--config", str(config)]) == 0
    capsys.readouterr()
    assert main(["env", "build", "--config", str(config)]) == 1
    assert "must not exist" in capsys.readouterr().err


def test_build_env_requires_explicit_data_and_domain(tmp_path):
    with pytest.raises(EnvBuildError, match="data is required"):
        build_env(
            ref_id="missing-data",
            domain="missing_data_profile",
            work_dir=str(tmp_path / "missing-data"),
        )
    with pytest.raises(EnvBuildError, match="domain is required"):
        build_env(
            data=str(DATASET),
            ref_id="missing-domain",
            work_dir=str(tmp_path / "missing-domain"),
        )


def test_retired_ascend_fault_alias_is_not_a_builtin_domain():
    with pytest.raises(EnvBuildError, match="cannot import domain profile"):
        build_env(
            data=str(DATASET),
            ref_id="retired-ascend-fault",
            domain="ascend-fault",
            work_dir="unused",
        )
