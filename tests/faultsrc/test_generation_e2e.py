"""End-to-end checks for Agent-native generation and reviewed-pack handoff."""

from __future__ import annotations

import json
import subprocess
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from data_designer.pipelines.faultsrc import cli
from data_designer.pipelines.faultsrc import recipe as recipe_module
from data_designer.pipelines.faultsrc.generation import tools as generation_tools
from data_designer.pipelines.faultsrc.scenario_data import scenario_to_dict
from tests.faultsrc.fixtures import identifiable_scenario, make_spec


def _git_repo_with_anchors(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "checkout"
    repo.mkdir()
    files = {
        "src/train.py": "\n" * 41 + "def train_step():\n    return None\n",
        "src/hccl_transport.cc": "\n" * 87 + "void transport();\n",
        "src/hccl_socket_manager.cc": "\n" * 820 + "void socket();\n",
    }
    for relative, content in files.items():
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(
        [shutil.which("git") or "git", "init", "-q", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), "add", "."],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            shutil.which("git") or "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Generation E2E Test",
            "-c",
            "user.email=generation-e2e@example.invalid",
            "commit",
            "-q",
            "-m",
            "fixture",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return repo, commit


def _pins_root(tmp_path: Path, commit: str) -> Path:
    source = (
        Path(__file__).resolve().parents[2]
        / "data_designer"
        / "pipelines"
        / "faultsrc"
        / "scenarios"
        / "data"
        / "pins.json"
    )
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["repos"]["cann/hccl"]["commit"] = commit
    root = tmp_path / "faultsrc-package"
    target = root / "scenarios" / "data" / "pins.json"
    target.parent.mkdir(parents=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return root


def _request(checkout: Path) -> dict:
    return {
        "schema_version": 1,
        "request_id": "generation-e2e-001",
        "seed": 42,
        "ruleset": {
            "id": "ascend-faultsrc-modeling-rules",
            "version": "1",
        },
        "source": {
            "pins_path": "scenarios/data/pins.json",
            "checkout_roots": {"cann/hccl": str(checkout)},
            "repositories": ["cann/hccl"],
        },
        "scope": {
            "families": ["build-handshake"],
            "components": ["hccl"],
            "domains": ["D1", "D4"],
            "scene_target_size": 1,
            "difficulty_mix": {"L1": 1.0},
            "ambiguity_fraction": 0.0,
        },
    }


def test_generation_cli_emits_manifest_and_requires_expert_evidence(
    tmp_path, monkeypatch
):
    checkout, commit = _git_repo_with_anchors(tmp_path)
    pins_root = _pins_root(tmp_path, commit)
    monkeypatch.setattr(generation_tools, "_FAULTSRC_ROOT", pins_root)
    monkeypatch.setattr(
        recipe_module,
        "load_recipe",
        lambda ref: SimpleNamespace(spec_factory=make_spec),
    )

    request_path = tmp_path / "request.json"
    request_path.write_text(
        json.dumps(_request(checkout), ensure_ascii=False),
        encoding="utf-8",
    )
    init = cli.main(
        [
            "generation",
            "init",
            "--workspace",
            str(tmp_path),
            "--request",
            str(request_path),
        ]
    )
    workspace = Path(init["workspace"])

    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": "candidate-e2e-001",
                "root_type": "peer_process_exit",
                "target": "rank-3",
                "domain": "D1",
                "entry_signal": "EI0006 handshake failure",
                "entry_codes": ["EI0006"],
                "supporting_evidence": ["rank-3 exited before handshake"],
                "counter_evidence": ["rank-3 emitted no timeout"],
                "competing_causes": ["rank-2 clock skew"],
                "anchor": {
                    "kind": "source_anchor",
                    "repo": "cann/hccl",
                    "file": "src/train.py",
                    "line": 42,
                    "commit": commit,
                },
                "state": "accepted",
            }
        ),
        encoding="utf-8",
    )
    candidate = cli.main(
        [
            "generation",
            "candidate",
            "--workspace",
            str(workspace),
            "--record",
            str(candidate_path),
        ]
    )
    assert candidate["state"] == "accepted"

    draft = scenario_to_dict(identifiable_scenario())
    draft_path = workspace / "drafts" / f"{draft['scenario_id']}.json"
    draft_path.write_text(
        json.dumps(draft, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    cli.main(
        [
            "generation",
            "validate",
            "--workspace",
            str(workspace),
            "--draft",
            str(draft_path),
        ]
    )

    strategies_path = tmp_path / "strategies.json"
    strategies_path.write_text(
        json.dumps(
            {"build-handshake": "inspect handshake logs before config changes"}
        ),
        encoding="utf-8",
    )
    cli.main(
        [
            "generation",
            "compile",
            "--workspace",
            str(workspace),
            "--batch-id",
            "e2e-batch",
            "--strategies",
            str(strategies_path),
        ]
    )

    pack_dir = workspace / "bundle" / "packs" / "e2e-batch" / "build-handshake"
    assert {path.name for path in pack_dir.iterdir()} == {
        "scenarios.json",
        "batch-delta.json",
        "strategies.json",
    }
    manifest_path = workspace / "bundle" / "generation-manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "generated_unreviewed"
    assert manifest["packs"][0]["family"] == "build-handshake"
