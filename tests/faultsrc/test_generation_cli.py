"""CLI wiring for the agent-native generation workspace."""

from __future__ import annotations

import json
import subprocess
import shutil
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import cli
from data_designer.pipelines.faultsrc.generation import tools as generation_tools


def _request(tmp_path, *, checkout_root: Path | None = None):
    return {
        "schema_version": 1,
        "request_id": "cli-generation-001",
        "seed": 42,
        "ruleset": {
            "id": "ascend-faultsrc-modeling-rules",
            "version": "1",
        },
        "source": {
            "pins_path": "scenarios/data/pins.json",
            "checkout_roots": {
                "cann/hccl": str(checkout_root or tmp_path / "src")
            },
            "repositories": ["cann/hccl"],
        },
        "scope": {
            "families": ["build-handshake"],
            "components": ["hccl"],
            "domains": ["D1", "D2"],
            "scene_target_size": 2,
            "difficulty_mix": {"L1": 0.5, "L2": 0.5},
            "ambiguity_fraction": 0.0,
        },
    }


def _git_repo_with_commit(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "checkout"
    repo.mkdir()
    (repo / "README.md").write_text("fixture\n", encoding="utf-8")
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
            "user.name=Generation CLI Test",
            "-c",
            "user.email=generation-cli@example.invalid",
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


def _write_temp_pins(
    tmp_path: Path,
    *,
    commit: str,
) -> Path:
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
    pins_root = tmp_path / "faultsrc-package"
    target = pins_root / "scenarios" / "data" / "pins.json"
    target.parent.mkdir(parents=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return pins_root


def test_generation_init_creates_workspace_from_validated_request(
    tmp_path, monkeypatch
):
    repo, commit = _git_repo_with_commit(tmp_path)
    pins_root = _write_temp_pins(tmp_path, commit=commit)
    monkeypatch.setattr(generation_tools, "_FAULTSRC_ROOT", pins_root)
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(_request(tmp_path, checkout_root=repo)),
        encoding="utf-8",
    )

    result = cli.main(
        [
            "generation",
            "init",
            "--workspace",
            str(tmp_path),
            "--request",
            str(request),
        ]
    )

    workspace = tmp_path / ".faultsrc-generation" / "cli-generation-001"
    assert result["workspace"] == str(workspace)
    assert (workspace / "request.json").is_file()
    assert (workspace / "ruleset.lock.json").is_file()
    assert (workspace / "candidates.jsonl").is_file()
    assert json.loads(
        (workspace / "pins.lock.json").read_text(encoding="utf-8")
    )["pins_path"] == "scenarios/data/pins.json"


def test_generation_init_rejects_missing_checkout(tmp_path):
    request = tmp_path / "request.json"
    missing = tmp_path / "missing-checkout"
    request.write_text(
        json.dumps(_request(tmp_path, checkout_root=missing)),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="checkout"):
        cli.main(
            [
                "generation",
                "init",
                "--workspace",
                str(tmp_path),
                "--request",
                str(request),
            ]
        )


def test_generation_cli_delegates_candidate_and_status(monkeypatch, tmp_path):
    calls = []
    workspace = tmp_path / "workspace"
    record = tmp_path / "candidate.json"
    record.write_text(json.dumps({"candidate_id": "c1"}), encoding="utf-8")

    monkeypatch.setattr(
        cli,
        "_generation_tools",
        lambda: type(
            "Tools",
            (),
            {
                "candidate_record": staticmethod(
                    lambda ws, payload: calls.append(("candidate", ws, payload))
                    or {"ok": True}
                ),
                "generation_status": staticmethod(
                    lambda ws: calls.append(("status", ws)) or {"ready": True}
                ),
            },
        )(),
    )

    assert cli.main(
        [
            "generation",
            "candidate",
            "--workspace",
            str(workspace),
            "--record",
            str(record),
        ]
    ) == {"ok": True}
    assert cli.main(
        ["generation", "status", "--workspace", str(workspace)]
    ) == {"ready": True}
    assert [call[0] for call in calls] == ["candidate", "status"]
