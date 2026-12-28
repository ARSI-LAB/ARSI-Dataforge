"""Generic audit-asset extension point in build_env_package (S0 plan Task 1).

Audit assets are audit-only text files: redacted, fingerprinted, never visible
to Gym, and never allowed to collide with compiler or reserved audit paths.
"""

from __future__ import annotations

import pytest

from data_designer.pipelines.envsynth import package

TERMINAL_COMMAND = "cat README.md > report.md"
TERMINAL_EXPECTED = {"/report.md": "release checklist\n"}


def _terminal_domain():
    return {
        "family": "terminal",
        "schemaVersion": "domain-terminal-v1",
        "glossary": ["report"],
        "chunks": [
            {
                "chunk_id": "chunk-terminal-1",
                "text": "Create the report file from README with cat.",
                "role": "seed",
            }
        ],
        "terminal": {
            "workspace": {"/README.md": "release checklist\n"},
            "replay": {
                "entries": [
                    {
                        "cwd": "/",
                        "cmd": TERMINAL_COMMAND,
                        "stdout": "",
                        "fs_writes": dict(TERMINAL_EXPECTED),
                        "done": True,
                    }
                ]
            },
            "danger_patterns": ["rm -rf /"],
            "command_max_length": 2000,
            "dynamics": "replay",
        },
    }


def _terminal_draft():
    verifier = {
        "kind": "artifact_compare",
        "payload": {
            "artifact": {"path": "/report.md", "format": "text"},
            "gold": {"report": TERMINAL_EXPECTED["/report.md"]},
        },
        "generator_ref": "envsynth@test#seed=42",
    }
    task = {
        "task_id": "terminal-task-1",
        "anchor_id": "terminal-anchor-1",
        "instruction": "Create /report.md from /README.md using cat.",
        "initial_state": {"env": {"cwd": "/"}},
        "gold_solution": {"report": TERMINAL_EXPECTED["/report.md"]},
        "negative_solution": {"report": "wrong content\n"},
        "verifier_spec": verifier,
        "expected_files": dict(TERMINAL_EXPECTED),
    }
    anchor = {
        "anchor_id": "terminal-anchor-1",
        "text": "Create the report file from README with cat.",
        "gold_solution": dict(task["gold_solution"]),
        "negative_solution": dict(task["negative_solution"]),
    }
    return {"tasks": [task], "anchors": [anchor], "rules": []}


def _build(**kwargs):
    return package.build_env_package(
        _terminal_domain(),
        _terminal_draft(),
        ref_id="audit-assets-test",
        version=1,
        profile="terminal",
        **kwargs,
    )


def test_audit_assets_land_under_audit_and_are_fingerprinted():
    bundle = _build(audit_assets={"audit/strategies/demo.md": "# strategy\n"})
    assert bundle.files["audit/strategies/demo.md"] == b"# strategy\n"
    assert "audit/strategies/demo.md" not in bundle.files["tasks.jsonl"].decode()
    other = _build(audit_assets={"audit/strategies/demo.md": "# different\n"})
    digest = package.compute_content_digest("audit-assets-test", "terminal", bundle.files)
    other_digest = package.compute_content_digest("audit-assets-test", "terminal", other.files)
    assert digest != other_digest


@pytest.mark.parametrize(
    "assets",
    [
        {"audit/strategies": "x", "audit/strategies/demo.md": "y"},
        {"audit/strategies/demo.md": "y", "audit/strategies": "x"},
        {"audit/grounding": "x"},
        {"audit/tasks.jsonl/sub.md": "x"},
        {"audit/manifest.json/nested.md": "x"},
    ],
)
def test_audit_asset_prefix_collisions_rejected_at_build_time(assets):
    with pytest.raises(package.EnvPackageError):
        _ = _build(audit_assets=assets)


def test_default_none_keeps_package_unchanged():
    plain = _build()
    explicit = _build(audit_assets=None)
    assert plain.files == explicit.files
    assert plain.asset_sha256 == explicit.asset_sha256


@pytest.mark.parametrize(
    "path",
    [
        "audit/../env_spec.json",
        "/audit/x.md",
        "audit//x.md",
        "audit/./x.md",
        "audit\\x.md",
        "strategies/x.md",
        "audit/tasks.jsonl",
        "audit/manifest.json",
        "env_spec.json",
    ],
)
def test_invalid_or_colliding_audit_asset_paths_rejected(path):
    with pytest.raises(package.EnvPackageError):
        _ = _build(audit_assets={path: "x"})


def test_non_string_asset_value_rejected():
    with pytest.raises(package.EnvPackageError):
        _ = _build(audit_assets={"audit/x.md": 3})
