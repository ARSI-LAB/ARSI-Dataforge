"""DataForge keeps package construction independent of Gym consumers."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_designer.cli.env import register


ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_TOKENS = (
    "clawcodex",
    "dsh_agent",
    "rsi_ascend",
)
SCANNED_ROOTS = (
    ROOT / "data_designer" / "integrations" / "gym",
    ROOT / "data_designer" / "pipelines" / "envsynth",
    ROOT / "data_designer" / "pipelines" / "faultsrc",
)


def test_dataforge_implementation_has_no_consumer_assembly_tokens() -> None:
    violations: list[str] = []
    for root in SCANNED_ROOTS:
        for path in sorted(root.rglob("*.py")):
            text = path.read_text(encoding="utf-8").lower()
            for token in FORBIDDEN_TOKENS:
                if token in text:
                    violations.append(f"{path.relative_to(ROOT)}: {token}")

    assert violations == []


def test_env_cli_exposes_only_package_boundary_actions() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    register(commands)

    env_parser = commands.choices["env"]
    action = next(
        action
        for action in env_parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )

    assert tuple(action.choices) == ("build", "publish", "split")
