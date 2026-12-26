"""§12.3 refresh-pins CLI: report-first, apply writes pins/history/data."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import types
import shutil
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import cli, refresh, source_pins
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.recipe import ReleaseRecipe
from data_designer.pipelines.faultsrc.scenario_data import dump_family
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from tests.faultsrc.fixtures import identifiable_scenario, make_spec

MODULE = "refresh_cli_test_recipe"
REPO = "cann/hccl"
FILE = "src/mod.cc"
TEXT = "EI0006 handshake timeout"


def _git(root, *args):
    return subprocess.run(
        [shutil.which("git") or "git", "-C", str(root), *args],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip()


def _commit(root, message):
    _ = _git(root, "add", "-A")
    _ = _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", message)
    return _git(root, "rev-parse", "HEAD")


def _scenario():
    anchor = AnchorRef(
        kind="source_anchor", repo=REPO, file=FILE, line=3,
        function="WaitLinkEstablish", expected_text=TEXT,
    )
    base = identifiable_scenario()
    steps = tuple(
        dataclasses.replace(step, evidence=anchor)
        if step.evidence.kind == "source_anchor" else step
        for step in base.chain.steps
    )
    return dataclasses.replace(
        base, chain=dataclasses.replace(base.chain, steps=steps)
    )


@pytest.fixture()
def env(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    origin.mkdir()
    _ = _git(origin, "init", "-q", "-b", "main")
    (origin / "src").mkdir()
    (origin / FILE).write_text(
        "// header\nint WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    (origin / "LICENSE").write_text(
        "CANN Open Software License Agreement Version 2.0\n",
        encoding="utf-8",
    )
    sha_a = _commit(origin, "A")
    (origin / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin, "B")
    clone = tmp_path / "clone"
    subprocess.run(
        [shutil.which("git") or "git", "clone", "-q", str(origin), str(clone)],
        capture_output=True, text=True, check=True, timeout=60,
    )
    recipe = ReleaseRecipe(
        name="refresh-test",
        catalog_factory=lambda: (_scenario(),),
        spec_factory=make_spec,
        holdout_families=("unrelated-family",),
        ref_id="faultsrc-refresh-test",
        version=7,
        seed=11,
        release_mode="candidate",
        source_checkout_roots={REPO: clone},
    )
    module = types.ModuleType(MODULE)
    module.RELEASE = recipe
    monkeypatch.setitem(sys.modules, MODULE, module)
    data_dir = tmp_path / "data"
    dump_family("demo", [_scenario()], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    entries = load_pin_entries()
    entries[REPO] = {
        **entries[REPO],
        "commit": sha_a,
        "license_evidence_sha256": source_pins.license_evidence_digest(
            source_pins.LICENSE_EVIDENCE[REPO],
            root=clone,
            commit=sha_a,
        ),
    }
    pins_path.write_text(
        json.dumps(
            {"schemaVersion": 1, "repos": entries},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return types.SimpleNamespace(
        tmp_path=tmp_path, sha_a=sha_a, sha_b=sha_b, recipe=recipe,
        data_dir=data_dir, pins_path=pins_path,
        history_path=tmp_path / "pin-history.jsonl",
        report_path=tmp_path / "delta.json",
    )


def _args(env, *extra):
    return [
        "refresh-pins", "--recipe", f"{MODULE}:RELEASE",
        "--to", env.sha_b,
        "--repos", REPO,
        "--report", str(env.report_path),
        "--pins-path", str(env.pins_path),
        "--data-dir", str(env.data_dir),
        "--history-path", str(env.history_path),
        *extra,
    ]


def test_report_only_writes_nothing(env):
    result = cli.main(_args(env))
    assert result["applied"] is False
    assert result["targets"] == {REPO: env.sha_b}
    report = json.loads(env.report_path.read_text(encoding="utf-8"))
    assert report["anchor_stats"]["MOVED"] >= 1
    pins = json.loads(env.pins_path.read_text(encoding="utf-8"))
    assert pins["repos"][REPO]["commit"] == env.sha_a  # untouched
    assert not env.history_path.exists()


def test_apply_updates_pins_history_and_data(env):
    result = cli.main(_args(env, "--apply", "--version", "8"))
    assert result["applied"] is True
    assert result["relocated"] == [_scenario().scenario_id]
    pins = json.loads(env.pins_path.read_text(encoding="utf-8"))
    assert pins["repos"][REPO]["commit"] == env.sha_b
    history = [
        json.loads(l)
        for l in env.history_path.read_text(encoding="utf-8").splitlines()
    ]
    assert history[0]["version"] == 8
    rows = json.loads((env.data_dir / "demo.json").read_text(encoding="utf-8"))
    lines = [
        step["evidence"]["line"]
        for step in rows[0]["chain"]["steps"]
        if step["evidence"]["kind"] == "source_anchor"
    ]
    assert lines and all(line == 8 for line in lines)


def test_apply_requires_version(env):
    with pytest.raises(ValueError, match="--version"):
        cli.main(_args(env, "--apply"))


def test_holdout_change_needs_approval(env, monkeypatch):
    recipe = dataclasses.replace(
        env.recipe, holdout_families=(_scenario().family,)
    )
    monkeypatch.setitem(sys.modules, MODULE, types.SimpleNamespace(RELEASE=recipe))
    with pytest.raises(refresh.RefreshError, match="holdout"):
        cli.main(_args(env, "--apply", "--version", "8"))
    result = cli.main(_args(env, "--apply", "--version", "8", "--approve-holdout"))
    assert result["applied"] is True
