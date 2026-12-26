"""Transactional refresh behavior across scenario, pin, and history files."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import shutil
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import persistent_transaction, refresh
from data_designer.pipelines.faultsrc import source_pins
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.scenario_data import dump_family
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from tests.faultsrc.fixtures import identifiable_scenario

REPO = "cann/hccl"
FILE = "src/mod.cc"
TEXT = "EI0006 handshake timeout"
LICENSE = "CANN Open Software License Agreement Version 2.0\n"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        [shutil.which("git") or "git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout.strip()


def _commit(root: Path, message: str) -> str:
    _ = _git(root, "add", "-A")
    _ = _git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-m",
        message,
    )
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture()
def origin(tmp_path: Path):
    root = tmp_path / "origin"
    root.mkdir()
    _ = _git(root, "init", "-q", "-b", "main")
    (root / "src").mkdir()
    (root / FILE).write_text(
        "// header\nint WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    (root / "LICENSE").write_text(LICENSE, encoding="utf-8")
    sha_a = _commit(root, "A")
    return root, sha_a


def _clone(tmp_path: Path, origin_root: Path) -> Path:
    clone = tmp_path / "clone"
    subprocess.run(
        [shutil.which("git") or "git", "clone", "-q", str(origin_root), str(clone)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return clone


def _move_anchor(origin_root: Path) -> str:
    (origin_root / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    return _commit(origin_root, "B")


def _anchor() -> AnchorRef:
    return AnchorRef(
        kind="source_anchor",
        repo=REPO,
        file=FILE,
        line=3,
        function="WaitLinkEstablish",
        expected_text=TEXT,
    )


def _scenario_with_anchor():
    base = identifiable_scenario()
    steps = tuple(
        dataclasses.replace(step, evidence=_anchor())
        if step.evidence.kind == "source_anchor"
        else step
        for step in base.chain.steps
    )
    return dataclasses.replace(
        base,
        chain=dataclasses.replace(base.chain, steps=steps),
    )


def _pinned_commits(commit: str) -> dict[str, str]:
    entries = load_pin_entries()
    return {
        repo: commit if repo == REPO else entry["commit"]
        for repo, entry in entries.items()
    }


def _write_pins(path: Path, commit: str, *, checkout: Path) -> None:
    entries = load_pin_entries()
    entries[REPO] = {
        **entries[REPO],
        "commit": commit,
        "license_evidence_sha256": source_pins.license_evidence_digest(
            source_pins.LICENSE_EVIDENCE[REPO],
            root=checkout,
            commit=commit,
        ),
    }
    path.write_text(
        json.dumps(
            {"schemaVersion": 1, "repos": entries},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _plan(
    checkout: Path,
    old_commit: str,
    target_commit: str,
    scenario,
) -> dict:
    return refresh.plan_refresh(
        [scenario],
        pins=_pinned_commits(old_commit),
        targets={REPO: target_commit},
        checkout_roots={REPO: checkout},
        known_codes=("EI0006",),
        holdout_families=(),
    )


def test_apply_refresh_updates_initial_scenario_files(origin, tmp_path):
    origin_root, sha_a = origin
    sha_b = _move_anchor(origin_root)
    checkout = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor()
    report = _plan(checkout, sha_a, sha_b, scenario)
    data_dir = tmp_path / "data"
    batch_path = dump_family(
        "batch-a",
        [scenario],
        data_dir=data_dir / "initial",
    )
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, checkout=checkout)

    refresh.apply_refresh(
        report,
        data_dir=data_dir,
        pins_path=pins_path,
        history_path=tmp_path / "history.jsonl",
        version=2,
    )

    rows = json.loads(batch_path.read_text(encoding="utf-8"))
    assert rows[0]["chain"]["steps"][0]["evidence"]["line"] == 8


def test_apply_refresh_recovers_pending_transaction_before_noop(
    origin, tmp_path, monkeypatch
):
    origin_root, sha_a = origin
    checkout = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor()
    report = _plan(checkout, sha_a, sha_a, scenario)
    data_dir = tmp_path / "data"
    dump_family("batch-a", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, checkout=checkout)
    pins_before = pins_path.read_bytes()
    second = tmp_path / "pending-second.json"
    second.write_bytes(b"old-second")

    real_replace = persistent_transaction._replace_file
    calls = 0

    def crash_before_second_replace(source, target):
        nonlocal calls
        if ".faultsrc-transactions" in source.parts:
            return real_replace(source, target)
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("simulated process death")
        return real_replace(source, target)

    monkeypatch.setattr(
        persistent_transaction,
        "_replace_file",
        crash_before_second_replace,
    )
    with pytest.raises(KeyboardInterrupt, match="simulated"):
        persistent_transaction.commit_file_updates(
            {pins_path: b"{not-valid-pins", second: b"new-second"},
            journal_root=tmp_path,
        )
    monkeypatch.setattr(persistent_transaction, "_replace_file", real_replace)
    assert pins_path.read_bytes() == b"{not-valid-pins"
    assert second.read_bytes() == b"old-second"

    refresh.apply_refresh(
        report,
        data_dir=data_dir,
        pins_path=pins_path,
        history_path=tmp_path / "history.jsonl",
        version=2,
    )

    assert pins_path.read_bytes() == pins_before
    assert second.read_bytes() == b"old-second"
    assert not list(
        persistent_transaction.transaction_journal_dir(tmp_path).glob("*.json")
    )


def test_apply_refresh_rolls_back_after_second_replace_failure(
    origin, tmp_path, monkeypatch
):
    origin_root, sha_a = origin
    sha_b = _move_anchor(origin_root)
    checkout = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor()
    report = _plan(checkout, sha_a, sha_b, scenario)
    data_dir = tmp_path / "data"
    scenario_path = dump_family(
        "batch-a",
        [scenario],
        data_dir=data_dir / "initial",
    )
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, checkout=checkout)
    history_path = tmp_path / "history.jsonl"
    history_path.write_text(
        '{"repo":"cann/hccl","old_sha":"'
        + sha_a
        + '","new_sha":"'
        + sha_a
        + '","version":1,"refreshedAt":"2026-01-01T00:00:00Z"}\n',
        encoding="utf-8",
    )
    before = {
        path: path.read_bytes()
        for path in (scenario_path, pins_path, history_path)
    }

    real_replace = persistent_transaction._replace_file
    calls = 0

    def fail_second_replace(source, target):
        nonlocal calls
        if ".faultsrc-transactions" in source.parts:
            return real_replace(source, target)
        calls += 1
        if calls == 2:
            raise OSError("injected second replace failure")
        return real_replace(source, target)

    monkeypatch.setattr(
        persistent_transaction,
        "_replace_file",
        fail_second_replace,
    )
    with pytest.raises(OSError, match="injected"):
        refresh.apply_refresh(
            report,
            data_dir=data_dir,
            pins_path=pins_path,
            history_path=history_path,
            version=2,
        )

    assert {path: path.read_bytes() for path in before} == before
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("*.bak"))


def test_apply_refresh_rejects_zero_overlap_custom_registry(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pins_path = tmp_path / "pins.json"
    pins_path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "repos": {
                    "unknown/repo": {
                        "url": "https://example.invalid/unknown/repo",
                        "commit": "b" * 40,
                        "license": "UNKNOWN",
                    }
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    pins_before = pins_path.read_bytes()
    report = refresh.plan_refresh(
        [],
        pins={"unknown/repo": "b" * 40},
        targets={},
        checkout_roots={},
        known_codes=(),
        holdout_families=(),
    )

    with pytest.raises(refresh.RefreshError, match="source pin"):
        refresh.apply_refresh(
            report,
            data_dir=data_dir,
            pins_path=pins_path,
            history_path=tmp_path / "history.jsonl",
            version=2,
        )

    assert pins_path.read_bytes() == pins_before
    assert not (tmp_path / "history.jsonl").exists()


def test_apply_refresh_noop_preserves_noncanonical_pins_bytes(
    origin, tmp_path, monkeypatch
):
    origin_root, sha_a = origin
    checkout = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor()
    report = _plan(checkout, sha_a, sha_a, scenario)
    data_dir = tmp_path / "data"
    dump_family("batch-a", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, checkout=checkout)
    compact_pins = json.dumps(
        json.loads(pins_path.read_bytes()),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    pins_path.write_bytes(compact_pins)

    def fail_replace(source, target):
        raise AssertionError("unchanged refresh must not replace files")

    monkeypatch.setattr(persistent_transaction, "_replace_file", fail_replace)

    result = refresh.apply_refresh(
        report,
        data_dir=data_dir,
        pins_path=pins_path,
        history_path=tmp_path / "history.jsonl",
        version=2,
    )

    assert result["pins_updated"] == []
    assert pins_path.read_bytes() == compact_pins
    assert not (tmp_path / "history.jsonl").exists()
