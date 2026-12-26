"""§12.3 refresh-pins: target resolution, anchor tri-state, delta scan, apply.

All git operations run against local fixture repositories; no network and no
mutation of the pinned checkout HEAD/worktree.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import shutil
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import refresh, source_pins
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.scenario_data import dump_family, load_family
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from tests.faultsrc.fixtures import identifiable_scenario

REPO = "cann/hccl"
FILE = "src/mod.cc"
TEXT = "EI0006 handshake timeout"
LICENSE = "CANN Open Software License Agreement Version 2.0\n"


def _git(root, *args):
    return subprocess.run(
        [shutil.which("git") or "git", "-C", str(root), *args],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip()


def _commit(root, message):
    _ = _git(root, "add", "-A")
    _ = _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", message)
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture()
def origin(tmp_path):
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


def _clone(tmp_path, origin_root):
    clone = tmp_path / "clone"
    subprocess.run(
        [shutil.which("git") or "git", "clone", "-q", str(origin_root), str(clone)],
        capture_output=True, text=True, check=True, timeout=60,
    )
    return clone


def _write_pins(path, commit, *, license_root=None, license_commit=None):
    entries = load_pin_entries()
    evidence_commit = license_commit or commit
    entries[REPO] = {
        **entries[REPO],
        "commit": commit,
        "license_evidence_sha256": source_pins.license_evidence_digest(
            source_pins.LICENSE_EVIDENCE[REPO],
            root=license_root,
            commit=evidence_commit,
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
    )


def _pinned_commits(commit):
    entries = load_pin_entries()
    return {
        repo: commit if repo == REPO else entry["commit"]
        for repo, entry in entries.items()
    }


def _anchor(line=3):
    return AnchorRef(
        kind="source_anchor", repo=REPO, file=FILE, line=line,
        function="WaitLinkEstablish",
        expected_text=f'LOG(ERROR) << "{TEXT}";',
    )


def _scenario_with_anchor(anchor):
    base = identifiable_scenario()
    steps = tuple(
        dataclasses.replace(step, evidence=anchor)
        if step.evidence.kind == "source_anchor" else step
        for step in base.chain.steps
    )
    chain = dataclasses.replace(base.chain, steps=steps)
    return dataclasses.replace(base, chain=chain)


def test_resolve_explicit_sha_without_mutating_head(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\n// pad\nint WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    head_before = _git(clone, "rev-parse", "HEAD")
    resolved = refresh.resolve_target_commit(clone, sha_b)
    assert resolved == sha_b
    assert _git(clone, "rev-parse", "HEAD") == head_before  # HEAD untouched
    assert _git(clone, "status", "--porcelain") == ""


def test_resolve_latest_tracks_remote_head(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / "extra.txt").write_text("x\n", encoding="utf-8")
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    head_before = _git(clone, "rev-parse", "HEAD")
    assert refresh.resolve_target_commit(clone, "latest") == sha_b
    assert _git(clone, "rev-parse", "HEAD") == head_before


def test_classify_intact(origin, tmp_path):
    origin_root, sha_a = origin
    clone = _clone(tmp_path, origin_root)
    finding = refresh.classify_anchor(_anchor(), clone, sha_a)
    assert finding.status == "INTACT"


def test_classify_moved_unique_relocates(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    finding = refresh.classify_anchor(_anchor(), clone, sha_b)
    assert finding.status == "MOVED"
    assert finding.new_line == 8
    assert finding.match_lines == (8,)


def test_classify_gone_when_text_removed(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\nint WaitLinkEstablish() {\n  return 0;\n}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    finding = refresh.classify_anchor(_anchor(), clone, sha_b)
    assert finding.status == "GONE"


def test_classify_ambiguous_goes_to_review(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
            f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    finding = refresh.classify_anchor(_anchor(), clone, sha_b)
    assert finding.status == "REVIEW"
    assert len(finding.match_lines) == 2
    assert finding.new_line is None


def test_delta_scan_reports_new_codes(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\nint WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        '  LOG(ERROR) << "EJ9999 brand new failure";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    codes = refresh.scan_new_codes(
        clone, sha_a, sha_b, files=[FILE], known_codes={"EI0006"}
    )
    assert codes == ["EJ9999"]


def _plan(clone, sha_a, sha_b, scenario):
    return refresh.plan_refresh(
        [scenario],
        pins=_pinned_commits(sha_a),
        targets={REPO: sha_b},
        checkout_roots={REPO: clone},
        known_codes={"EI0006"},
        holdout_families=(),
    )


def test_plan_moved_lists_relocation_and_review(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_b, scenario)
    assert report["anchor_stats"]["MOVED"] >= 1
    assert report["relocations"][0]["scenario_id"] == scenario.scenario_id
    assert report["relocations"][0]["new_line"] == 8
    assert scenario.scenario_id in report["needs_review"]
    assert report["review_queue"] == []
    assert report["holdout_affected"] == []


def test_plan_gone_marks_retirement_candidate(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\nint WaitLinkEstablish() {\n  return 0;\n}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_b, scenario)
    assert report["retirements"][0]["scenario_id"] == scenario.scenario_id
    assert report["anchor_stats"]["GONE"] >= 1


def test_plan_binds_complete_refresh_state(origin, tmp_path):
    origin_root, sha_a = origin
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())

    report = _plan(clone, sha_a, sha_a, scenario)

    assert report["pins"] == _pinned_commits(sha_a)
    assert set(report["pins"]) == set(load_pin_entries())
    assert len(report["pins_digest"]) == 64
    assert len(report["scenario_data_digest"]) == 64
    assert report["known_codes"] == ["EI0006"]
    assert report["holdout_families"] == []
    assert report["checkout_roots"] == {REPO: str(clone.resolve())}


def test_plan_holdout_affected_flagged(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\nint WaitLinkEstablish() {\n  return 0;\n}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = refresh.plan_refresh(
        [scenario], pins=_pinned_commits(sha_a), targets={REPO: sha_b},
        checkout_roots={REPO: clone}, known_codes={"EI0006"},
        holdout_families=(scenario.family,),
    )
    assert report["holdout_affected"] == [scenario.scenario_id]


def test_apply_writes_pins_history_and_data(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_b, scenario)

    data_dir = tmp_path / "data"
    dump_family("demo", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, license_root=clone, license_commit=sha_a)
    history_path = tmp_path / "pin-history.jsonl"

    result = refresh.apply_refresh(
        report, data_dir=data_dir, pins_path=pins_path,
        history_path=history_path, version=8,
    )
    assert result["relocated"] == [scenario.scenario_id]
    pins = json.loads(pins_path.read_text(encoding="utf-8"))
    assert pins["repos"][REPO]["commit"] == sha_b
    history = [json.loads(l) for l in history_path.read_text(encoding="utf-8").splitlines()]
    assert history[0]["repo"] == REPO
    assert history[0]["old_sha"] == sha_a and history[0]["new_sha"] == sha_b
    rows = json.loads((data_dir / "demo.json").read_text(encoding="utf-8"))
    moved_lines = [
        step["evidence"]["line"]
        for step in rows[0]["chain"]["steps"]
        if step["evidence"]["kind"] == "source_anchor"
    ]
    assert moved_lines and all(line == 8 for line in moved_lines)


def test_apply_rejects_stale_scenario_state_before_write(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_b, scenario)
    data_dir = tmp_path / "data"
    dump_family("demo", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, license_root=clone, license_commit=sha_a)
    pins_before = pins_path.read_bytes()
    scenario_path = data_dir / "demo.json"
    rows = json.loads(scenario_path.read_text(encoding="utf-8"))
    rows[0]["causal_summary"] += " changed after review"
    scenario_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    stale_bytes = scenario_path.read_bytes()

    with pytest.raises(refresh.RefreshError, match="scenario.*digest"):
        refresh.apply_refresh(
            report,
            data_dir=data_dir,
            pins_path=pins_path,
            history_path=tmp_path / "pin-history.jsonl",
            version=8,
        )

    assert pins_path.read_bytes() == pins_before
    assert scenario_path.read_bytes() == stale_bytes
    assert not (tmp_path / "pin-history.jsonl").exists()


def test_apply_rejects_forged_target_commit_before_write(origin, tmp_path):
    origin_root, sha_a = origin
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_a, scenario)
    report["targets"][REPO] = "c" * 40
    data_dir = tmp_path / "data"
    dump_family("demo", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, license_root=clone, license_commit=sha_a)
    pins_before = pins_path.read_bytes()

    with pytest.raises(refresh.RefreshError, match="target commit"):
        refresh.apply_refresh(
            report,
            data_dir=data_dir,
            pins_path=pins_path,
            history_path=tmp_path / "pin-history.jsonl",
            version=8,
        )

    assert pins_path.read_bytes() == pins_before
    assert not (tmp_path / "pin-history.jsonl").exists()


def test_apply_rejects_forged_analysis_without_writing(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_b, scenario)
    report["relocations"][0]["new_line"] = 9
    data_dir = tmp_path / "data"
    dump_family("demo", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, license_root=clone, license_commit=sha_a)

    with pytest.raises(refresh.RefreshError, match="report.*does not match"):
        refresh.apply_refresh(
            report,
            data_dir=data_dir,
            pins_path=pins_path,
            history_path=tmp_path / "pin-history.jsonl",
            version=8,
        )

    rows = json.loads((data_dir / "demo.json").read_text(encoding="utf-8"))
    assert rows[0]["chain"]["steps"][1]["evidence"]["line"] == 3


@pytest.mark.parametrize("version", [0, -1, True, "1", 1.0])
def test_apply_rejects_invalid_version_before_write(origin, tmp_path, version):
    origin_root, sha_a = origin
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_a, scenario)

    with pytest.raises(refresh.RefreshError, match="positive integer"):
        refresh.apply_refresh(
            report,
            data_dir=tmp_path / "data",
            pins_path=tmp_path / "pins.json",
            history_path=tmp_path / "pin-history.jsonl",
            version=version,
        )


def test_apply_refresh_rejects_changed_license(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    (origin_root / "LICENSE").write_text(
        LICENSE + "Changed terms.\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_b, scenario)
    data_dir = tmp_path / "data"
    dump_family("demo", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, license_root=clone, license_commit=sha_a)
    pins_before = pins_path.read_bytes()

    with pytest.raises(refresh.RefreshError, match="license evidence.*pins.json"):
        refresh.apply_refresh(
            report,
            data_dir=data_dir,
            pins_path=pins_path,
            history_path=tmp_path / "pin-history.jsonl",
            version=8,
        )

    assert pins_path.read_bytes() == pins_before
    assert json.loads((data_dir / "demo.json").read_text(encoding="utf-8"))[
        0
    ]["chain"]["steps"][1]["evidence"]["line"] == 3
    assert not (tmp_path / "pin-history.jsonl").exists()


def test_apply_retires_gone_and_loader_filters(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\nint WaitLinkEstablish() {\n  return 0;\n}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_b, scenario)
    data_dir = tmp_path / "data"
    dump_family("demo", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, license_root=clone, license_commit=sha_a)
    refresh.apply_refresh(
        report, data_dir=data_dir, pins_path=pins_path,
        history_path=tmp_path / "pin-history.jsonl", version=8,
    )
    assert load_family("demo", data_dir=data_dir) == ()
    kept = load_family("demo", data_dir=data_dir, include_retired=True)
    assert kept[0].scenario_id == scenario.scenario_id
    assert kept[0].retired is True and kept[0].retired_reason


def test_apply_refuses_unapproved_holdout_change(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\nint WaitLinkEstablish() {\n  return 0;\n}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = refresh.plan_refresh(
        [scenario], pins=_pinned_commits(sha_a), targets={REPO: sha_b},
        checkout_roots={REPO: clone}, known_codes={"EI0006"},
        holdout_families=(scenario.family,),
    )
    data_dir = tmp_path / "data"
    dump_family("demo", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, license_root=clone, license_commit=sha_a)
    with pytest.raises(refresh.RefreshError, match="holdout"):
        refresh.apply_refresh(
            report, data_dir=data_dir, pins_path=pins_path,
            history_path=tmp_path / "h.jsonl", version=8,
        )


def test_apply_refuses_open_review_queue(origin, tmp_path):
    origin_root, sha_a = origin
    (origin_root / FILE).write_text(
        "// header\n// pad1\n// pad2\n// pad3\n// pad4\n// pad5\n"
        "int WaitLinkEstablish() {\n"
        f'  LOG(ERROR) << "{TEXT}";\n'
            f'  LOG(ERROR) << "{TEXT}";\n'
        "}\n",
        encoding="utf-8",
    )
    sha_b = _commit(origin_root, "B")
    clone = _clone(tmp_path, origin_root)
    scenario = _scenario_with_anchor(_anchor())
    report = _plan(clone, sha_a, sha_b, scenario)
    assert report["review_queue"]
    data_dir = tmp_path / "data"
    dump_family("demo", [scenario], data_dir=data_dir)
    pins_path = tmp_path / "pins.json"
    _write_pins(pins_path, sha_a, license_root=clone, license_commit=sha_a)
    with pytest.raises(refresh.RefreshError, match="review"):
        refresh.apply_refresh(
            report, data_dir=data_dir, pins_path=pins_path,
            history_path=tmp_path / "h.jsonl", version=8,
        )
