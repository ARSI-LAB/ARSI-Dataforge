"""Frozen source proofs must survive independently of build-time derivation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import api, release, source_pins
from data_designer.pipelines.faultsrc import frozen_anchor_migration
from data_designer.pipelines.faultsrc.error_sites import AnchorRef, classify_anchor_proof
from data_designer.pipelines.faultsrc.frozen_anchor_migration import (
    AnchorMigrationError,
    UnprovableAnchorError,
    derive_frozen_anchor_proof,
    migrate_frozen_anchor_proofs,
    resolve_pin_root,
)
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.source_pins import SourcePin, resolve_source_anchor
from tests.faultsrc.fixtures import identifiable_scenario, make_spec
from tests.faultsrc.pin_roots import configured_pin_root


CHECKOUT_DIRS = {
    "Ascend/pytorch": "pytorch",
    "MindIE-LLM": "mindie-llm",
    "MindSpeed-RL": "mindspeed-rl",
    "ascend-device-plugin": "mind-cluster",
    "ascend-docker-runtime": "mind-cluster",
    "ascend-for-volcano": "mind-cluster",
    "ascend-operator": "mind-cluster",
    "cann/driver": "driver",
    "cann/hccl": "hccl",
    "cann/hcomm": "hcomm",
    "cann/ops-nn": "ops-nn",
    "cann/runtime": "runtime",
    "clusterd": "mind-cluster",
    "noded": "mind-cluster",
    "npu-exporter": "mind-cluster",
    "taskd": "mind-cluster",
    "volcano-sh/volcano": "volcano",
}


def _source_anchors():
    for scenario in load_recipe("full").catalog_factory():
        for step in scenario.chain.steps:
            if step.evidence.kind == "source_anchor":
                yield scenario.scenario_id, step, step.evidence


def test_catalog_has_no_coordinate_only_source_anchor_defects():
    coordinate_only = [
        (scenario_id, step.node, anchor.repo, anchor.file, anchor.line)
        for scenario_id, step, anchor in _source_anchors()
        if classify_anchor_proof(anchor) != "mechanism"
    ]

    assert coordinate_only == []


def test_release_source_verification_uses_chain_proofs_not_catalog_coordinates(
    tmp_path,
):
    repo, _commit = _source_repo(
        tmp_path,
        "void WaitLink(int status) {\n"
        "    if (status != 0) {\n"
        '        HcclLogError("wait socket establish timeout");\n'
        "        return HCCL_E_TIMEOUT;\n"
        "    }\n"
        "}\n",
    )
    (repo / "LICENSE").write_text(
        "CANN Open Software License Agreement Version 2.0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "LICENSE")
    _git(repo, "commit", "-m", "add license")
    commit = _git(repo, "rev-parse", "HEAD")
    pin = SourcePin(
        repo="cann/hcomm",
        url="https://example.invalid/hcomm",
        commit=commit,
        license="CANN Open Software License Agreement Version 2.0",
    )
    catalog_coordinate = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=3,
        function="WaitLink",
    )
    proof = replace(
        catalog_coordinate,
        expected_text='HcclLogError("wait socket establish timeout");',
    )
    spec = replace(
        make_spec(),
        pins=(pin,),
        entry_anchors={"EI0006": (catalog_coordinate,)},
    )
    scenario = identifiable_scenario()
    chain = replace(
        scenario.chain,
        steps=(
            replace(
                scenario.chain.steps[0],
                evidence=proof,
            ),
        ),
    )
    scenario = replace(scenario, chain=chain)

    release._verify_release_sources(
        [scenario],
        spec,
        {"cann/hcomm": repo},
    )


def test_every_frozen_proof_resolves_against_its_pinned_git_object():
    if not configured_pin_root():
        pytest.skip("source pin root is not configured")
    root = resolve_pin_root(environ=os.environ)
    if not root.is_dir():
        pytest.fail(
            f"pinned source clones are required but unavailable at {root}"
        )
    pins = load_pin_entries()
    failures: list[tuple[str, str, str, str]] = []
    resolved = 0

    for scenario_id, _step, anchor in _source_anchors():
        if classify_anchor_proof(anchor) != "mechanism":
            continue
        repo_root = root / CHECKOUT_DIRS[anchor.repo]
        try:
            resolve_source_anchor(
                anchor,
                repo_root,
                commit=pins[anchor.repo]["commit"],
            )
            resolved += 1
        except ValueError as error:
            failures.append((scenario_id, anchor.repo, anchor.file, str(error)))

    assert failures == []
    assert resolved > 0


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _source_repo(tmp_path: Path, source: str) -> tuple[Path, str]:
    return _source_repo_file(tmp_path, "src/mechanism.cc", source)


def _source_repo_file(
    tmp_path: Path,
    relative_path: str,
    source: str,
) -> tuple[Path, str]:
    repo = tmp_path / "hcomm"
    path = repo / relative_path
    path.parent.mkdir(parents=True)
    path.write_text(source, encoding="utf-8")
    _ = _git(repo, "init")
    _ = _git(repo, "config", "user.name", "Faultsrc Test")
    _ = _git(repo, "config", "user.email", "faultsrc@example.invalid")
    _ = _git(repo, "add", relative_path)
    _ = _git(repo, "commit", "-m", "fixture")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_derive_frozen_proof_ignores_function_names_in_comments_and_strings(
    tmp_path,
):
    repo, commit = _source_repo(
        tmp_path,
        "// WaitLink is mentioned only in documentation\n"
        'const char* message = "WaitLink";\n'
        "return HCCL_E_TIMEOUT;\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=3,
        function="WaitLink",
    )

    with pytest.raises(UnprovableAnchorError, match="not visible near"):
        derive_frozen_anchor_proof(anchor, repo, commit=commit)


def test_derive_frozen_proof_reads_the_pinned_object_not_the_worktree(tmp_path):
    repo, commit = _source_repo(
        tmp_path,
        "void WaitLink(int status) {\n"
        "    if (status != 0) {\n"
        '        HcclLogError("wait socket establish timeout");\n'
        "        return HCCL_E_TIMEOUT;\n"
        "    }\n"
        "}\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=3,
        function="WaitLink",
    )
    (repo / "src" / "mechanism.cc").write_text(
        "void Unrelated() {}\n",
        encoding="utf-8",
    )

    proof = derive_frozen_anchor_proof(anchor, repo, commit=commit)

    assert proof.expected_text == (
        'HcclLogError("wait socket establish timeout");'
    )
    frozen = replace(anchor, expected_text=proof.expected_text)
    resolve_source_anchor(frozen, repo, commit=commit)
    assert proof.expected_text not in (
        repo / "src" / "mechanism.cc"
    ).read_text(encoding="utf-8")


def test_derive_frozen_proof_rejects_a_coordinate_without_a_mechanism(tmp_path):
    repo, commit = _source_repo(
        tmp_path,
        "void WaitLink() {\n"
        "    // no executable statement in the proof window\n"
        "}\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=1,
        function="WaitLink",
    )

    with pytest.raises(
        UnprovableAnchorError,
        match=r"cann/hcomm:src/mechanism\.cc:.*meaningful",
    ):
        derive_frozen_anchor_proof(anchor, repo, commit=commit)


def test_derive_frozen_proof_rejects_a_function_signature(tmp_path):
    repo, commit = _source_repo(
        tmp_path,
        "STATIC void hdc_mem_info_show(unsigned int log_level)\n"
        "{\n"
        "    HDC_LOG_ERR(\"memory information unavailable\");\n"
        "}\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=1,
        function="hdc_mem_info_show",
    )

    with pytest.raises(UnprovableAnchorError, match="meaningful"):
        derive_frozen_anchor_proof(anchor, repo, commit=commit)


def test_derive_frozen_proof_keeps_a_complete_multiline_c_macro(tmp_path):
    repo, commit = _source_repo(
        tmp_path,
        "void WaitLink(int status) {\n"
        "    HCCL_ERROR(\n"
        '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
        "        static_cast<unsigned int>(status));\n"
        "}\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=3,
        function="WaitLink",
    )

    proof = derive_frozen_anchor_proof(anchor, repo, commit=commit)

    assert proof.expected_text == (
        "HCCL_ERROR(\n"
        '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
        "        static_cast<unsigned int>(status));"
    )


def test_derive_frozen_proof_keeps_a_complete_multiline_go_call(tmp_path):
    repo, commit = _source_repo_file(
        tmp_path,
        "src/mechanism.go",
        "func WaitLink(status int) {\n"
        "    hcclError(\n"
        '        "wait socket establish timeout",\n'
        "        status,\n"
        "    )\n"
        "}\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.go",
        line=3,
        function="WaitLink",
    )

    proof = derive_frozen_anchor_proof(anchor, repo, commit=commit)

    assert proof.expected_text == (
        "hcclError(\n"
        '        "wait socket establish timeout",\n'
        "        status,\n"
        "    )"
    )


def test_derive_frozen_proof_keeps_a_complete_multiline_python_call(tmp_path):
    repo, commit = _source_repo_file(
        tmp_path,
        "src/mechanism.py",
        "def wait_link(status):\n"
        "    logger.error(\n"
        '        "wait socket establish timeout",\n'
        "        status,\n"
        "    )\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.py",
        line=3,
        function="wait_link",
    )

    proof = derive_frozen_anchor_proof(anchor, repo, commit=commit)

    assert proof.expected_text == (
        "logger.error(\n"
        '        "wait socket establish timeout",\n'
        "        status,\n"
        "    )"
    )


def test_derive_frozen_proof_rejects_an_unclosed_multiline_call(tmp_path):
    repo, commit = _source_repo(
        tmp_path,
        "void WaitLink(int status) {\n"
        "    HCCL_ERROR(\n"
        '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
        "        static_cast<unsigned int>(status);\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=3,
        function="WaitLink",
    )

    with pytest.raises(
        UnprovableAnchorError,
        match=r"cann/hcomm:src/mechanism\.cc:.*unclosed",
    ):
        derive_frozen_anchor_proof(anchor, repo, commit=commit)


def test_resolver_accepts_a_coordinate_inside_the_frozen_multiline_statement(
    tmp_path,
):
    repo, commit = _source_repo(
        tmp_path,
        "void WaitLink(int status) {\n"
        "    HCCL_ERROR(\n"
        '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
        "        static_cast<unsigned int>(status));\n"
        "}\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=3,
        function="WaitLink",
        expected_text=(
            "HCCL_ERROR(\n"
            '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
            "        static_cast<unsigned int>(status));"
        ),
    )

    resolve_source_anchor(anchor, repo, commit=commit)


def test_resolver_rejects_an_anchor_outside_its_frozen_statement_span(tmp_path):
    repo, commit = _source_repo(
        tmp_path,
        "void WaitLink(int status) {\n"
        "    HCCL_ERROR(\n"
        '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
        "        static_cast<unsigned int>(status));\n"
        "}\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=1,
        function="WaitLink",
        expected_text=(
            "HCCL_ERROR(\n"
            '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
            "        static_cast<unsigned int>(status));"
        ),
    )

    with pytest.raises(ValueError, match="does not cover anchor line 1"):
        resolve_source_anchor(anchor, repo, commit=commit)


def test_resolver_fails_closed_when_git_head_cannot_be_read(tmp_path, monkeypatch):
    repo = tmp_path / "hcomm"
    path = repo / "src" / "mechanism.cc"
    path.parent.mkdir(parents=True)
    path.write_text("return HCCL_E_TIMEOUT;\n", encoding="utf-8")
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=1,
        expected_text="return HCCL_E_TIMEOUT;",
    )

    def fail_head(_root, repo_name):
        raise ValueError(
            f"git HEAD verification failed for source checkout {repo_name!r}: fixture"
        )

    monkeypatch.setattr(source_pins, "_git_head", fail_head)

    with pytest.raises(ValueError, match="git HEAD verification failed"):
        resolve_source_anchor(anchor, repo)


def test_resolver_accepts_a_complete_python_elif_header(tmp_path):
    repo, commit = _source_repo_file(
        tmp_path,
        "src/mechanism.py",
        "def classify(ret):\n"
        "    if ret == 1:\n"
        "        return 'retry'\n"
        "    elif ret == 2:\n"
        "        return 'abort'\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.py",
        line=5,
        function="classify",
        expected_guard="elif ret == 2:",
    )

    resolve_source_anchor(anchor, repo, commit=commit)


def test_migration_rejects_an_existing_coordinate_only_proof(
    tmp_path, monkeypatch
):
    _ = _source_repo(
        tmp_path,
        "void WaitLink(int status) {\n"
        "    HcclLogError(\"wait socket establish timeout\");\n"
        "}\n",
    )
    repo, commit = _
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    scenario_path = data_dir / "scenario.json"
    scenario_path.write_text(
        json.dumps(
            [
                {
                    "scenario_id": "fixture",
                    "chain": {
                        "steps": [
                            {
                                "step": 0,
                                "evidence": {
                                    "kind": "source_anchor",
                                    "repo": "cann/hcomm",
                                    "file": "src/mechanism.cc",
                                    "line": 1,
                                    "function": "WaitLink",
                                    "expected_text": "void WaitLink(int status) {",
                                    "expected_guard": "",
                                },
                            }
                        ]
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        frozen_anchor_migration,
        "load_pin_entries",
        lambda _path=None: {"cann/hcomm": {"commit": commit}},
    )

    with pytest.raises(AnchorMigrationError, match="coordinate-only"):
        migrate_frozen_anchor_proofs(data_dir=data_dir, pin_root=tmp_path)

    assert json.loads(scenario_path.read_text(encoding="utf-8"))[0]["chain"][
        "steps"
    ][0]["evidence"]["expected_text"] == "void WaitLink(int status) {"


def test_migration_repair_replaces_a_truncated_proof_without_moving_the_anchor_line(
    tmp_path, monkeypatch
):
    _ = _source_repo(
        tmp_path,
        "void WaitLink(int status) {\n"
        "    HCCL_ERROR(\n"
        '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
        "        static_cast<unsigned int>(status));\n"
        "}\n",
    )
    repo, commit = _
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    scenario_path = data_dir / "scenario.json"
    scenario_path.write_text(
        json.dumps(
            [
                {
                    "scenario_id": "fixture",
                    "chain": {
                        "steps": [
                            {
                                "step": 0,
                                "evidence": {
                                    "kind": "source_anchor",
                                    "repo": "cann/hcomm",
                                    "file": "src/mechanism.cc",
                                    "line": 3,
                                    "function": "WaitLink",
                                    "expected_text": "HCCL_ERROR(",
                                    "expected_guard": "",
                                },
                            }
                        ]
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        frozen_anchor_migration,
        "load_pin_entries",
        lambda _path=None: {"cann/hcomm": {"commit": commit}},
    )

    migrate_frozen_anchor_proofs(
        data_dir=data_dir,
        pin_root=tmp_path,
        repair_invalid=True,
    )

    evidence = json.loads(scenario_path.read_text(encoding="utf-8"))[0]["chain"][
        "steps"
    ][0]["evidence"]
    assert evidence["line"] == 3
    assert evidence["expected_text"] == (
        "HCCL_ERROR(\n"
        '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
        "        static_cast<unsigned int>(status));"
    )


def test_migration_freezes_the_full_statement_without_moving_the_anchor_line(
    tmp_path, monkeypatch
):
    _ = _source_repo(
        tmp_path,
        "void WaitLink(int status) {\n"
        "    HCCL_ERROR(\n"
        '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
        "        static_cast<unsigned int>(status));\n"
        "}\n",
    )
    repo, commit = _
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    scenario_path = data_dir / "scenario.json"
    scenario_path.write_text(
        json.dumps(
            [
                {
                    "scenario_id": "fixture",
                    "chain": {
                        "steps": [
                            {
                                "step": 0,
                                "evidence": {
                                    "kind": "source_anchor",
                                    "repo": "cann/hcomm",
                                    "file": "src/mechanism.cc",
                                    "line": 3,
                                    "function": "WaitLink",
                                    "expected_text": "",
                                    "expected_guard": "",
                                },
                            }
                        ]
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        frozen_anchor_migration,
        "load_pin_entries",
        lambda _path=None: {"cann/hcomm": {"commit": commit}},
    )

    migrate_frozen_anchor_proofs(data_dir=data_dir, pin_root=tmp_path)

    evidence = json.loads(scenario_path.read_text(encoding="utf-8"))[0]["chain"][
        "steps"
    ][0]["evidence"]
    assert evidence["line"] == 3
    assert evidence["expected_text"] == (
        "HCCL_ERROR(\n"
        '        "[Wait][LinkEstablish]wait socket establish timeout",\n'
        "        static_cast<unsigned int>(status));"
    )


def test_pin_root_has_no_implicit_personal_default():
    with pytest.raises(ValueError, match="FAULTSRC_PIN_ROOT"):
        resolve_pin_root(environ={})


def test_formal_source_pin_proofs_require_an_explicit_root():
    with pytest.raises(ValueError, match="FAULTSRC_REQUIRE_SOURCE_PIN_PROOFS"):
        resolve_pin_root(
            environ={"FAULTSRC_REQUIRE_SOURCE_PIN_PROOFS": "1"},
        )


def test_pin_root_prefers_the_explicit_cli_value(tmp_path):
    cli_root = tmp_path / "cli-pins"
    env_root = tmp_path / "env-pins"

    resolved = resolve_pin_root(
        cli_root,
        environ={"FAULTSRC_PIN_ROOT": str(env_root)},
    )

    assert resolved == cli_root


def test_frozen_anchor_migration_cli_fails_cleanly_without_pin_root(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("FAULTSRC_PIN_ROOT", raising=False)
    monkeypatch.delenv("FAULTSRC_REQUIRE_SOURCE_PIN_PROOFS", raising=False)

    exit_code = frozen_anchor_migration.main(["--data-dir", str(tmp_path)])

    assert exit_code == 1
    assert "FAULTSRC_PIN_ROOT is required" in capsys.readouterr().out


def test_final_release_source_verification_rejects_missing_roots():
    with pytest.raises(
        api.FaultsrcPackageError,
        match="source checkout mapping is required for a final release",
    ):
        release._verify_release_sources([], make_spec(), None)
