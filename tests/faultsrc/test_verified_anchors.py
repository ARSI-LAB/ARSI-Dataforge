"""S0 verified anchor catalog: EI0006/EI0002 pinned to real repositories.

These entries were machine-verified against shallow clones of gitcode.com
cann/hccl and cann/hcomm on 2026-11-25; human review per design §3.1 is still
required before real packaging. The tests freeze structural invariants, not
the upstream facts themselves.
"""

import re
import dataclasses
import subprocess
import shutil
from pathlib import Path

from tests.faultsrc.pin_roots import configured_pin_root

import pytest

from data_designer.pipelines.faultsrc.error_sites import (
    AnchorRef,
    grade_for_anchor_kinds,
)
from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S0_COMPONENT_ANCHORS,
    S0_ERROR_ANCHORS,
    S0_REPOS,
    S0_ROOT_CAUSE_ANCHORS,
    S0_VERIFIED_CREDENTIALS,
    s0_pins,
)
from data_designer.pipelines.faultsrc.source_pins import SourcePin


def test_verified_credentials_are_valid_subset_of_s0_repos():
    assert S0_VERIFIED_CREDENTIALS, "S0 must carry at least the verified hccl/hcomm pins"
    urls = {entry["repo"]: entry["url"] for entry in S0_REPOS}
    for repo, cred in S0_VERIFIED_CREDENTIALS.items():
        assert repo in urls, f"{repo} is not an S0 repo"
        assert re.fullmatch(r"[0-9a-f]{40}", cred["commit"]), repo
        assert cred["license"].strip(), repo
        SourcePin(repo=repo, url=urls[repo], commit=cred["commit"], license=cred["license"]).validate()


def test_first_batch_error_codes_have_source_and_doc_anchors():
    for code in ("EI0006", "EI0002", "EI0001", "EI0015", "EI0004"):
        anchors = S0_ERROR_ANCHORS[code]
        assert anchors, code
        kinds = [anchor.validate().kind for anchor in anchors]
        assert "source_anchor" in kinds, code
        assert "doc_anchor" in kinds, code


def test_source_anchors_only_reference_verified_repos():
    for code, anchors in S0_ERROR_ANCHORS.items():
        for anchor in anchors:
            if anchor.kind == "source_anchor":
                assert anchor.repo in S0_VERIFIED_CREDENTIALS, (code, anchor.repo)
                assert isinstance(anchor.line, int) and anchor.line > 0, (code, anchor.file)
                assert anchor.function.strip(), (code, anchor.file)


def test_every_error_code_chain_reaches_source_anchored_grade():
    for code, anchors in S0_ERROR_ANCHORS.items():
        assert grade_for_anchor_kinds([a.kind for a in anchors]) == "source-anchored", code


def test_verified_credentials_cover_all_eleven_s0_repos():
    pins = s0_pins(S0_VERIFIED_CREDENTIALS)
    assert {pin.repo for pin in pins} == {entry["repo"] for entry in S0_REPOS}
    assert len(pins) == 11


def test_control_plane_components_have_verified_source_anchors():
    for component in ("volcano-gang", "ascend-device-plugin", "ascend-docker-runtime"):
        anchors = S0_COMPONENT_ANCHORS[component]
        assert anchors, component
        for anchor in anchors:
            assert anchor.validate().kind == "source_anchor", component
            assert anchor.repo in S0_VERIFIED_CREDENTIALS, (component, anchor.repo)
            assert isinstance(anchor.line, int) and anchor.line > 0, (component, anchor.file)
            assert anchor.function.strip(), (component, anchor.file)


# repo -> shallow-clone subdirectory under a configured source-pin root (mind-cluster is a
# monorepo hosting both ascend-device-plugin and ascend-docker-runtime).
_CLONE_DIRS = {
    "cann/hccl": "hccl",
    "cann/hcomm": "hcomm",
    "volcano-sh/volcano": "volcano",
    "ascend-device-plugin": "mind-cluster",
    "ascend-docker-runtime": "mind-cluster",
}


def _clone_root_or_skip() -> Path:
    root = configured_pin_root()
    if not root.is_dir():
        pytest.skip("FAULTSRC_PIN_ROOT is not configured or source-pin checkouts are unavailable")
    return root


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _source_repo_file(
    tmp_path: Path,
    relative_path: str,
    source: str,
) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    path = repo / relative_path
    path.parent.mkdir(parents=True)
    path.write_text(source, encoding="utf-8")
    _ = _git(repo, "init")
    _ = _git(repo, "config", "user.name", "Faultsrc Test")
    _ = _git(repo, "config", "user.email", "faultsrc@example.invalid")
    _ = _git(repo, "add", relative_path)
    _ = _git(repo, "commit", "-m", "fixture")
    return repo, _git(repo, "rev-parse", "HEAD")


def _catalog_source_anchors():
    anchors = [
        anchor
        for group in S0_ERROR_ANCHORS.values()
        for anchor in group
        if anchor.kind == "source_anchor"
    ]
    anchors.extend(a for group in S0_COMPONENT_ANCHORS.values() for a in group)
    anchors.extend(S0_ROOT_CAUSE_ANCHORS.values())
    return anchors


def test_anchor_catalog_resolves_against_local_pinned_clones():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    root = _clone_root_or_skip()
    for anchor in _catalog_source_anchors():
        resolve_source_anchor(anchor, root / _CLONE_DIRS[anchor.repo])


def test_resolver_rejects_missing_file():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    root = _clone_root_or_skip()
    anchor = dataclasses.replace(
        S0_ROOT_CAUSE_ANCHORS["tls_cert_mismatch"], file="src/no_such_file.cc"
    )
    with pytest.raises(ValueError, match="file"):
        resolve_source_anchor(anchor, root / "hcomm")


def test_resolver_rejects_line_out_of_range():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    root = _clone_root_or_skip()
    anchor = dataclasses.replace(S0_ROOT_CAUSE_ANCHORS["tls_cert_mismatch"], line=10**9)
    with pytest.raises(ValueError, match="line"):
        resolve_source_anchor(anchor, root / "hcomm")


def test_resolver_rejects_function_outside_line_window():
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    root = _clone_root_or_skip()
    anchor = dataclasses.replace(
        S0_ROOT_CAUSE_ANCHORS["tls_cert_mismatch"], function="NoSuchFunctionAnywhere"
    )
    with pytest.raises(ValueError, match="function"):
        resolve_source_anchor(anchor, root / "hcomm")


def test_resolver_rejects_line_outside_named_python_function(tmp_path):
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    repo, commit = _source_repo_file(
        tmp_path,
        "module.py",
        "def target():\n"
        "    value = 1\n"
        "\n"
        "def later():\n"
        "    raise ValueError('wrong branch')\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="example",
        file="module.py",
        line=5,
        function="target",
    )
    with pytest.raises(ValueError, match="function"):
        resolve_source_anchor(anchor, repo, commit=commit)


def test_resolver_rejects_same_named_method_on_wrong_class(tmp_path):
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    repo, commit = _source_repo_file(
        tmp_path,
        "module.py",
        "class CorrectWorker:\n"
        "    def exit_infer_mode(self):\n"
        "        raise RuntimeError('right class')\n"
        "\n"
        "class WrongWorker:\n"
        "    def exit_infer_mode(self):\n"
        "        raise RuntimeError('wrong class')\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="example",
        file="module.py",
        line=7,
        function="CorrectWorker.exit_infer_mode",
    )
    with pytest.raises(ValueError, match="function"):
        resolve_source_anchor(anchor, repo, commit=commit)


def test_resolver_rejects_raise_under_different_guard(tmp_path):
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    repo, commit = _source_repo_file(
        tmp_path,
        "module.py",
        "def target(value):\n"
        "    if value > 0:\n"
        "        raise RuntimeError('frozen branch')\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="example",
        file="module.py",
        line=3,
        function="target",
        expected_text="raise RuntimeError('frozen branch')",
        expected_guard="if value < 0:",
    )
    with pytest.raises(ValueError, match="guard"):
        resolve_source_anchor(anchor, repo, commit=commit)


def test_resolver_rejects_missing_frozen_source_text(tmp_path):
    from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor

    repo, commit = _source_repo_file(
        tmp_path,
        "module.py",
        "def target():\n"
        "    raise ValueError('frozen branch text')\n",
    )
    anchor = AnchorRef(
        kind="source_anchor",
        repo="example",
        file="module.py",
        line=2,
        function="target",
        expected_text="different branch text",
    )
    with pytest.raises(ValueError, match="frozen text"):
        resolve_source_anchor(anchor, repo, commit=commit)
