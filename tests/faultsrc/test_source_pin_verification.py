"""Source checkout verification for final release credentials."""

from __future__ import annotations

import hashlib
import subprocess
import shutil
from pathlib import Path
from dataclasses import replace

import pytest

from data_designer.pipelines.faultsrc import source_pins
from data_designer.pipelines.faultsrc.error_sites import AnchorRef


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _checkout(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "ops-nn"
    source = repo / "conv" / "example.cpp"
    source.parent.mkdir(parents=True)
    (repo / "LICENSE").write_text(
        "CANN Open Software License Agreement Version 2.0\n"
        "Additional terms.\n",
        encoding="utf-8",
    )
    source.write_text(
        "void Check(int value) {\n"
        "    if (value < 0) {\n"
        "        return;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    _ = _git(repo, "init")
    _ = _git(repo, "config", "user.name", "Faultsrc Test")
    _ = _git(repo, "config", "user.email", "faultsrc@example.invalid")
    _ = _git(repo, "add", "LICENSE", "conv/example.cpp")
    _ = _git(repo, "commit", "-m", "fixture")
    head = _git(repo, "rev-parse", "HEAD")
    license_sha256 = hashlib.sha256((repo / "LICENSE").read_bytes()).hexdigest()
    return repo, head, license_sha256


def _pin(head: str, license_sha256: str):
    return source_pins.SourcePin(
        repo="cann/ops-nn",
        url="https://example.invalid/ops-nn",
        commit=head,
        license="CANN Open Software License Agreement Version 2.0",
        license_sha256=license_sha256,
    )


def _anchor() -> AnchorRef:
    return AnchorRef(
        kind="source_anchor",
        repo="cann/ops-nn",
        file="conv/example.cpp",
        line=2,
        function="Check",
        expected_text="if (value < 0) {",
    )


def test_verify_source_pins_checks_head_license_sha_and_cpp_anchors(tmp_path):
    repo, head, license_sha256 = _checkout(tmp_path)
    verified = source_pins.verify_source_pins(
        [_pin(head, license_sha256)],
        {"cann/ops-nn": repo},
        [_anchor()],
    )

    assert verified["cann/ops-nn"]["commit"] == head
    assert verified["cann/ops-nn"]["license_sha256"] == license_sha256
    assert verified["cann/ops-nn"]["anchors"] == [
        {
            "file": "conv/example.cpp",
            "line": 2,
            "function": "Check",
        }
    ]


def test_verify_source_pins_requires_complete_checkout_mapping(tmp_path):
    repo, head, license_sha256 = _checkout(tmp_path)
    with pytest.raises(ValueError, match="checkout mapping"):
        source_pins.verify_source_pins(
            [_pin(head, license_sha256)],
            {},
            [_anchor()],
        )
    assert repo.is_dir()


def test_verify_source_pins_rejects_wrong_head(tmp_path):
    _ = _checkout(tmp_path)
    repo, _head, license_sha256 = _
    with pytest.raises(ValueError, match="HEAD"):
        source_pins.verify_source_pins(
            [_pin("a" * 40, license_sha256)],
            {"cann/ops-nn": repo},
            [_anchor()],
        )


def test_verify_source_pins_rejects_wrong_license_first_line(tmp_path):
    repo, head, license_sha256 = _checkout(tmp_path)
    pin = source_pins.SourcePin(
        repo="cann/ops-nn",
        url="https://example.invalid/ops-nn",
        commit=head,
        license="Different License",
        license_sha256=license_sha256,
    )
    with pytest.raises(ValueError, match="LICENSE"):
        source_pins.verify_source_pins(
            [pin],
            {"cann/ops-nn": repo},
            [_anchor()],
        )


def test_verify_source_pins_rejects_wrong_license_sha256(tmp_path):
    _ = _checkout(tmp_path)
    repo, head, _license_sha256 = _
    with pytest.raises(ValueError, match="SHA256"):
        source_pins.verify_source_pins(
            [_pin(head, "b" * 64)],
            {"cann/ops-nn": repo},
            [_anchor()],
        )


def test_verify_source_pins_rejects_unresolvable_anchor(tmp_path):
    repo, head, license_sha256 = _checkout(tmp_path)
    bad_anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/ops-nn",
        file="conv/example.cpp",
        line=2,
        function="Check",
        expected_text="if (different_condition)",
    )
    with pytest.raises(ValueError, match="frozen text"):
        source_pins.verify_source_pins(
            [_pin(head, license_sha256)],
            {"cann/ops-nn": repo},
            [bad_anchor],
        )


def test_verify_source_pins_rejects_anchor_without_mechanism_proof(tmp_path):
    repo, head, license_sha256 = _checkout(tmp_path)
    coordinate_only = replace(_anchor(), expected_text="")

    with pytest.raises(ValueError, match="mechanism proof"):
        source_pins.verify_source_pins(
            [_pin(head, license_sha256)],
            {"cann/ops-nn": repo},
            [coordinate_only],
        )


def test_verify_source_pins_uses_explicit_multi_file_license_evidence(tmp_path):
    repo = tmp_path / "driver"
    (repo / "LICENSES").mkdir(parents=True)
    (repo / "LICENSES" / "CANN-V2.0").write_text(
        "CANN Open Software License Agreement Version 2.0\n",
        encoding="utf-8",
    )
    (repo / "LICENSES" / "GPL-V2.0").write_text(
        "GNU GENERAL PUBLIC LICENSE\nVersion 2, June 1991\n",
        encoding="utf-8",
    )
    _ = _git(repo, "init")
    _ = _git(repo, "config", "user.name", "Faultsrc Test")
    _ = _git(repo, "config", "user.email", "faultsrc@example.invalid")
    _ = _git(repo, "add", "LICENSES")
    _ = _git(repo, "commit", "-m", "dual license fixture")
    head = _git(repo, "rev-parse", "HEAD")
    pin = source_pins.SourcePin(
        repo="cann/driver",
        url="https://example.invalid/driver",
        commit=head,
        license="CANN-2.0 OR GPL-2.0",
        license_evidence=(
            ("LICENSES/CANN-V2.0", "CANN Open Software License Agreement"),
            ("LICENSES/GPL-V2.0", "GNU GENERAL PUBLIC LICENSE"),
        ),
    )

    verified = source_pins.verify_source_pins(
        [pin],
        {"cann/driver": repo},
    )

    assert [
        license["path"] for license in verified["cann/driver"]["licenses"]
    ] == ["LICENSES/CANN-V2.0", "LICENSES/GPL-V2.0"]


def test_verify_source_pins_supports_spdx_license_md_marker(tmp_path):
    repo = tmp_path / "mindie"
    repo.mkdir()
    (repo / "LICENSE.md").write_text(
        "# 木兰宽松许可证， 第2版\n\n"
        "2020年1月\n",
        encoding="utf-8",
    )
    _ = _git(repo, "init")
    _ = _git(repo, "config", "user.name", "Faultsrc Test")
    _ = _git(repo, "config", "user.email", "faultsrc@example.invalid")
    _ = _git(repo, "add", "LICENSE.md")
    _ = _git(repo, "commit", "-m", "license markdown fixture")
    head = _git(repo, "rev-parse", "HEAD")
    pin = source_pins.SourcePin(
        repo="MindIE-LLM",
        url="https://example.invalid/mindie",
        commit=head,
        license="MulanPSL-2.0",
        license_evidence=(
            ("LICENSE.md", "木兰宽松许可证， 第2版"),
        ),
    )

    verified = source_pins.verify_source_pins(
        [pin],
        {"MindIE-LLM": repo},
    )

    assert verified["MindIE-LLM"]["licenses"][0]["path"] == "LICENSE.md"


def test_license_evidence_digest_matches_frozen_canonical_records():
    digest = source_pins.license_evidence_digest(
        source_pins.LICENSE_EVIDENCE["cann/driver"]
    )

    assert digest == (
        "071438dcc6347df4aa20eb64b00fdcd8cfb160e58092ecc89e37ca71097bb030"
    )


def test_verify_license_evidence_for_commit_accepts_unchanged_license(tmp_path):
    _ = _checkout(tmp_path)
    repo, head, _license_sha256 = _
    expected = source_pins.license_evidence_digest(
        source_pins.LICENSE_EVIDENCE["cann/ops-nn"],
        root=repo,
        commit=head,
    )

    verified = source_pins.verify_license_evidence_for_commit(
        repo,
        "cann/ops-nn",
        head,
        expected,
    )

    assert verified["license_evidence_sha256"] == expected
    assert verified["licenses"][0]["path"] == "LICENSE"


def test_verify_license_evidence_for_commit_rejects_changed_license(tmp_path):
    _ = _checkout(tmp_path)
    repo, head, _license_sha256 = _
    expected = source_pins.license_evidence_digest(
        source_pins.LICENSE_EVIDENCE["cann/ops-nn"],
        root=repo,
        commit=head,
    )
    (repo / "LICENSE").write_text(
        "CANN Open Software License Agreement Version 2.0\n"
        "Changed terms.\n",
        encoding="utf-8",
    )
    _ = _git(repo, "add", "LICENSE")
    _ = _git(repo, "commit", "-m", "changed license")
    changed = _git(repo, "rev-parse", "HEAD")

    with pytest.raises(ValueError, match="license evidence.*changed"):
        source_pins.verify_license_evidence_for_commit(
            repo,
            "cann/ops-nn",
            changed,
            expected,
        )


def test_source_pin_rejects_ambiguous_sha_for_multi_file_license(tmp_path):
    pin = source_pins.SourcePin(
        repo="cann/driver",
        url="https://example.invalid/driver",
        commit="d" * 40,
        license="CANN-2.0 OR GPL-2.0",
        license_sha256="a" * 64,
        license_evidence=(
            ("LICENSES/CANN-V2.0", "CANN Open Software License Agreement"),
            ("LICENSES/GPL-V2.0", "GNU GENERAL PUBLIC LICENSE"),
        ),
    )

    with pytest.raises(ValueError, match="single license"):
        pin.validate()
    assert not (tmp_path / "unused").exists()


def test_verify_source_pins_rejects_dirty_pinned_license(tmp_path):
    repo, head, license_sha256 = _checkout(tmp_path)
    (repo / "LICENSE").write_text(
        "CANN Open Software License Agreement Version 2.0\n"
        "substituted after commit\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dirty.*LICENSE"):
        source_pins.verify_source_pins(
            [_pin(head, license_sha256)],
            {"cann/ops-nn": repo},
            [_anchor()],
        )


def test_verify_source_pins_rejects_dirty_pinned_anchor_file(tmp_path):
    repo, head, license_sha256 = _checkout(tmp_path)
    (repo / "conv" / "example.cpp").write_text(
        "void Check(int value) {\n"
        "    if (value < 0) {\n"
        "        return;\n"
        "    }\n"
        "}\n"
        "// substituted after commit\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dirty.*conv/example.cpp"):
        source_pins.verify_source_pins(
            [_pin(head, license_sha256)],
            {"cann/ops-nn": repo},
            [_anchor()],
        )


def test_verify_source_pins_fails_closed_when_git_cannot_run(tmp_path):
    repo = tmp_path / "not-a-checkout"
    repo.mkdir()
    (repo / "LICENSE").write_text(
        "CANN Open Software License Agreement Version 2.0\n",
        encoding="utf-8",
    )
    pin = source_pins.SourcePin(
        repo="cann/ops-nn",
        url="https://example.invalid/ops-nn",
        commit="c" * 40,
        license="CANN Open Software License Agreement Version 2.0",
    )
    with pytest.raises(ValueError, match="git"):
        source_pins.verify_source_pins(
            [pin],
            {"cann/ops-nn": repo},
            [],
        )


def test_verify_source_pins_normalizes_driver_alias_and_rejects_unknown_repo(tmp_path):
    repo, head, license_sha256 = _checkout(tmp_path)
    pin = replace(_pin(head, license_sha256), repo="cann/driver")
    driver_alias = replace(_anchor(), repo="driver")
    unknown_repo = replace(_anchor(), repo="not-a-known-repo")

    verified = source_pins.verify_source_pins(
        [pin],
        {"cann/driver": repo},
        [driver_alias],
    )
    assert verified["cann/driver"]["anchors"] == [
        {
            "file": "conv/example.cpp",
            "line": 2,
            "function": "Check",
        }
    ]

    with pytest.raises(ValueError, match="unknown source anchor repo"):
        source_pins.verify_source_pins(
            [pin],
            {"cann/driver": repo},
            [unknown_repo],
        )


def test_verify_source_pins_rejects_duplicate_canonical_checkout_keys(tmp_path):
    repo, head, license_sha256 = _checkout(tmp_path)
    pin = replace(_pin(head, license_sha256), repo="cann/driver")
    with pytest.raises(ValueError, match="duplicate canonical repository"):
        source_pins.verify_source_pins(
            [pin],
            {"driver": repo, "cann/driver": repo},
            [],
        )


def test_resolve_source_anchor_ignores_function_names_in_comments_and_strings(
    tmp_path,
):
    repo = tmp_path / "hcomm"
    path = repo / "src" / "mechanism.cc"
    path.parent.mkdir(parents=True)
    path.write_text(
        "// WaitLink is mentioned only in documentation\n"
        'const char* message = "WaitLink";\n'
        "return HCCL_E_TIMEOUT;\n",
        encoding="utf-8",
    )
    _ = _git(repo, "init")
    _ = _git(repo, "config", "user.name", "Faultsrc Test")
    _ = _git(repo, "config", "user.email", "faultsrc@example.invalid")
    _ = _git(repo, "add", "src/mechanism.cc")
    _ = _git(repo, "commit", "-m", "fixture")
    commit = _git(repo, "rev-parse", "HEAD")
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=3,
        function="WaitLink",
    )

    with pytest.raises(ValueError, match="not found near line"):
        source_pins.resolve_source_anchor(anchor, repo, commit=commit)


def test_resolve_source_anchor_accepts_json_member_name_as_function(tmp_path):
    repo = tmp_path / "mind-cluster"
    path = repo / "build" / "faultCode.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        '{\n'
        '  "NotHandleFaultCodes": ["80E01805"]\n'
        "}\n",
        encoding="utf-8",
    )
    _ = _git(repo, "init")
    _ = _git(repo, "config", "user.name", "Faultsrc Test")
    _ = _git(repo, "config", "user.email", "faultsrc@example.invalid")
    _ = _git(repo, "add", "build/faultCode.json")
    _ = _git(repo, "commit", "-m", "fixture")
    commit = _git(repo, "rev-parse", "HEAD")
    anchor = AnchorRef(
        kind="source_anchor",
        repo="ascend-device-plugin",
        file="build/faultCode.json",
        line=2,
        function="NotHandleFaultCodes",
    )

    source_pins.resolve_source_anchor(anchor, repo, commit=commit)


def test_resolve_source_anchor_rejects_non_utf8_file(tmp_path):
    repo = tmp_path / "hcomm"
    path = repo / "src" / "mechanism.cc"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"void WaitLink() {\n\xff\n}\n")
    _ = _git(repo, "init")
    _ = _git(repo, "config", "user.name", "Faultsrc Test")
    _ = _git(repo, "config", "user.email", "faultsrc@example.invalid")
    _ = _git(repo, "add", "src/mechanism.cc")
    _ = _git(repo, "commit", "-m", "fixture")
    commit = _git(repo, "rev-parse", "HEAD")
    anchor = AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/mechanism.cc",
        line=1,
        function="WaitLink",
    )

    with pytest.raises(ValueError, match="not valid UTF-8"):
        source_pins.resolve_source_anchor(anchor, repo, commit=commit)

