"""Version credentials for every anchored repository (design §2.1/§2.4)."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import shutil
from dataclasses import dataclass
from dataclasses import replace as _replace
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import urlsplit

from data_designer.pipelines.faultsrc.error_sites import (
    AnchorRef,
    classify_anchor_proof,
    is_mechanism_proof,
    is_python_control_block,
    parse_python_guard,
    source_symbol_plane,
    statement_span_for_line,
    validate_json_anchor_proof,
)


def _non_empty(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


REPO_ALIASES: Mapping[str, str] = {
    "driver": "cann/driver",
}


def canonical_repo(repo: str) -> str:
    """Return the canonical repository name for a known alias.

    Unknown repository names are returned unchanged so callers can reject them
    against the pinned repository set rather than silently mapping them.
    """
    if not _non_empty(repo):
        raise ValueError("repository name must be a non-empty string")
    return REPO_ALIASES.get(repo, repo)


LicenseEvidence = tuple[str, str] | tuple[str, str, str]


LICENSE_EVIDENCE: Mapping[str, tuple[LicenseEvidence, ...]] = {
    "cann/hccl": (
        (
            "LICENSE",
            "CANN Open Software License Agreement Version 2.0",
            "0cd634b25394fbdcf931b500a4be68c8659da4f7e84971a662ea20860fef1e8f",
        ),
    ),
    "cann/hcomm": (
        (
            "LICENSE",
            "CANN Open Software License Agreement Version 2.0",
            "0d4e3b4d4ba1672b7d44aaf3d6db8559175083517e4768b9ddb34c5476a8fa7a",
        ),
    ),
    "cann/runtime": (
        (
            "LICENSE",
            "CANN Open Software License Agreement Version 2.0",
            "cb282ac2b66d7d6734c3fb354db792b28cf23ab29fbc16d5cfd8bd542bedeb1e",
        ),
    ),
    "cann/driver": (
        (
            "LICENSES/CANN-V2.0",
            "CANN Open Software License Agreement Version 2.0",
            "6d483fb1279fb1c44129066d6e18a4bd98b5fa7e5c644a2c3903b1f7e4458935",
        ),
        (
            "LICENSES/GPL-V2.0",
            "GNU GENERAL PUBLIC LICENSE",
            "6ecd5ffe00973f8120c39a7c46ca2cc75dc3e0ab5f8ad3b3cd032137fdeec27d",
        ),
    ),
    "Ascend/pytorch": (
        (
            "LICENSE",
            "From PyTorch:",
            "99317d26c99c8037890c770fd67fa84cc78d210581ed563d3b1abe42976f47be",
        ),
    ),
    "ascend-device-plugin": (
        (
            "component/ascend-device-plugin/LICENSE",
            "Apache License",
            "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
        ),
    ),
    "ascend-docker-runtime": (
        (
            "component/ascend-docker-runtime/LICENSE",
            "Apache License",
            "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
        ),
    ),
    "ascend-for-volcano": (
        (
            "component/ascend-for-volcano/LICENSE",
            "Apache License",
            "7339fa418c9ad3e8e12e74ad0fd26a9cc4be8703f9c110728a992b193be85cb2",
        ),
    ),
    "volcano-sh/volcano": (
        (
            "LICENSE",
            "Apache License",
            "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        ),
    ),
    "clusterd": (
        (
            "LICENSE",
            "Apache License",
            "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
        ),
    ),
    "taskd": (
        (
            "LICENSE",
            "Apache License",
            "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
        ),
    ),
    "noded": (
        (
            "component/noded/LICENSE",
            "Apache License",
            "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
        ),
    ),
    "npu-exporter": (
        (
            "component/npu-exporter/LICENSE",
            "Apache License",
            "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
        ),
    ),
    "ascend-operator": (
        (
            "component/ascend-operator/LICENSE",
            "Apache License",
            "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        ),
    ),
    "MindIE-LLM": (
        (
            "LICENSE.md",
            "# 木兰宽松许可证， 第2版",
            "1b783a52f139dfb8847407e59baf2d8f9ad1edd0472da74e2608048649577ee8",
        ),
    ),
    "MindSpeed-RL": (
        (
            "LICENSE",
            "MIT License",
            "f3b35694eda5ab1bbd78913cb0975519725e63d5b71589d52cece77b108e34ca",
        ),
    ),
    "cann/ops-nn": (
        (
            "LICENSE",
            "CANN Open Software License Agreement Version 2.0",
            "cb282ac2b66d7d6734c3fb354db792b28cf23ab29fbc16d5cfd8bd542bedeb1e",
        ),
    ),
}

SOURCE_REPOSITORY_URLS: Mapping[str, str] = {
    "cann/hccl": "https://gitcode.com/cann/hccl",
    "cann/hcomm": "https://gitcode.com/cann/hcomm",
    "cann/runtime": "https://gitcode.com/cann/runtime",
    "cann/driver": "https://gitcode.com/cann/driver",
    "Ascend/pytorch": "https://gitcode.com/Ascend/pytorch",
    "ascend-device-plugin": "https://gitee.com/ascend/mind-cluster",
    "ascend-docker-runtime": "https://gitee.com/ascend/mind-cluster",
    "ascend-for-volcano": "https://gitee.com/ascend/mind-cluster",
    "volcano-sh/volcano": "https://github.com/volcano-sh/volcano",
    "clusterd": "https://gitee.com/ascend/mind-cluster",
    "taskd": "https://gitee.com/ascend/mind-cluster",
    "noded": "https://gitee.com/ascend/mind-cluster",
    "npu-exporter": "https://gitee.com/ascend/mind-cluster",
    "ascend-operator": "https://gitee.com/ascend/mind-cluster",
    "MindIE-LLM": "https://gitcode.com/Ascend/MindIE-LLM",
    "MindSpeed-RL": "https://gitcode.com/Ascend/MindSpeed-RL",
    "cann/ops-nn": "https://gitcode.com/cann/ops-nn",
}

SOURCE_REPOSITORY_LICENSES: Mapping[str, str] = {
    "cann/hccl": "CANN Open Software License Agreement Version 2.0",
    "cann/hcomm": "CANN Open Software License Agreement Version 2.0",
    "cann/runtime": "CANN Open Software License Agreement Version 2.0",
    "cann/driver": (
        "CANN Open Software License Agreement Version 2.0 OR "
        "GPL-2.0 (dual, see LICENSES/)"
    ),
    "Ascend/pytorch": "BSD-3-Clause",
    "ascend-device-plugin": "Apache-2.0",
    "ascend-docker-runtime": "Apache-2.0",
    "ascend-for-volcano": "Apache-2.0",
    "volcano-sh/volcano": "Apache-2.0",
    "clusterd": "Apache-2.0",
    "taskd": "Apache-2.0",
    "noded": "Apache-2.0",
    "npu-exporter": "Apache-2.0",
    "ascend-operator": "Apache-2.0",
    "MindIE-LLM": "MulanPSL-2.0",
    "MindSpeed-RL": "MIT",
    "cann/ops-nn": "CANN Open Software License Agreement Version 2.0",
}

SOURCE_PIN_ENTRY_FIELDS = frozenset(
    {"url", "commit", "license", "license_evidence_sha256"}
)
SOURCE_PIN_REQUIRED_ENTRY_FIELDS = frozenset({"url", "commit", "license"})

_COMMIT_DIGEST = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def _validate_commit_digest(commit: str, *, field_name: str) -> None:
    if not isinstance(commit, str) or not _COMMIT_DIGEST.fullmatch(commit):
        raise ValueError(
            f"{field_name} must be a lowercase 40-character SHA-1 "
            "or 64-character SHA-256 digest"
        )


def _validate_https_url(url: str, *, field_name: str) -> None:
    if not isinstance(url, str) or not url:
        raise ValueError(f"{field_name} must be a non-empty HTTPS URL")
    try:
        parsed = urlsplit(url)
    except ValueError as error:
        raise ValueError(f"{field_name} must be a valid HTTPS URL") from error
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{field_name} must be a credential-free HTTPS URL")


def validate_source_pin_credentials(
    repo: str,
    url: str,
    commit: str,
    license: str,
) -> str:
    """Validate one production source pin against the frozen data whitelist."""
    canonical = canonical_repo(repo)
    try:
        expected_url = SOURCE_REPOSITORY_URLS[canonical]
        expected_license = SOURCE_REPOSITORY_LICENSES[canonical]
    except KeyError as error:
        raise ValueError(
            f"SourcePin.repo {canonical!r} is not a registered source repository"
        ) from error
    _validate_https_url(url, field_name="SourcePin.url")
    if url != expected_url:
        raise ValueError(
            f"SourcePin.url for {canonical!r} must be the frozen repository URL "
            f"{expected_url!r}"
        )
    _validate_commit_digest(commit, field_name="SourcePin.commit")
    if not isinstance(license, str) or license != expected_license:
        raise ValueError(
            f"SourcePin.license for {canonical!r} must be "
            f"{expected_license!r}"
        )
    return canonical


def license_evidence_for(repo: str) -> tuple[LicenseEvidence, ...]:
    """Return the frozen license-path evidence for a known repository."""
    canonical = canonical_repo(repo)
    try:
        return LICENSE_EVIDENCE[canonical]
    except KeyError as error:
        raise ValueError(
            f"no frozen license evidence for repository {repo!r}"
        ) from error


def _license_evidence_records(
    evidence: Sequence[LicenseEvidence],
    *,
    root: str | Path | None = None,
    commit: str | None = None,
) -> list[dict[str, str]]:
    if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
        raise ValueError("license evidence must be a sequence")
    if not evidence:
        raise ValueError("license evidence must not be empty")
    if commit is not None and root is None:
        raise ValueError("license evidence commit requires a checkout root")
    records: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    for entry in evidence:
        if not isinstance(entry, tuple) or len(entry) not in (2, 3):
            raise ValueError(
                "license evidence entries must be "
                "(path, marker) or (path, marker, sha256)"
            )
        path, marker = entry[0], entry[1]
        if not _non_empty(path) or path.startswith("/") or ".." in Path(path).parts:
            raise ValueError("license evidence path must be a non-empty relative path")
        if not _non_empty(marker):
            raise ValueError("license evidence marker must be a non-empty string")
        if path in seen_paths:
            raise ValueError(f"license evidence contains duplicate path {path!r}")
        seen_paths.add(path)
        frozen_sha256 = entry[2] if len(entry) == 3 else ""
        if frozen_sha256 and not re.fullmatch(r"[0-9a-f]{64}", frozen_sha256):
            raise ValueError(
                "license evidence SHA256 must be a lowercase SHA256 hex digest"
            )
        if root is None:
            if not frozen_sha256:
                raise ValueError(
                    f"license evidence for {path!r} has no frozen SHA256"
                )
            sha256 = frozen_sha256
        else:
            source_bytes = _git_show(
                Path(root), "license evidence", commit or "", path
            )
            try:
                source_text = source_bytes.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(
                    f"license evidence {path!r} must be UTF-8"
                ) from error
            if marker not in source_text:
                raise ValueError(
                    f"license evidence marker changed for {path!r}: "
                    f"expected {marker!r}"
                )
            sha256 = hashlib.sha256(source_bytes).hexdigest()
        records.append({"path": path, "marker": marker, "sha256": sha256})
    return records


def license_evidence_digest(
    evidence: Sequence[LicenseEvidence],
    *,
    root: str | Path | None = None,
    commit: str | None = None,
) -> str:
    """Return the canonical digest of license paths, markers and file bytes."""
    records = _license_evidence_records(evidence, root=root, commit=commit)
    payload = json.dumps(
        records,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_license_evidence_for_commit(
    root: str | Path,
    repo: str,
    commit: str,
    expected_digest: str,
) -> dict[str, object]:
    """Verify one pinned commit's license evidence against its frozen digest."""
    canonical = canonical_repo(repo)
    _validate_commit_digest(commit, field_name="license evidence commit")
    if not isinstance(expected_digest, str) or not re.fullmatch(
        r"[0-9a-f]{64}", expected_digest
    ):
        raise ValueError(
            "license_evidence_sha256 must be a lowercase SHA256 hex digest"
        )
    evidence = license_evidence_for(canonical)
    records = _license_evidence_records(
        evidence,
        root=Path(root),
        commit=commit,
    )
    actual_digest = license_evidence_digest(
        evidence,
        root=Path(root),
        commit=commit,
    )
    if actual_digest != expected_digest:
        raise ValueError(
            f"license evidence changed for {canonical!r} at {commit}: "
            f"expected digest {expected_digest}, got {actual_digest}; "
            "review the license text and update pins.json explicitly"
        )
    return {
        "repo": canonical,
        "commit": commit,
        "license_evidence_sha256": actual_digest,
        "licenses": records,
    }


@dataclass(frozen=True)
class SourcePin:
    repo: str
    url: str
    commit: str
    license: str
    tag: str = ""
    build_id: str = ""
    version_string: str = ""
    license_sha256: str = ""
    license_evidence: tuple[LicenseEvidence, ...] = ()

    def validate(self) -> "SourcePin":
        for name in ("repo", "url", "commit", "license"):
            if not _non_empty(getattr(self, name)):
                raise ValueError(f"SourcePin.{name} must be a non-empty string")
        canonical = canonical_repo(self.repo)
        if canonical not in LICENSE_EVIDENCE:
            raise ValueError(
                f"SourcePin.repo {canonical!r} is not a registered source repository"
            )
        _validate_https_url(self.url, field_name="SourcePin.url")
        _validate_commit_digest(self.commit, field_name="SourcePin.commit")
        for name in ("tag", "build_id", "version_string"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"SourcePin.{name} must be a string")
        if not isinstance(self.license_sha256, str):
            raise ValueError("SourcePin.license_sha256 must be a string")
        if self.license_sha256:
            if not re.fullmatch(r"[0-9a-f]{64}", self.license_sha256):
                raise ValueError(
                    "SourcePin.license_sha256 must be a lowercase SHA256 hex digest"
                )
        if not isinstance(self.license_evidence, tuple):
            raise ValueError("SourcePin.license_evidence must be a tuple")
        seen_paths: set[str] = set()
        for entry in self.license_evidence:
            if not isinstance(entry, tuple) or len(entry) not in (2, 3):
                raise ValueError(
                    "SourcePin.license_evidence entries must be "
                    "(path, marker) or (path, marker, sha256)"
                )
            path, marker = entry[0], entry[1]
            if not _non_empty(path) or path.startswith("/") or ".." in Path(path).parts:
                raise ValueError(
                    "SourcePin.license_evidence path must be a non-empty relative path"
                )
            if not _non_empty(marker):
                raise ValueError(
                    "SourcePin.license_evidence marker must be a non-empty string"
                )
            if path in seen_paths:
                raise ValueError(
                    f"SourcePin.license_evidence contains duplicate path {path!r}"
                )
            seen_paths.add(path)
            if len(entry) == 3 and entry[2]:
                if not re.fullmatch(r"[0-9a-f]{64}", entry[2]):
                    raise ValueError(
                        "SourcePin.license_evidence SHA256 must be a lowercase "
                        "SHA256 hex digest"
                    )
        if self.license_sha256 and len(self.license_evidence) > 1:
            raise ValueError(
                "SourcePin.license_sha256 is only valid for a single license file"
            )
        return self


def verify_source_pins(
    pins: Sequence[SourcePin],
    checkout_roots: Mapping[str, str | Path],
    anchors: Sequence[AnchorRef] = (),
) -> dict[str, dict[str, object]]:
    """Verify complete source checkouts against frozen release credentials.

    Every pin must have exactly one checkout mapping. The checkout HEAD and
    LICENSE first line must match the pin, and ``license_sha256`` is enforced
    when present. Every supplied source anchor is resolved against the checkout
    for its repository. Any unavailable check raises ``ValueError``.
    """
    pinned = tuple(
        _replace(pin, repo=canonical_repo(pin.repo)).validate() for pin in pins
    )
    if not pinned:
        raise ValueError("source checkout mapping requires at least one source pin")

    repos = [pin.repo for pin in pinned]
    if len(set(repos)) != len(repos):
        raise ValueError("source checkout mapping requires unique pinned repositories")
    if not isinstance(checkout_roots, Mapping):
        raise ValueError("source checkout mapping must be a repo-to-path mapping")

    mapped_repos: dict[str, str | Path] = {}
    for repo, path in checkout_roots.items():
        try:
            canonical = canonical_repo(repo)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "source checkout mapping keys must be repository names"
            ) from error
        if canonical in mapped_repos:
            raise ValueError(
                "source checkout mapping has duplicate canonical repository "
                f"{canonical!r}; supply exactly one checkout root per repository"
            )
        mapped_repos[canonical] = path
    expected_repos = set(repos)
    mapped_repo_names = set(mapped_repos)
    missing = sorted(expected_repos - mapped_repo_names)
    extra = sorted(mapped_repo_names - expected_repos)
    if missing or extra:
        raise ValueError(
            "source checkout mapping must be complete: "
            f"missing={missing}, unknown={extra}"
        )

    roots: dict[str, Path] = {}
    for repo in repos:
        value = mapped_repos[repo]
        try:
            root = Path(value)
        except TypeError as error:
            raise ValueError(
                f"source checkout path for {repo!r} must be path-like"
            ) from error
        if not root.is_dir():
            raise ValueError(
                f"source checkout directory for {repo!r} does not exist: {root}"
            )
        roots[repo] = root

    anchors_by_repo: dict[str, list[AnchorRef]] = {repo: [] for repo in repos}
    for anchor in anchors:
        if anchor.kind != "source_anchor":
            continue
        anchor_repo = canonical_repo(anchor.repo)
        if anchor_repo not in roots:
            raise ValueError(
                f"unknown source anchor repo {anchor.repo!r} is not in the checkout mapping"
            )
        anchors_by_repo[anchor_repo].append(anchor)

    verified: dict[str, dict[str, object]] = {}
    for pin in pinned:
        root = roots[pin.repo]
        head = _git_head(root, pin.repo)
        if head != pin.commit:
            raise ValueError(
                f"source checkout HEAD mismatch for {pin.repo!r}: "
                f"expected {pin.commit}, got {head}"
            )

        evidence = pin.license_evidence or (("LICENSE", pin.license),)
        licenses: list[dict[str, object]] = []
        for entry in evidence:
            path, marker = entry[0], entry[1]
            expected_sha = entry[2] if len(entry) == 3 else ""
            _assert_clean_path(root, pin.repo, path)
            license_bytes = _git_show(root, pin.repo, pin.commit, path)
            try:
                license_text = license_bytes.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(
                    f"source checkout license {path!r} must be UTF-8 for "
                    f"{pin.repo!r}"
                ) from error
            if marker not in license_text:
                first_line = license_text.splitlines()[0] if license_text else ""
                raise ValueError(
                    f"source checkout license marker mismatch for {pin.repo!r} "
                    f"{path!r}: expected {marker!r}, got first line {first_line!r}"
                )
            actual_sha256 = hashlib.sha256(license_bytes).hexdigest()
            expected_sha = expected_sha or (
                pin.license_sha256 if len(evidence) == 1 else ""
            )
            if expected_sha and actual_sha256 != expected_sha:
                raise ValueError(
                    f"source checkout license SHA256 mismatch for {pin.repo!r} "
                    f"{path!r}: expected {expected_sha}, got {actual_sha256}"
                )
            licenses.append(
                {
                    "path": path,
                    "marker": marker,
                    "sha256": actual_sha256,
                }
            )

        verified_anchors: list[dict[str, object]] = []
        for anchor in anchors_by_repo[pin.repo]:
            _assert_clean_path(root, pin.repo, anchor.file)
            try:
                if classify_anchor_proof(anchor) != "mechanism":
                    raise ValueError(
                        "source anchor has no complete mechanism proof"
                    )
                resolve_source_anchor(anchor, root, commit=pin.commit)
            except ValueError as error:
                raise ValueError(
                    f"source anchor verification failed for {pin.repo!r} "
                    f"{anchor.file}:{anchor.line}: {error}"
                ) from error
            verified_anchors.append(
                {
                    "file": anchor.file,
                    "line": anchor.line,
                    "function": anchor.function,
                }
            )
        verified[pin.repo] = {
            "commit": head,
            "license": pin.license,
            "licenses": licenses,
            "license_sha256": (
                licenses[0]["sha256"] if len(licenses) == 1 else ""
            ),
            "anchors": verified_anchors,
        }
    return verified


def _git_head(root: Path, repo: str) -> str:
    try:
        result = subprocess.run(
            [shutil.which("git") or "git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            check=False,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(
            f"git HEAD verification could not run for source checkout {repo!r}: {error}"
        ) from error
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
        raise ValueError(
            f"git HEAD verification failed for source checkout {repo!r}: {detail}"
        )
    head = result.stdout.strip()
    if not head:
        raise ValueError(
            f"git HEAD verification returned an empty commit for {repo!r}"
        )
    return head


def _git_show(root: Path, repo: str, commit: str, path: str) -> bytes:
    """Read exact bytes from a pinned Git object, never from the worktree."""
    if not _non_empty(commit):
        raise ValueError(f"source checkout commit is empty for {repo!r}")
    if not _non_empty(path) or path.startswith("/") or ".." in Path(path).parts:
        raise ValueError(f"source checkout path is invalid for {repo!r}: {path!r}")
    try:
        result = subprocess.run(
            [shutil.which("git") or "git", "-C", str(root), "show", f"{commit}:{path}"],
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(
            f"git object read could not run for source checkout {repo!r}: {error}"
        ) from error
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(
            f"git object read failed for source checkout {repo!r} "
            f"{commit}:{path}: {detail}"
        )
    return result.stdout


def _assert_clean_path(root: Path, repo: str, path: str) -> None:
    """Reject a dirty checkout path even though object bytes are authoritative."""
    try:
        result = subprocess.run(
            [shutil.which("git") or "git", "-C", str(root), "status", "--porcelain", "--", path],
            capture_output=True,
            check=False,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(
            f"git status could not run for source checkout {repo!r}: {error}"
        ) from error
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
        raise ValueError(
            f"git status failed for source checkout {repo!r}: {detail}"
        )
    if result.stdout.strip():
        raise ValueError(
            f"source checkout is dirty for {repo!r} at pinned path {path!r}"
        )


def resolve_source_anchor(
    anchor: AnchorRef,
    clone_root: Path,
    *,
    commit: str | None = None,
) -> None:
    """Resolve a source anchor against a pinned repository clone (§6.1).

    Python anchors must resolve to a line inside a declared function body.
    Non-Python anchors search the visible code plane near the coordinate so a
    symbol mentioned only in a comment or string cannot satisfy the anchor;
    JSON member names are data symbols and remain visible. An optional
    expected_text freezes the target branch and must appear immediately after
    the anchor.
    """
    if anchor.kind != "source_anchor":
        raise ValueError("resolve_source_anchor requires a source_anchor")
    root = Path(clone_root)
    path = Path(anchor.file)
    if commit is None:
        commit = _git_head(root, anchor.repo)
    source_bytes = _git_show(root, anchor.repo, commit, anchor.file)
    try:
        source = source_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"anchor file is not valid UTF-8: {anchor.file}"
        ) from error
    lines = source.splitlines()
    if not isinstance(anchor.line, int) or isinstance(anchor.line, bool):
        raise ValueError("anchor line must be an integer for clone resolution")
    if not 1 <= anchor.line <= len(lines):
        raise ValueError(
            f"anchor line {anchor.line} out of range for {anchor.file} ({len(lines)} lines)"
        )
    if anchor.function:
        parts = [
            part.strip()
            for part in re.split(r"::|\.", anchor.function)
            if part.strip()
        ]
        bare = parts[-1]
        if path.suffix == ".py":
            _resolve_python_function_anchor(anchor, source, bare, lines)
        else:
            visible_lines = source_symbol_plane(
                source,
                suffix=path.suffix,
            ).splitlines()
            prefix = "\n".join(visible_lines[: anchor.line + 3])
            if bare not in prefix:
                raise ValueError(
                    f"anchor function {anchor.function!r} not found near line "
                    f"{anchor.line} of {anchor.file}"
                )
    if anchor.expected_text:
        expected_text = anchor.expected_text.strip()
        if not is_mechanism_proof(expected_text, anchor.file):
            raise ValueError(
                f"frozen text at anchor line {anchor.line} of {anchor.file} "
                "is not a complete mechanism statement"
            )
        if path.suffix == ".json":
            validate_json_anchor_proof(
                source,
                expected_text,
                anchor.line,
            )
        else:
            try:
                span = statement_span_for_line(source, anchor.line)
            except ValueError as error:
                raise ValueError(
                    f"frozen text does not cover anchor line {anchor.line} "
                    f"with a complete statement in {anchor.file}: {error}"
                ) from error
            python_control_prefix = (
                path.suffix == ".py"
                and is_python_control_block(expected_text)
                and span.text.startswith(expected_text)
            )
            if expected_text != span.text and not python_control_prefix:
                raise ValueError(
                    f"frozen text does not cover anchor line {anchor.line} with "
                    f"the complete source statement in {anchor.file}"
                )
    if anchor.expected_guard:
        if path.suffix != ".py":
            raise ValueError("expected_guard is only supported for Python anchors")
        _resolve_python_guard(anchor, source)


def _resolve_python_function_anchor(
    anchor: AnchorRef, source: str, bare: str, lines: list[str]
) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"anchor file is not valid Python: {anchor.file}") from exc
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    function_name = anchor.function.strip()
    expected_classes = tuple(
        part.strip()
        for part in re.split(r"::|\.", function_name)
        if part.strip()
    )[:-1]
    function_matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == bare
    ]
    symbol_matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(target, ast.Name) and target.id == bare
            for target in (
                node.targets
                if isinstance(node, ast.Assign)
                else (node.target,)
            )
        )
    ]
    matches = [*function_matches, *symbol_matches]
    if not matches:
        raise ValueError(
            f"anchor function/symbol {anchor.function!r} not found in {anchor.file}"
        )
    line_matches = [
        node
        for node in matches
        if node.lineno <= anchor.line <= (node.end_lineno or node.lineno)
    ]
    if not line_matches:
        raise ValueError(
            f"anchor line {anchor.line} is outside function "
            f"{anchor.function!r} in {anchor.file}"
        )
    if expected_classes and not any(
        _python_class_scope(node, parents) == expected_classes
        for node in line_matches
    ):
        raise ValueError(
            f"anchor function {anchor.function!r} is outside class scope "
            f"{'.'.join(expected_classes)!r} in {anchor.file}"
        )


def _python_class_scope(
    node: ast.AST, parents: dict[ast.AST, ast.AST]
) -> tuple[str, ...]:
    classes: list[str] = []
    parent = parents.get(node)
    while parent is not None:
        if isinstance(parent, ast.ClassDef):
            classes.append(parent.name)
        parent = parents.get(parent)
    return tuple(reversed(classes))


def _resolve_python_guard(anchor: AnchorRef, source: str) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"anchor file is not valid Python: {anchor.file}") from exc
    expected = _parse_guard(anchor.expected_guard)
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    line_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.stmt)
        and node.lineno <= anchor.line <= (node.end_lineno or node.lineno)
    ]
    for node in line_nodes:
        parent = parents.get(node)
        while parent is not None:
            if (
                isinstance(parent, ast.If)
                and _is_in_statement_field(node, parent, "body", parents)
                and ast.dump(parent.test, include_attributes=False)
                == ast.dump(expected, include_attributes=False)
            ):
                return
            node, parent = parent, parents.get(parent)
    raise ValueError(
        f"anchor line {anchor.line} is outside expected guard "
        f"{anchor.expected_guard!r} in {anchor.file}"
    )


def _parse_guard(guard: str) -> ast.expr:
    return parse_python_guard(guard)


def _is_in_statement_field(
    node: ast.AST,
    ancestor: ast.AST,
    field: str,
    parents: dict[ast.AST, ast.AST],
) -> bool:
    child = node
    parent = parents.get(child)
    while parent is not None and parent is not ancestor:
        child = parent
        parent = parents.get(child)
    if parent is not ancestor:
        return False
    return any(item is child for item in getattr(ancestor, field, ()))


__all__ = [
    "LicenseEvidence",
    "SourcePin",
    "LICENSE_EVIDENCE",
    "SOURCE_PIN_ENTRY_FIELDS",
    "SOURCE_PIN_REQUIRED_ENTRY_FIELDS",
    "SOURCE_REPOSITORY_LICENSES",
    "SOURCE_REPOSITORY_URLS",
    "canonical_repo",
    "license_evidence_digest",
    "license_evidence_for",
    "resolve_source_anchor",
    "validate_source_pin_credentials",
    "verify_license_evidence_for_commit",
    "verify_source_pins",
]
