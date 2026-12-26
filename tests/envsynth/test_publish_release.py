"""Raw-byte binding between release.json and quality_report.json."""

from __future__ import annotations

import hashlib

import pytest

from data_designer.integrations.gym import env_publish
from data_designer.pipelines.envsynth.serialization import json_bytes
from tests.envsynth.test_env_publish import _quality_release_payloads


def _write_quality_release(
    release_root,
    quality,
    raw_release,
    *,
    quality_bytes=None,
):
    actual_quality_bytes = (
        json_bytes(quality) if quality_bytes is None else quality_bytes
    )
    raw_release["quality_report_sha256"] = hashlib.sha256(
        actual_quality_bytes
    ).hexdigest()
    (release_root / "quality_report.json").write_bytes(actual_quality_bytes)
    (release_root / "release.json").write_bytes(json_bytes(raw_release))


def _load(release_root, manifest, package_files):
    return env_publish._load_verified_quality(
        release_root,
        {"refId": "quality-fixture"},
        {"refId": "quality-fixture", "version": 1, "assetSha256": "0" * 64},
        manifest=manifest,
        package_files=package_files,
    )


def test_quality_verification_accepts_exact_byte_binding(tmp_path):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(release_root)
    )
    _write_quality_release(release_root, quality, raw_release)

    summary = _load(release_root, manifest, package_files)

    assert summary == {
        "release_grade": quality["release_grade"],
        "quality_levels": quality["quality_levels"],
    }


def test_quality_verification_rejects_missing_quality_hash(tmp_path):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(release_root)
    )
    _write_quality_release(release_root, quality, raw_release)
    raw_release.pop("quality_report_sha256")
    (release_root / "release.json").write_bytes(json_bytes(raw_release))

    with pytest.raises(
        env_publish.GymPublishError,
        match="quality_report_sha256",
    ):
        _ = _load(release_root, manifest, package_files)


def test_quality_verification_rejects_invalid_quality_hash(tmp_path):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(release_root)
    )
    _write_quality_release(release_root, quality, raw_release)
    raw_release["quality_report_sha256"] = "not-a-sha256"
    (release_root / "release.json").write_bytes(json_bytes(raw_release))

    with pytest.raises(
        env_publish.GymPublishError,
        match="quality_report_sha256",
    ):
        _ = _load(release_root, manifest, package_files)


def test_quality_verification_rejects_json_equivalent_byte_tamper(tmp_path):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(release_root)
    )
    canonical_bytes = json_bytes(quality)
    _write_quality_release(
        release_root,
        quality,
        raw_release,
        quality_bytes=canonical_bytes + b" ",
    )
    # Bind the canonical bytes, then alter only insignificant trailing whitespace.
    raw_release["quality_report_sha256"] = hashlib.sha256(
        canonical_bytes
    ).hexdigest()
    (release_root / "release.json").write_bytes(json_bytes(raw_release))

    with pytest.raises(
        env_publish.GymPublishError,
        match="quality_report_sha256",
    ):
        _ = _load(release_root, manifest, package_files)
