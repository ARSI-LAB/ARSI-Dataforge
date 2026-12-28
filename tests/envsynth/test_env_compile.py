"""Expert-review policy propagation through the env compiler."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from data_designer.pipelines.envsynth import artifacts
from data_designer.pipelines.envsynth.cli import env_compile as worker
from tests.envsynth.env_fixtures import (
    build_seed,
    run_template_build,
    worker_request,
    write_input,
)


TICKETS = [
    ("GD-2026-0001", "线路检修", "已审批"),
    ("GD-2026-0002", "停送电操作", "审核中"),
    ("GD-2026-0003", "缺陷处理", "草稿"),
]

POLICY = {
    "mode": "waived",
    "sampleRate": 0.0,
    "requireContentDigest": True,
    "contentDigestExclusions": ["pinned_commit"],
}


def _fingerprint_input(review):
    return SimpleNamespace(
        expert_review=review,
        quality_threshold=0.5,
        anchor_holdout_ratio=0.3,
        mode="template",
        max_rounds=3,
        seed=42,
        embed_model="char-ngram-v1",
        top_k=4,
        model=None,
        simulator_model=None,
        env_profile="office",
        family="power-ticket",
        split="train",
    )


def test_expert_review_parser_preserves_digest_policy():
    review = worker._expert_review({"expertReview": POLICY})

    assert review.require_content_digest is True
    assert review.content_digest_exclusions == ["pinned_commit"]


def test_expert_review_parser_defaults_to_digest_policy():
    review = worker._expert_review({})

    assert review.require_content_digest is False
    assert review.content_digest_exclusions == ["pinned_commit"]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"requireContentDigest": "true"}, "requireContentDigest"),
        ({"contentDigestExclusions": "pinned_commit"}, "contentDigestExclusions"),
        ({"contentDigestExclusions": []}, "contentDigestExclusions"),
        (
            {"contentDigestExclusions": ["pinned_commit", "op"]},
            "contentDigestExclusions",
        ),
    ],
)
def test_expert_review_parser_rejects_invalid_digest_policy(raw, message):
    with pytest.raises(worker.WorkerError, match=message):
        worker._expert_review({"expertReview": raw})


def test_expert_review_policy_reaches_build_release_gate_and_audit(tmp_path):
    asset_root, snapshot, _ = run_template_build(
        tmp_path,
        TICKETS,
        request_overrides={"expertReview": POLICY},
    )

    assert snapshot["buildReport"]["params"]["expertReview"] == POLICY
    assert snapshot["buildReport"]["gates"]["expertReview"][
        "requireContentDigest"
    ] is True
    assert snapshot["buildReport"]["gates"]["expertReview"][
        "contentDigestExclusions"
    ] == ["pinned_commit"]

    release_dir = Path(asset_root) / "office-power" / "v1"
    release_meta, _ = artifacts.load_release_metadata(release_dir)
    assert release_meta["params"]["expertReview"] == POLICY

    audit_manifest = json.loads(
        (release_dir / "package" / "audit" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert audit_manifest["expert_review"] == POLICY


def test_expert_review_policy_is_part_of_build_fingerprint():
    base = worker._expert_review({"expertReview": POLICY})
    base_fingerprint = worker._build_fingerprint(
        "content", _fingerprint_input(base)
    )

    digest_changed = copy.copy(base)
    digest_changed.require_content_digest = False
    assert worker._build_fingerprint(
        "content", _fingerprint_input(digest_changed)
    ) != base_fingerprint

    exclusions_changed = copy.copy(base)
    exclusions_changed.content_digest_exclusions = ["op"]
    assert worker._build_fingerprint(
        "content", _fingerprint_input(exclusions_changed)
    ) != base_fingerprint


def test_failure_diagnostics_preserve_expert_review_policy(tmp_path):
    _, seed_dir = build_seed(tmp_path, TICKETS, seed_name="seed-failure")
    input_path = write_input(
        tmp_path,
        worker_request(
            tmp_path,
            seed_dir,
            expertReview=POLICY,
        ),
        name="failure-input.json",
    )
    data = worker.parse_input(input_path)
    snapshot_path = tmp_path / "failed.json"
    failure = worker.BuildFailure("injected gate failure", stage="gates")

    worker._write_failure_files(snapshot_path, data, failure)

    diagnostics = json.loads(
        (tmp_path / "failed.diagnostics.json").read_text(encoding="utf-8")
    )
    assert diagnostics["params"]["expertReview"] == POLICY
