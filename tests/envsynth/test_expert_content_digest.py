"""T2 (§12.2b): expert verdicts bind a semantic task-content digest.

The digest covers goal/budget/success_check plus the task's evidence files,
minus declared provenance-only fields (initially ``pinned_commit``), so a pin
bump alone does not invalidate verdicts while real content edits do.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from data_designer.pipelines.envsynth import gates

TASK_ID = "fault.demo.001"


def _snapshot(rows):
    return (
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"
    ).encode("utf-8")


def _bundle(
    commit="a" * 40,
    goal="diagnose the fault",
    log="rank-0 timeout\n",
    op="matmul",
    catalog_entry=None,
    other_catalog_entry=None,
):
    task = {
        "task_id": TASK_ID,
        "goal": goal,
        "max_steps": 32,
        "success_check": {"verifier": "artifact_rubric", "payload": {"fields": {}}},
    }
    files = {
        "fs/snapshot.jsonl": _snapshot(
            [
                {"path": f"/data/evidence/{TASK_ID}/logs/rank-0.plog", "content": log},
                {
                    "path": f"/data/evidence/{TASK_ID}/logs/op_call.json",
                    "content": json.dumps({"op": op, "pinned_commit": commit}),
                },
                {
                    "path": "/data/tools/catalog.json",
                    "content": json.dumps(
                        {
                            "evidence": {
                                TASK_ID: catalog_entry
                                or [
                                    {
                                        "id": "ev.rank0",
                                        "path": f"/data/evidence/{TASK_ID}/logs/rank-0.plog",
                                        "kind": "log_record",
                                        "description": "Rank zero timeout log.",
                                    }
                                ],
                                "other.task": other_catalog_entry or [],
                            }
                        }
                    ),
                },
                {"path": "/data/evidence/other.task/logs/x.plog", "content": "unrelated"},
            ]
        )
    }
    return SimpleNamespace(tasks=[task], gym_tasks=[task], files=files)


def _neutral_path_projection(bundle):
    rows = [
        json.loads(line)
        for line in bundle.files["fs/snapshot.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        path = str(row["path"])
        if path.startswith("/data/evidence/"):
            row["path"] = path[1:]
        elif path == "/data/tools/catalog.json":
            row["path"] = path[1:]
            payload = json.loads(row["content"])
            for entries in payload["evidence"].values():
                for entry in entries:
                    entry["path"] = entry["path"].lstrip("/")
            row["content"] = json.dumps(payload)
    return SimpleNamespace(
        tasks=list(bundle.tasks),
        gym_tasks=list(bundle.gym_tasks),
        files={"fs/snapshot.jsonl": _snapshot(rows)},
    )


def _evidence(verdict_extra=None):
    verdict = {"taskId": TASK_ID, "verdict": "pass"}
    if verdict_extra:
        verdict.update(verdict_extra)
    return {
        "schemaVersion": 1,
        "reviewer": "expert-agent",
        "reviewedAt": "2026-12-01T00:00:00Z",
        "sampleRate": 1.0,
        "verdicts": [verdict],
    }


def _run(bundle, evidence, tmp_path, expert_review=None):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    review = {"mode": "required", "sampleRate": 1.0}
    review.update(expert_review or {})
    return gates.run_gate(
        "expert_review",
        bundle,
        expert_review=review,
        expert_evidence_path=str(path),
    )


def test_digest_excludes_declared_provenance_fields():
    a = gates.task_content_digest(_bundle(commit="a" * 40).tasks[0], _bundle().files)
    b = gates.task_content_digest(_bundle(commit="b" * 40).tasks[0], _bundle(commit="b" * 40).files)
    assert a == b
    with pytest.raises(gates.GateError, match="contentDigestExclusions"):
        gates.task_content_digest(
            _bundle(commit="b" * 40).tasks[0],
            _bundle(commit="b" * 40).files,
            exclusions=(),
        )


def test_digest_changes_with_real_content():
    base = _bundle()
    edited = _bundle(log="rank-0 timeout\nrank-3 handshake absence\n")
    assert gates.task_content_digest(base.tasks[0], base.files) != gates.task_content_digest(
        edited.tasks[0], edited.files
    )
    goal_edit = _bundle(goal="a different goal")
    assert gates.task_content_digest(base.tasks[0], base.files) != gates.task_content_digest(
        goal_edit.tasks[0], goal_edit.files
    )


def test_digest_changes_with_task_catalog_slice():
    base = _bundle()
    edited = _bundle(
        catalog_entry=[
            {
                "id": "ev.rank0.updated",
                "path": f"/data/evidence/{TASK_ID}/logs/rank-0.plog",
                "kind": "timing_signal",
                "description": "Rank zero timing signal.",
            }
        ]
    )
    assert gates.task_content_digest(base.tasks[0], base.files) != gates.task_content_digest(
        edited.tasks[0], edited.files
    )

    unrelated = _bundle(
        other_catalog_entry=[
            {
                "id": "ev.other",
                "path": "/data/evidence/other.task/logs/x.plog",
                "kind": "log_record",
                "description": "Unrelated task evidence.",
            }
        ]
    )
    assert gates.task_content_digest(base.tasks[0], base.files) == gates.task_content_digest(
        unrelated.tasks[0], unrelated.files
    )


def test_matching_digest_passes(tmp_path):
    bundle = _bundle()
    digest = gates.task_content_digest(bundle.tasks[0], bundle.files)
    result = _run(bundle, _evidence({"contentSha256": digest}), tmp_path)
    assert result["passed"] is True
    assert result["unboundVerdictCount"] == 0
    assert result["contentDigestExclusions"] == ["pinned_commit"]


def test_mismatching_digest_fails_closed(tmp_path):
    bundle = _bundle()
    with pytest.raises(gates.GateError, match="contentSha256"):
        _ = _run(bundle, _evidence({"contentSha256": "0" * 64}), tmp_path)


def test_pin_bump_alone_keeps_verdict_valid(tmp_path):
    digest = gates.task_content_digest(_bundle().tasks[0], _bundle().files)
    bumped = _bundle(commit="c" * 40)
    result = _run(bumped, _evidence({"contentSha256": digest}), tmp_path)
    assert result["passed"] is True


def test_absolute_and_neutral_snapshot_paths_have_same_content_digest():
    absolute = _bundle()
    neutral = _neutral_path_projection(absolute)
    assert gates.task_content_digest(
        absolute.tasks[0], absolute.files
    ) == gates.task_content_digest(neutral.tasks[0], neutral.files)


def test_catalog_entry_path_form_does_not_change_content_digest():
    absolute = _bundle()
    relative_entry = _bundle(
        catalog_entry=[
            {
                "id": "ev.rank0",
                "path": f"data/evidence/{TASK_ID}/logs/rank-0.plog",
                "kind": "log_record",
                "description": "Rank zero timeout log.",
            }
        ]
    )
    assert gates.task_content_digest(
        absolute.tasks[0], absolute.files
    ) == gates.task_content_digest(relative_entry.tasks[0], relative_entry.files)


def test_missing_digest_rejected_when_required(tmp_path):
    with pytest.raises(gates.GateError, match="contentSha256"):
        _ = _run(_bundle(), _evidence(), tmp_path, {"requireContentDigest": True})


def test_missing_digest_allowed_for_legacy_evidence(tmp_path):
    result = _run(_bundle(), _evidence(), tmp_path)
    assert result["passed"] is True
    assert result["unboundVerdictCount"] == 1


def test_custom_exclusions_from_expert_review_fail_closed(tmp_path):
    bundle = _bundle()
    with pytest.raises(gates.GateError, match="contentDigestExclusions"):
        _ = _run(
            bundle,
            _evidence({"contentSha256": "0" * 64}),
            tmp_path,
            {"contentDigestExclusions": []},
        )


def test_bind_verdict_digests_rejects_custom_exclusions():
    bundle = _bundle()
    with pytest.raises(gates.GateError, match="contentDigestExclusions"):
        gates.bind_verdict_digests(
            _evidence(),
            bundle.tasks,
            bundle.files,
            exclusions=["op"],
        )


def test_nested_user_exclusion_cannot_hide_content_changes(tmp_path):
    base = _bundle(op="matmul")
    edited = _bundle(op="dma")
    assert gates.task_content_digest(
        base.tasks[0], base.files
    ) != gates.task_content_digest(edited.tasks[0], edited.files)

    with pytest.raises(gates.GateError, match="contentDigestExclusions"):
        _ = _run(
            base,
            _evidence(
                {
                    "contentSha256": gates.task_content_digest(
                        edited.tasks[0], edited.files
                    )
                }
            ),
            tmp_path,
            {"contentDigestExclusions": ["op"]},
        )


def test_bind_verdict_digests_backfills():
    bundle = _bundle()
    evidence = _evidence()
    bound = gates.bind_verdict_digests(evidence, bundle.tasks, bundle.files)
    expected = gates.task_content_digest(bundle.tasks[0], bundle.files)
    assert bound["verdicts"][0]["contentSha256"] == expected
    # Input evidence is not mutated; other fields survive.
    assert "contentSha256" not in evidence["verdicts"][0]
    assert bound["reviewer"] == evidence["reviewer"]


def test_digest_binds_public_gym_row_not_draft(tmp_path):
    """Experts review the published Gym projection; draft tasks use a different
    goal/success_check representation, so the gate must digest bundle.gym_tasks."""
    bundle = _bundle()
    draft = {
        "task_id": TASK_ID,
        "goal": "DRAFT goal (DD representation)",
        "max_steps": 32,
        "success_check": {"kind": "artifact_compare", "payload": {"artifact": "x"}},
    }
    bundle.tasks = [draft]
    public_digest = gates.task_content_digest(bundle.gym_tasks[0], bundle.files)
    result = _run(bundle, _evidence({"contentSha256": public_digest}), tmp_path)
    assert result["passed"] is True
    draft_digest = gates.task_content_digest(draft, bundle.files)
    with pytest.raises(gates.GateError, match="contentSha256 mismatch"):
        _ = _run(bundle, _evidence({"contentSha256": draft_digest}), tmp_path)


def test_missing_gym_projection_fails_closed(tmp_path):
    bundle = _bundle()
    bundle.gym_tasks = []
    digest = gates.task_content_digest(bundle.tasks[0], bundle.files)
    with pytest.raises(gates.GateError, match="Gym task projection"):
        _ = _run(bundle, _evidence({"contentSha256": digest}), tmp_path)
