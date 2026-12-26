"""T5 (§12.5): canonical content-digest hard gate + mechanism-signature soft
report. Dedup runs on the pre-perturbation catalog, so declared holdout twins
are naturally out of scope."""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.faultsrc import api, dedup, release

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
)


def _pair():
    return [identifiable_scenario(), ambiguous_scenario()]


def _expert_evidence(tmp_path, scenarios):
    payload = {
        "schemaVersion": 1,
        "reviewer": "dedup-test-reviewer",
        "reviewedAt": "2026-12-01",
        "sampleRate": 1.0,
        "verdicts": [{"taskId": s.scenario_id, "verdict": "pass"} for s in scenarios],
    }
    path = tmp_path / "expert_evidence.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_digest_ignores_identifiers_only():
    base = identifiable_scenario()
    renamed = dataclasses.replace(
        base, scenario_id="fault.hccl.ei0006.999", base_scene_group="other.group"
    )
    assert dedup.canonical_content_digest(base) == dedup.canonical_content_digest(renamed)
    edited = dataclasses.replace(base, causal_summary="a different summary")
    assert dedup.canonical_content_digest(base) != dedup.canonical_content_digest(edited)


def test_digest_ignores_task_identity_in_evidence_paths_and_replay_commands():
    base = identifiable_scenario()
    new_id = "fault.hccl.ei0006.999"
    renamed = dataclasses.replace(
        base,
        scenario_id=new_id,
        base_scene_group="other.group",
        evidence_files={
            path.replace(base.scenario_id, new_id): content
            for path, content in base.evidence_files.items()
        },
        evidence_catalog=tuple(
            {**entry, "path": entry["path"].replace(base.scenario_id, new_id)}
            if entry.get("path")
            else dict(entry)
            for entry in base.evidence_catalog
        ),
        replay_views=tuple(
            {
                **view,
                "cmd": view["cmd"].replace(base.scenario_id, new_id),
            }
            for view in base.replay_views
        ),
    )

    assert dedup.canonical_content_digest(base) == dedup.canonical_content_digest(renamed)


def test_duplicate_content_is_hard_failure():
    base = identifiable_scenario()
    twin = dataclasses.replace(base, scenario_id="fault.hccl.ei0006.999")
    report = dedup.run_dedup([base, twin, ambiguous_scenario()])
    assert report["duplicate_groups"] == [
        [base.scenario_id, twin.scenario_id]
    ]
    assert report["unique_content_digests"] == 2


def test_distinct_catalog_passes_with_signature_report():
    scenarios = _pair()
    report = dedup.run_dedup(scenarios)
    assert report["duplicate_groups"] == []
    assert report["unique_content_digests"] == 2
    assert report["algorithm"] == "sha256-canonical-v2"
    assert isinstance(report["mechanism_signature_groups"], list)


def test_digest_ignores_confidence_difficulty_timestamps_and_authoring_suffixes():
    base = identifiable_scenario()
    base_with_content = dataclasses.replace(
        base,
        evidence_files={
            path: "2026-01-01T00:00:00Z\n" + content
            for path, content in base.evidence_files.items()
        },
        negative_submission={**base.negative_submission, "confidence": 0.9},
        removal=dataclasses.replace(
            base.removal,
            removed_content={"rank-3-crash-stack": "rank-3 crash record"},
        ),
    )
    new_id = "fault.hccl.ei0006.999"
    twin = dataclasses.replace(
        base_with_content,
        scenario_id=new_id,
        base_scene_group="other.group",
        difficulty="L3",
        confidence=0.55,
        evidence_files={
            path.replace(base.scenario_id, new_id): (
                "2026-09-09T12:34:56Z\n"
                + content.replace("2026-01-01T00:00:00Z\n", "")
            )
            for path, content in base_with_content.evidence_files.items()
        },
        evidence_catalog=tuple(
            {**entry, "path": entry["path"].replace(base.scenario_id, new_id)}
            if entry.get("path")
            else dict(entry)
            for entry in base_with_content.evidence_catalog
        ),
        replay_views=tuple(
            {
                **view,
                "cmd": view["cmd"].replace(base.scenario_id, new_id),
            }
            for view in base_with_content.replay_views
        ),
        negative_submission={**base_with_content.negative_submission, "confidence": 0.1},
        removal=dataclasses.replace(
            base_with_content.removal,
            removed_artifacts=("rank-3-crash-stack-i123",),
            removed_content={
                "rank-3-crash-stack-i123": (
                    "rank-3 crash record\ninitial-instance=fault.hccl.ei0006.999\n"
                )
            },
        ),
    )

    assert dedup.canonical_content_digest(base_with_content) == (
        dedup.canonical_content_digest(twin)
    )


def test_digest_still_tracks_diagnostic_target_changes():
    base = identifiable_scenario()
    changed = dataclasses.replace(
        base,
        root_cause=dataclasses.replace(
            base.root_cause,
            targets=("rank-5",),
            locations=("node-b/rank-5/process",),
        ),
    )

    assert dedup.canonical_content_digest(base) != dedup.canonical_content_digest(changed)


def test_mechanism_signature_pairs_same_mechanism():
    base = identifiable_scenario()
    variant = dataclasses.replace(
        base,
        scenario_id="fault.hccl.ei0006.999",
        causal_summary="a genuinely different narrative and evidence",
        evidence_files={
            path: content + "\nextra distinguishing line"
            for path, content in base.evidence_files.items()
        },
    )
    report = dedup.run_dedup([base, variant])
    assert report["duplicate_groups"] == []
    groups = report["mechanism_signature_groups"]
    assert len(groups) == 1
    assert sorted(groups[0]["scenario_ids"]) == sorted(
        [base.scenario_id, variant.scenario_id]
    )


def test_mechanism_signature_is_identifier_perturbation_invariant():
    base = identifiable_scenario()
    canonical = dataclasses.replace(
        base,
        removal=dataclasses.replace(
            base.removal,
            removed_nodes=("rank-1",),
            removed_artifacts=("rank-1-crash-record",),
        ),
    )
    perturbed = dataclasses.replace(
        canonical,
        removal=dataclasses.replace(
            canonical.removal,
            removed_nodes=("rank-3",),
            removed_artifacts=("rank-3-crash-record",),
        ),
    )
    different_parity = dataclasses.replace(
        canonical,
        removal=dataclasses.replace(
            canonical.removal,
            removed_nodes=("rank-2",),
            removed_artifacts=("rank-2-crash-record",),
        ),
    )

    assert dedup.mechanism_signature(canonical) == (
        dedup.mechanism_signature(perturbed)
    )
    assert dedup.mechanism_signature(canonical) != (
        dedup.mechanism_signature(different_parity)
    )


def test_release_rejects_duplicate_content(tmp_path):
    base = identifiable_scenario()
    twin = dataclasses.replace(base, scenario_id="fault.hccl.ei0006.999")
    scenarios = [base, twin, ambiguous_scenario()]
    with pytest.raises(api.FaultsrcPackageError, match="duplicate"):
        release.write_release(
            str(tmp_path / "release"),
            scenarios,
            make_spec(),
            ref_id="faultsrc-dedup-test",
            expert_review={"mode": "required", "sampleRate": 1.0},
            expert_evidence_path=_expert_evidence(tmp_path, scenarios),
        )
    assert not (tmp_path / "release").exists()


def test_release_writes_dedup_report_to_private_audit(tmp_path):
    scenarios = _pair()
    release.write_release(
        str(tmp_path / "release"),
        scenarios,
        make_spec(),
        ref_id="faultsrc-dedup-test",
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=_expert_evidence(tmp_path, scenarios),
        private_audit_dir=str(tmp_path / "audit"),
    )
    report = json.loads(
        (tmp_path / "audit" / "dedup_report.json").read_text(encoding="utf-8")
    )
    assert report["duplicate_groups"] == []
    assert report["task_count"] == 2
