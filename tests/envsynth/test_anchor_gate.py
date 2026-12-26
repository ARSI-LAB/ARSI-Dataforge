from __future__ import annotations

from types import SimpleNamespace

from data_designer.pipelines.envsynth import gates


def _distribution_bundle(*, instruction, env_spec, glossary=None):
    verifier = {
        "kind": "artifact_compare",
        "payload": {"gold": {"status": "approved"}},
        "generator_ref": "test#seed=1",
    }
    return SimpleNamespace(
        tasks=[
            {
                "task_id": "task-1",
                "instruction": instruction,
                "verifier_spec": verifier,
                "gold_solution": {"status": "approved"},
                "negative_solution": {"status": "rejected"},
            }
        ],
        anchors=[{"text": "D1 diagnostic anchor"}],
        files={
            "audit/env_spec.yaml": env_spec,
            "audit/rules.yaml": b"schemaVersion: rules-v1\nrules: []\n",
        },
        manifest={"glossary": list(glossary or [])},
    )


def test_anchor_gate_rejects_task_without_anchor_id_when_anchor_is_used():
    verifier = {
        "kind": "artifact_compare",
        "payload": {"gold": {"status": "approved"}},
        "generator_ref": "test#seed=1",
    }
    anchored = {
        "task_id": "anchored",
        "anchor_id": "anchor-1",
        "verifier_spec": verifier,
        "gold_solution": {"status": "approved"},
        "negative_solution": {"status": "rejected"},
    }
    unanchored = {
        "task_id": "unanchored",
        "verifier_spec": verifier,
        "gold_solution": {"status": "approved"},
        "negative_solution": {"status": "rejected"},
    }
    anchor = {
        "anchor_id": "anchor-1",
        "gold_solution": anchored["gold_solution"],
        "negative_solution": anchored["negative_solution"],
    }
    bundle = SimpleNamespace(tasks=[anchored, unanchored], anchors=[anchor])

    result = gates.run_gate("anchor_replay", bundle)

    assert result["passed"] is False
    assert "anchor_gate:unanchored:missing_anchor_id" in result["failedChecks"]


def test_distribution_gate_reads_audit_env_spec_glossary():
    bundle = _distribution_bundle(
        instruction="Classify D1 failures from the supplied evidence.",
        env_spec=b"glossary:\n  - D1\n  - not-present-token\n",
    )

    result = gates.run_gate("distribution", bundle, quality_threshold=0.5)

    assert result["termCoverage"] == 0.5
    assert result["termCoverageApplicable"] is True


def test_distribution_gate_marks_term_coverage_not_applicable_without_vocabulary():
    bundle = _distribution_bundle(
        instruction="Classify this failure without a declared vocabulary.",
        env_spec=b"{}\n",
    )

    result = gates.run_gate("distribution", bundle, quality_threshold=0.5)

    assert result["termCoverage"] is None
    assert result["termCoverageApplicable"] is False
    assert result["termCoverageReason"]
    assert "distribution_gate:term_coverage" not in result["failedChecks"]
