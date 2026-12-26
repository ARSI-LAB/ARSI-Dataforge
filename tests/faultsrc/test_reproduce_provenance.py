"""Source-input checks for the faultsrc reproduce command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import dataclasses

from data_designer.pipelines.faultsrc import cli, provenance

from tests.faultsrc import test_reproduce_cli as reproduce_fixtures


def _publish(
    tmp_path: Path,
    recipe,
    *,
    strategies=None,
    expert_evidence: Path | None = None,
    overrides: dict | None = None,
    remove_fields: tuple[str, ...] = (),
):
    prov = provenance.build_provenance(
        recipe.catalog_factory(),
        recipe.spec_factory(),
        recipe_name=recipe.name,
        seed=recipe.seed,
        strategies=strategies,
        expert_evidence_path=expert_evidence,
    )
    if overrides:
        prov.update(overrides)
    prov.setdefault("pass_score", float(recipe.scoring["pass_score"]))
    prov.setdefault(
        "build_inputs",
        {
            "release_mode": recipe.release_mode,
            "holdout_families": list(recipe.holdout_families),
            "root_coverage_policy": recipe.root_coverage_policy.as_dict(),
        },
    )
    for field in remove_fields:
        prov.pop(field, None)
    target = tmp_path / "published"
    reproduce_fixtures._fake_write(
        str(target),
        None,
        None,
        ref_id=recipe.ref_id,
        version=recipe.version,
        provenance=prov,
    )
    return target


def _run(target: Path, *extra_args: str):
    return cli.main(
        [
            "reproduce",
            "--release-dir",
            str(target),
            "--recipe",
            f"{reproduce_fixtures.MODULE}:RELEASE",
            *extra_args,
        ]
    )


def test_reproduce_rejects_strategy_input_drift(monkeypatch, tmp_path):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    target = _publish(
        tmp_path,
        recipe,
        strategies={"execution-sync": "inspect the original timeline"},
    )
    reproduce_fixtures._patch(monkeypatch)
    monkeypatch.setattr(
        cli,
        "_load_strategies",
        lambda ref: {"execution-sync": "a different strategy"},
    )

    with pytest.raises(ValueError, match="strategies_digest"):
        _ = _run(target)


def test_reproduce_treats_empty_strategies_as_recorded_none(monkeypatch, tmp_path):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    target = _publish(tmp_path, recipe, strategies={})
    reproduce_fixtures._patch(monkeypatch)
    monkeypatch.setattr(cli, "_load_strategies", lambda ref: {})

    summary = _run(target)

    assert summary["provenance_mode"] == "source-complete"


def test_reproduce_rejects_operator_version_drift(monkeypatch, tmp_path):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    target = _publish(
        tmp_path,
        recipe,
        overrides={"perturbation_operator_version": "legacy-operator"},
    )
    reproduce_fixtures._patch(monkeypatch)

    with pytest.raises(ValueError, match="perturbation_operator_version"):
        _ = _run(target)


def test_reproduce_rejects_recorded_split_digest_drift(monkeypatch, tmp_path):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    target = _publish(
        tmp_path,
        recipe,
        overrides={"split_digest": "0" * 64},
    )
    reproduce_fixtures._patch(monkeypatch)

    with pytest.raises(ValueError, match="split_digest"):
        _ = _run(target)


def test_reproduce_legacy_provenance_reports_bytes_only(monkeypatch, tmp_path):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    target = _publish(
        tmp_path,
        recipe,
        remove_fields=(
            "strategies_digest",
            "expert_evidence_digest",
            "perturbation_operator_version",
            "content_digest_exclusions",
            "pass_score",
            "build_inputs",
        ),
    )
    reproduce_fixtures._patch(monkeypatch)

    summary = _run(target)

    assert summary["reproduced"] is True
    assert summary["provenance_mode"] == "bytes-only"
    assert set(summary["provenance_unverified"]) == {
        "strategies_digest",
        "expert_evidence_digest",
        "perturbation_operator_version",
        "content_digest_exclusions",
        "pass_score",
        "build_inputs",
    }


def test_reproduce_marks_unavailable_expert_evidence_bytes_only(
    monkeypatch, tmp_path
):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    evidence = tmp_path / "expert-evidence.json"
    evidence.write_text(json.dumps({"review": "original"}), encoding="utf-8")
    target = _publish(tmp_path, recipe, expert_evidence=evidence)
    reproduce_fixtures._patch(monkeypatch)

    summary = _run(target)

    assert summary["reproduced"] is True
    assert summary["provenance_mode"] == "bytes-only"
    assert summary["provenance_unverified"] == ["expert_evidence_digest"]


def test_reproduce_rejects_expert_evidence_drift(monkeypatch, tmp_path):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    original = tmp_path / "expert-evidence.json"
    original.write_text(json.dumps({"review": "original"}), encoding="utf-8")
    changed = tmp_path / "changed-expert-evidence.json"
    changed.write_text(json.dumps({"review": "changed"}), encoding="utf-8")
    target = _publish(tmp_path, recipe, expert_evidence=original)
    reproduce_fixtures._patch(monkeypatch)

    with pytest.raises(ValueError, match="expert_evidence_digest"):
        _ = _run(target, "--expert-evidence", str(changed))


def test_reproduce_source_complete_when_all_recorded_inputs_match(
    monkeypatch, tmp_path
):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    evidence = tmp_path / "expert-evidence.json"
    evidence.write_text(json.dumps({"review": "original"}), encoding="utf-8")
    target = _publish(
        tmp_path,
        recipe,
        strategies={"execution-sync": "inspect the recorded timeline"},
        expert_evidence=evidence,
    )
    reproduce_fixtures._patch(monkeypatch)
    monkeypatch.setattr(
        cli,
        "_load_strategies",
        lambda ref: {"execution-sync": "inspect the recorded timeline"},
    )

    summary = _run(target, "--expert-evidence", str(evidence))

    assert summary["provenance_mode"] == "source-complete"
    assert summary["provenance_unverified"] == []


def test_reproduce_rejects_pass_score_drift(monkeypatch, tmp_path):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    target = _publish(tmp_path, recipe)
    reproduce_fixtures._patch(monkeypatch)
    changed = dataclasses.replace(recipe, scoring={"pass_score": 0.71})
    monkeypatch.setattr(cli, "load_recipe", lambda ref: changed)

    with pytest.raises(ValueError, match="pass_score"):
        _ = _run(target)


@pytest.mark.parametrize(
    "recorded_pass_score",
    [True, "0.7", None, -0.1, 1.1],
)
def test_reproduce_rejects_invalid_recorded_pass_score(
    monkeypatch, tmp_path, recorded_pass_score
):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    target = _publish(
        tmp_path,
        recipe,
        overrides={"pass_score": recorded_pass_score},
    )
    reproduce_fixtures._patch(monkeypatch)

    with pytest.raises(ValueError, match="pass_score"):
        _ = _run(target)


def test_reproduce_rejects_build_input_drift(monkeypatch, tmp_path):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    target = _publish(tmp_path, recipe)
    reproduce_fixtures._patch(monkeypatch)
    changed = dataclasses.replace(recipe, release_mode="final")
    monkeypatch.setattr(cli, "load_recipe", lambda ref: changed)

    with pytest.raises(ValueError, match="build_inputs"):
        _ = _run(target)


def test_reproduce_rejects_invalid_recorded_build_inputs(monkeypatch, tmp_path):
    recipe = reproduce_fixtures._install(monkeypatch, tmp_path)
    target = _publish(
        tmp_path,
        recipe,
        overrides={"build_inputs": ["not", "an", "object"]},
    )
    reproduce_fixtures._patch(monkeypatch)

    with pytest.raises(ValueError, match="build_inputs"):
        _ = _run(target)
