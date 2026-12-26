from __future__ import annotations

import hashlib
import dataclasses
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from data_designer.pipelines.envsynth.package import ZIP_NAME
from data_designer.pipelines.faultsrc import cli, provenance, release_ledger
from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.ledger_lock import (
    LedgerLockTimeoutError,
    ledger_lock,
)
from data_designer.pipelines.faultsrc.recipe import (
    BUILTIN_RECIPES,
    DEFAULT_CLONE_ROOT,
    ReleaseRecipe,
    load_recipe,
)
from data_designer.pipelines.faultsrc.split import build_split_plan as make_split_plan
from tests.faultsrc.fixtures import identifiable_scenario
from tests.faultsrc.fixtures import scenario_variant
from tests.faultsrc.fixtures import make_spec


TEST_RECIPE_MODULE = "release_cli_test_recipe"
TEST_STRATEGIES_MODULE = "release_cli_test_strategies"
FINGERPRINT = "0123456789abcdef"
TASK_COUNT = 3


def _test_recipe() -> ReleaseRecipe:
    return ReleaseRecipe(
        name="release-cli-test",
        catalog_factory=lambda: [identifiable_scenario()],
        spec_factory=make_spec,
        holdout_families=("holdout",),
        ref_id="faultsrc-cli-test",
        version=7,
        seed=11,
        release_mode="candidate",
        source_checkout_roots={
            "repo-a": DEFAULT_CLONE_ROOT / "a",
            "repo-b": DEFAULT_CLONE_ROOT / "b",
        },
    )


def _install_recipe_module(monkeypatch: pytest.MonkeyPatch) -> str:
    module = types.ModuleType(TEST_RECIPE_MODULE)
    module.RELEASE = _test_recipe()
    monkeypatch.setitem(sys.modules, TEST_RECIPE_MODULE, module)
    return f"{TEST_RECIPE_MODULE}:RELEASE"


def _install_strategies_module(monkeypatch: pytest.MonkeyPatch) -> str:
    module = types.ModuleType(TEST_STRATEGIES_MODULE)
    module.STRATEGIES = {"holdout": "review evidence before concluding"}
    monkeypatch.setitem(sys.modules, TEST_STRATEGIES_MODULE, module)
    return f"{TEST_STRATEGIES_MODULE}:STRATEGIES"


def _split_plan_catalog() -> list[FaultScenario]:
    return [
        dataclasses.replace(
            scenario_variant(
                index,
                code=f"EI{2000 + index}",
                family=("holdout", "train-a", "train-b")[index % 3],
            ),
            base_scene_group=f"release-cli-split-{index}",
        )
        for index in range(1, 11)
    ]


def _write_fake_release(
    release_dir: str,
    *,
    ref_id: str,
    version: int,
    split_plan: dict,
) -> dict:
    root = Path(release_dir)
    package = root / "package"
    package.mkdir(parents=True, exist_ok=True)
    zip_bytes = b"dynamic test package"
    zip_sha = __import__("hashlib").sha256(zip_bytes).hexdigest()
    tasks = [
        {
            "task_id": f"task-{index}",
            "env_release": {
                "ref_id": ref_id,
                "version": version,
                "fingerprint": FINGERPRINT,
            },
        }
        for index in range(TASK_COUNT)
    ]
    (package / "tasks.jsonl").write_text(
        "".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8"
    )
    manifest = {
        "description": "fake release for CLI validation tests",
        "fingerprint": FINGERPRINT,
        "profile": "terminal",
        "ref_id": ref_id,
        "version": version,
    }
    (package / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (root / ZIP_NAME).write_bytes(zip_bytes)
    split_counts = {
        key: len(split_plan[key])
        for key in ("search_train", "validation", "holdout")
    }
    quality_levels = {
        "G1": "passed",
        "G2": "conditional",
        "G3": "not_claimed",
    }
    release_quality = {
        "release_grade": "preview-candidate",
        "quality_levels": quality_levels,
    }
    release = {
        "refId": ref_id,
        "version": version,
        "fingerprint": FINGERPRINT,
        "assetSha256": zip_sha,
        "manifest": manifest,
        "quality": release_quality,
    }
    (root / "release.json").write_text(
        json.dumps(release, indent=2), encoding="utf-8"
    )
    quality = {
        "schemaVersion": 1,
        "refId": ref_id,
        "version": version,
        "release_grade": release_quality["release_grade"],
        "quality_levels": quality_levels,
        "digests": {
            "content_digest": FINGERPRINT,
            "asset_sha256": zip_sha,
            "label_digest": "labelfingerprint",
        },
        "split": {"counts": split_counts},
    }
    (root / "quality_report.json").write_text(
        json.dumps(quality, indent=2), encoding="utf-8"
    )
    return {
        "release": release,
        "release_grade": quality["release_grade"],
        "quality_levels": quality["quality_levels"],
    }


def _patch_orchestration(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
) -> None:
    def fake_split(scenarios, *, holdout_families, root_coverage_policy=None):
        events.append("split")
        assert list(holdout_families) == ["holdout"]
        return {
            "search_train": ["a"],
            "validation": ["b"],
            "holdout": ["c"],
        }

    def fake_write(release_dir, scenarios, spec, **kwargs):
        events.append("write")
        return _write_fake_release(
            release_dir,
            ref_id=kwargs["ref_id"],
            version=kwargs["version"],
            split_plan=kwargs["split_plan"],
        )

    def fake_validate(tasks):
        events.append("validate")

    monkeypatch.setattr(cli, "build_split_plan", fake_split)
    monkeypatch.setattr(cli.release, "write_release", fake_write)
    monkeypatch.setattr(cli.gym_contract, "validate_tasks", fake_validate)


def test_builtin_full_recipe_matches_accepted_input():
    recipe = load_recipe("full")

    assert set(BUILTIN_RECIPES) == {"full", "full-candidate"}
    assert recipe is BUILTIN_RECIPES["full"]
    assert recipe.name == "full"
    catalog = recipe.catalog_factory()
    spec = recipe.spec_factory()

    assert len(catalog) == 200
    assert all(isinstance(scenario, FaultScenario) for scenario in catalog)
    assert len(spec.pins) == 17
    assert recipe.holdout_families == (
        "execution-sync",
        "inner-runtime",
        "inference-runtime",
        "train-infer-integration",
    )
    assert recipe.ref_id == "ascend-faultsrc"
    assert recipe.version == 1
    assert recipe.seed == 42
    assert recipe.release_mode == "final"
    assert set(recipe.source_checkout_roots) == {pin.repo for pin in spec.pins}


def test_builtin_candidate_recipe_is_the_non_publishable_build_surface():
    final_recipe = load_recipe("full")
    candidate_recipe = load_recipe("full-candidate")

    assert candidate_recipe is BUILTIN_RECIPES["full-candidate"]
    assert candidate_recipe.name == "full-candidate"
    assert candidate_recipe.release_mode == "candidate"
    assert candidate_recipe.catalog_factory is final_recipe.catalog_factory
    assert candidate_recipe.spec_factory is final_recipe.spec_factory
    assert candidate_recipe.holdout_families == final_recipe.holdout_families
    assert candidate_recipe.ref_id == final_recipe.ref_id
    assert candidate_recipe.version == final_recipe.version
    assert candidate_recipe.seed == final_recipe.seed
    assert candidate_recipe.root_coverage_policy == final_recipe.root_coverage_policy
    assert candidate_recipe.source_checkout_roots == final_recipe.source_checkout_roots
    assert candidate_recipe.scoring == final_recipe.scoring


def test_load_recipe_rejects_bad_refs_and_types(monkeypatch):
    with pytest.raises(ValueError, match="builtin"):
        load_recipe("does-not-exist")

    module = types.ModuleType("release_cli_bad_recipe")
    module.NOT_A_RECIPE = {"name": "not-a-recipe"}
    monkeypatch.setitem(sys.modules, "release_cli_bad_recipe", module)
    with pytest.raises(ValueError, match="must be a ReleaseRecipe"):
        load_recipe("release_cli_bad_recipe:NOT_A_RECIPE")

    with pytest.raises(ValueError, match="holdout_families"):
        ReleaseRecipe(
            name="bad",
            catalog_factory=lambda: [],
            spec_factory=lambda: object(),
            holdout_families=["holdout"],
            ref_id="bad-recipe",
            version=1,
        )


def test_load_recipe_imports_module_attribute(monkeypatch):
    recipe_path = _install_recipe_module(monkeypatch)

    assert load_recipe(recipe_path) is sys.modules[TEST_RECIPE_MODULE].RELEASE


def test_build_orchestrates_release_publish_and_load(monkeypatch, tmp_path, capsys):
    events: list[str] = []
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    release_dir = tmp_path / "release"
    gym_root = tmp_path / "gym"
    gym_python = tmp_path / "python"
    expert_evidence = tmp_path / "expert.json"
    expert_evidence.write_text("[]", encoding="utf-8")
    _patch_orchestration(monkeypatch, events)

    recipe = _test_recipe()
    recipe = ReleaseRecipe(
        **{
            **recipe.__dict__,
            "release_mode": "final",
            "catalog_factory": lambda: (
                events.append("catalog"),
                [identifiable_scenario()],
            )[1],
            "spec_factory": lambda: (events.append("spec"), make_spec())[1],
        }
    )
    sys.modules[TEST_RECIPE_MODULE].RELEASE = recipe

    publish_calls: list[dict] = []

    def fake_publish(**kwargs):
        events.append("publish")
        publish_calls.append(kwargs)
        record = json.loads(
            (Path(kwargs["release_dir"]) / "release.json").read_text(encoding="utf-8")
        )
        return {
            "status": record["quality"]["release_grade"],
            "runnable": True,
            "item_count": TASK_COUNT,
            "quality": record["quality"],
            "release": {
                "refId": record["refId"],
                "version": record["version"],
                "fingerprint": record["fingerprint"],
                "assetSha256": record["assetSha256"],
            },
            "registration": {"status": "registered"},
        }

    monkeypatch.setattr(cli, "publish_release", fake_publish)

    subprocess_calls: list[list[str]] = []

    def fake_subprocess_run(args, **kwargs):
        events.append("verify")
        subprocess_calls.append(args)
        return subprocess.CompletedProcess(
            args,
            0,
            stdout=json.dumps({"loaded": True, "tasks": TASK_COUNT}),
            stderr="",
        )

    monkeypatch.setattr(cli.subprocess, "run", fake_subprocess_run)

    cli.main(
        [
            "build",
            "--recipe",
            recipe_path,
            "--release-dir",
            str(release_dir),
            "--ref-id",
            "faultsrc-cli-override",
            "--version",
            "9",
            "--clone-root",
            str(tmp_path / "pins"),
            "--source-roots",
            json.dumps({"repo-c": str(tmp_path / "repo-c")}),
            "--strategies-module",
            strategies_path,
            "--expert-evidence",
            str(expert_evidence),
            "--expert-mode",
            "required",
            "--expert-sample-rate",
            "0.25",
            "--publish",
            "--gym-root",
            str(gym_root),
            "--verify-load",
            "--gym-python",
            str(gym_python),
        ]
    )

    assert events == [
        "catalog",
        "spec",
        "split",
        "write",
        "validate",
        "publish",
        "verify",
    ]
    assert publish_calls == [
        {
            "release_dir": str(release_dir),
            "gym_root": str(gym_root),
            "register": True,
        }
    ]
    assert len(subprocess_calls) == 1
    verify_args = subprocess_calls[0]
    assert verify_args[0] == str(gym_python)
    assert verify_args[1] == "-c"
    expectations = json.loads(verify_args[3])
    assert expectations == {
        "gym_root": str(gym_root),
        "ref_id": "faultsrc-cli-override",
        "version": 9,
        "fingerprint": FINGERPRINT,
        "zip_sha256": json.loads(
            (release_dir / "release.json").read_text(encoding="utf-8")
        )["assetSha256"],
        "task_count": TASK_COUNT,
    }
    assert "load_package_zip" in verify_args[2]
    assert "prepare.py" in verify_args[2]
    assert "synth_env.yaml" in verify_args[2]

    source = Path(cli.__file__).read_text(encoding="utf-8")
    assert "94" not in source
    assert "24294927fb1b7a2491fc65af584f537690027dac4ec907ecb6e9b9cdc63f4126" not in source

    summary = json.loads(capsys.readouterr().out)
    assert summary["release_dir"] == str(release_dir)
    assert summary["ref_id"] == "faultsrc-cli-override"
    assert summary["version"] == 9
    assert summary["tasks"] == TASK_COUNT
    assert summary["split_counts"] == {"search_train": 1, "validation": 1, "holdout": 1}
    assert summary["publish"]["status"] == "preview-candidate"
    assert summary["load"]["loaded"] is True


def test_build_passes_recipe_inputs_to_write_release(monkeypatch, tmp_path):
    events: list[str] = []
    recipe_path = _install_recipe_module(monkeypatch)
    sys.modules[TEST_RECIPE_MODULE].RELEASE = dataclasses.replace(
        sys.modules[TEST_RECIPE_MODULE].RELEASE,
        scoring={"pass_score": 0.65},
    )
    strategies_path = _install_strategies_module(monkeypatch)
    release_dir = tmp_path / "release"
    (tmp_path / "expert.json").write_text("[]", encoding="utf-8")
    _patch_orchestration(monkeypatch, events)
    write_kwargs: dict = {}

    def fake_write(release_dir, scenarios, spec, **kwargs):
        events.append("write")
        write_kwargs.update(kwargs)
        return _write_fake_release(
            release_dir,
            ref_id=kwargs["ref_id"],
            version=kwargs["version"],
            split_plan=kwargs["split_plan"],
        )

    monkeypatch.setattr(cli.release, "write_release", fake_write)

    cli.main(
        [
            "build",
            "--recipe",
            recipe_path,
            "--release-dir",
            str(release_dir),
            "--clone-root",
            str(tmp_path / "pins"),
            "--source-roots",
            json.dumps({"repo-c": str(tmp_path / "repo-c")}),
            "--strategies-module",
            strategies_path,
            "--expert-evidence",
            str(tmp_path / "expert.json"),
            "--expert-mode",
            "required",
            "--expert-sample-rate",
            "0.25",
        ]
    )

    assert write_kwargs["ref_id"] == "faultsrc-cli-test"
    assert write_kwargs["version"] == 7
    assert write_kwargs["seed"] == 11
    assert write_kwargs["split_plan"]["holdout"] == ["c"]
    assert write_kwargs["release_mode"] == "candidate"
    assert write_kwargs["strategies"] == {"holdout": "review evidence before concluding"}
    assert write_kwargs["expert_review"] == {
        "mode": "required",
        "sampleRate": 0.25,
        "requireContentDigest": True,
    }
    assert write_kwargs["expert_evidence_path"] == str(tmp_path / "expert.json")
    assert write_kwargs["private_audit_dir"] == str(release_dir / "private-audit")
    assert write_kwargs["catalog_validator"] is None
    assert write_kwargs["source_checkout_roots"] == {
        "repo-a": tmp_path / "pins" / "a",
        "repo-b": tmp_path / "pins" / "b",
        "repo-c": tmp_path / "repo-c",
    }
    assert write_kwargs["pass_score"] == 0.65
    assert write_kwargs["provenance"]["pass_score"] == 0.65
    assert write_kwargs["provenance"]["split_plan_digest"] == (
        provenance.canonical_sha256(write_kwargs["split_plan"])
    )
    assert write_kwargs["provenance"]["build_inputs"] == {
        "release_mode": "candidate",
        "holdout_families": ["holdout"],
        "root_coverage_policy": {
            "critical_root_causes": [],
            "confusion_pairs": [],
        },
    }


def test_build_forwards_supplied_split_plan_to_release_writer(
    monkeypatch, tmp_path
):
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    catalog = _split_plan_catalog()
    supplied_plan = make_split_plan(
        catalog,
        holdout_families=[catalog[0].family],
    )
    supplied_plan["target_size"] = len(catalog)
    plan_path = tmp_path / "split-plan.json"
    plan_path.write_text(json.dumps(supplied_plan), encoding="utf-8")

    sys.modules[TEST_RECIPE_MODULE].RELEASE = dataclasses.replace(
        sys.modules[TEST_RECIPE_MODULE].RELEASE,
        catalog_factory=lambda: catalog,
        holdout_families=(catalog[0].family,),
    )

    def unexpected_build_split_plan(*args, **kwargs):
        raise AssertionError("supplied split plan must bypass build_split_plan")

    monkeypatch.setattr(cli, "build_split_plan", unexpected_build_split_plan)
    write_calls: list[dict] = []

    def fake_write(release_dir, scenarios, spec, **kwargs):
        write_calls.append(kwargs)

    monkeypatch.setattr(cli.release, "write_release", fake_write)

    counts = {
        split: len(supplied_plan[split])
        for split in ("search_train", "validation", "holdout")
    }

    def fake_validate_artifacts(*args, **kwargs):
        return {
            "tasks": [{} for _ in catalog],
            "fingerprint": FINGERPRINT,
            "asset_sha256": "0" * 64,
            "zip_bytes": 0,
            "quality": {
                "split": {"counts": counts},
                "release_grade": "preview-candidate",
                "quality_levels": {},
            },
        }

    monkeypatch.setattr(cli, "_validate_release_artifacts", fake_validate_artifacts)

    cli.main(
        [
            "build",
            "--recipe",
            recipe_path,
            "--release-dir",
            str(tmp_path / "release"),
            "--strategies-module",
            strategies_path,
            "--split-plan",
            str(plan_path),
        ]
    )

    assert write_calls[0]["split_plan"] == supplied_plan
    assert write_calls[0]["provenance"]["split_plan_digest"] == (
        provenance.canonical_sha256(supplied_plan)
    )


def test_build_rejects_supplied_plan_target_size_mismatch_before_write(
    monkeypatch, tmp_path
):
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    catalog = _split_plan_catalog()
    supplied_plan = make_split_plan(
        catalog,
        holdout_families=[catalog[0].family],
    )
    supplied_plan["target_size"] = len(catalog) - 1
    plan_path = tmp_path / "split-plan.json"
    plan_path.write_text(json.dumps(supplied_plan), encoding="utf-8")

    sys.modules[TEST_RECIPE_MODULE].RELEASE = dataclasses.replace(
        sys.modules[TEST_RECIPE_MODULE].RELEASE,
        catalog_factory=lambda: catalog,
        holdout_families=(catalog[0].family,),
    )

    write_calls: list[dict] = []

    def fake_write(release_dir, scenarios, spec, **kwargs):
        write_calls.append(kwargs)

    monkeypatch.setattr(cli.release, "write_release", fake_write)

    with pytest.raises(
        ValueError,
        match=r"target_size 9.*catalog size 10",
    ):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(tmp_path / "release"),
                "--strategies-module",
                strategies_path,
                "--split-plan",
                str(plan_path),
            ]
        )

    assert write_calls == []


def test_build_rejects_supplied_plan_missing_target_size_before_write(
    monkeypatch, tmp_path
):
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    catalog = _split_plan_catalog()
    supplied_plan = make_split_plan(
        catalog,
        holdout_families=[catalog[0].family],
    )
    supplied_plan.pop("target_size", None)
    plan_path = tmp_path / "split-plan.json"
    plan_path.write_text(json.dumps(supplied_plan), encoding="utf-8")

    sys.modules[TEST_RECIPE_MODULE].RELEASE = dataclasses.replace(
        sys.modules[TEST_RECIPE_MODULE].RELEASE,
        catalog_factory=lambda: catalog,
        holdout_families=(catalog[0].family,),
    )

    write_calls: list[dict] = []

    def fake_write(release_dir, scenarios, spec, **kwargs):
        write_calls.append(kwargs)

    monkeypatch.setattr(cli.release, "write_release", fake_write)

    with pytest.raises(ValueError, match="target_size is required"):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(tmp_path / "release"),
                "--strategies-module",
                strategies_path,
                "--split-plan",
                str(plan_path),
            ]
        )

    assert write_calls == []


def test_build_rejects_degraded_split_plan_for_final_release_before_write(
    monkeypatch, tmp_path
):
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    catalog = _split_plan_catalog()
    supplied_plan = make_split_plan(
        catalog,
        holdout_families=[catalog[0].family],
    )
    supplied_plan["target_size"] = len(catalog)
    supplied_plan["quota_policy"] = "degraded"
    plan_path = tmp_path / "split-plan.json"
    plan_path.write_text(json.dumps(supplied_plan), encoding="utf-8")

    sys.modules[TEST_RECIPE_MODULE].RELEASE = dataclasses.replace(
        sys.modules[TEST_RECIPE_MODULE].RELEASE,
        catalog_factory=lambda: catalog,
        holdout_families=(catalog[0].family,),
        release_mode="final",
    )

    write_calls: list[dict] = []

    def fake_write(release_dir, scenarios, spec, **kwargs):
        write_calls.append(kwargs)

    monkeypatch.setattr(cli.release, "write_release", fake_write)

    with pytest.raises(
        ValueError,
        match="final release split plan quota_policy must be 'strict'",
    ):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(tmp_path / "release"),
                "--strategies-module",
                strategies_path,
                "--split-plan",
                str(plan_path),
            ]
        )

    assert write_calls == []


def test_publish_mismatch_fails_against_current_release(monkeypatch, tmp_path):
    events: list[str] = []
    recipe_path = _install_recipe_module(monkeypatch)
    sys.modules[TEST_RECIPE_MODULE].RELEASE = dataclasses.replace(
        sys.modules[TEST_RECIPE_MODULE].RELEASE, release_mode="final"
    )
    release_dir = tmp_path / "release"
    _patch_orchestration(monkeypatch, events)

    def fake_publish(**kwargs):
        record = json.loads(
            (Path(kwargs["release_dir"]) / "release.json").read_text(encoding="utf-8")
        )
        return {
            "status": record["quality"]["release_grade"],
            "quality": record["quality"],
            "release": {
                "refId": record["refId"],
                "version": record["version"],
                "fingerprint": "ffffffffffffffff",
                "assetSha256": record["assetSha256"],
            },
            "registration": {"status": "registered"},
        }

    monkeypatch.setattr(cli, "publish_release", fake_publish)

    with pytest.raises(ValueError, match="fingerprint"):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(release_dir),
                "--publish",
                "--gym-root",
                str(tmp_path / "gym"),
            ]
        )


def test_build_refuses_existing_non_empty_release_dir(monkeypatch, tmp_path):
    recipe_path = _install_recipe_module(monkeypatch)
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / "keep.txt").write_text("keep", encoding="utf-8")
    _patch_orchestration(monkeypatch, [])

    with pytest.raises(ValueError, match="non-empty"):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(release_dir),
            ]
        )


def test_verify_load_requires_gym_root(monkeypatch, tmp_path):
    recipe_path = _install_recipe_module(monkeypatch)
    _patch_orchestration(monkeypatch, [])

    with pytest.raises(ValueError, match="--gym-root"):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(tmp_path / "release"),
                "--verify-load",
                "--gym-python",
                str(tmp_path / "python"),
            ]
        )


def test_validate_release_artifacts_accepts_real_manifest_schema(monkeypatch, tmp_path):
    # Regression (T9): the real package manifest carries only
    # description/fingerprint/profile/ref_id/version -- NO task_count key.
    # Validation must accept that schema; task-count integrity comes from
    # len(tasks) + the split-count sum check, not a manifest field.
    monkeypatch.setattr(cli.gym_contract, "validate_tasks", lambda tasks: None)
    ref_id, version = "faultsrc-cli-test", 7
    split_plan = {"search_train": ["a"], "validation": ["b"], "holdout": ["c"]}
    _ = _write_fake_release(
        str(tmp_path), ref_id=ref_id, version=version, split_plan=split_plan
    )
    manifest = json.loads(
        (tmp_path / "package" / "manifest.json").read_text(encoding="utf-8")
    )
    assert "task_count" not in manifest
    assert {"description", "fingerprint", "profile", "ref_id", "version"} <= set(
        manifest
    )
    artifacts = cli._validate_release_artifacts(
        tmp_path, ref_id=ref_id, version=version
    )
    assert len(artifacts["tasks"]) == TASK_COUNT
    assert artifacts["fingerprint"] == FINGERPRINT


def test_validate_release_artifacts_rejects_split_count_mismatch(monkeypatch, tmp_path):
    # Task-count integrity is still enforced via the quality split-count sum.
    monkeypatch.setattr(cli.gym_contract, "validate_tasks", lambda tasks: None)
    ref_id, version = "faultsrc-cli-test", 7
    split_plan = {"search_train": ["a"], "validation": ["b"], "holdout": ["c"]}
    _ = _write_fake_release(
        str(tmp_path), ref_id=ref_id, version=version, split_plan=split_plan
    )
    quality = json.loads(
        (tmp_path / "quality_report.json").read_text(encoding="utf-8")
    )
    quality["split"]["counts"]["search_train"] = 99
    (tmp_path / "quality_report.json").write_text(
        json.dumps(quality), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="split counts"):
        cli._validate_release_artifacts(tmp_path, ref_id=ref_id, version=version)


_VERIFY_EXPECT = {
    "gym_root": "/gym",
    "ref_id": "faultsrc-cli-test",
    "version": 2,
    "fingerprint": FINGERPRINT,
    "zip_sha256": "0" * 64,
    "task_count": TASK_COUNT,
}


def test_verify_load_surfaces_stderr_on_failure(monkeypatch, tmp_path):
    # T2 Minor 1: a failed Gym-side check must surface its stderr, not just the
    # 87-line command rendering of CalledProcessError.
    def boom(args, **kwargs):
        raise subprocess.CalledProcessError(
            1, args, output="", stderr="Gym-side assertion: fingerprint mismatch\n"
        )

    monkeypatch.setattr(cli.subprocess, "run", boom)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        cli.verify_gym_load(tmp_path / "py", tmp_path / "gym", _VERIFY_EXPECT)


def test_verify_load_parses_last_json_line(monkeypatch, tmp_path):
    # T2 Minor 3: stray stdout before the JSON result must not break parsing.
    def ok(args, **kwargs):
        return subprocess.CompletedProcess(
            args, 0, stdout='stray log line\n{"loaded": true}\n', stderr=""
        )

    monkeypatch.setattr(cli.subprocess, "run", ok)
    result = cli.verify_gym_load(tmp_path / "py", tmp_path / "gym", _VERIFY_EXPECT)
    assert result == {"loaded": True}


def test_verify_load_rejects_non_dict_stdout(monkeypatch, tmp_path):
    def ok(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout="[1, 2, 3]\n", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", ok)
    with pytest.raises(ValueError, match="dict"):
        cli.verify_gym_load(tmp_path / "py", tmp_path / "gym", _VERIFY_EXPECT)


def test_verify_load_rejects_empty_stdout(monkeypatch, tmp_path):
    def ok(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout="  \n", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", ok)
    with pytest.raises(ValueError, match="JSON"):
        cli.verify_gym_load(tmp_path / "py", tmp_path / "gym", _VERIFY_EXPECT)


def test_validate_release_artifacts_requires_release_grade(monkeypatch, tmp_path):
    # T2 Minor 6: a missing grade must raise a clear ValueError, not a KeyError
    # deep in _run_build.
    monkeypatch.setattr(cli.gym_contract, "validate_tasks", lambda tasks: None)
    ref_id, version = "faultsrc-cli-test", 7
    split_plan = {"search_train": ["a"], "validation": ["b"], "holdout": ["c"]}
    _ = _write_fake_release(
        str(tmp_path), ref_id=ref_id, version=version, split_plan=split_plan
    )
    quality = json.loads(
        (tmp_path / "quality_report.json").read_text(encoding="utf-8")
    )
    del quality["release_grade"]
    (tmp_path / "quality_report.json").write_text(
        json.dumps(quality), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="release_grade"):
        cli._validate_release_artifacts(tmp_path, ref_id=ref_id, version=version)


def test_gym_payload_guards_optimize_and_parses_rows():
    # T2 Minor 4: bare asserts are stripped under PYTHONOPTIMIZE -> explicit guard.
    # T2 Minor 5: generated-data rows must be parsed, not just counted.
    source = cli._gym_load_verification_code()
    assert "sys.flags.optimize" in source
    assert "json.loads(line)" in source
    # The payload is a string literal; compile it so an escape mistake (e.g. a
    # raw newline inside split("\n")) fails here, not only at real-Gym runtime.
    compile(source, "<gym-load-payload>", "exec")


def test_gym_payload_type_checks_data_rows():
    # Review Minor 6: a file of 94 JSON numbers must not satisfy the row count.
    source = cli._gym_load_verification_code()
    assert "isinstance(row, dict)" in source


def test_gym_load_verification_forwards_published_oracle_sidecars(tmp_path):
    gym_root = tmp_path / "gym"
    benchmark_name = "synth-faultsrc-sidecars"
    benchmark = gym_root / "overlay" / "benchmarks" / benchmark_name
    assets = benchmark / "assets"
    assets.mkdir(parents=True)
    (benchmark / "data").mkdir()

    ref_id = "faultsrc-sidecars"
    fingerprint = "0123456789abcdef"
    version = 7
    task_count = 2
    zip_bytes = b"fake package zip"
    oracle_bytes = b'{"task_id":"task-1","reference":{"answer":"gold"}}\n'
    oracle_pin_bytes = b'{"tasks_sha256":"pin"}\n'
    package_path = f"benchmarks/{benchmark_name}/assets/package.zip"
    data_path = f"benchmarks/{benchmark_name}/data/tasks.jsonl"
    holdout_data_path = f"benchmarks/{benchmark_name}/data/tasks-holdout.jsonl"

    (gym_root / "overlay" / package_path).parent.mkdir(parents=True, exist_ok=True)
    (gym_root / "overlay" / package_path).write_bytes(zip_bytes)
    data_file = gym_root / "overlay" / data_path
    data_file.write_text(
        json.dumps(
            {
                "task_id": "task-1",
                "env_release": {"ref_id": ref_id, "fingerprint": fingerprint},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    holdout_file = gym_root / "overlay" / holdout_data_path
    holdout_file.write_text(
        json.dumps(
            {
                "task_id": "task-2",
                "env_release": {"ref_id": ref_id, "fingerprint": fingerprint},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (assets / "oracle.jsonl").write_bytes(oracle_bytes)
    (assets / "oracle.pin.json").write_bytes(oracle_pin_bytes)
    record = {
        "release": {
            "refId": ref_id,
            "version": version,
            "fingerprint": fingerprint,
            "assetSha256": hashlib.sha256(zip_bytes).hexdigest(),
        },
        "taskset": {"itemCount": task_count},
        "assets": {
            "packageZip": package_path,
            "generatedData": data_path,
            "generatedHoldoutData": holdout_data_path,
        },
        "sidecars": {
            "oracle.jsonl": {
                "path": f"benchmarks/{benchmark_name}/assets/oracle.jsonl",
                "sha256": hashlib.sha256(oracle_bytes).hexdigest(),
            },
            "oracle.pin.json": {
                "path": f"benchmarks/{benchmark_name}/assets/oracle.pin.json",
                "sha256": hashlib.sha256(oracle_pin_bytes).hexdigest(),
            },
        },
    }
    (benchmark / "publish.json").write_text(json.dumps(record), encoding="utf-8")
    (benchmark / "prepare.py").write_text(
        "from pathlib import Path\n"
        f"path = Path({str(data_file)!r})\n"
        "path.write_bytes(path.read_bytes())\n"
        f"holdout = Path({str(holdout_file)!r})\n"
        "holdout.write_bytes(holdout.read_bytes())\n",
        encoding="utf-8",
    )
    synth_config = (
        gym_root
        / "overlay"
        / "resources_servers"
        / "synth_env"
        / "configs"
        / "synth_env.yaml"
    )
    synth_config.parent.mkdir(parents=True)
    synth_config.write_text(
        "synth_env:\n"
        "  resources_servers:\n"
        "    synth_env:\n"
        "      package_paths:\n"
        f"        - {package_path}\n",
        encoding="utf-8",
    )

    module_root = gym_root / "overlay" / "resources_servers"
    package_module = module_root / "synth_env"
    package_module.mkdir(parents=True, exist_ok=True)
    (module_root / "__init__.py").write_text("", encoding="utf-8")
    (package_module / "__init__.py").write_text("", encoding="utf-8")
    capture_path = tmp_path / "captured-sidecars.json"
    (package_module / "package_loader.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "\n"
        "class EnvReleasePin:\n"
        "    def __init__(self, ref_id, fingerprint):\n"
        "        self.ref_id = ref_id\n"
        "        self.fingerprint = fingerprint\n"
        "\n"
        "def load_package_zip(zip_bytes, *, expect, oracle_bytes, oracle_pin_bytes):\n"
        "    Path(__import__('os').environ['CAPTURE_PATH']).write_text(json.dumps({\n"
        "        'zip_bytes': list(zip_bytes),\n"
        "        'oracle_bytes': list(oracle_bytes),\n"
        "        'oracle_pin_bytes': list(oracle_pin_bytes),\n"
        "    }))\n"
        "    pin = SimpleNamespace(ref_id=expect.ref_id, fingerprint=expect.fingerprint)\n"
        "    return SimpleNamespace(\n"
        "        manifest=pin,\n"
        "        tasks={'task-1': SimpleNamespace(env_release=pin),\n"
        "                 'task-2': SimpleNamespace(env_release=pin)},\n"
        "    )\n",
        encoding="utf-8",
    )

    expect = {
        "gym_root": str(gym_root),
        "ref_id": ref_id,
        "version": version,
        "fingerprint": fingerprint,
        "task_count": task_count,
        "zip_sha256": hashlib.sha256(zip_bytes).hexdigest(),
    }
    completed = subprocess.run(
        [sys.executable, "-c", cli._gym_load_verification_code(), json.dumps(expect)],
        cwd=gym_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "CAPTURE_PATH": str(capture_path)},
    )

    assert completed.returncode == 0, completed.stderr
    captured = json.loads(capture_path.read_text(encoding="utf-8"))
    assert bytes(captured["oracle_bytes"]) == oracle_bytes
    assert bytes(captured["oracle_pin_bytes"]) == oracle_pin_bytes


def test_verify_load_caps_stdout_fallback(monkeypatch, tmp_path):
    # Review Minor 5: the error.stdout fallback must be capped like stderr.
    huge = "x" * 100000

    def boom(args, **kwargs):
        raise subprocess.CalledProcessError(1, args, output=huge, stderr="")

    monkeypatch.setattr(cli.subprocess, "run", boom)
    with pytest.raises(ValueError) as excinfo:
        cli.verify_gym_load(tmp_path / "py", tmp_path / "gym", _VERIFY_EXPECT)
    assert len(str(excinfo.value)) < 5000


def _auto_recipe_module(monkeypatch, *, seed=11):
    module = types.ModuleType(TEST_RECIPE_MODULE)
    module.RELEASE = ReleaseRecipe(
        name="release-cli-auto",
        catalog_factory=lambda: [identifiable_scenario()],
        spec_factory=make_spec,
        holdout_families=("holdout",),
        ref_id="faultsrc-cli-test",
        version=7,
        seed=seed,
        release_mode="candidate",
        source_checkout_roots={"repo-a": DEFAULT_CLONE_ROOT / "a"},
    )
    monkeypatch.setitem(sys.modules, TEST_RECIPE_MODULE, module)
    return f"{TEST_RECIPE_MODULE}:RELEASE"


def _auto_build(tmp_path, release_dir, ledger, recipe_path, strategies_path):
    return cli.main(
        [
            "build",
            "--recipe",
            recipe_path,
            "--release-dir",
            str(release_dir),
            "--strategies-module",
            strategies_path,
            "--clone-root",
            str(tmp_path / "pins"),
            "--auto-version",
            "--release-history",
            str(ledger),
        ]
    )


def _assert_ledger_is_locked(ledger):
    with pytest.raises(LedgerLockTimeoutError):
        with ledger_lock(ledger, timeout_seconds=0.05):
            pass


def test_auto_version_first_build_allocates_one_and_appends_ledger(
    monkeypatch, tmp_path
):
    recipe_path = _auto_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    _patch_orchestration(monkeypatch, [])
    ledger = tmp_path / "release-history.jsonl"

    result = _auto_build(
        tmp_path, tmp_path / "r1", ledger, recipe_path, strategies_path
    )

    assert result["version"] == 1
    assert result["version_role"] == "internal-ledger-epoch"
    assert result["version_reused"] is False
    entries = [
        json.loads(line)
        for line in ledger.read_text(encoding="utf-8").splitlines()
    ]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["version"] == 1
    assert entry["refId"] == "faultsrc-cli-test"
    assert len(entry["contentKey"]) == 64
    assert entry["fingerprint"] == FINGERPRINT
    assert entry["releasedAt"]


def test_auto_version_uses_resolved_expert_and_provenance_for_content_key(
    monkeypatch, tmp_path
):
    recipe_path = _auto_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    events: list[str] = []
    _patch_orchestration(monkeypatch, events)
    ledger = tmp_path / "release-history.jsonl"
    evidence_path = tmp_path / "expert.json"
    evidence_path.write_bytes(b"[]")
    expert_review = {
        "mode": "required",
        "sampleRate": 1.0,
        "requireContentDigest": True,
    }
    captured: dict = {}

    def resolve_expert(recipe, args):
        events.append("expert")
        return expert_review, evidence_path

    def content_key(*args, **kwargs):
        events.append("content_key")
        captured.update(kwargs)
        return "a" * 64

    monkeypatch.setattr(cli, "_resolve_expert_inputs", resolve_expert)
    monkeypatch.setattr(release_ledger, "content_key", content_key)

    result = cli.main(
        [
            "build",
            "--recipe",
            recipe_path,
            "--release-dir",
            str(tmp_path / "r1"),
            "--strategies-module",
            strategies_path,
            "--auto-version",
            "--release-history",
            str(ledger),
            "--provenance",
        ]
    )

    assert result["version"] == 1
    assert events == ["split", "expert", "content_key", "write", "validate"]
    assert captured["expert_review"] == expert_review
    assert captured["expert_evidence_digest"] == hashlib.sha256(b"[]").hexdigest()
    assert captured["pass_score"] == 0.7
    assert captured["build_inputs"] == {
        "release_mode": "candidate",
        "holdout_families": ["holdout"],
        "root_coverage_policy": {
            "critical_root_causes": [],
            "confusion_pairs": [],
        },
    }
    assert captured["provenance"]["recipe"] == {
        "name": "release-cli-auto",
        "seed": 11,
    }
    assert captured["provenance"]["expert_evidence_digest"] == hashlib.sha256(
        b"[]"
    ).hexdigest()
    assert captured["provenance"]["pass_score"] == 0.7
    assert captured["provenance"]["build_inputs"] == captured["build_inputs"]


def test_auto_version_rebuild_same_content_reuses_one_immutable_epoch(
    monkeypatch,
    tmp_path,
):
    recipe_path = _auto_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    _patch_orchestration(monkeypatch, [])
    ledger = tmp_path / "release-history.jsonl"

    first = _auto_build(
        tmp_path, tmp_path / "r1", ledger, recipe_path, strategies_path
    )
    second = _auto_build(
        tmp_path, tmp_path / "r2", ledger, recipe_path, strategies_path
    )

    assert first["version"] == second["version"] == 1
    assert second["version_reused"] is True
    entries = [
        json.loads(line)
        for line in ledger.read_text(encoding="utf-8").splitlines()
    ]
    assert len(entries) == 1
    assert entries[0]["version"] == 1


def test_auto_version_builds_without_holding_the_ledger_lock(
    monkeypatch, tmp_path
):
    recipe_path = _auto_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    _patch_orchestration(monkeypatch, [])
    ledger = tmp_path / "release-history.jsonl"
    build_steps: list[str] = []

    def fake_write(release_dir, scenarios, spec, **kwargs):
        with ledger_lock(ledger, timeout_seconds=0.2):
            pass
        build_steps.append("write")
        return _write_fake_release(
            release_dir,
            ref_id=kwargs["ref_id"],
            version=kwargs["version"],
            split_plan=kwargs["split_plan"],
        )

    original_validate = cli._validate_release_artifacts

    def checked_validate(*args, **kwargs):
        with ledger_lock(ledger, timeout_seconds=0.2):
            pass
        build_steps.append("validate")
        return original_validate(*args, **kwargs)

    monkeypatch.setattr(cli.release, "write_release", fake_write)
    monkeypatch.setattr(cli, "_validate_release_artifacts", checked_validate)

    result = _auto_build(
        tmp_path, tmp_path / "r1", ledger, recipe_path, strategies_path
    )

    assert result["version"] == 1
    assert result["ledger_epoch"] == 1
    assert build_steps == ["write", "validate"]
    assert [entry["version"] for entry in release_ledger.load_release_history(ledger)] == [
        1
    ]


def test_auto_version_write_failure_aborts_reservation(
    monkeypatch, tmp_path
):
    recipe_path = _auto_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    _patch_orchestration(monkeypatch, [])
    ledger = tmp_path / "release-history.jsonl"

    def failing_write(release_dir, scenarios, spec, **kwargs):
        with ledger_lock(ledger, timeout_seconds=0.2):
            pass
        raise RuntimeError("release write failed")

    monkeypatch.setattr(cli.release, "write_release", failing_write)

    with pytest.raises(RuntimeError, match="release write failed"):
        _ = _auto_build(
            tmp_path, tmp_path / "r1", ledger, recipe_path, strategies_path
        )

    with ledger_lock(ledger, timeout_seconds=0.2):
        pass
    assert not ledger.exists()
    assert release_ledger.load_release_history(ledger) == []
    assert release_ledger.load_pending_release_reservations(ledger) == []


def test_auto_version_validation_failure_aborts_reservation(
    monkeypatch, tmp_path
):
    recipe_path = _auto_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    _patch_orchestration(monkeypatch, [])
    ledger = tmp_path / "release-history.jsonl"

    def failing_validate(*args, **kwargs):
        raise RuntimeError("release validation failed")

    monkeypatch.setattr(cli, "_validate_release_artifacts", failing_validate)

    with pytest.raises(RuntimeError, match="release validation failed"):
        _ = _auto_build(
            tmp_path, tmp_path / "r1", ledger, recipe_path, strategies_path
        )

    assert release_ledger.load_release_history(ledger) == []
    assert release_ledger.load_pending_release_reservations(ledger) == []


def test_recover_release_lists_pending_without_exposing_ledger_epoch(
    tmp_path,
):
    ledger = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        ledger,
        ref_id="faultsrc-cli-test",
        content_key="content-key",
    )

    result = cli.main(
        ["recover-release", "--release-history", str(ledger)]
    )

    assert result["pending"] == [
        {
            "reservation_id": reservation.reservation_id,
            "ref_id": "faultsrc-cli-test",
            "content_key": "content-key",
            "created_at": reservation.createdAt,
            "state": "reserved",
        }
    ]
    assert "version" not in result["pending"][0]
    assert "ledger_epoch" not in result["pending"][0]


def test_recover_release_resume_rolls_forward_idempotently(
    tmp_path, monkeypatch
):
    ledger = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        ledger,
        ref_id="faultsrc-cli-test",
        content_key="content-key",
    )
    entry = {
        "version": reservation.version,
        "refId": "faultsrc-cli-test",
        "contentKey": "content-key",
        "fingerprint": FINGERPRINT,
        "releasedAt": "2026-12-14T00:00:00+00:00",
    }
    with monkeypatch.context() as patcher:
        def fail_append(*args, **kwargs):
            raise OSError("simulated crash before ledger append")

        patcher.setattr(
            release_ledger,
            "append_jsonl_batch_unlocked",
            fail_append,
        )
        with pytest.raises(OSError, match="simulated crash"):
            reservation.finalize([entry])

    resumed = cli.main(
        [
            "recover-release",
            "--release-history",
            str(ledger),
            "--resume",
            reservation.reservation_id,
        ]
    )
    repeated = cli.main(
        [
            "recover-release",
            "--release-history",
            str(ledger),
            "--resume",
            reservation.reservation_id,
        ]
    )

    assert resumed["state"] == repeated["state"] == "committed"
    assert release_ledger.load_release_history(ledger) == [entry]
    assert release_ledger.load_pending_release_reservations(ledger) == []


def test_recover_release_resume_requires_completion_intent(tmp_path):
    ledger = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        ledger,
        ref_id="faultsrc-cli-test",
        content_key="content-key",
    )

    with pytest.raises(RuntimeError, match="completion intent|rebuild|abort"):
        cli.main(
            [
                "recover-release",
                "--release-history",
                str(ledger),
                "--resume",
                reservation.reservation_id,
            ]
        )

    assert release_ledger.load_pending_release_reservations(ledger) == [
        reservation
    ]
    assert release_ledger.load_release_history(ledger) == []


def test_recover_release_resume_rejects_wrong_ledger_epoch(
    tmp_path, monkeypatch
):
    ledger = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        ledger,
        ref_id="faultsrc-cli-test",
        content_key="content-key",
    )
    entry = {
        "version": reservation.version,
        "refId": "faultsrc-cli-test",
        "contentKey": "content-key",
        "fingerprint": FINGERPRINT,
        "releasedAt": "2026-12-14T00:00:00+00:00",
    }
    with monkeypatch.context() as patcher:
        def fail_append(*args, **kwargs):
            raise OSError("simulated crash before ledger append")

        patcher.setattr(
            release_ledger,
            "append_jsonl_batch_unlocked",
            fail_append,
        )
        with pytest.raises(OSError, match="simulated crash"):
            reservation.finalize([entry])

    with pytest.raises(ValueError, match="epoch mismatch"):
        cli.main(
            [
                "recover-release",
                "--release-history",
                str(ledger),
                "--resume",
                reservation.reservation_id,
                "--ledger-epoch",
                str(reservation.version + 1),
            ]
        )

    pending = release_ledger.load_pending_release_reservations(ledger)
    assert [(item.reservation_id, item.state) for item in pending] == [
        (reservation.reservation_id, "finalized")
    ]
    assert release_ledger.load_release_history(ledger) == []

    result = cli.main(
        [
            "recover-release",
            "--release-history",
            str(ledger),
            "--resume",
            reservation.reservation_id,
            "--ledger-epoch",
            str(reservation.version),
        ]
    )

    assert result == {
        "ref_id": "faultsrc-cli-test",
        "state": "committed",
        "reservation_id": reservation.reservation_id,
    }
    assert release_ledger.load_release_history(ledger) == [entry]


def test_recover_release_abort_is_idempotent_and_unknown_id_fails_closed(
    tmp_path,
):
    ledger = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        ledger,
        ref_id="faultsrc-cli-test",
        content_key="content-key",
    )

    aborted = cli.main(
        [
            "recover-release",
            "--release-history",
            str(ledger),
            "--abort",
            reservation.reservation_id,
        ]
    )
    repeated = cli.main(
        [
            "recover-release",
            "--release-history",
            str(ledger),
            "--abort",
            reservation.reservation_id,
        ]
    )

    assert aborted["state"] == repeated["state"] == "aborted"
    assert release_ledger.load_pending_release_reservations(ledger) == []
    assert release_ledger.load_release_history(ledger) == []

    survivor = release_ledger.reserve_release_version(
        ledger,
        ref_id="faultsrc-cli-test",
        content_key="survivor",
    )
    for action in ("--resume", "--abort"):
        with pytest.raises(ValueError, match="not found"):
            cli.main(
                [
                    "recover-release",
                    "--release-history",
                    str(ledger),
                    action,
                "unknown-id",
                ]
            )
        assert release_ledger.load_pending_release_reservations(ledger) == [
            survivor
        ]
        assert release_ledger.load_release_history(ledger) == []


def test_recover_release_abort_rejects_wrong_ledger_epoch(tmp_path):
    ledger = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        ledger,
        ref_id="faultsrc-cli-test",
        content_key="content-key",
    )

    with pytest.raises(ValueError, match="epoch mismatch"):
        cli.main(
            [
                "recover-release",
                "--release-history",
                str(ledger),
                "--abort",
                reservation.reservation_id,
                "--ledger-epoch",
                str(reservation.version + 1),
            ]
        )

    assert release_ledger.load_pending_release_reservations(ledger) == [
        reservation
    ]
    assert release_ledger.load_release_history(ledger) == []

    result = cli.main(
        [
            "recover-release",
            "--release-history",
            str(ledger),
            "--abort",
            reservation.reservation_id,
            "--ledger-epoch",
            str(reservation.version),
        ]
    )

    assert result == {
        "ref_id": "faultsrc-cli-test",
        "state": "aborted",
        "reservation_id": reservation.reservation_id,
    }
    assert release_ledger.load_pending_release_reservations(ledger) == []
    assert release_ledger.load_release_history(ledger) == []


def test_auto_version_content_change_increments(monkeypatch, tmp_path):
    recipe_path = _auto_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    _patch_orchestration(monkeypatch, [])
    ledger = tmp_path / "release-history.jsonl"

    _ = _auto_build(tmp_path, tmp_path / "r1", ledger, recipe_path, strategies_path)
    _ = _auto_recipe_module(monkeypatch, seed=12)
    second = _auto_build(
        tmp_path, tmp_path / "r2", ledger, recipe_path, strategies_path
    )

    assert second["version"] == 2
    assert second["version_reused"] is False


def test_auto_version_conflicts_with_explicit_version(monkeypatch, tmp_path):
    recipe_path = _auto_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    _patch_orchestration(monkeypatch, [])
    with pytest.raises(ValueError, match="mutually exclusive"):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(tmp_path / "r1"),
                "--strategies-module",
                strategies_path,
                "--auto-version",
                "--version",
                "9",
            ]
        )


def test_build_parser_marks_version_as_internal_audit_only(capsys):
    with pytest.raises(SystemExit) as exited:
        cli.main(["build", "--help"])

    help_text = capsys.readouterr().out

    assert exited.value.code == 0
    assert "internal audit epoch" in help_text
    assert "never selects a package" in help_text
    assert "--ledger-epoch" in help_text
    assert "--version" in help_text


def test_build_refuses_publish_for_candidate_recipe(monkeypatch, tmp_path):
    recipe_path = _install_recipe_module(monkeypatch)
    events: list[str] = []
    _patch_orchestration(monkeypatch, events)

    with pytest.raises(ValueError, match="--publish requires a final release"):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(tmp_path / "release"),
                "--publish",
                "--gym-root",
                str(tmp_path / "gym"),
            ]
        )

    assert events == []


def test_build_forwards_publish_flag_to_release_writer(monkeypatch, tmp_path):
    recipe_path = _auto_recipe_module(monkeypatch)
    sys.modules[TEST_RECIPE_MODULE].RELEASE = dataclasses.replace(
        sys.modules[TEST_RECIPE_MODULE].RELEASE, release_mode="final"
    )
    strategies_path = _install_strategies_module(monkeypatch)
    events: list[str] = []
    _patch_orchestration(monkeypatch, events)
    captured: dict = {}

    def fake_write(release_dir, scenarios, spec, **kwargs):
        events.append("write")
        captured.update(kwargs)
        return _write_fake_release(
            release_dir,
            ref_id=kwargs["ref_id"],
            version=kwargs["version"],
            split_plan=kwargs["split_plan"],
        )

    def fake_publish(**kwargs):
        record = json.loads(
            (Path(kwargs["release_dir"]) / "release.json").read_text(
                encoding="utf-8"
            )
        )
        return {
            "status": record["quality"]["release_grade"],
            "runnable": True,
            "item_count": TASK_COUNT,
            "quality": record["quality"],
            "release": {
                "refId": record["refId"],
                "version": record["version"],
                "fingerprint": record["fingerprint"],
                "assetSha256": record["assetSha256"],
            },
            "registration": {"status": "registered"},
        }

    monkeypatch.setattr(cli.release, "write_release", fake_write)
    monkeypatch.setattr(cli, "publish_release", fake_publish)

    cli.main(
        [
            "build",
            "--recipe",
            recipe_path,
            "--release-dir",
            str(tmp_path / "release"),
            "--strategies-module",
            strategies_path,
            "--auto-version",
            "--release-history",
            str(tmp_path / "release-history.jsonl"),
            "--publish",
            "--gym-root",
            str(tmp_path / "gym"),
        ]
    )

    assert captured["publish"] is True


def test_publish_failure_keeps_the_finalized_ledger_entry(monkeypatch, tmp_path):
    recipe_path = _auto_recipe_module(monkeypatch)
    sys.modules[TEST_RECIPE_MODULE].RELEASE = dataclasses.replace(
        sys.modules[TEST_RECIPE_MODULE].RELEASE, release_mode="final"
    )
    strategies_path = _install_strategies_module(monkeypatch)
    _patch_orchestration(monkeypatch, [])
    ledger = tmp_path / "release-history.jsonl"
    release_dir = tmp_path / "r1"

    def failing_publish(**kwargs):
        raise RuntimeError("gym overlay unavailable")

    monkeypatch.setattr(cli, "publish_release", failing_publish)

    with pytest.raises(RuntimeError, match="publishing to Gym failed"):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(release_dir),
                "--strategies-module",
                strategies_path,
                "--clone-root",
                str(tmp_path / "pins"),
                "--auto-version",
                "--release-history",
                str(ledger),
                "--publish",
                "--gym-root",
                str(tmp_path / "gym"),
            ]
        )

    # The release exists on disk, so the ledger entry must survive the
    # Gym-side failure instead of being aborted.
    history = release_ledger.load_release_history(ledger)
    assert [entry["version"] for entry in history] == [1]
    assert release_ledger.load_pending_release_reservations(ledger) == []
    assert (release_dir / "release.json").exists()


def test_build_recovers_interrupted_transaction_before_refusing_non_empty_dir(
    monkeypatch, tmp_path
):
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    events: list[str] = []
    _patch_orchestration(monkeypatch, events)
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / "keep.txt").write_text("keep", encoding="utf-8")

    calls: list[Path] = []

    def fake_recover(target):
        calls.append(Path(target))
        return {"action": "rolled_back", "recovered": True}

    monkeypatch.setattr(cli.release, "recover_release_directory", fake_recover)

    with pytest.raises(ValueError, match="non-empty"):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(release_dir),
                "--strategies-module",
                strategies_path,
            ]
        )

    assert calls == [release_dir]
    assert (release_dir / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert "write" not in events


def test_build_rejects_empty_supplied_split_plan_before_recovery(
    monkeypatch, tmp_path
):
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / "marker.txt").write_text("keep", encoding="utf-8")
    restore_calls: list[Path] = []

    def unexpected_recover(target):
        restore_calls.append(Path(target))
        raise AssertionError("recovery must wait for split-plan validation")

    monkeypatch.setattr(cli.release, "recover_release_directory", unexpected_recover)

    with pytest.raises(ValueError, match="--split-plan"):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(release_dir),
                "--strategies-module",
                strategies_path,
                "--split-plan",
                "",
            ]
        )

    assert restore_calls == []
    assert (release_dir / "marker.txt").read_text(encoding="utf-8") == "keep"


def test_build_rejects_malformed_split_plan_before_recovery(
    monkeypatch, tmp_path
):
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / "marker.txt").write_text("keep", encoding="utf-8")
    plan_path = tmp_path / "split-plan.json"
    plan_path.write_text("{}", encoding="utf-8")
    restore_calls: list[Path] = []

    def unexpected_recover(target):
        restore_calls.append(Path(target))
        raise AssertionError("recovery must wait for split-plan validation")

    monkeypatch.setattr(cli.release, "recover_release_directory", unexpected_recover)

    with pytest.raises(ValueError):
        cli.main(
            [
                "build",
                "--recipe",
                recipe_path,
                "--release-dir",
                str(release_dir),
                "--strategies-module",
                strategies_path,
                "--split-plan",
                str(plan_path),
            ]
        )

    assert restore_calls == []
    assert (release_dir / "marker.txt").read_text(encoding="utf-8") == "keep"


def test_build_proceeds_when_recovery_empties_the_release_dir(monkeypatch, tmp_path):
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    events: list[str] = []
    _patch_orchestration(monkeypatch, events)
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / "leftover.txt").write_text("stale", encoding="utf-8")

    def fake_recover(target):
        (Path(target) / "leftover.txt").unlink()
        return {"action": "rolled_back", "recovered": True}

    monkeypatch.setattr(cli.release, "recover_release_directory", fake_recover)

    summary = cli.main(
        [
            "build",
            "--recipe",
            recipe_path,
            "--release-dir",
            str(release_dir),
            "--strategies-module",
            strategies_path,
        ]
    )

    assert summary["recovery"] == {"action": "rolled_back", "recovered": True}
    assert "write" in events


def test_recover_release_recovers_filesystem_transaction(monkeypatch, tmp_path):
    calls: list[Path] = []

    def fake_recover(target):
        calls.append(Path(target))
        return {"action": "rolled_forward", "recovered": True}

    monkeypatch.setattr(cli.release, "recover_release_directory", fake_recover)

    result = cli.main(
        ["recover-release", "--release-dir", str(tmp_path / "release")]
    )

    assert calls == [tmp_path / "release"]
    assert result == {"action": "rolled_forward", "recovered": True}


def test_recover_release_requires_history_or_release_dir():
    with pytest.raises(ValueError, match="--release-history is required"):
        cli.main(["recover-release"])


def test_recover_release_rejects_release_dir_with_ledger_action(tmp_path):
    with pytest.raises(ValueError, match="cannot be combined"):
        cli.main(
            [
                "recover-release",
                "--release-dir",
                str(tmp_path / "release"),
                "--abort",
                "reservation-id",
            ]
        )
