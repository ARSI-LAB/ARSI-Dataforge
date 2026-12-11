from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import cli
from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.recipe import (
    BUILTIN_RECIPES,
    ReleaseRecipe,
    load_recipe,
)


TEST_RECIPE_MODULE = "release_cli_test_recipe"
TEST_STRATEGIES_MODULE = "release_cli_test_strategies"
FINGERPRINT = "0123456789abcdef"
TASK_COUNT = 3


def _test_recipe() -> ReleaseRecipe:
    return ReleaseRecipe(
        name="release-cli-test",
        catalog_factory=lambda: ["scenario"],
        spec_factory=lambda: object(),
        holdout_families=("holdout",),
        ref_id="faultsrc-cli-test",
        version=7,
        seed=11,
        release_mode="candidate",
        source_checkout_roots={
            "repo-a": Path("/tmp/ascend-pins/a"),
            "repo-b": Path("/opt/custom-b"),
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
    (root / "gym-env-package-v1.zip").write_bytes(zip_bytes)
    release = {
        "refId": ref_id,
        "version": version,
        "fingerprint": FINGERPRINT,
        "assetSha256": zip_sha,
        "manifest": manifest,
    }
    (root / "release.json").write_text(
        json.dumps(release, indent=2), encoding="utf-8"
    )
    split_counts = {
        key: len(split_plan[key])
        for key in ("search_train", "validation", "holdout")
    }
    quality = {
        "release_grade": "test-grade",
        "quality_levels": {"G1": "passed", "G2": "conditional"},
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
    def fake_split(scenarios, *, holdout_families):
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

    assert set(BUILTIN_RECIPES) == {"full"}
    assert recipe is BUILTIN_RECIPES["full"]
    assert recipe.name == "full"
    catalog = recipe.catalog_factory()
    spec = recipe.spec_factory()

    assert len(catalog) == 94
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
            "catalog_factory": lambda: (events.append("catalog"), ["scenario"])[1],
            "spec_factory": lambda: (events.append("spec"), object())[1],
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
            "status": "published",
            "runnable": True,
            "item_count": TASK_COUNT,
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
    assert summary["publish"]["status"] == "published"
    assert summary["load"]["loaded"] is True


def test_build_passes_recipe_inputs_to_write_release(monkeypatch, tmp_path):
    events: list[str] = []
    recipe_path = _install_recipe_module(monkeypatch)
    strategies_path = _install_strategies_module(monkeypatch)
    release_dir = tmp_path / "release"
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
    assert write_kwargs["expert_review"] == {"mode": "required", "sampleRate": 0.25}
    assert write_kwargs["expert_evidence_path"] == str(tmp_path / "expert.json")
    assert write_kwargs["private_audit_dir"] == str(release_dir / "private-audit")
    assert write_kwargs["catalog_validator"] is None
    assert write_kwargs["source_checkout_roots"] == {
        "repo-a": tmp_path / "pins" / "a",
        "repo-b": Path("/opt/custom-b"),
        "repo-c": tmp_path / "repo-c",
    }


def test_publish_mismatch_fails_against_current_release(monkeypatch, tmp_path):
    events: list[str] = []
    recipe_path = _install_recipe_module(monkeypatch)
    release_dir = tmp_path / "release"
    _patch_orchestration(monkeypatch, events)

    def fake_publish(**kwargs):
        record = json.loads(
            (Path(kwargs["release_dir"]) / "release.json").read_text(encoding="utf-8")
        )
        return {
            "status": "published",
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
    _write_fake_release(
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
    _write_fake_release(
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
    _write_fake_release(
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


def test_verify_load_caps_stdout_fallback(monkeypatch, tmp_path):
    # Review Minor 5: the error.stdout fallback must be capped like stderr.
    huge = "x" * 100000

    def boom(args, **kwargs):
        raise subprocess.CalledProcessError(1, args, output=huge, stderr="")

    monkeypatch.setattr(cli.subprocess, "run", boom)
    with pytest.raises(ValueError) as excinfo:
        cli.verify_gym_load(tmp_path / "py", tmp_path / "gym", _VERIFY_EXPECT)
    assert len(str(excinfo.value)) < 5000
