"""One-command build, publish, and Gym-side verification for faultsrc releases."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
from typing import Any, Sequence

from data_designer.pipelines.envsynth import gym_contract
from data_designer.pipelines.envsynth.package import ZIP_NAME
from data_designer.integrations.gym.env_publish import publish_release
from data_designer.pipelines.faultsrc import release
from data_designer.pipelines.faultsrc.recipe import (
    DEFAULT_CLONE_ROOT,
    ReleaseRecipe,
    load_recipe,
)
from data_designer.pipelines.faultsrc.split import build_split_plan


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m data_designer.pipelines.faultsrc.cli"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="build and optionally publish a release")
    build.add_argument("--recipe", default="full")
    build.add_argument("--release-dir", required=True)
    build.add_argument("--ref-id")
    build.add_argument("--version", type=int)
    build.add_argument("--clone-root")
    build.add_argument("--source-roots")
    build.add_argument("--strategies-module")
    build.add_argument("--expert-evidence")
    build.add_argument("--expert-mode", choices=("required", "waived"))
    build.add_argument("--expert-sample-rate", type=float)
    build.add_argument("--publish", action="store_true")
    build.add_argument("--gym-root")
    build.add_argument("--verify-load", action="store_true")
    build.add_argument("--gym-python")
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = _build_parser().parse_args(argv)
    if args.command != "build":
        raise ValueError(f"unsupported command: {args.command!r}")
    return _run_build(args)


def _ensure_available_release_dir(release_dir: Path) -> None:
    if release_dir.exists():
        if not release_dir.is_dir():
            raise ValueError(f"release_dir exists and is not a directory: {release_dir}")
        if any(release_dir.iterdir()):
            raise ValueError(f"release_dir is non-empty: {release_dir}")


def _import_object(ref: str) -> Any:
    parts = ref.split(":")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(f"module ref must be 'module:attr', got {ref!r}")
    module_name, attribute = parts
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ValueError(f"cannot import module {module_name!r}: {error}") from error
    try:
        return getattr(module, attribute)
    except AttributeError as error:
        raise ValueError(
            f"module {module_name!r} has no attribute {attribute!r}"
        ) from error


def _load_strategies(ref: str | None) -> Mapping[str, str] | None:
    if ref is None:
        return None
    strategies = _import_object(ref)
    if not isinstance(strategies, Mapping):
        raise ValueError(f"strategies module {ref!r} must return a mapping")
    result: dict[str, str] = {}
    for family, strategy in strategies.items():
        if not isinstance(family, str) or not family.strip():
            raise ValueError("strategies keys must be non-empty strings")
        if not isinstance(strategy, str) or not strategy.strip():
            raise ValueError(f"strategies[{family!r}] must be a non-empty string")
        result[family] = strategy
    return result


def _load_source_roots(value: str | None) -> dict[str, Path]:
    if value is None:
        return {}
    text = value.strip()
    try:
        payload = json.loads(text) if text.startswith("{") else json.loads(
            Path(value).expanduser().read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"--source-roots must be inline JSON or a JSON file: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("--source-roots JSON must be an object")
    roots: dict[str, Path] = {}
    for repo, path in payload.items():
        if not isinstance(repo, str) or not repo.strip():
            raise ValueError("--source-roots keys must be non-empty strings")
        if not isinstance(path, (str, Path)):
            raise ValueError(f"--source-roots[{repo!r}] must be a string path")
        roots[repo] = Path(path).expanduser()
    return roots


def _replace_default_clone_root(
    roots: Mapping[str, str | Path], clone_root: Path
) -> dict[str, str | Path]:
    result: dict[str, str | Path] = {}
    for repo, value in roots.items():
        path = Path(value).expanduser()
        try:
            relative = path.relative_to(DEFAULT_CLONE_ROOT)
        except ValueError:
            result[repo] = path
        else:
            result[repo] = clone_root / relative
    return result


def _resolve_source_roots(
    recipe: ReleaseRecipe, args: argparse.Namespace
) -> dict[str, str | Path]:
    roots: dict[str, str | Path] = dict(recipe.source_checkout_roots)
    if args.clone_root is not None:
        roots = _replace_default_clone_root(
            roots, Path(args.clone_root).expanduser()
        )
    roots.update(_load_source_roots(args.source_roots))
    return roots


def _resolve_expert_inputs(
    recipe: ReleaseRecipe, args: argparse.Namespace
) -> tuple[Mapping[str, Any], str | Path | None]:
    expert_review: dict[str, Any] = dict(recipe.expert_review or {})
    mode = args.expert_mode or expert_review.get("mode") or "waived"
    if mode not in {"required", "waived"}:
        raise ValueError(f"expert mode must be 'required' or 'waived', got {mode!r}")
    sample_rate = args.expert_sample_rate
    if sample_rate is None:
        sample_rate = expert_review.get("sampleRate", 1.0)
    if (
        not isinstance(sample_rate, (int, float))
        or isinstance(sample_rate, bool)
        or not 0 <= float(sample_rate) <= 1
    ):
        raise ValueError("expert sample rate must be between zero and one")
    expert_review["mode"] = mode
    expert_review["sampleRate"] = float(sample_rate)

    evidence = args.expert_evidence or recipe.expert_evidence_path
    if evidence is not None:
        evidence = Path(evidence).expanduser()
    if mode == "required" and evidence is None:
        raise ValueError("--expert-evidence is required when expert mode is required")
    return expert_review, evidence


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read JSON artifact {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"JSON artifact must be an object: {path}")
    return payload


def _read_tasks(path: Path) -> list[dict[str, Any]]:
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read tasks artifact {path}: {error}") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"tasks artifact contains a non-object row: {path}")
    return rows


def _validate_release_artifacts(
    release_dir: Path,
    *,
    ref_id: str,
    version: int,
) -> dict[str, Any]:
    package_dir = release_dir / "package"
    tasks = _read_tasks(package_dir / "tasks.jsonl")
    gym_contract.validate_tasks(tasks)

    manifest = _read_json(package_dir / "manifest.json")
    release_record = _read_json(release_dir / "release.json")
    release_manifest = release_record.get("manifest")
    if not isinstance(release_manifest, dict) or release_manifest != manifest:
        raise ValueError("release.json manifest does not match package manifest")

    if manifest.get("ref_id") != ref_id:
        raise ValueError(
            f"manifest ref_id mismatch: expected {ref_id!r}, got {manifest.get('ref_id')!r}"
        )
    if manifest.get("version") != version:
        raise ValueError(
            f"manifest version mismatch: expected {version}, got {manifest.get('version')!r}"
        )
    if release_record.get("refId") != ref_id:
        raise ValueError(
            f"release refId mismatch: expected {ref_id!r}, got {release_record.get('refId')!r}"
        )
    if release_record.get("version") != version:
        raise ValueError(
            f"release version mismatch: expected {version}, got {release_record.get('version')!r}"
        )
    fingerprint = manifest.get("fingerprint")
    asset_sha256 = release_record.get("assetSha256")
    if release_record.get("fingerprint") != fingerprint:
        raise ValueError("release fingerprint does not match package manifest")

    for task in tasks:
        pin = task.get("env_release")
        if not isinstance(pin, dict):
            raise ValueError("task is missing env_release")
        if pin.get("ref_id") != ref_id or pin.get("version") != version:
            raise ValueError(f"task env_release identity mismatch: {task.get('task_id')!r}")
        if pin.get("fingerprint") != fingerprint:
            raise ValueError(f"task env_release fingerprint mismatch: {task.get('task_id')!r}")

    zip_path = release_dir / ZIP_NAME
    try:
        zip_bytes = zip_path.read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read release zip {zip_path}: {error}") from error
    actual_sha256 = hashlib.sha256(zip_bytes).hexdigest()
    if actual_sha256 != asset_sha256:
        raise ValueError(
            "release zip SHA-256 does not match assetSha256: "
            f"expected {asset_sha256!r}, got {actual_sha256!r}"
        )

    quality = _read_json(release_dir / "quality_report.json")
    split = quality.get("split")
    if not isinstance(split, dict) or not isinstance(split.get("counts"), dict):
        raise ValueError("quality report is missing split counts")
    if sum(split["counts"].values()) != len(tasks):
        raise ValueError("quality report split counts do not equal task count")
    if not isinstance(quality.get("quality_levels"), dict):
        raise ValueError("quality report is missing quality_levels")
    if "release_grade" not in quality:
        raise ValueError("quality report is missing release_grade")

    return {
        "tasks": tasks,
        "fingerprint": fingerprint,
        "asset_sha256": asset_sha256,
        "zip_bytes": len(zip_bytes),
        "quality": quality,
    }


def _validate_publish_result(
    result: Mapping[str, Any],
    *,
    ref_id: str,
    version: int,
    fingerprint: str,
    asset_sha256: str,
    task_count: int,
) -> None:
    published = result.get("release")
    if not isinstance(published, dict):
        raise ValueError("publish result is missing release identity")
    mismatches = {
        "refId": (published.get("refId"), ref_id),
        "version": (published.get("version"), version),
        "fingerprint": (published.get("fingerprint"), fingerprint),
        "assetSha256": (published.get("assetSha256"), asset_sha256),
    }
    for field, (actual, expected) in mismatches.items():
        if actual != expected:
            raise ValueError(
                f"publish result {field} mismatch: expected {expected!r}, got {actual!r}"
            )
    if result.get("status") != "published":
        raise ValueError(f"publish status is not published: {result.get('status')!r}")
    if result.get("item_count") != task_count:
        raise ValueError(
            f"publish item_count mismatch: expected {task_count}, got {result.get('item_count')!r}"
        )
    registration = result.get("registration")
    if not isinstance(registration, dict) or registration.get("status") != "registered":
        raise ValueError("publish registration status is not registered")


def _gym_load_verification_code() -> str:
    return """
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

if sys.flags.optimize:
    raise SystemExit("Gym load verification requires asserts; unset PYTHONOPTIMIZE")

expect = json.loads(sys.argv[1])
gym_root = Path(expect["gym_root"])
ref_id = expect["ref_id"]
version = int(expect["version"])
fingerprint = expect["fingerprint"]
task_count = int(expect["task_count"])
zip_sha256 = expect["zip_sha256"]

sys.path.insert(0, str(gym_root / "overlay"))
from resources_servers.synth_env.package_loader import (
    EnvReleasePin,
    load_package_zip,
)

safe_name = re.sub("[^a-zA-Z0-9_-]+", "-", ref_id).strip("-").lower()
benchmark_name = safe_name if safe_name.startswith("synth-") else "synth-" + safe_name
benchmark = gym_root / "overlay" / "benchmarks" / benchmark_name
record = json.loads((benchmark / "publish.json").read_text(encoding="utf-8"))
published = record["release"]
assert published["refId"] == ref_id, published
assert int(published["version"]) == version, published
assert published["fingerprint"] == fingerprint, published
assert published["assetSha256"] == zip_sha256, published
assert int(record["taskset"]["itemCount"]) == task_count, record["taskset"]

zip_path = gym_root / "overlay" / record["assets"]["packageZip"]
zip_bytes = zip_path.read_bytes()
assert hashlib.sha256(zip_bytes).hexdigest() == zip_sha256, zip_path
loaded = load_package_zip(
    zip_bytes,
    expect=EnvReleasePin(
        ref_id=ref_id,
        version=str(version),
        fingerprint=fingerprint,
    ),
)
assert len(loaded.tasks) == task_count, len(loaded.tasks)
for task_id, row in loaded.tasks.items():
    pin = row.env_release
    assert pin.ref_id == ref_id, task_id
    assert str(pin.version) == str(version), task_id
    assert pin.fingerprint == fingerprint, task_id

data_path = gym_root / "overlay" / record["assets"]["generatedData"]
before = data_path.read_bytes()
rows = [json.loads(line) for line in before.decode("utf-8").split("\\n") if line.strip()]
assert all(isinstance(row, dict) for row in rows), "generated-data rows must be objects"
assert len(rows) == task_count, len(rows)
subprocess.run(
    [sys.executable, str(benchmark / "prepare.py")],
    check=True,
    capture_output=True,
    text=True,
)
assert data_path.read_bytes() == before, "prepare.py is not byte-idempotent"

import yaml
config_path = (
    gym_root
    / "overlay"
    / "resources_servers"
    / "synth_env"
    / "configs"
    / "synth_env.yaml"
)
config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
paths = config["synth_env"]["resources_servers"]["synth_env"]["package_paths"]
registered_path = record["assets"]["packageZip"]
assert registered_path in paths, paths

print(json.dumps({
    "loaded": True,
    "ref_id": loaded.manifest.ref_id,
    "version": loaded.manifest.version,
    "fingerprint": loaded.manifest.fingerprint,
    "tasks": len(loaded.tasks),
    "benchmark_rows": len(rows),
    "prepare_idempotent": True,
    "registered_path": registered_path,
}, sort_keys=True))
"""


def verify_gym_load(
    gym_python: str | Path,
    gym_root: str | Path,
    expectations: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the Gym-side checks with the Gym interpreter, not DataForge imports."""
    payload = json.dumps(expectations, sort_keys=True, separators=(",", ":"))
    try:
        completed = subprocess.run(
            [str(gym_python), "-c", _gym_load_verification_code(), payload],
            cwd=str(gym_root),
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except subprocess.CalledProcessError as error:
        stderr_tail = (error.stderr or "").strip()[-2000:]
        raise ValueError(
            "Gym load verification failed "
            f"(exit {error.returncode}): "
            f"{stderr_tail or (error.stdout or '').strip()[-2000:] or 'no output'}"
        ) from error
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Gym load verification did not return JSON: empty stdout")
    try:
        result = json.loads(lines[-1])
    except ValueError as error:
        raise ValueError(
            "Gym load verification did not return JSON: " + completed.stdout
        ) from error
    if not isinstance(result, dict):
        raise ValueError(
            "Gym load verification result must be a dict, got: " + repr(result)
        )
    return result


def _run_build(args: argparse.Namespace) -> dict[str, Any]:
    recipe = load_recipe(args.recipe)
    release_dir = Path(args.release_dir).expanduser()
    _ensure_available_release_dir(release_dir)
    if args.publish and not args.gym_root:
        raise ValueError("--gym-root is required when --publish is set")
    if args.verify_load and not args.gym_root:
        raise ValueError("--gym-root is required when --verify-load is set")
    if args.verify_load and not args.gym_python:
        raise ValueError("--gym-python is required when --verify-load is set")

    catalog = recipe.catalog_factory()
    spec = recipe.spec_factory()
    split_plan = build_split_plan(
        catalog, holdout_families=list(recipe.holdout_families)
    )

    ref_id = args.ref_id or recipe.ref_id
    version = args.version if args.version is not None else recipe.version
    strategies = _load_strategies(
        args.strategies_module or recipe.strategies_module
    )
    expert_review, expert_evidence_path = _resolve_expert_inputs(recipe, args)

    release.write_release(
        str(release_dir),
        catalog,
        spec,
        ref_id=ref_id,
        version=version,
        seed=recipe.seed,
        split_plan=split_plan,
        release_mode=recipe.release_mode,
        source_checkout_roots=_resolve_source_roots(recipe, args),
        strategies=strategies,
        expert_review=expert_review,
        expert_evidence_path=(
            str(expert_evidence_path)
            if expert_evidence_path is not None
            else None
        ),
        private_audit_dir=str(release_dir / "private-audit"),
        catalog_validator=None,
    )

    artifacts = _validate_release_artifacts(
        release_dir, ref_id=ref_id, version=version
    )
    publish_result = None
    if args.publish:
        publish_result = publish_release(
            release_dir=str(release_dir),
            gym_root=str(Path(args.gym_root).expanduser()),
            register=True,
        )
        _validate_publish_result(
            publish_result,
            ref_id=ref_id,
            version=version,
            fingerprint=artifacts["fingerprint"],
            asset_sha256=artifacts["asset_sha256"],
            task_count=len(artifacts["tasks"]),
        )

    load_result = None
    if args.verify_load:
        load_result = verify_gym_load(
            args.gym_python,
            str(Path(args.gym_root).expanduser()),
            {
                "gym_root": str(Path(args.gym_root).expanduser()),
                "ref_id": ref_id,
                "version": version,
                "fingerprint": artifacts["fingerprint"],
                "zip_sha256": artifacts["asset_sha256"],
                "task_count": len(artifacts["tasks"]),
            },
        )

    quality = artifacts["quality"]
    summary: dict[str, Any] = {
        "release_dir": str(release_dir),
        "ref_id": ref_id,
        "version": version,
        "fingerprint": artifacts["fingerprint"],
        "zip_sha256": artifacts["asset_sha256"],
        "zip_bytes": artifacts["zip_bytes"],
        "tasks": len(artifacts["tasks"]),
        "split_counts": quality["split"]["counts"],
        "release_grade": quality["release_grade"],
        "quality_levels": quality["quality_levels"],
    }
    if publish_result is not None:
        summary["publish"] = publish_result
    if load_result is not None:
        summary["load"] = load_result
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return summary


__all__ = ["main", "verify_gym_load"]


if __name__ == "__main__":
    main()
