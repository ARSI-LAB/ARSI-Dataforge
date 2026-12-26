"""One-command build, publish, and Gym-side verification for faultsrc releases."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import shutil
from typing import Any, Sequence

from data_designer.pipelines.envsynth import gym_contract
from data_designer.pipelines.envsynth.package import ZIP_NAME
from data_designer.integrations.gym.env_publish import publish_release
from data_designer.pipelines.faultsrc import provenance, release, release_ledger, variants
from data_designer.pipelines.faultsrc.recipe import (
    DEFAULT_CLONE_ROOT,
    ReleaseRecipe,
    frozen_catalog,
    load_recipe,
)
from data_designer.pipelines.faultsrc.split import build_split_plan, validate_split_plan


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m data_designer.pipelines.faultsrc.cli"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser(
        "build",
        help="build and optionally publish a release",
        description=(
            "Build the latest release for a fixed ref_id. The internal audit "
            "epoch is release-ledger metadata and never selects a package."
        ),
    )
    build.add_argument("--recipe", default="full")
    build.add_argument("--release-dir", required=True)
    build.add_argument("--ref-id")
    build.add_argument(
        "--ledger-epoch",
        type=int,
        help=(
            "Internal release-ledger epoch; never selects a package "
            "(a ref_id always resolves to its latest release)"
        ),
    )
    build.add_argument(
        "--version",
        type=int,
        help=(
            "Deprecated alias for --ledger-epoch; never selects a package "
            "(a ref_id always resolves to its latest release)"
        ),
    )
    build.add_argument(
        "--auto-version",
        action="store_true",
        help=(
            "allocate an internal ledger epoch from the release ledger with "
            "content dedup; never selects a package "
            "(mutually exclusive with --ledger-epoch/--version)"
        ),
    )
    build.add_argument(
        "--release-history",
        help="release ledger path (default: scenarios/release-history.jsonl)",
    )
    build.add_argument("--clone-root")
    build.add_argument("--source-roots")
    build.add_argument("--split-plan")
    build.add_argument("--strategies-module")
    build.add_argument("--expert-evidence")
    build.add_argument("--expert-mode", choices=("required", "waived"))
    build.add_argument("--expert-sample-rate", type=float)
    build.add_argument("--publish", action="store_true")
    build.add_argument("--gym-root")
    build.add_argument("--verify-load", action="store_true")
    build.add_argument("--gym-python")
    build.add_argument(
        "--provenance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="record reproducible inputs in release.json (default: enabled)",
    )
    repro = subparsers.add_parser(
        "reproduce", help="rebuild a published release and compare package bytes"
    )
    repro.add_argument("--release-dir", required=True)
    repro.add_argument("--recipe")
    repro.add_argument("--clone-root")
    repro.add_argument("--source-roots")
    repro.add_argument("--strategies-module")
    repro.add_argument(
        "--expert-evidence",
        help="expert evidence file to verify against the recorded digest",
    )
    refresh_parser = subparsers.add_parser(
        "refresh-pins",
        help="resolve new source pins, classify anchors, report (and optionally apply)",
    )
    refresh_parser.add_argument("--recipe", default="full")
    refresh_parser.add_argument("--to", required=True, help="'latest' or a tag/sha")
    refresh_parser.add_argument("--repos", help="comma-separated repository subset")
    refresh_parser.add_argument("--report", required=True)
    refresh_parser.add_argument("--clone-root")
    refresh_parser.add_argument("--source-roots")
    refresh_parser.add_argument("--apply", action="store_true")
    refresh_parser.add_argument("--approve-holdout", action="store_true")
    refresh_parser.add_argument("--version", type=int)
    refresh_parser.add_argument("--data-dir")
    refresh_parser.add_argument("--pins-path")
    refresh_parser.add_argument("--history-path")
    split_plan = subparsers.add_parser(
        "split-plan",
        help="build a split plan for an exact active catalog size",
    )
    split_plan.add_argument("--recipe", default="full")
    split_plan.add_argument("--target-size", type=int, required=True)
    split_plan.add_argument("--ratio", help="three split weights, e.g. 6:2:2")
    split_plan.add_argument("--previous-plan")
    split_plan.add_argument("--output", required=True)
    generation = subparsers.add_parser(
        "generation",
        help="agent-native scenario generation workspace",
    )
    generation_sub = generation.add_subparsers(
        dest="generation_command",
        required=True,
    )
    generation_init = generation_sub.add_parser("init")
    generation_init.add_argument("--workspace", required=True)
    generation_init.add_argument("--request", required=True)
    for name in ("source-scope", "status"):
        command = generation_sub.add_parser(name)
        command.add_argument("--workspace", required=True)
    generation_candidate = generation_sub.add_parser("candidate")
    generation_candidate.add_argument("--workspace", required=True)
    generation_candidate.add_argument("--record", required=True)
    generation_validate = generation_sub.add_parser("validate")
    generation_validate.add_argument("--workspace", required=True)
    generation_validate.add_argument("--draft", required=True)
    generation_compile = generation_sub.add_parser("compile")
    generation_compile.add_argument("--workspace", required=True)
    generation_compile.add_argument("--batch-id", required=True)
    generation_compile.add_argument("--strategies", required=True)
    recover = subparsers.add_parser(
        "recover-release",
        help=(
            "inspect or recover pending release-ledger reservations, or "
            "recover an interrupted filesystem release transaction"
        ),
        description=(
            "List pending reservations, roll a finalized reservation forward, "
            "abort one by reservation ID, or recover an interrupted release transaction "
            "on disk. The ledger epoch is internal audit metadata."
        ),
    )
    recover.add_argument(
        "--release-history",
        help="release ledger path (required unless --release-dir is given)",
    )
    recover.add_argument(
        "--release-dir",
        help=(
            "recover an interrupted filesystem release transaction at this "
            "directory instead of touching the ledger"
        ),
    )
    recovery_action = recover.add_mutually_exclusive_group()
    recovery_action.add_argument(
        "--resume",
        metavar="RESERVATION_ID",
        help="roll a finalized reservation forward using its completion intent",
    )
    recovery_action.add_argument(
        "--abort",
        metavar="RESERVATION_ID",
        help="abort an uncommitted reservation by reservation ID",
    )
    recover.add_argument(
        "--ledger-epoch",
        type=int,
        help=(
            "optional internal epoch guard for --resume/--abort; "
            "never a user-facing data version"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = _build_parser().parse_args(argv)
    if args.command == "reproduce":
        return _run_reproduce(args)
    if args.command == "refresh-pins":
        return _run_refresh_pins(args)
    if args.command == "split-plan":
        return _run_split_plan(args)
    if args.command == "generation":
        return _run_generation(args)
    if args.command == "recover-release":
        return _run_recover_release(args)
    if args.command != "build":
        raise ValueError(f"unsupported command: {args.command!r}")
    return _run_build(args)


def _ensure_available_release_dir(release_dir: Path) -> dict[str, Any] | None:
    """Return a recovery report when an interrupted transaction was repaired.

    A crashed build leaves staging/backup/marker leftovers behind. Without a
    recovery step the next build refuses the directory outright, so the
    filesystem transaction recovery inside ``release.write_release`` is
    unreachable. Recover first, then apply the original non-empty check so a
    directory that still holds a real release is refused.
    """
    if not release_dir.exists():
        return None
    if not release_dir.is_dir():
        raise ValueError(f"release_dir exists and is not a directory: {release_dir}")
    if not any(release_dir.iterdir()):
        return None
    recovery = release.recover_release_directory(release_dir)
    if any(release_dir.iterdir()):
        raise ValueError(
            f"release_dir is non-empty: {release_dir} "
            f"(recovery action: {recovery.get('action')!r})"
        )
    return recovery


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
    if mode == "required":
        # §12.2b: faultsrc releases only accept digest-bound verdicts.
        expert_review["requireContentDigest"] = True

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


def split_audit_summary(split_plan: Mapping[str, Any]) -> dict[str, Any]:
    """Expose the public split contract and its derived holdout views."""
    quota = split_plan.get("quota_audit")
    ood = split_plan.get("ood_coverage")
    views = split_plan.get("views")
    public_views = views if isinstance(views, Mapping) else {}
    return {
        "split_counts": {
            split: len(split_plan.get(split, []))
            for split in ("search_train", "validation", "holdout")
        },
        "holdout_views": {
            "holdout": len(split_plan.get("holdout", [])),
            "ood_probe": len(public_views.get("ood_probe", [])),
            "non_ood_holdout": len(public_views.get("non_ood_holdout", [])),
        },
        "quota_status": (
            quota.get("status") if isinstance(quota, Mapping) else "missing"
        ),
        "ood_coverage_status": (
            ood.get("status") if isinstance(ood, Mapping) else "missing"
        ),
        "root_coverage_status": (
            quota.get("root_cause", {}).get("status", "missing")
            if isinstance(quota, Mapping)
            else "missing"
        ),
        "confusion_pair_status": (
            quota.get("confusion_pair", {}).get("status", "missing")
            if isinstance(quota, Mapping)
            else "missing"
        ),
    }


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
        if pin.get("ref_id") != ref_id or pin.get("fingerprint") != fingerprint:
            raise ValueError(f"task env_release identity mismatch: {task.get('task_id')!r}")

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
    quality_summary = {
        "release_grade": quality["release_grade"],
        "quality_levels": quality["quality_levels"],
    }
    if release_record.get("quality") != quality_summary:
        raise ValueError(
            "release.json quality does not match quality_report.json"
        )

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
    quality: Mapping[str, Any],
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
    expected_grade = quality["release_grade"]
    if result.get("status") != expected_grade:
        raise ValueError(
            "publish status does not match release_grade: "
            f"expected {expected_grade!r}, got {result.get('status')!r}"
        )
    quality_summary = {
        "release_grade": quality["release_grade"],
        "quality_levels": quality["quality_levels"],
    }
    if result.get("quality") != quality_summary:
        raise ValueError("publish result quality does not match quality report")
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
sidecars = record.get("sidecars") or {}
sidecar_names = ("oracle.jsonl", "oracle.pin.json")
if sidecars and set(sidecars) != set(sidecar_names):
    raise AssertionError("published oracle sidecars must be present together")

def read_sidecar(name):
    entry = sidecars[name]
    path = gym_root / "overlay" / entry["path"]
    data = path.read_bytes()
    actual_sha256 = hashlib.sha256(data).hexdigest()
    assert actual_sha256 == entry["sha256"], path
    return data

oracle_bytes = read_sidecar("oracle.jsonl") if sidecars else None
oracle_pin_bytes = read_sidecar("oracle.pin.json") if sidecars else None
loaded = load_package_zip(
    zip_bytes,
    expect=EnvReleasePin(
        ref_id=ref_id,
        fingerprint=fingerprint,
    ),
    oracle_bytes=oracle_bytes,
    oracle_pin_bytes=oracle_pin_bytes,
)
assert len(loaded.tasks) == task_count, len(loaded.tasks)
for task_id, row in loaded.tasks.items():
    pin = row.env_release
    assert pin.ref_id == ref_id, task_id
    assert pin.fingerprint == fingerprint, task_id

data_path = gym_root / "overlay" / record["assets"]["generatedData"]
holdout_path = gym_root / "overlay" / record["assets"]["generatedHoldoutData"]
before = data_path.read_bytes()
holdout_before = holdout_path.read_bytes()
rows = [json.loads(line) for line in before.decode("utf-8").split("\\n") if line.strip()]
holdout_rows = [json.loads(line) for line in holdout_before.decode("utf-8").split("\\n") if line.strip()]
assert all(isinstance(row, dict) for row in rows + holdout_rows), "generated-data rows must be objects"
train_ids = {row["task_id"] for row in rows}
holdout_ids = {row["task_id"] for row in holdout_rows}
assert not (train_ids & holdout_ids), "train/holdout data files overlap"
assert train_ids | holdout_ids == set(loaded.tasks), "data files must partition the package tasks"
assert len(rows) + len(holdout_rows) == task_count, (len(rows), len(holdout_rows))
subprocess.run(
    [sys.executable, str(benchmark / "prepare.py")],
    check=True,
    capture_output=True,
    text=True,
)
assert data_path.read_bytes() == before, "prepare.py is not byte-idempotent"
assert holdout_path.read_bytes() == holdout_before, "prepare.py holdout file is not byte-idempotent"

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
    "fingerprint": loaded.manifest.fingerprint,
    "tasks": len(loaded.tasks),
    "benchmark_rows": len(rows),
    "holdout_rows": len(holdout_rows),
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
    if args.ledger_epoch is not None and args.version is not None:
        raise ValueError("--ledger-epoch and deprecated --version are aliases")
    explicit_epoch = (
        args.ledger_epoch if args.ledger_epoch is not None else args.version
    )
    if args.auto_version and explicit_epoch is not None:
        raise ValueError(
            "--auto-version and --ledger-epoch/--version are mutually exclusive"
        )
    recipe = load_recipe(args.recipe)
    if args.publish and recipe.release_mode != "final":
        raise ValueError(
            "--publish requires a final release recipe; recipe "
            f"{recipe.name!r} has release_mode={recipe.release_mode!r}. "
            "A candidate release skips the source-anchor and final-catalog "
            "gates and must not be published."
        )
    release_dir = Path(args.release_dir).expanduser()
    if args.publish and not args.gym_root:
        raise ValueError("--gym-root is required when --publish is set")
    if args.verify_load and not args.gym_root:
        raise ValueError("--gym-root is required when --verify-load is set")
    if args.verify_load and not args.gym_python:
        raise ValueError("--gym-python is required when --verify-load is set")

    catalog = recipe.catalog_factory()
    spec = recipe.spec_factory()
    if args.split_plan is not None:
        if not args.split_plan.strip():
            raise ValueError("--split-plan must not be empty")
        split_plan = _read_json(Path(args.split_plan).expanduser())
        validate_split_plan(
            split_plan,
            catalog,
            root_coverage_policy=recipe.root_coverage_policy,
            require_target_size=True,
            require_strict_quota=recipe.release_mode == "final",
        )
    else:
        split_plan = build_split_plan(
            catalog,
            holdout_families=list(recipe.holdout_families),
            root_coverage_policy=recipe.root_coverage_policy,
        )

    ref_id = args.ref_id or recipe.ref_id
    strategies = _load_strategies(
        args.strategies_module or recipe.strategies_module
    )
    build_inputs = _recipe_build_inputs(recipe)
    pass_score = float(recipe.scoring["pass_score"])
    expert_review, expert_evidence_path = _resolve_expert_inputs(recipe, args)
    provenance_record = provenance.build_provenance(
        catalog,
        spec,
        recipe_name=recipe.name,
        seed=recipe.seed,
        strategies=strategies,
        expert_evidence_path=expert_evidence_path,
    )
    provenance_record["pass_score"] = pass_score
    provenance_record["build_inputs"] = build_inputs
    provenance_record["split_plan_digest"] = _canonical_json_sha256(
        dict(split_plan)
    )
    expert_evidence_digest = provenance_record.get("expert_evidence_digest")
    recovery = _ensure_available_release_dir(release_dir)

    version_reused = False
    ledger_path: Path | None = None
    ledger_content_key: str | None = None
    reservation: release_ledger.ReleaseVersionReservation | None = None
    if args.auto_version:
        from data_designer.pipelines.faultsrc import scenario_data

        ledger_path = (
            Path(args.release_history).expanduser()
            if args.release_history
            else Path(scenario_data.__file__).parent
            / "scenarios"
            / "release-history.jsonl"
        )
        ledger_content_key = release_ledger.content_key(
            catalog,
            split_plan,
            strategies=strategies,
            seed=recipe.seed,
            perturbation_operator_version=variants.OPERATOR_VERSION,
            pass_score=pass_score,
            build_inputs=build_inputs,
            expert_review=expert_review,
            expert_evidence_digest=expert_evidence_digest,
            provenance=provenance_record,
        )
        reservation = release_ledger.reserve_release_version(
            ledger_path,
            ref_id=ref_id,
            content_key=ledger_content_key,
        )
        version = reservation.version
        version_reused = reservation.reused
    else:
        version = explicit_epoch if explicit_epoch is not None else recipe.version
    try:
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
            provenance=provenance_record,
            pass_score=pass_score,
            publish=args.publish,
        )

        artifacts = _validate_release_artifacts(
            release_dir, ref_id=ref_id, version=version
        )
        if reservation is not None:
            reservation.finalize(
                [
                    {
                        "version": version,
                        "refId": ref_id,
                        "contentKey": ledger_content_key,
                        "fingerprint": artifacts["fingerprint"],
                        "releasedAt": datetime.now(timezone.utc).isoformat(
                            timespec="seconds"
                        ),
                    }
                ]
            )
    except Exception:
        if reservation is not None:
            reservation.abort()
        raise
    publish_result = None
    if args.publish:
        try:
            publish_result = publish_release(
                release_dir=str(release_dir),
                gym_root=str(Path(args.gym_root).expanduser()),
                register=True,
            )
        except Exception as error:
            # The release is already promoted and finalized in the ledger, so
            # the ledger entry must survive a Gym-side failure. Say so
            # explicitly instead of aborting a reservation for a release that
            # exists on disk.
            raise RuntimeError(
                "release was built and recorded in the release ledger "
                f"(ref_id={ref_id!r}, version={version}, "
                f"fingerprint={artifacts['fingerprint']}) but publishing to "
                f"Gym failed: {error}. The ledger entry is kept because the "
                "release exists; re-run publish to retry."
            ) from error
        _validate_publish_result(
            publish_result,
            ref_id=ref_id,
            version=version,
            fingerprint=artifacts["fingerprint"],
            asset_sha256=artifacts["asset_sha256"],
            task_count=len(artifacts["tasks"]),
            quality=artifacts["quality"],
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
        "ledger_epoch": version,
        "version_role": "internal-ledger-epoch",
        "fingerprint": artifacts["fingerprint"],
        "zip_sha256": artifacts["asset_sha256"],
        "zip_bytes": artifacts["zip_bytes"],
        "tasks": len(artifacts["tasks"]),
        "split_counts": quality["split"]["counts"],
        "release_grade": quality["release_grade"],
        "quality_levels": quality["quality_levels"],
    }
    summary.update(split_audit_summary(split_plan))
    if recovery is not None:
        summary["recovery"] = recovery
    if args.auto_version:
        summary["version_reused"] = version_reused
    if publish_result is not None:
        summary["publish"] = publish_result
    if load_result is not None:
        summary["load"] = load_result
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return summary


def _recipe_build_inputs(recipe: ReleaseRecipe) -> dict[str, Any]:
    return {
        "release_mode": recipe.release_mode,
        "holdout_families": list(recipe.holdout_families),
        "root_coverage_policy": recipe.root_coverage_policy.as_dict(),
    }


def _run_recover_release(args: argparse.Namespace) -> dict[str, Any]:
    if args.release_dir is not None:
        if args.resume is not None or args.abort is not None:
            raise ValueError(
                "--release-dir cannot be combined with --resume or --abort"
            )
        result = release.recover_release_directory(
            Path(args.release_dir).expanduser()
        )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return result
    if args.release_history is None:
        raise ValueError(
            "--release-history is required unless --release-dir is given"
        )
    ledger_path = Path(args.release_history).expanduser()
    if args.resume is None and args.abort is None:
        if args.ledger_epoch is not None:
            raise ValueError("--ledger-epoch requires --resume or --abort")
        result = {
            "pending": [
                {
                    "reservation_id": reservation.reservation_id,
                    "ref_id": reservation.ref_id,
                    "content_key": reservation.content_key,
                    "created_at": reservation.createdAt,
                    "state": reservation.state,
                }
                for reservation in release_ledger.load_pending_release_reservations(
                    ledger_path
                )
            ]
        }
    elif args.resume is not None:
        reservation = release_ledger.resume_release_version(
            ledger_path,
            args.resume,
            expected_version=args.ledger_epoch,
        )
        reservation.roll_forward()
        result = {
            "reservation_id": reservation.reservation_id,
            "ref_id": reservation.ref_id,
            "state": reservation.state,
        }
    else:
        reservation = release_ledger.abort_release_version(
            ledger_path,
            args.abort,
            expected_version=args.ledger_epoch,
        )
        result = {
            "reservation_id": reservation.reservation_id,
            "ref_id": reservation.ref_id,
            "state": reservation.state,
        }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


def _verify_checkout_heads(
    pins: Mapping[str, str], roots: Mapping[str, str | Path]
) -> None:
    """Check each checkout HEAD equals the recorded pin; never auto-checkout."""
    heads: dict[Path, str] = {}
    for repo, expected in sorted(pins.items()):
        root = roots.get(repo)
        if root is None:
            raise ValueError(f"no source checkout root configured for repo {repo!r}")
        root = Path(root).expanduser()
        if root not in heads:
            if not root.is_dir():
                raise ValueError(f"source checkout for {repo!r} is missing: {root}")
            completed = subprocess.run(
                [shutil.which("git") or "git", "-C", str(root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
            heads[root] = completed.stdout.strip()
        if heads[root] != expected:
            raise ValueError(
                f"checkout HEAD for {repo!r} is {heads[root]}, expected {expected}; "
                "check out the recorded commit manually before reproducing"
            )


def _package_tree(root: Path) -> dict[str, str]:
    package = root / "package"
    return {
        str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*"))
        if path.is_file()
    }


def _canonical_json_sha256(payload: Any) -> str:
    text = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_reproduce_provenance(
    prov: Mapping[str, Any],
    *,
    strategies: Mapping[str, str] | None,
    split_plan: Mapping[str, Any],
    expert_evidence_path: Path | None,
    pass_score: float,
    build_inputs: Mapping[str, Any],
) -> tuple[str, list[str]]:
    """Compare every recorded source input that can be reconstructed locally."""
    unverified: list[str] = []

    strategies_field = "strategies_digest"
    if strategies_field not in prov:
        unverified.append(strategies_field)
    else:
        recorded = prov[strategies_field]
        current = (
            _canonical_json_sha256(dict(strategies))
            if strategies
            else None
        )
        if recorded is None:
            if current is not None:
                raise ValueError(
                    "strategies_digest differs: the release recorded no strategies "
                    "but the current recipe supplies one"
                )
        elif not isinstance(recorded, str) or len(recorded) != 64:
            raise ValueError(
                "strategies_digest must be a SHA-256 digest or null"
            )
        elif current is None:
            raise ValueError(
                "strategies_digest differs: the release recorded strategies but "
                "the current recipe supplies none"
            )
        elif current != recorded:
            raise ValueError(
                "strategies_digest differs from the published provenance"
            )

    operator_field = "perturbation_operator_version"
    if operator_field not in prov:
        unverified.append(operator_field)
    elif prov[operator_field] != variants.OPERATOR_VERSION:
        raise ValueError(
            "perturbation_operator_version differs from the published provenance"
        )

    exclusions_field = "content_digest_exclusions"
    if exclusions_field not in prov:
        unverified.append(exclusions_field)
    else:
        recorded_exclusions = prov[exclusions_field]
        if not isinstance(recorded_exclusions, list) or any(
            not isinstance(item, str) for item in recorded_exclusions
        ):
            raise ValueError("content_digest_exclusions must be a list of strings")
        if recorded_exclusions != list(provenance.DEFAULT_CONTENT_DIGEST_EXCLUSIONS):
            raise ValueError(
                "content_digest_exclusions differs from the published provenance"
            )

    expert_field = "expert_evidence_digest"
    if expert_field not in prov:
        unverified.append(expert_field)
    else:
        recorded_expert = prov[expert_field]
        current_expert = None
        if expert_evidence_path is not None:
            if not expert_evidence_path.is_file():
                raise ValueError(
                    f"expert evidence file is missing: {expert_evidence_path}"
                )
            current_expert = hashlib.sha256(
                expert_evidence_path.read_bytes()
            ).hexdigest()
        if recorded_expert is None:
            if current_expert is not None:
                raise ValueError(
                    "expert_evidence_digest differs: the release recorded no "
                    "expert evidence but a file was supplied"
                )
        elif not isinstance(recorded_expert, str) or len(recorded_expert) != 64:
            raise ValueError(
                "expert_evidence_digest must be a SHA-256 digest or null"
            )
        elif current_expert is None:
            unverified.append(expert_field)
        elif current_expert != recorded_expert:
            raise ValueError(
                "expert_evidence_digest differs from the published provenance"
            )

    split_fields = [
        field
        for field in ("split_digest", "split_plan_digest")
        if field in prov
    ]
    if split_fields:
        recorded_values = [prov[field] for field in split_fields]
        if len(set(recorded_values)) > 1:
            raise ValueError("split digest fields disagree in published provenance")
        recorded_split = recorded_values[0]
        if not isinstance(recorded_split, str) or len(recorded_split) != 64:
            raise ValueError(
                f"{split_fields[0]} must be a SHA-256 digest"
            )
        current_split = _canonical_json_sha256(dict(split_plan))
        if current_split != recorded_split:
            raise ValueError(
                f"{split_fields[0]} differs from the published provenance"
            )

    pass_score_field = "pass_score"
    if pass_score_field not in prov:
        unverified.append(pass_score_field)
    else:
        recorded_pass_score = prov[pass_score_field]
        if (
            isinstance(recorded_pass_score, bool)
            or not isinstance(recorded_pass_score, (int, float))
            or not math.isfinite(float(recorded_pass_score))
            or not 0 <= float(recorded_pass_score) <= 1
        ):
            raise ValueError("pass_score must be a finite number in [0, 1]")
        if float(recorded_pass_score) != float(pass_score):
            raise ValueError("pass_score differs from the published provenance")

    build_inputs_field = "build_inputs"
    if build_inputs_field not in prov:
        unverified.append(build_inputs_field)
    else:
        recorded_build_inputs = prov[build_inputs_field]
        if not isinstance(recorded_build_inputs, Mapping):
            raise ValueError("build_inputs must be a JSON object")
        if _canonical_json_sha256(dict(recorded_build_inputs)) != (
            _canonical_json_sha256(dict(build_inputs))
        ):
            raise ValueError("build_inputs differ from the published provenance")

    mode = "bytes-only" if unverified else "source-complete"
    return mode, unverified


def _run_reproduce(args: argparse.Namespace) -> dict[str, Any]:
    published = Path(args.release_dir).expanduser()
    record = _read_json(published / "release.json")
    prov = record.get("provenance")
    if not isinstance(prov, dict) or prov.get("schemaVersion") != 1:
        raise ValueError(
            "release.json has no provenance block; only provenance-enabled "
            "releases can be reproduced"
        )
    recipe = load_recipe(args.recipe or prov["recipe"]["name"])
    catalog = recipe.catalog_factory()
    spec = recipe.spec_factory()
    strategies = _load_strategies(
        args.strategies_module or recipe.strategies_module
    )
    split_plan = build_split_plan(
        catalog,
        holdout_families=list(recipe.holdout_families),
        root_coverage_policy=recipe.root_coverage_policy,
    )
    current_pins = {pin.repo: pin.commit for pin in spec.pins}
    if current_pins != prov.get("pins"):
        raise ValueError(
            "current pins differ from the published provenance; restore the "
            "recorded commits in scenarios/data/pins.json first"
        )
    if provenance.scenario_data_digest(catalog) != prov.get("scenario_data_digest"):
        raise ValueError(
            "scenario data changed since the published release; restore the "
            "recorded scenario data before reproducing"
        )
    expert_evidence_path = (
        Path(args.expert_evidence).expanduser()
        if args.expert_evidence
        else None
    )
    provenance_mode, provenance_unverified = _validate_reproduce_provenance(
        prov,
        strategies=strategies,
        split_plan=split_plan,
        expert_evidence_path=expert_evidence_path,
        pass_score=float(recipe.scoring["pass_score"]),
        build_inputs=_recipe_build_inputs(recipe),
    )
    roots = _resolve_source_roots(recipe, args)
    _verify_checkout_heads(prov["pins"], roots)
    ref_id = record["refId"]
    version = int(record["version"])
    with tempfile.TemporaryDirectory(prefix="faultsrc-reproduce-") as tmp:
        rebuild_dir = Path(tmp) / "release"
        release.write_release(
            str(rebuild_dir),
            catalog,
            spec,
            ref_id=ref_id,
            version=version,
            seed=int(prov["recipe"]["seed"]),
            split_plan=split_plan,
            release_mode=recipe.release_mode,
            reproduction_only=True,
            source_checkout_roots=roots,
            strategies=strategies,
            # Package bytes are gate-independent; the expert gate is re-run at
            # the real build, not during byte reproduction.
            expert_review={"mode": "waived", "sampleRate": 0.0},
            provenance=prov,
            pass_score=float(recipe.scoring["pass_score"]),
        )
        published_tree = _package_tree(published)
        rebuild_tree = _package_tree(rebuild_dir)
        drift = sorted(
            path
            for path in set(published_tree) | set(rebuild_tree)
            if published_tree.get(path) != rebuild_tree.get(path)
        )
        published_zip = hashlib.sha256(
            (published / ZIP_NAME).read_bytes()
        ).hexdigest()
        rebuild_zip = hashlib.sha256(
            (rebuild_dir / ZIP_NAME).read_bytes()
        ).hexdigest()
    if drift or published_zip != rebuild_zip:
        raise ValueError(
            "rebuild is not byte-identical to the published release: "
            f"files={drift[:20]}, zip_match={published_zip == rebuild_zip}"
        )
    summary = {
        "reproduced": True,
        "ref_id": ref_id,
        "version": version,
        "version_role": "internal-ledger-epoch",
        "zip_sha256": published_zip,
        "package_files": len(published_tree),
        "provenance_mode": provenance_mode,
        "provenance_unverified": provenance_unverified,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return summary


def _run_refresh_pins(args: argparse.Namespace) -> dict[str, Any]:
    from data_designer.pipelines.faultsrc import refresh, scenario_data
    from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
    from data_designer.pipelines.faultsrc.source_pins import canonical_repo

    recipe = load_recipe(args.recipe)
    roots = _resolve_source_roots(recipe, args)
    default_data_dir = Path(scenario_data.__file__).parent / "scenarios" / "data"
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else default_data_dir
    pins_path = (
        Path(args.pins_path).expanduser() if args.pins_path else data_dir / "pins.json"
    )
    history_path = (
        Path(args.history_path).expanduser()
        if args.history_path else data_dir.parent / "pin-history.jsonl"
    )
    pins = load_pin_entries(pins_path)
    if args.repos:
        requested = [canonical_repo(r.strip()) for r in args.repos.split(",") if r.strip()]
        unknown = sorted(set(requested) - set(pins))
        if unknown:
            raise ValueError(f"--repos contains unknown repositories: {unknown}")
        repos = requested
    else:
        repos = sorted(pins)
    targets = {
        repo: refresh.resolve_target_commit(roots[repo], args.to)
        for repo in repos
    }
    scenarios = recipe.catalog_factory()
    known_codes = sorted({
        code
        for scenario in scenarios
        for code in scenario.symptom.get("entry_codes", ())
    })
    report = refresh.plan_refresh(
        scenarios,
        pins={repo: pins[repo]["commit"] for repo in targets},
        targets=targets,
        checkout_roots=roots,
        known_codes=known_codes,
        holdout_families=recipe.holdout_families,
    )
    report_path = Path(args.report).expanduser()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result: dict[str, Any] = {
        "applied": False,
        "report": str(report_path),
        "targets": targets,
        "anchor_stats": report["anchor_stats"],
        "new_error_codes": report["new_error_codes"],
        "holdout_affected": report["holdout_affected"],
    }
    if args.apply:
        if args.version is None:
            raise ValueError("--version is required with --apply (pin-history ledger)")
        applied = refresh.apply_refresh(
            report,
            data_dir=data_dir,
            pins_path=pins_path,
            history_path=history_path,
            version=args.version,
            approve_holdout=args.approve_holdout,
        )
        result["applied"] = True
        result.update(applied)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


def _merge_expert_evidence(
    baseline: Mapping[str, Any], pack_evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """Union of baseline and pack verdicts; duplicate taskIds fail closed."""
    for payload in (baseline, pack_evidence):
        if not isinstance(payload, Mapping) or payload.get("schemaVersion") != 1:
            raise ValueError("expert evidence must be {schemaVersion:1, ...}")
        if not isinstance(payload.get("verdicts"), (list, tuple)):
            raise ValueError("expert evidence.verdicts must be an array")
    baseline_verdicts = []
    pack_verdicts = []
    for payload, target in (
        (baseline, baseline_verdicts),
        (pack_evidence, pack_verdicts),
    ):
        for verdict in payload["verdicts"]:
            if not isinstance(verdict, Mapping):
                raise ValueError("expert evidence verdicts must be objects")
            target.append(dict(verdict))
    ids = [str(v["taskId"]) for v in baseline_verdicts + pack_verdicts]
    if len(set(ids)) != len(ids):
        raise ValueError(
            "duplicate taskId across baseline and pack expert evidence"
        )
    reviewers = []
    for payload in (baseline, pack_evidence):
        reviewer = str(payload.get("reviewer", "")).strip()
        if reviewer and reviewer not in reviewers:
            reviewers.append(reviewer)
    return {
        "schemaVersion": 1,
        "reviewer": ", ".join(reviewers),
        "reviewedAt": max(
            str(baseline.get("reviewedAt", "")),
            str(pack_evidence.get("reviewedAt", "")),
        ),
        "sampleRate": min(
            float(baseline.get("sampleRate", 1.0)),
            float(pack_evidence.get("sampleRate", 1.0)),
        ),
        "verdicts": baseline_verdicts + pack_verdicts,
    }


def _parse_split_ratio(value: str | None) -> dict[str, float] | None:
    if value is None:
        return None
    parts = value.split(":")
    if len(parts) != 3 or any(not part.strip() for part in parts):
        raise ValueError("ratio must be three positive weights, e.g. 6:2:2")
    try:
        weights = [float(part) for part in parts]
    except ValueError as error:
        raise ValueError(
            "ratio must be three positive weights, e.g. 6:2:2"
        ) from error
    if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("ratio weights must be finite and positive")
    total = sum(weights)
    return {
        split: weight / total
        for split, weight in zip(
            ("search_train", "validation", "holdout"), weights
        )
    }


def _run_split_plan(args: argparse.Namespace) -> dict[str, Any]:
    from data_designer.pipelines.faultsrc.split import check_assignment_drift

    recipe = load_recipe(args.recipe)
    catalog = list(recipe.catalog_factory())
    ratio = _parse_split_ratio(args.ratio)
    previous_plan = (
        _read_json(Path(args.previous_plan).expanduser())
        if args.previous_plan
        else None
    )
    plan = build_split_plan(
        catalog,
        holdout_families=recipe.holdout_families,
        previous_plan=previous_plan,
        root_coverage_policy=recipe.root_coverage_policy,
        ratio=ratio,
        expected_size=args.target_size,
    )
    if previous_plan is not None:
        check_assignment_drift(previous_plan, plan)

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "output": str(output),
        "target_size": args.target_size,
        "ratio": plan.get("ratio"),
        **split_audit_summary(plan),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return summary


def _generation_tools():
    from data_designer.pipelines.faultsrc.generation import tools

    return tools


def _run_generation(args: argparse.Namespace) -> dict[str, Any]:
    command = args.generation_command
    workspace = Path(args.workspace).expanduser()
    tools = _generation_tools()
    if command == "init":
        from data_designer.pipelines.faultsrc.generation import (
            GenerationRequest,
            create_workspace,
            load_ruleset,
        )

        payload = _read_json(Path(args.request).expanduser())
        request = GenerationRequest.from_mapping(payload)
        ruleset, digest = load_ruleset(
            request.ruleset["id"],
            request.ruleset["version"],
        )
        created = create_workspace(workspace, request, ruleset, digest)
        tools.generation_source_scope(created)
        result = {
            "workspace": str(created),
            "request_id": request.request_id,
            "ruleset_digest": digest,
        }
    elif command == "source-scope":
        result = tools.generation_source_scope(workspace)
    elif command == "candidate":
        result = tools.candidate_record(
            workspace,
            _read_json(Path(args.record).expanduser()),
        )
    elif command == "validate":
        result = tools.scenario_validate(
            workspace,
            _read_json(Path(args.draft).expanduser()),
        )
    elif command == "compile":
        result = tools.pack_compile(
            workspace,
            args.batch_id,
            _read_json(Path(args.strategies).expanduser()),
        )
    elif command == "status":
        result = tools.generation_status(workspace)
    else:
        raise ValueError(f"unsupported generation command: {command!r}")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


__all__ = ["main", "verify_gym_load"]


if __name__ == "__main__":
    _ = main()
