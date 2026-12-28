"""Public entry points for building and verifying performance workload packages."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

from base.provenance import content_digest, file_digest

from . import multi_session_cache_eviction, post_compaction_prefill, subagent_cache_priority, tool_gap
from ._common import ENV_SCHEMA, _check_fields, _only_keys, _read, _require, _seconds, _text, _write
from .tool_gap import tool_arguments


__all__ = ["build_workload_set", "load_workload_set", "tool_arguments"]

_SCENARIOS = {
    module.SCENARIO: module
    for module in (post_compaction_prefill, tool_gap, multi_session_cache_eviction, subagent_cache_priority)
}


def build_workload_set(config, output):
    """Publish a deterministic package without replacing an existing package."""
    config = Path(config)
    job = _read(config)
    job.pop("generator_version", None)  # Accept legacy jobs without propagating the field.
    environment = job.get("environment", {})
    _require(
        isinstance(environment, dict) and environment.get("delivery_mode", "simulated") == "simulated",
        "workload generation supports simulated delivery",
    )
    _only_keys(environment, "delivery_mode time_scale", "environment")
    scale = _seconds(environment.get("time_scale", 1), "time_scale", 1)
    if "scenarios" in job:
        scenarios = job["scenarios"]
        _require(isinstance(scenarios, dict) and len(scenarios) == 1, "expected exactly one scenario")
        scenario = next(iter(scenarios))
        _require(scenario in _SCENARIOS, f"unsupported scenario: {scenario}")
        handler = _SCENARIOS[scenario]
    else:
        # Explicit tool cases carry their definitions directly in the job.
        handler = tool_gap
    scenario = handler.SCENARIO
    files, count, profiles, scenario_fields = handler.build_files(job, config.parent)
    for value in files.values():
        _check_fields(value)
    output = Path(output)
    _require(not output.exists() and not output.is_symlink(), f"package already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".perfworkload-", dir=output.parent) as temporary:
        stage = Path(temporary) / "package"
        for name, value in files.items():
            _write(stage / name, value)
        inventory = [
            {"path": name, "sha256": file_digest(stage / name), "bytes": (stage / name).stat().st_size}
            for name in sorted(files)
        ]
        manifest = {
            "schema_version": ENV_SCHEMA,
            "set_id": job["set_id"],
            "seed": job["seed"],
            "delivery_mode": "simulated",
            "time_scale": scale,
            "capabilities": {scenario: handler.CAPABILITIES},
            "realization": {scenario: handler.REALIZATION},
            "counts": {scenario: count},
            "files": inventory,
            "workload_digest": content_digest(inventory),
            "substrate": None,
            **scenario_fields,
        }
        if profiles:
            manifest["tokenizer_profiles"] = profiles
        manifest["env_digest"] = content_digest(manifest)
        _write(stage / "env.json", manifest)
        _require(not output.exists() and not output.is_symlink(), f"package already exists: {output}")
        stage.rename(output)
    return manifest


def load_workload_set(package, *, deep=False):
    """Load and verify a package, optionally rebuilding it to check reproducibility."""
    root = Path(package).resolve()
    _require(not (root / "env.json").is_symlink(), "env.json cannot be a symlink")
    manifest = _read(root / "env.json")
    realization = manifest.get("realization")
    handler = next(
        (module for key, module in _SCENARIOS.items() if realization == {key: module.REALIZATION}), None
    )
    _require(handler is not None, "unsupported workload environment")
    scenario_key = handler.SCENARIO
    _require(
        manifest.get("schema_version") == ENV_SCHEMA
        and manifest.get("delivery_mode") == "simulated"
        and manifest.get("capabilities") == {scenario_key: handler.CAPABILITIES}
        and manifest.get("substrate") is None,
        "unsupported workload environment",
    )
    _text(manifest.get("set_id"), "set_id")
    _seconds(manifest.get("time_scale"), "time_scale", 1)
    signed = dict(manifest)
    _require(signed.pop("env_digest", None) == content_digest(signed), "env_digest_mismatch")
    inventory = manifest.get("files")
    _require(
        isinstance(inventory, list) and manifest.get("workload_digest") == content_digest(inventory),
        "workload_digest_mismatch",
    )
    files = {}
    for entry in inventory:
        _require(isinstance(entry, dict), "invalid inventory entry")
        name = entry.get("path")
        _require(
            isinstance(name, str)
            and re.fullmatch(
                rf"(coverage|generation/{scenario_key.lower()}|tokenizers/[a-z0-9][a-z0-9_-]*|"
                rf"workloads/(?:{re.escape(scenario_key)}/)?"
                r"[a-z0-9][a-z0-9._-]*|tools/[A-Za-z0-9._-]+|resources/[a-f0-9]{64})\.json",
                name,
            )
            and name not in files,
            "invalid or duplicate inventory path",
        )
        path = root / name
        _require(path.resolve() == path and path.is_file(), f"invalid package file: {name}")
        value = path.read_bytes()
        # Verify and parse the same bytes, including on a concurrently modified tree.
        _require(len(value) == entry.get("bytes"), f"file size mismatch: {name}")
        _require(
            "sha256:" + hashlib.sha256(value).hexdigest() == entry.get("sha256"),
            f"file integrity mismatch: {name}",
        )
        files[name] = json.loads(value.decode("utf-8"))
        _check_fields(files[name])
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob('*')
        if path.is_file() or path.is_symlink()
    }
    _require(actual == {"env.json", *files}, "package contains unlisted files")
    try:
        handler.verify(manifest, files, deep=deep)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"invalid {scenario_key} package structure") from error
    return manifest, files
