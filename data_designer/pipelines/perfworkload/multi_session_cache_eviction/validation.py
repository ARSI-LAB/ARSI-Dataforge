"""Verify multi_session_cache_eviction coverage, content and deterministic rebuilds."""

from base.provenance import canonical_json, content_digest

from .._common import _require
from ..swebench_seed_data import validate_snapshot
from ..tokenization import text_digest, validate_profile
from . import multi_session_cache_eviction as generator
from .multi_session_cache_eviction import SCENARIO, _cells, compile_cases


def verify(manifest, files, *, deep=False):
    """Check coverage, session order and payload integrity before optional regeneration."""
    recipe_path = f"generation/{SCENARIO}.json"
    issues = validate_snapshot(files[recipe_path])
    profiles = manifest.get("tokenizer_profiles")
    _require(
        isinstance(profiles, list) and len(profiles) == 1,
        "expected one tokenizer profile",
    )
    profile = profiles[0]
    _require(isinstance(profile, str) and profile, "invalid tokenizer profile")
    asset_path = f"tokenizers/{profile}.json"
    _require(asset_path in files, "missing tokenizer asset")
    asset = files[asset_path]
    validate_profile(asset)
    _require(asset["profile"]["profile_id"] == profile, "invalid tokenizer reference")
    seed = manifest["seed"]
    _require(type(seed) is int, "invalid seed")
    referenced = {recipe_path, asset_path, "coverage.json"}
    grid = list(_cells())
    cells = [cell for cell, _ in grid]
    _require(
        canonical_json(files["coverage.json"])
        == canonical_json({"cells": cells, "count": len(cells)})
        and manifest["counts"][SCENARIO] == len(cells),
        "invalid coverage cells",
    )
    _require(
        len({c["workload_id"] for c in cells}) == len(cells), "duplicate workload ID"
    )
    for cell, schedule in grid:
        metadata = cell.copy()
        case_id = metadata.pop("workload_id")
        path = f"workloads/{case_id}.json"
        referenced.add(path)
        unsigned = dict(files[path])
        _require(
            unsigned.pop("content_digest") == content_digest(unsigned),
            "invalid case digest",
        )
        sessions = unsigned["structure"]["sessions"]
        expected = generator.case_fields(
            case_id, seed, profile, metadata, schedule, sessions
        )
        _require(
            canonical_json(unsigned) == canonical_json(expected), "invalid case fields"
        )
        plan = list(generator.session_plan(cell, schedule, issues, seed))
        _require(
            isinstance(sessions, list) and len(sessions) == len(plan),
            "invalid session count",
        )
        for session, (name, issue, role, budget) in zip(sessions, plan):
            _require(
                isinstance(session, dict)
                and session.keys()
                == {
                    "session",
                    "role",
                    "instance_id",
                    "budget_tokens",
                    "text_tokens",
                    "content_ref",
                },
                "invalid session fields",
            )
            _require(
                session["session"] == name
                and session["role"] == role
                and session["instance_id"] == issue["instance_id"],
                "invalid session source or role",
            )
            measured = session["text_tokens"]
            _require(
                type(session["budget_tokens"]) is int
                and session["budget_tokens"] == budget
                and type(measured) is int
                and 0 < measured <= budget,
                "invalid session tokens",
            )
            ref = session["content_ref"]
            _require(isinstance(ref, str), "invalid material reference")
            resource = f"resources/{ref[7:]}.json"
            _require(resource in files, "missing material")
            payload = files[resource]
            _require(
                isinstance(payload, dict)
                and payload.keys() == {"content"}
                and isinstance(payload["content"], str)
                and payload["content"]
                and text_digest(payload["content"]) == ref,
                "invalid material",
            )
            referenced.add(resource)
    _require(files.keys() == referenced, "unreferenced package files")
    if deep:
        rebuilt, *_ = compile_cases(files[recipe_path], asset, seed)
        _require(
            rebuilt == files, "eviction package differs from deterministic rebuild"
        )
