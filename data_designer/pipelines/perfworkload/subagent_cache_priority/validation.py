"""Validate the complete subagent cache priority matrix independently of the trace builder."""

import re
from functools import lru_cache
from itertools import product

from base.provenance import content_digest

from .._common import _require
from ..swebench_seed_data import validate_snapshot
from ..tokenization import text_digest
from . import profile as spec
from .subagent_cache_priority import compile_cases


def _resolve_case(case, files, used, referenced):
    """Return a validation view without changing the serialized package."""
    steps = []
    for step in case["steps"]:
        if not referenced:
            _require("content_ref" not in step, "unexpected content_ref")
            steps.append(step)
            continue
        ref = step.get("content_ref")
        _require(
            isinstance(ref, str)
            and re.fullmatch(r"sha256:[0-9a-f]{64}", ref)
            and not {"text", "block", "source_ids"}.intersection(step),
            "invalid content_ref",
        )
        path = f"resources/{ref[7:]}.json"
        _require(path in files, "missing prompt resource")
        resource = files[path]
        if path not in used:
            _require(
                isinstance(resource, dict)
                and resource.keys() == {"content", "source_ids"}
                and content_digest(resource) == ref,
                "invalid prompt resource digest",
            )
            used.add(path)
        steps.append(
            dict(step, text=resource["content"], source_ids=resource["source_ids"])
        )
    return dict(case, steps=steps)


def _verify_case(case, group, waves, parent, child, sample, limit, count, sources):
    name = f"{group}.sample{sample:02}"
    _require(
        case["id"] == name
        and case["group"] == group
        and case["sample"] == sample
        and case["waves"] == waves
        and case["parent_output"] == parent
        and case["child_output"] == child
        and case["complete"] is True,
        f"invalid subagent cache priority case metadata: {name}",
    )
    # Check lifecycle and per-session budgets without calling build_case().
    steps = iter(case["steps"])
    history = {}

    def check(role, stage, wave, size, *, end=False):
        step = next(steps, None)
        output = parent if role == "P" else child
        _require(
            step is not None
            and step["role"] == role
            and step["stage"] == stage
            and step["wave"] == wave
            and step["last"] is end
            and step["size"] == size
            and step["output"] == output
            and step["prefix"] == f"review {sample} {role}"
            and type(step["input_tokens"]) is int
            and step["input_tokens"] > size,
            f"invalid subagent cache priority case: {name} {role} {stage}",
        )
        prefix = step["prefix"]
        if sources is not None:
            body = step["text"]
            ids = step["source_ids"]
            _require(
                isinstance(body, str)
                and "block" not in step
                and isinstance(ids, list)
                and ids
                and all(key in sources and f"[{key}]" in body for key in ids),
                "invalid source issue",
            )
        else:
            block = step["block"]
            _require(
                isinstance(block, str) and count(block) == spec.PROMPT_BLOCK_TOKENS,
                "invalid block token count",
            )
            body = block * (size // spec.PROMPT_BLOCK_TOKENS)
        _require(
            count(body) == size
            and count(prefix) + size == step["input_tokens"]
            and count(prefix + body) == step["input_tokens"],
            f"invalid subagent cache priority case token count: {name} {role} {stage}",
        )
        # The exact chat template and re-tokenized model output are checked at replay.
        history[role] = history.get(role, 0) + step["input_tokens"] + output
        _require(history[role] <= limit, f"context budget exceeded: {name} {role}")
        if end:
            del history[role]

    check("P", "init", 0, spec.PARENT_CONTEXT)
    for wave in range(1, waves + 1):
        suffix = str(wave) if waves > 1 else ""
        children = [role + suffix for role in "BCDE"]
        for role in children:
            check(role, "start", wave, spec.CHILD_CONTEXT)
        check("A" + suffix, "return", wave, spec.EARLY_RETURN_CONTEXT, end=True)
        check("P", "resume", wave, spec.RESUME_INPUT[waves])
        for role in children:
            check(role, "finish", wave, spec.CHILD_FOLLOWUP, end=True)
    check("P", "summary", waves, spec.SUMMARY_INPUT[waves], end=True)
    _require(
        not history and next(steps, None) is None,
        f"invalid subagent cache priority ending: {name}",
    )


def verify(manifest, files, *, deep=False):
    raw = files[spec.ASSET]["tokenizer_json"]
    recipe = files[f"generation/{spec.SCENARIO}.json"]
    _require(
        text_digest(raw) == recipe["tokenizer_sha256"], "tokenizer digest mismatch"
    )
    _require(
        manifest["tokenizer_profiles"] == [spec.PROFILE], "invalid tokenizer profile"
    )
    _require(
        manifest.get("trace_format", spec.TRACE_FORMAT) == spec.TRACE_FORMAT,
        "invalid subagent cache priority trace format",
    )
    _require(
        recipe["waves"] == list(spec.WAVES)
        and recipe["parent"] == list(spec.PARENT_OUTPUTS)
        and recipe["child"] == list(spec.CHILD_OUTPUTS)
        and recipe["samples"] == spec.SAMPLES
        and recipe["seed"] == manifest["seed"],
        "invalid subagent cache priority recipe",
    )
    referenced = recipe.get("prompt_storage") == "content_ref"
    _require(
        "prompt_storage" not in recipe or (referenced and "source" in recipe),
        "invalid prompt storage",
    )
    used = set()
    snapshot, sources = None, None
    if "source" in recipe:
        source = recipe["source"]
        snapshot = files[source["resource"]]
        _require(
            source["resource"] == f"resources/{content_digest(snapshot)[7:]}.json",
            "invalid snapshot digest",
        )
        used.add(source["resource"])
        sources = {issue["instance_id"] for issue in validate_snapshot(snapshot)}
        _require(
            source["dataset"] == "SWE-bench Verified"
            and source["revision"] == snapshot["revision"],
            "invalid source snapshot",
        )
    coverage = files["coverage.json"]
    _require(
        coverage["blocks"] == spec.KV_BLOCKS
        and coverage["block_size"] == spec.KV_BLOCK_TOKENS
        and coverage["model_limit"] == spec.KV_BLOCKS * spec.KV_BLOCK_TOKENS,
        "invalid subagent cache priority budget",
    )
    ids = coverage["cases"]
    inventory = {key for key in files if key.startswith("workloads/")}
    _require(
        len(set(ids)) == len(ids) == spec.CASE_COUNT
        and inventory == {f"workloads/{name}.json" for name in ids}
        and manifest["counts"] == {spec.SCENARIO: spec.CASE_COUNT},
        "invalid subagent cache priority matrix",
    )
    # Use the packaged vocabulary even in ordinary validation. Only deep mode
    # additionally verifies deterministic seed-to-text reconstruction.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(raw)

    # Reuse bodies, prefixes and joined prompts across output budgets. The
    # largest group has 3 samples × 32 steps, with up to 3 strings per step.
    @lru_cache(maxsize=512)
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    for waves, parent, child in product(
        spec.WAVES, spec.PARENT_OUTPUTS, spec.CHILD_OUTPUTS
    ):
        group = f"resume{waves}.parent{parent}.child{child}"
        lengths = set()
        for sample in range(1, spec.SAMPLES + 1):
            key = f"workloads/{group}.sample{sample:02}.json"
            _require(key in inventory, f"missing subagent cache priority case: {key}")
            case = _resolve_case(files[key], files, used, referenced)
            _verify_case(
                case,
                group,
                waves,
                parent,
                child,
                sample,
                coverage["model_limit"],
                count,
                sources,
            )
            lengths.add(tuple(step["input_tokens"] for step in case["steps"]))
        _require(len(lengths) == 1, f"unequal input lengths: {group}")
    if referenced:
        _require(
            used == {key for key in files if key.startswith("resources/")},
            "unreferenced resource",
        )
    if deep:
        expected, *_ = compile_cases(
            raw, manifest["seed"], snapshot, inline=not referenced
        )
        _require(expected == files, "subagent cache priority reconstruction mismatch")
