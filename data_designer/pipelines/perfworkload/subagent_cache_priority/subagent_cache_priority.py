"""Build deterministic, equal-length parent and child conversations."""

import json
import random
from itertools import product
from pathlib import Path

from base.provenance import content_digest

from .._common import JOB_SCHEMA, _require
from ..tokenization import local_path, text_digest
from . import profile
from .issues import issue_prompts
from .profile import ASSET, PROFILE, SCENARIO

REALIZATION = "harness_behavior"
CAPABILITIES = ["prefix caching", "session continuation", "KV retention priority"]


def build_case(waves, parent, child):
    steps = []

    def add(role, size, stage, wave, last=False):
        steps.append(
            {
                "role": role,
                "size": size,
                "stage": stage,
                "wave": wave,
                "last": last,
                "output": parent if role == "P" else child,
            }
        )

    add("P", profile.PARENT_CONTEXT, "init", 0)
    for wave in range(1, waves + 1):
        suffix = str(wave) if waves > 1 else ""
        for role in "BCDE":
            add(role + suffix, profile.CHILD_CONTEXT, "start", wave)
        add("A" + suffix, profile.EARLY_RETURN_CONTEXT, "return", wave, True)
        add("P", profile.RESUME_INPUT[waves], "resume", wave)
        for role in "BCDE":
            add(role + suffix, profile.CHILD_FOLLOWUP, "finish", wave, True)

    add("P", profile.SUMMARY_INPUT[waves], "summary", waves, True)
    return {
        "waves": waves,
        "complete": True,
        "parent_output": parent,
        "child_output": child,
        "steps": steps,
    }


def _legacy_prompts(case, seed, tokenizer):
    """Use independent deterministic streams so selection order cannot change a case."""

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    rng = random.Random(f"{seed}:{case['id']}")
    width = profile.PROMPT_BLOCK_TOKENS
    for step in case["steps"]:
        prefix = f"review {case['sample']} {step['role']}"
        block = (
            profile.WORDS[0] * width
            if case["sample"] == 1
            else "".join(rng.choices(profile.WORDS, k=width))
        )
        repeats, remainder = divmod(step["size"], width)
        expected = count(prefix) + step["size"]
        _require(
            not remainder
            and count(block) == width
            and count(prefix + block * repeats) == expected,
            f"token mismatch: {case['id']} {step['role']}",
        )
        step.update(prefix=prefix, block=block, input_tokens=expected)


def _store_resources(steps, files):
    for step in steps:
        resource = {"content": step.pop("text"), "source_ids": step.pop("source_ids")}
        ref = content_digest(resource)
        files.setdefault(f"resources/{ref[7:]}.json", resource)
        step["content_ref"] = ref


def compile_cases(raw, seed, snapshot=None, *, inline=False):
    import tokenizers

    _require(
        tokenizers.__version__ == profile.TOKENIZERS_VERSION,
        f"expected tokenizers {profile.TOKENIZERS_VERSION}",
    )
    tokenizer = tokenizers.Tokenizer.from_str(raw)
    recipe = {
        "seed": seed,
        "tokenizer_sha256": text_digest(raw),
        "tokenizers": tokenizers.__version__,
        "samples": profile.SAMPLES,
        "model": "Qwen3-4B-Instruct-2507",
        "parent": list(profile.PARENT_OUTPUTS),
        "child": list(profile.CHILD_OUTPUTS),
        "waves": list(profile.WAVES),
    }
    populate = None
    if snapshot is not None:
        populate = issue_prompts(snapshot, seed, tokenizer)
        resource = snapshot
        if not inline:
            recipe["prompt_storage"] = "content_ref"
        recipe["source"] = {
            "dataset": "SWE-bench Verified",
            "revision": snapshot["revision"],
            "resource": f"resources/{content_digest(resource)[7:]}.json",
        }
    else:
        resource = {"words": list(profile.WORDS)}
    files = {
        ASSET: {"profile_id": PROFILE, "tokenizer_json": raw},
        f"generation/{SCENARIO}.json": recipe,
        f"resources/{content_digest(resource)[7:]}.json": resource,
    }
    ids = []
    for waves, parent, child in product(
        recipe["waves"], recipe["parent"], recipe["child"]
    ):
        group = f"resume{waves}.parent{parent}.child{child}"
        for sample in range(1, recipe["samples"] + 1):
            name = f"{group}.sample{sample:02}"
            case = build_case(waves, parent, child)
            case.update(id=name, group=group, sample=sample)
            if populate is None:
                _legacy_prompts(case, seed, tokenizer)
            else:
                populate(case)
                if not inline:
                    _store_resources(case["steps"], files)
            ids.append(name)
            files[f"workloads/{name}.json"] = case
    files["coverage.json"] = {
        "cases": ids,
        "model_limit": profile.KV_BLOCKS * profile.KV_BLOCK_TOKENS,
        "blocks": profile.KV_BLOCKS,
        "block_size": profile.KV_BLOCK_TOKENS,
    }
    return files, len(ids), [PROFILE], {"trace_format": profile.TRACE_FORMAT.copy()}


def build_files(job, root):
    _require(
        job["schema_version"] == JOB_SCHEMA
        and job["scenarios"] == {SCENARIO: {"enabled": True}},
        "expected a single enabled subagent cache priority scenario",
    )
    raw = local_path(root, job["input"]["tokenizer_file"]).read_bytes().decode("utf-8")
    digest = text_digest(raw)
    _require(
        digest == profile.TOKENIZER_SHA256,
        f"Unexpected tokenizer for {PROFILE}. Expected {profile.TOKENIZER_SHA256}, got {digest}",
    )
    snapshot = json.loads(
        Path(__file__).with_name("swebench_verified.json").read_bytes()
    )
    return compile_cases(raw, job["seed"], snapshot)
