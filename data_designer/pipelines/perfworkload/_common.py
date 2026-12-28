"""Shared constants, validation, and JSON I/O for workload packages."""

import json

ENV_SCHEMA = "agent-perf-env-v1"
JOB_SCHEMA = "dataforge-workload-job-v1"
DEFAULT_SEED = 20261124
FORBIDDEN = {
    "agent_hint",
    "session_id",
    "parent_session_id",
    "lifecycle",
    "reuse",
    "retention",
    "context_management",
    "priority",
    "scheduling",
    "placement",
    "routing",
    "cache_policy",
    "eviction_policy",
    "ttl",
    "tier",
    "fallback",
    "agent_hint_usage",
    "hint",
    "prefill",
    "offload",
    "evict",
    "metrics",
    "ttft",
    "throughput",
    "latency_slo",
    "reference_script",
    "replay",
    "action_sequence",
    "ground_truth_action_sequence",
    "manage_request",
    "osl",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_fields(value):
    if isinstance(value, dict):
        forbidden = FORBIDDEN.intersection(value)
        _require(not forbidden, f"forbidden_field: {sorted(forbidden)}")
        for child in value.values():
            _check_fields(child)
    elif isinstance(value, list):
        for child in value:
            _check_fields(child)


def _read(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"expected JSON object: {path.name}")
    _check_fields(value)
    return value


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    formatted = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    path.write_bytes((formatted + "\n").encode("utf-8"))


def _only_keys(value, allowed, where):
    unexpected = value.keys() - set(allowed.split())
    _require(not unexpected, f"unsupported fields in {where}: {sorted(unexpected)}")


def _seconds(value, name, maximum):
    _require(
        type(value) in (int, float) and 0 < value <= maximum,
        f"{name} must be greater than 0 and at most {maximum}",
    )
    return float(value)


def _text(value, name):
    _require(isinstance(value, str) and value.strip(), f"{name} must be a nonempty string")
    return value


def _truncate(text, limit, count, marker="\n[truncated]"):
    """Keep the longest prefix of text that fits the token limit."""
    if count(text) <= limit:
        return text
    _require(limit > 0, "truncation limit must be positive")
    _require(count(marker) <= limit, "truncation limit is too small for its marker")
    low, high = 0, len(text)
    while high - low > 1:
        middle = (low + high) // 2
        if count(text[:middle] + marker) <= limit:
            low = middle
        else:
            high = middle
    result = text[:low].rstrip() + marker
    while low > 0 and count(result) > limit:
        low -= 1
        result = text[:low].rstrip() + marker
    return result
