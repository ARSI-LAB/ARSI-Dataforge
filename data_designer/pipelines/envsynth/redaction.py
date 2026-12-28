"""Central redaction for user-data paths before freezing or agent retrieval."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Sequence

_REDACTED_PATH = "<redacted-path>"

PATH_KEYS = frozenset(
    {
        "absolute_path",
        "absolutePath",
        "assetDir",
        "assetRoot",
        "expertEvidencePath",
        "inputPath",
        "manifestOutDir",
        "outputDir",
        "path_ref",
        "pathRef",
        "regulationPaths",
        "relativeRef",
        "seedManifestPath",
        "source_file",
        "source_path",
        "sourceFile",
        "sourcePath",
        "sourcePaths",
        "storePath",
    }
)

# Host filesystem spellings are redacted even when they appear in free text.
# Virtual-environment paths such as /report.md are intentionally left alone;
# callers that know their virtual workspace can additionally pass allowed_paths.
_BACKSLASH = re.escape("\\")
_HOST_PATH_PATTERNS = (
    re.compile(
        r"(?<![\w])[A-Za-z]:" + "[" + _BACKSLASH + "/]" + r"[^\s\"'<>|`;]+"
    ),
    re.compile(
        r"(?<![\w])"
        + _BACKSLASH
        + _BACKSLASH
        + r"[A-Za-z0-9._$-]+(?:"
        + _BACKSLASH
        + r"[^\s\\\"'<>|`;]+)+"
    ),
    re.compile(
        r"(?<![\w:])/(?:home|Users|root|mnt|tmp|var|opt|etc|srv|private|data|Volumes)/"
        # Backslash is excluded so a declared virtual path embedded in
        # serialized JSON (\"...\") matches exactly instead of swallowing
        # the escape and corrupting the surrounding document.
        r"(?:[^\s\"'<>|\\`;]+)"
    ),
)


def _matches_allowed(path: str, allowed_paths: Sequence[str]) -> bool:
    normalized = path.rstrip("/")
    if not normalized:
        return False
    for allowed in allowed_paths:
        if not isinstance(allowed, str) or not allowed.startswith("/"):
            continue
        if allowed == "/":
            # The virtual root is a cwd, not a blanket allow-list.
            continue
        declared = allowed.rstrip("/")
        if (
            normalized == declared
            or normalized.startswith(declared + "/")
            # An ancestor directory of a declared virtual path is itself
            # virtual (e.g. /data/evidence/<task>/ referenced in a goal).
            or declared.startswith(normalized + "/")
        ):
            return True
    return False


def redact_text(value: str, *, allowed_paths: Sequence[str] = ()) -> str:
    """Redact host-looking paths while preserving declared virtual paths."""
    if not isinstance(value, str):
        return value
    result = value
    for pattern in _HOST_PATH_PATTERNS:
        def replace(match: re.Match[str]) -> str:
            path = match.group(0)
            return path if _matches_allowed(path, allowed_paths) else _REDACTED_PATH

        result = pattern.sub(replace, result)
    return result


def _splice_json_literals(text: str, allowed_paths: Sequence[str]) -> str:
    """Redact decoded JSON string literals in place, preserving other bytes.

    Only literals whose decoded content actually changes are re-encoded; every
    other literal keeps its original spelling, so files with no host paths come
    out byte-identical (formatting, key order and escapes are untouched).
    """
    pieces: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    break
                j += 1
            literal = text[i : j + 1]
            decoded = json.loads(literal)
            redacted = redact_text(decoded, allowed_paths=allowed_paths)
            pieces.append(
                json.dumps(redacted, ensure_ascii=True)
                if redacted != decoded
                else literal
            )
            i = j + 1
        else:
            j = i
            while j < n and text[j] != '"':
                j += 1
            pieces.append(text[i:j])
            i = j
    return "".join(pieces)


def redact_json_text(
    text: str, *, allowed_paths: Sequence[str] = (), jsonl: bool = False
) -> str:
    """Redact host paths in serialized JSON without corrupting escaped content.

    Host-path regexes must run on DECODED string content, not on the serialized
    text: a YAML key such as ``node-b:`` followed by a newline serializes to
    ``b:\\n`` and the drive-letter pattern would otherwise eat the escape and the
    next key. The document is validated first (fail closed on malformed JSON),
    then each string literal is decoded, redacted and spliced back only if it
    changed.
    """
    if jsonl:
        for line in text.split("\n"):
            if line.strip():
                json.loads(line)
    else:
        json.loads(text)
    return _splice_json_literals(text, allowed_paths)


def redact(value: Any, *, allowed_paths: Sequence[str] = ()) -> Any:
    """Recursively drop path-carrying keys and redact host paths in strings."""
    if isinstance(value, dict):
        return {
            key: redact(item, allowed_paths=allowed_paths)
            for key, item in value.items()
            if key not in PATH_KEYS and item is not None and item != ""
        }
    if isinstance(value, list):
        return [redact(item, allowed_paths=allowed_paths) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item, allowed_paths=allowed_paths) for item in value)
    if isinstance(value, str):
        return redact_text(value, allowed_paths=allowed_paths)
    return value


def sanitize_source(source: Any, *, allowed_paths: Sequence[str] = ()) -> Dict[str, Any]:
    return (
        redact(source, allowed_paths=allowed_paths)
        if isinstance(source, dict)
        else {}
    )


def sanitize_record(record: Any, *, allowed_paths: Sequence[str] = ()) -> Dict[str, Any]:
    return (
        redact(record, allowed_paths=allowed_paths)
        if isinstance(record, dict)
        else {}
    )


def sanitize_draft(draft: Any, *, allowed_paths: Sequence[str] = ()) -> Dict[str, Any]:
    return (
        redact(draft, allowed_paths=allowed_paths)
        if isinstance(draft, dict)
        else {}
    )


__all__ = [
    "PATH_KEYS",
    "redact",
    "redact_json_text",
    "redact_text",
    "sanitize_draft",
    "sanitize_record",
    "sanitize_source",
]
