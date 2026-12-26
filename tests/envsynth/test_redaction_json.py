"""Regression tests for JSON-aware package redaction (Task 10/T8).

The expert review of build A found that host-path regexes run over the
already-serialized JSON text corrupt decoded content: a YAML key ``node-b:``
followed by a newline becomes ``b:\\n`` once JSON-escaped, and the drive-letter
pattern eats the escape plus the following key. These tests pin the corrected
behavior: redact DECODED string literals, preserve bytes for non-hits, and keep
allowlisted virtual paths that carry trailing prose punctuation.
"""

from __future__ import annotations

import json

import pytest

from data_designer.pipelines.envsynth.package import (
    EnvPackageError,
    _redact_package_text,
)
from data_designer.pipelines.envsynth.redaction import redact_text
from data_designer.pipelines.envsynth.serialization import json_bytes, jsonl_bytes


_RETRY_CACHE = (
    "# clusterd retry cache snapshot (node-b)\n"
    "cacheScope: previous cycle cached\n"
    "linkdownSwitchFault:\n"
    "  node-b:\n"
    '    AssembledFaultCode: "EZ9999"\n'
    "    alarmAgeSeconds: 210\n"
    "linkdownTimeout: 180\n"
)


def _decode_jsonl(data: bytes) -> list[dict]:
    return [
        json.loads(line)
        for line in data.decode("utf-8").splitlines()
        if line.strip()
    ]


def test_jsonl_yaml_key_ending_in_drive_letter_survives():
    # The expert's exact repro: fs snapshot row whose content has `node-b:`.
    files = {
        "fs/snapshot.jsonl": jsonl_bytes(
            [
                {
                    "path": "/data/evidence/t/logs/retry-cache.txt",
                    "content": _RETRY_CACHE,
                }
            ]
        )
    }
    allowed = ("/data/evidence/t/logs/retry-cache.txt",)
    out = _redact_package_text(files, allowed)
    rows = _decode_jsonl(out["fs/snapshot.jsonl"])
    assert rows[0]["content"] == _RETRY_CACHE
    assert "node-b:\n" in rows[0]["content"]
    assert "<redacted-path>" not in rows[0]["content"]


def test_replay_stdout_yaml_key_survives():
    files = {
        "replay/replay.jsonl": jsonl_bytes(
            [
                {
                    "command": "cat /data/evidence/t/logs/retry-cache.txt",
                    "stdout": _RETRY_CACHE,
                    "cwd": "/data/evidence/t",
                }
            ]
        )
    }
    allowed = ("/data/evidence/t/logs/retry-cache.txt",)
    out = _redact_package_text(files, allowed)
    rows = _decode_jsonl(out["replay/replay.jsonl"])
    assert rows[0]["stdout"] == _RETRY_CACHE
    assert "<redacted-path>" not in rows[0]["stdout"]


def test_host_drive_path_inside_json_content_is_redacted():
    content = "see C:\\Users\\ops\\secret.log for details\n"
    files = {"fs/snapshot.jsonl": jsonl_bytes([{"content": content}])}
    out = _redact_package_text(files, ())
    decoded = _decode_jsonl(out["fs/snapshot.jsonl"])[0]["content"]
    assert "<redacted-path>" in decoded
    assert "C:\\Users" not in decoded


def test_unc_host_path_inside_json_content_is_redacted():
    # Previously missed: serialized UNC doubles the backslashes so the raw-text
    # UNC pattern never matched. Decoded-content redaction must catch it.
    content = "dump at \\\\fileserver\\share\\dump.bin now\n"
    files = {"fs/snapshot.jsonl": jsonl_bytes([{"content": content}])}
    out = _redact_package_text(files, ())
    decoded = _decode_jsonl(out["fs/snapshot.jsonl"])[0]["content"]
    assert "<redacted-path>" in decoded
    assert "fileserver" not in decoded


def test_goal_evidence_root_phrase_with_trailing_punctuation_survives():
    goal = "证据根目录 `/data/evidence/fault.x.001`; 开始诊断"
    allowed = ("/data/evidence/fault.x.001/logs/a.txt",)
    assert redact_text(goal, allowed_paths=allowed) == goal


def test_host_path_with_trailing_backtick_still_redacted():
    text = "`C:\\Users\\x\\y`"
    out = redact_text(text, allowed_paths=())
    assert "<redacted-path>" in out
    assert "C:\\Users" not in out
    # The surrounding backticks are prose, not part of the path.
    assert out == "`<redacted-path>`"


def test_byte_stability_for_non_hit_json_and_jsonl():
    pretty = json_bytes({"msg": 'héllo "world"', "n": 42, "arr": [1, 2, 3]})
    compact = jsonl_bytes([{"a": 1, "b": "héllo"}, {"a": 2, "b": "wörld"}])
    files = {"env_spec.json": pretty, "fs/snapshot.jsonl": compact}
    out = _redact_package_text(files, ())
    assert out["env_spec.json"] == pretty
    assert out["fs/snapshot.jsonl"] == compact


def test_non_json_text_behavior_unchanged():
    files = {
        "README.md": b"host C:\\Users\\x\\y and virtual /data/evidence/t/a.txt\n",
    }
    allowed = ("/data/evidence/t/a.txt",)
    out = _redact_package_text(files, allowed)
    text = out["README.md"].decode("utf-8")
    assert "<redacted-path>" in text
    assert "C:\\Users" not in text
    assert "/data/evidence/t/a.txt" in text


def test_malformed_json_fails_closed():
    files = {"bad.json": b"{not valid json"}
    with pytest.raises(EnvPackageError):
        _redact_package_text(files, ())


def test_malformed_jsonl_line_fails_closed():
    files = {"bad.jsonl": b'{"a": 1}\n{broken\n'}
    with pytest.raises(EnvPackageError):
        _redact_package_text(files, ())


def test_jsonl_row_with_raw_unicode_line_separator_is_valid():
    # Independent review (Important): str.splitlines() splits on U+2028/U+2029/
    # U+0085, but JSONL records separate only on "\n". The serializer emits these
    # raw (ensure_ascii=False), so validation must split on "\n", not splitlines.
    content = "alpha\u2028beta\u2029gamma\u0085delta\n"
    files = {"fs/snapshot.jsonl": jsonl_bytes([{"content": content}])}
    out = _redact_package_text(files, ())
    lines = [
        line
        for line in out["fs/snapshot.jsonl"].decode("utf-8").split("\n")
        if line.strip()
    ]
    assert len(lines) == 1
    assert json.loads(lines[0])["content"] == content


def test_changed_literal_does_not_emit_raw_line_separator():
    # A changed literal must be re-encoded with ensure_ascii=True so an escaped
    # \u2028 is not turned into a raw U+2028 that breaks splitlines() consumers.
    content = "path C:\\Users\\x\\y and sep \u2028 end"
    raw = (
        json.dumps(
            {"content": content},
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    files = {"fs/snapshot.jsonl": raw}
    out = _redact_package_text(files, ())
    text = out["fs/snapshot.jsonl"].decode("utf-8")
    assert "\u2028" not in text  # no RAW line separator introduced
    assert "\\u2028" in text  # escaped form preserved
    decoded = json.loads(text.split("\n")[0])["content"]
    assert "<redacted-path>" in decoded
    assert "C:\\Users" not in decoded


def test_changed_literal_with_lone_surrogate_encodes_safely():
    # ensure_ascii=True escapes a lone surrogate instead of raising
    # UnicodeEncodeError on UTF-8 encode (review Minor 1, subsumed by the fix).
    content = "host C:\\Users\\x and lone \ud800 surrogate"
    raw = (
        json.dumps(
            {"content": content},
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    files = {"fs/snapshot.jsonl": raw}
    out = _redact_package_text(files, ())  # must not raise UnicodeEncodeError
    decoded = json.loads(out["fs/snapshot.jsonl"].decode("utf-8").split("\n")[0])[
        "content"
    ]
    assert "<redacted-path>" in decoded
