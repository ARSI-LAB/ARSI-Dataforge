"""Check deterministic regeneration without downloading production weights."""

import json
from pathlib import Path

import pytest
from base.provenance import file_digest
from data_designer.pipelines.perfworkload.api import load_workload_set
from data_designer.pipelines.perfworkload.prepare import prepare_controlled
from data_designer.pipelines.perfworkload.subagent_cache_priority import profile, verify
from data_designer.pipelines.perfworkload.subagent_cache_priority.issues import issue_prompts
from tokenizers import Tokenizer, models, pre_tokenizers


def test_snapshot_must_cover_the_last_offset_in_every_sample():
    path = Path(profile.__file__).with_name("swebench_verified.json")
    snapshot = json.loads(path.read_bytes())
    issues = snapshot["swebench_verified"]
    # Offset 150 needs 151 issues per sample. Only the last pool is short.
    snapshot["swebench_verified"] = issues[: 151 * profile.SAMPLES - 1]
    with pytest.raises(ValueError, match="at least 151 SWE-bench issues"):
        issue_prompts(snapshot, profile.DEFAULT_SEED, None)
    snapshot["swebench_verified"] = issues[: 151 * profile.SAMPLES]
    assert callable(issue_prompts(snapshot, profile.DEFAULT_SEED, None))


def test_regenerate(tmp_path, monkeypatch):
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    a, b = tmp_path / "a", tmp_path / "b"
    with pytest.raises(ValueError, match="Unexpected tokenizer"):
        prepare_controlled(a, path)
    assert not a.exists()
    monkeypatch.setattr(profile, "TOKENIZER_SHA256", file_digest(path))
    prepare_controlled(a, path)
    prepare_controlled(b, path)
    assert (a / "env.json").read_bytes() == (b / "env.json").read_bytes()
    ids = json.loads((a / "coverage.json").read_bytes())["cases"]
    assert len(set(ids)) == 54
    _, data = load_workload_set(a)
    refs = []
    for name in ids:
        case = json.loads((a / "workloads" / f"{name}.json").read_bytes())
        for step in case["steps"]:
            assert not {"text", "source_ids", "block"}.intersection(step)
            ref = step["content_ref"]
            refs.append(ref)
            resource = data[f"resources/{ref[7:]}.json"]
            assert resource["source_ids"]
            text = step["prefix"] + resource["content"]
            assert len(tok.encode(text).ids) == step["input_tokens"]
    assert len(set(refs)) < len(refs) == 1188
    with pytest.raises(FileExistsError):
        prepare_controlled(a, path)

    manifest, files = load_workload_set(a)
    files[f"workloads/{ids[0]}.json"]["steps"][1]["output"] = 512
    with pytest.raises(ValueError, match="invalid subagent cache priority case"):
        verify(manifest, files)

    for field, value in [
        ("group", "invalid"),
        ("sample", 999),
        ("parent_output", 1024),
    ]:
        manifest, files = load_workload_set(a)
        files[f"workloads/{ids[0]}.json"][field] = value
        with pytest.raises(ValueError, match="metadata"):
            verify(manifest, files)

    for field, value in [("last", False), ("stage", "resume"), ("input_tokens", 50000)]:
        manifest, files = load_workload_set(a)
        files[f"workloads/{ids[0]}.json"]["steps"][5][field] = value
        with pytest.raises(
            ValueError, match="invalid subagent cache priority case|budget exceeded"
        ):
            verify(manifest, files)
    manifest, files = load_workload_set(a)
    assert manifest.pop("trace_format") == {
        "prompt_block_tokens": 64,
        "children_per_wave": 5,
    }
    verify(manifest, files, deep=True)
    files["coverage.json"]["cases"][0] = ids[1]
    with pytest.raises(ValueError, match="matrix"):
        verify(manifest, files)


def test_block_tokens_are_not_whitespace_words(tmp_path, monkeypatch):
    # Whitespace() also splits punctuation. Each "x!" encodes to two tokens.
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    package = tmp_path / "package"
    monkeypatch.setattr(profile, "TOKENIZER_SHA256", file_digest(path))
    prepare_controlled(package, path)
    manifest, files = load_workload_set(package)
    name = files["coverage.json"]["cases"][0]
    step = files[f"workloads/{name}.json"]["steps"][0]
    path = f"resources/{step['content_ref'][7:]}.json"
    resource = files[path]
    original = resource["content"]
    assert resource["source_ids"] and "[" + resource["source_ids"][0] + "]" in original
    assert len(tok.encode(original).ids) == step["size"]
    assert len(original.split()) != step["size"]
    resource["content"] += " x!"
    with pytest.raises(ValueError, match="resource digest"):
        verify(manifest, files)
    resource["content"] = original
    step["input_tokens"] += 1
    with pytest.raises(ValueError, match="token count"):
        verify(manifest, files)
