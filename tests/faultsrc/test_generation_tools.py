"""Generation foundation contracts: request, ruleset, and workspace."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import threading
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from setuptools.config.pyprojecttoml import read_configuration

import data_designer.pipelines.faultsrc.generation.workspace as workspace_module
import data_designer.pipelines.faultsrc.recipe as recipe_module
from data_designer.pipelines.faultsrc.generation import (
    GenerationRequest,
    canonical_digest,
    create_workspace,
    load_ruleset,
)
from data_designer.pipelines.faultsrc.generation.tools import (
    candidate_record,
    generation_status,
    generation_source_scope,
    pack_compile,
    scenario_validate,
    write_generation_manifest,
)
from data_designer.pipelines.faultsrc.scenario_data import (
    scenario_from_dict,
    scenario_to_dict,
)
from tests.faultsrc.fixtures import identifiable_scenario, make_spec


RULESET_ID = "ascend-faultsrc-modeling-rules"
RULESET_VERSION = "1"
GENERATION_PACKAGE = "data_designer.pipelines.faultsrc.generation"
SCENARIOS_PACKAGE = "data_designer.pipelines.faultsrc.scenarios"


def _request_payload() -> dict:
    return {
        "schema_version": 1,
        "request_id": "ascend-faultsrc-generation-001",
        "seed": 42,
        "ruleset": {"id": RULESET_ID, "version": RULESET_VERSION},
        "source": {
            "pins_path": "scenarios/data/pins.json",
            "checkout_roots": {"cann/hccl": "/src/hccl"},
            "repositories": ["cann/hccl"],
        },
        "scope": {
            "families": ["execution-sync", "build-handshake"],
            "components": ["runtime", "hccl"],
            "domains": ["D3", "D1"],
            "scene_target_size": 20,
            "difficulty_mix": {"L1": 0.35, "L2": 0.45, "L3": 0.2},
            "ambiguity_fraction": 0.1,
        },
    }


def _reverse_top_level_keys(value: dict) -> dict:
    return {key: value[key] for key in reversed(value)}


def test_pyproject_package_data_includes_generation_rules():
    repo_root = Path(__file__).resolve().parents[2]
    configuration = read_configuration(repo_root / "pyproject.toml")
    package_data = configuration["tool"]["setuptools"]["package-data"]

    patterns = package_data.get(GENERATION_PACKAGE, [])
    assert "rules/**/*.json" in patterns
    package_root = repo_root / GENERATION_PACKAGE.replace(".", "/")
    discovered = list(package_root.glob("rules/**/*.json"))
    assert any(path.name == f"v{RULESET_VERSION}.json" for path in discovered)

    scenario_patterns = package_data.get(SCENARIOS_PACKAGE, [])
    scenario_root = repo_root / SCENARIOS_PACKAGE.replace(".", "/")
    assert "data/initial/*.json" in scenario_patterns
    assert "initial_spec_extensions.json" in scenario_patterns
    assert list(scenario_root.glob("data/initial/*.json"))
    assert (scenario_root / "initial_spec_extensions.json").is_file()


def test_generation_request_normalizes_set_like_fields():
    request = GenerationRequest.from_mapping(_request_payload())

    normalized = request.to_mapping()
    assert normalized["scope"]["families"] == [
        "build-handshake",
        "execution-sync",
    ]
    assert normalized["scope"]["components"] == ["hccl", "runtime"]
    assert normalized["scope"]["domains"] == ["D1", "D3"]
    assert normalized["source"]["repositories"] == ["cann/hccl"]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("request_id",), "../escape", "request_id"),
        (("seed",), True, "seed"),
        (("scope", "families"), ["build-handshake", "build-handshake"], "families"),
        (("scope", "scene_target_size"), 0, "scene_target_size"),
        (("scope", "ambiguity_fraction"), 1.1, "ambiguity_fraction"),
        (("source", "repositories"), ["cann/runtime"], "checkout_roots"),
    ],
)
def test_generation_request_rejects_invalid_values(path, value, message):
    payload = _request_payload()
    target = payload
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value

    with pytest.raises(ValueError, match=message):
        GenerationRequest.from_mapping(payload)


@pytest.mark.parametrize(
    ("difficulty_mix", "message"),
    [
        ({"L1": 0.5, "L2": 0.4}, "sum"),
        ({"L1": -0.1, "L2": 0.7, "L3": 0.4}, "difficulty_mix"),
        ({"L1": 0.5, "L9": 0.5}, "difficulty_mix"),
    ],
)
def test_generation_request_rejects_invalid_difficulty_mix(
    difficulty_mix, message
):
    payload = _request_payload()
    payload["scope"]["difficulty_mix"] = difficulty_mix

    with pytest.raises(ValueError, match=message):
        GenerationRequest.from_mapping(payload)


def test_generation_request_digest_is_stable_across_mapping_and_set_order():
    first = GenerationRequest.from_mapping(_request_payload())
    payload = _reverse_top_level_keys(_request_payload())
    payload["scope"]["families"] = list(reversed(payload["scope"]["families"]))
    payload["scope"]["components"] = list(reversed(payload["scope"]["components"]))
    payload["scope"]["domains"] = list(reversed(payload["scope"]["domains"]))
    second = GenerationRequest.from_mapping(payload)

    first_digest = canonical_digest(first.to_mapping())
    second_digest = canonical_digest(second.to_mapping())

    assert first_digest == second_digest
    assert len(first_digest) == 64
    int(first_digest, 16)


def test_generation_request_nested_state_is_deeply_immutable_and_json_safe():
    request = GenerationRequest.from_mapping(_request_payload())

    with pytest.raises(TypeError):
        request.source["pins_path"] = "../escape"
    with pytest.raises(AttributeError):
        request.scope["families"].append("unknown-family")

    exposed = request.to_mapping()
    exposed["source"]["pins_path"] = "../escape"
    exposed["scope"]["families"].append("unknown-family")
    assert request.source["pins_path"] == "scenarios/data/pins.json"
    assert request.scope["families"] == (
        "build-handshake",
        "execution-sync",
    )
    assert json.loads(
        json.dumps(request.to_mapping(), ensure_ascii=False)
    )["source"]["pins_path"] == "scenarios/data/pins.json"


def test_canonical_digest_uses_compact_sorted_utf8_json():
    value = {"z": "fault", "a": [2, 1]}
    canonical_bytes = b'{"a":[2,1],"z":"fault"}'

    assert canonical_digest(value) == hashlib.sha256(canonical_bytes).hexdigest()


def test_builtin_ruleset_loads_with_stable_digest():
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)
    second_ruleset, second_digest = load_ruleset(RULESET_ID, RULESET_VERSION)

    assert ruleset["id"] == RULESET_ID
    assert ruleset["version"] == RULESET_VERSION
    assert ruleset["schema_version"] == 1
    assert ruleset == second_ruleset
    assert digest == second_digest == canonical_digest(ruleset)


def test_ruleset_digest_ignores_json_key_order(tmp_path):
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)
    custom_root = tmp_path / "rules"
    target = custom_root / RULESET_ID / f"v{RULESET_VERSION}.json"
    target.parent.mkdir(parents=True)
    target.write_text(
        json.dumps(_reverse_top_level_keys(copy.deepcopy(ruleset)), indent=2)
        + "\n",
        encoding="utf-8",
    )

    custom_ruleset, custom_digest = load_ruleset(
        RULESET_ID, RULESET_VERSION, rules_root=custom_root
    )

    assert custom_ruleset == ruleset
    assert custom_digest == digest


def test_unknown_ruleset_version_is_rejected():
    with pytest.raises(ValueError, match="unknown ruleset version"):
        load_ruleset(RULESET_ID, "999")


def test_ruleset_loader_rejects_identity_mismatch(tmp_path):
    ruleset, _ = load_ruleset(RULESET_ID, RULESET_VERSION)
    ruleset["id"] = "different-ruleset"
    target = tmp_path / "rules" / RULESET_ID / f"v{RULESET_VERSION}.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(ruleset), encoding="utf-8")

    with pytest.raises(ValueError, match="ruleset id"):
        load_ruleset(
            RULESET_ID, RULESET_VERSION, rules_root=tmp_path / "rules"
        )


def test_ruleset_loader_rejects_boolean_schema_version(tmp_path):
    ruleset, _ = load_ruleset(RULESET_ID, RULESET_VERSION)
    ruleset["schema_version"] = True
    target = tmp_path / "rules" / RULESET_ID / f"v{RULESET_VERSION}.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(ruleset), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version"):
        load_ruleset(
            RULESET_ID, RULESET_VERSION, rules_root=tmp_path / "rules"
        )


def test_create_workspace_persists_request_ruleset_and_layout(tmp_path):
    request = GenerationRequest.from_mapping(_request_payload())
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)

    workspace = create_workspace(tmp_path, request, ruleset, digest)

    assert workspace == (
        tmp_path / ".faultsrc-generation" / request.request_id
    )
    assert json.loads((workspace / "request.json").read_text(encoding="utf-8")) == (
        request.to_mapping()
    )
    assert json.loads(
        (workspace / "ruleset.lock.json").read_text(encoding="utf-8")
    ) == {
        "schema_version": 1,
        "ruleset": {"id": RULESET_ID, "version": RULESET_VERSION},
        "digest": digest,
    }
    assert (workspace / "candidates.jsonl").read_bytes() == b""
    assert (workspace / "drafts").is_dir()
    assert (workspace / "validation").is_dir()
    assert (workspace / "bundle" / "packs").is_dir()


def test_create_workspace_is_idempotent_for_the_same_request(tmp_path):
    request = GenerationRequest.from_mapping(_request_payload())
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)

    first = create_workspace(tmp_path, request, ruleset, digest)
    second = create_workspace(tmp_path, request, ruleset, digest)

    assert second == first


def test_create_workspace_preflights_directories_before_writes(tmp_path):
    request = GenerationRequest.from_mapping(_request_payload())
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)
    workspace = tmp_path / ".faultsrc-generation" / request.request_id
    (workspace / "drafts").mkdir(parents=True)
    (workspace / "validation").write_text("not a directory", encoding="utf-8")

    with pytest.raises(ValueError, match="directory"):
        create_workspace(tmp_path, request, ruleset, digest)

    assert not (workspace / "request.json").exists()
    assert not (workspace / "ruleset.lock.json").exists()
    assert not (workspace / "candidates.jsonl").exists()


def test_create_workspace_tolerates_candidates_creation_race(
    tmp_path, monkeypatch
):
    request = GenerationRequest.from_mapping(_request_payload())
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)
    candidates_path = (
        tmp_path
        / ".faultsrc-generation"
        / request.request_id
        / "candidates.jsonl"
    )
    original_open = Path.open

    def racing_open(path, *args, **kwargs):
        if path == candidates_path and args and args[0] == "xb":
            original_open(path, "x").close()
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", racing_open)

    workspace = create_workspace(tmp_path, request, ruleset, digest)

    assert (workspace / "candidates.jsonl").read_bytes() == b""


def test_concurrent_conflicting_initialization_fails_closed(
    tmp_path, monkeypatch
):
    first_request = GenerationRequest.from_mapping(_request_payload())
    second_payload = _request_payload()
    second_payload["seed"] = 43
    second_request = GenerationRequest.from_mapping(second_payload)
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)
    first_write_started = threading.Event()
    allow_first_write = threading.Event()
    original_atomic_write = workspace_module._atomic_write
    outcomes = {}

    def interleaved_atomic_write(path, payload, workspace):
        if (
            path.name == "request.json"
            and threading.current_thread().name == "first-init"
        ):
            first_write_started.set()
            allow_first_write.wait(timeout=10)
        return original_atomic_write(path, payload, workspace)

    monkeypatch.setattr(
        workspace_module, "_atomic_write", interleaved_atomic_write
    )

    def initialize(name, request):
        try:
            outcomes[name] = (
                "ok",
                create_workspace(tmp_path, request, ruleset, digest),
            )
        except Exception as error:
            outcomes[name] = ("error", error)

    first = threading.Thread(
        target=initialize, name="first-init", args=("first", first_request)
    )
    second = threading.Thread(
        target=initialize,
        name="second-init",
        args=("second", second_request),
    )
    first.start()
    assert first_write_started.wait(timeout=10)
    second.start()
    second.join(timeout=10)
    assert not second.is_alive()
    allow_first_write.set()
    first.join(timeout=10)
    assert not first.is_alive()

    successes = {
        name: value
        for (name, (status, value)) in outcomes.items()
        if status == 'ok'
    }
    errors = {
        name: value
        for name, (status, value) in outcomes.items()
        if status == "error"
    }
    assert len(successes) == 1
    assert len(errors) == 1
    assert isinstance(next(iter(errors.values())), ValueError)
    assert "ownership" in str(next(iter(errors.values())))

    owner = next(iter(successes))
    expected = first_request if owner == "first" else second_request
    request_path = next(iter(successes.values())) / "request.json"
    assert json.loads(request_path.read_text(encoding="utf-8")) == (
        expected.to_mapping()
    )


def test_concurrent_same_request_different_ruleset_fails_closed(
    tmp_path, monkeypatch
):
    request = GenerationRequest.from_mapping(_request_payload())
    first_ruleset, first_digest = load_ruleset(RULESET_ID, RULESET_VERSION)
    second_ruleset = copy.deepcopy(first_ruleset)
    second_ruleset["modeling_rules"]["variant"] = "alternate"
    second_digest = canonical_digest(second_ruleset)
    assert second_digest != first_digest
    first_write_started = threading.Event()
    allow_first_write = threading.Event()
    original_atomic_write = workspace_module._atomic_write
    outcomes = {}

    def interleaved_atomic_write(path, payload, workspace):
        if (
            path.name == "request.json"
            and threading.current_thread().name == "first-init"
        ):
            first_write_started.set()
            allow_first_write.wait(timeout=10)
        return original_atomic_write(path, payload, workspace)

    monkeypatch.setattr(
        workspace_module, "_atomic_write", interleaved_atomic_write
    )

    def initialize(name, ruleset, digest):
        try:
            outcomes[name] = (
                "ok",
                create_workspace(tmp_path, request, ruleset, digest),
            )
        except Exception as error:
            outcomes[name] = ("error", error)

    first = threading.Thread(
        target=initialize,
        name="first-init",
        args=("first", first_ruleset, first_digest),
    )
    second = threading.Thread(
        target=initialize,
        name="second-init",
        args=("second", second_ruleset, second_digest),
    )
    first.start()
    assert first_write_started.wait(timeout=10)
    second.start()
    second.join(timeout=10)
    assert not second.is_alive()
    allow_first_write.set()
    first.join(timeout=10)
    assert not first.is_alive()

    successes = {
        name: value
        for (name, (status, value)) in outcomes.items()
        if status == 'ok'
    }
    errors = {
        name: value
        for name, (status, value) in outcomes.items()
        if status == "error"
    }
    assert len(successes) == 1
    assert len(errors) == 1
    assert isinstance(next(iter(errors.values())), ValueError)
    assert "ownership" in str(next(iter(errors.values())))

    owner = next(iter(successes))
    expected_digest = first_digest if owner == "first" else second_digest
    workspace = next(iter(successes.values()))
    lock_payload = json.loads(
        (workspace / "ruleset.lock.json").read_text(encoding="utf-8")
    )
    assert lock_payload["digest"] == expected_digest


def test_create_workspace_rejects_forged_ruleset_digest(tmp_path):
    request = GenerationRequest.from_mapping(_request_payload())
    ruleset, _ = load_ruleset(RULESET_ID, RULESET_VERSION)

    with pytest.raises(ValueError, match="ruleset digest"):
        create_workspace(tmp_path, request, ruleset, "0" * 64)

    assert not (tmp_path / ".faultsrc-generation").exists()


def test_create_workspace_rejects_values_outside_ruleset(tmp_path):
    payload = _request_payload()
    payload["scope"]["families"] = ["unknown-family"]
    request = GenerationRequest.from_mapping(payload)
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)

    with pytest.raises(ValueError, match="ruleset"):
        create_workspace(tmp_path, request, ruleset, digest)

    assert not (tmp_path / ".faultsrc-generation").exists()


def test_create_workspace_revalidates_forged_mutable_request(tmp_path):
    request = GenerationRequest.from_mapping(_request_payload())
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)
    forged = object.__new__(GenerationRequest)
    for field in ("schema_version", "request_id", "seed", "ruleset", "scope"):
        object.__setattr__(forged, field, getattr(request, field))
    escaped_source = request.to_mapping()["source"]
    escaped_source["pins_path"] = "../escape"
    object.__setattr__(forged, "source", escaped_source)

    with pytest.raises(ValueError, match="pins_path"):
        create_workspace(tmp_path, forged, ruleset, digest)

    assert not (tmp_path / ".faultsrc-generation").exists()


def test_create_workspace_rejects_symlinked_generation_root(tmp_path):
    request = GenerationRequest.from_mapping(_request_payload())
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    try:
        (tmp_path / ".faultsrc-generation").symlink_to(
            outside,
            target_is_directory=True,
        )
    except OSError as error:
        pytest.skip(f"symlink creation is unavailable: {error}")

    with pytest.raises(ValueError, match="symlink"):
        create_workspace(tmp_path, request, ruleset, digest)

    assert list(outside.iterdir()) == []


def _create_tools_workspace(
    tmp_path: Path,
    *,
    checkout_roots: dict[str, str] | None = None,
) -> Path:
    payload = _request_payload()
    if checkout_roots is not None:
        payload["source"]["checkout_roots"] = checkout_roots
        payload["source"]["repositories"] = sorted(checkout_roots)
    request = GenerationRequest.from_mapping(payload)
    ruleset, digest = load_ruleset(RULESET_ID, RULESET_VERSION)
    return create_workspace(tmp_path, request, ruleset, digest)


def _git_repo_with_files(
    tmp_path: Path,
    files: dict[str, str] | None = None,
) -> tuple[Path, str]:
    repo = tmp_path / "checkout"
    repo.mkdir()
    subprocess.run(
        [shutil.which("git") or "git", "init", "-q", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    for relative, content in (files or {"src/hccl.cc": "line\n"}).items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), "add", "."],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            shutil.which("git") or "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Generation Tools Test",
            "-c",
            "user.email=generation-tools@example.invalid",
            "commit",
            "-q",
            "-m",
            "fixture",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return repo, commit


def _pin_entries(commit: str) -> dict[str, dict[str, str]]:
    return {
        "cann/hccl": {
            "commit": commit,
            "url": "https://gitcode.com/cann/hccl",
            "license": "CANN Open Software License Agreement Version 2.0",
            "license_evidence_sha256": "0" * 64,
        }
    }


def _candidate_payload(anchor: dict, **overrides) -> dict:
    payload = {
        "candidate_id": "candidate-001",
        "root_type": "peer_process_exit",
        "target": "rank-3",
        "domain": "D1",
        "entry_signal": "EI0006 handshake failure",
        "entry_codes": ["EI0006"],
        "supporting_evidence": ["rank-3 exited before handshake"],
        "counter_evidence": ["rank-3 emitted no timeout"],
        "competing_causes": [
            "rank-2 clock skew",
            "rank-3 timeout",
        ],
        "anchor": anchor,
        "state": "accepted",
    }
    payload.update(overrides)
    return payload


def _fixture_recipe() -> SimpleNamespace:
    return SimpleNamespace(spec_factory=make_spec)


def test_generation_source_scope_returns_workspace_scope_without_catalog(
    tmp_path, monkeypatch
):
    checkout, commit = _git_repo_with_files(tmp_path)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(checkout)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    monkeypatch.setattr(
        recipe_module,
        "load_recipe",
        lambda ref: pytest.fail(f"source scope loaded recipe {ref!r}"),
    )

    scope = generation_source_scope(workspace)

    assert scope["repositories"] == ["cann/hccl"]
    assert scope["commits"] == {"cann/hccl": commit}
    assert scope["checkout_roots"] == {"cann/hccl": str(checkout)}
    assert scope["families"] == ["build-handshake", "execution-sync"]
    assert scope["components"] == ["hccl", "runtime"]
    assert scope["domains"] == ["D1", "D3"]
    assert "gold" not in scope
    assert "oracle" not in scope
    assert "expert_evidence" not in scope


def test_generation_source_scope_rejects_request_mutation(
    tmp_path, monkeypatch
):
    checkout, commit = _git_repo_with_files(tmp_path)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(checkout)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    generation_source_scope(workspace)
    request_path = workspace / "request.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["seed"] = 43
    request_path.write_text(
        json.dumps(request, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="request_digest|ownership"):
        generation_source_scope(workspace)


def test_generation_source_scope_rejects_missing_checkout(tmp_path):
    missing = tmp_path / "missing-checkout"
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(missing)},
    )

    with pytest.raises(ValueError, match="checkout"):
        generation_source_scope(workspace)


def test_generation_source_scope_rejects_checkout_head_mismatch(
    tmp_path, monkeypatch
):
    repo, pinned_commit = _git_repo_with_files(tmp_path)
    (repo / "README.md").write_text("head moved\n", encoding="utf-8")
    subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), "add", "README.md"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            shutil.which("git") or "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Generation Tools Test",
            "-c",
            "user.email=generation-tools@example.invalid",
            "commit",
            "-q",
            "-m",
            "head moved",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(pinned_commit),
    )

    with pytest.raises(ValueError, match="HEAD mismatch"):
        generation_source_scope(workspace)


def test_generation_source_scope_freezes_pins_on_first_use(
    tmp_path, monkeypatch
):
    checkout, commit = _git_repo_with_files(tmp_path)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(checkout)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    first = generation_source_scope(workspace)
    assert first["commits"] == {"cann/hccl": commit}

    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries("b" * 40),
    )
    with pytest.raises(ValueError, match="pins.lock"):
        generation_source_scope(workspace)

    lock = json.loads(
        (workspace / "pins.lock.json").read_text(encoding="utf-8")
    )
    assert lock["pins_path"] == "scenarios/data/pins.json"
    assert len(lock["digest"]) == 64


def test_candidate_record_appends_accepted_anchor_against_pin_commit(
    tmp_path, monkeypatch
):
    repo, commit = _git_repo_with_files(
        tmp_path,
        {"src/hccl.cc": "\n" * 9 + "void handshake() {}\n"},
    )
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    record = {
        "candidate_id": "candidate-001",
        "root_type": "peer_process_exit",
        "target": "rank-3",
        "domain": "D1",
        "entry_signal": "EI0006 handshake failure",
        "entry_codes": ["EI0006"],
        "supporting_evidence": ["rank-3 exited before handshake"],
        "counter_evidence": ["rank-3 emitted no timeout"],
        "competing_causes": [
            "rank-2 clock skew",
            "rank-3 timeout",
        ],
        "anchor": {
            "kind": "source_anchor",
            "repo": "cann/hccl",
            "file": "src/hccl.cc",
            "line": 10,
            "commit": commit,
        },
        "state": "accepted",
    }

    saved = candidate_record(workspace, record)
    second = candidate_record(
        workspace,
        {
            **record,
            "candidate_id": "candidate-002",
            "state": "rejected",
        },
    )

    assert saved["state"] == "accepted"
    assert saved["anchor_resolution"] == {
        "ok": True,
        "source_anchor": True,
        "repo": "cann/hccl",
        "commit": commit,
        "file": "src/hccl.cc",
        "line": 10,
        "error": "",
    }
    assert second["state"] == "rejected"
    lines = [
        json.loads(line)
        for line in (workspace / "candidates.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [line["candidate_id"] for line in lines] == [
        "candidate-001",
        "candidate-002",
    ]


def test_candidate_record_retries_short_jsonl_writes(tmp_path, monkeypatch):
    repo, commit = _git_repo_with_files(tmp_path)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    import data_designer.pipelines.faultsrc.generation.tools as tools_module

    original_write = tools_module.os.write
    write_calls = 0

    def short_write(descriptor, data):
        nonlocal write_calls
        write_calls += 1
        if write_calls == 1 and len(data) > 4:
            return original_write(descriptor, data[:4])
        return original_write(descriptor, data)

    monkeypatch.setattr(tools_module.os, "write", short_write)

    saved = candidate_record(
        workspace,
        _candidate_payload(
            {
                "kind": "source_anchor",
                "repo": "cann/hccl",
                "file": "src/hccl.cc",
                "line": 1,
                "commit": commit,
            }
        ),
    )

    assert write_calls >= 2
    assert json.loads(
        (workspace / "candidates.jsonl").read_text(encoding="utf-8")
    ) == saved


def test_candidate_record_marks_invalid_source_anchor_needs_review(
    tmp_path, monkeypatch
):
    repo, commit = _git_repo_with_files(tmp_path)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )

    saved = candidate_record(
        workspace,
        _candidate_payload(
            {
                "kind": "source_anchor",
                "repo": "cann/hccl",
                "file": "src/missing.cc",
                "line": 1,
            },
            candidate_id="candidate-invalid",
        ),
    )

    persisted = json.loads(
        (workspace / "candidates.jsonl").read_text(encoding="utf-8")
    )
    assert saved["state"] == "needs_review"
    assert saved["anchor_resolution"]["ok"] is False
    assert saved["anchor_resolution"]["error"]
    assert persisted == saved


def test_candidate_record_requires_allowed_state(tmp_path):
    workspace = _create_tools_workspace(tmp_path)

    with pytest.raises(ValueError, match="candidate state"):
        candidate_record(
            workspace,
            {
                "candidate_id": "candidate-invalid-state",
                "anchor": {
                    "kind": "source_anchor",
                    "repo": "cann/hccl",
                    "file": "src/hccl.cc",
                    "line": 1,
                },
                "state": "approved",
            },
        )

    assert (workspace / "candidates.jsonl").read_bytes() == b""


def test_candidate_record_canonicalizes_status_alias_when_anchor_fails(
    tmp_path, monkeypatch
):
    repo, commit = _git_repo_with_files(tmp_path)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    record = _candidate_payload(
        {
            "kind": "source_anchor",
            "repo": "cann/hccl",
            "file": "src/missing.cc",
            "line": 1,
        }
    )
    record.pop("state")
    record["status"] = "accepted"

    saved = candidate_record(workspace, record)

    assert saved["state"] == "needs_review"
    assert "status" not in saved
    assert json.loads(
        (workspace / "candidates.jsonl").read_text(encoding="utf-8")
    ) == saved


@pytest.mark.parametrize(
    "anchor",
    [
        {"kind": "doc_anchor", "ref": "docs/design.md"},
        {"kind": "expert_anchor", "ref": "expert-review.json"},
    ],
)
def test_candidate_record_does_not_accept_non_source_anchor(tmp_path, anchor):
    workspace = _create_tools_workspace(tmp_path)

    saved = candidate_record(workspace, _candidate_payload(anchor))

    assert saved["state"] == "needs_review"
    assert saved["anchor_resolution"]["ok"] is False
    assert "source_anchor_required" in saved["anchor_resolution"]["error"]


def test_candidate_record_rejects_missing_required_field(tmp_path, monkeypatch):
    repo, commit = _git_repo_with_files(tmp_path)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    record = _candidate_payload(
        {
            "kind": "source_anchor",
            "repo": "cann/hccl",
            "file": "src/hccl.cc",
            "line": 1,
        }
    )
    record.pop("counter_evidence")

    with pytest.raises(ValueError, match="counter_evidence"):
        candidate_record(workspace, record)

    assert (workspace / "candidates.jsonl").read_bytes() == b""


def test_candidate_record_rejects_missing_competing_causes(tmp_path):
    workspace = _create_tools_workspace(tmp_path)
    record = _candidate_payload(
        {
            "kind": "source_anchor",
            "repo": "cann/hccl",
            "file": "src/hccl.cc",
            "line": 1,
        }
    )
    record.pop("competing_causes")

    with pytest.raises(ValueError, match="competing_causes"):
        candidate_record(workspace, record)

    assert (workspace / "candidates.jsonl").read_bytes() == b""


def test_candidate_record_uses_required_fields_from_frozen_ruleset(
    tmp_path, monkeypatch
):
    request = GenerationRequest.from_mapping(_request_payload())
    ruleset, _ = load_ruleset(RULESET_ID, RULESET_VERSION)
    ruleset["modeling_rules"]["required_candidate_fields"] = [
        "candidate_id",
        "root_type",
        "target",
        "domain",
        "entry_signal",
        "supporting_evidence",
        "counter_evidence",
        "competing_causes",
        "custom_required",
    ]
    digest = canonical_digest(ruleset)
    workspace = create_workspace(tmp_path, request, ruleset, digest)
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools.load_ruleset",
        lambda ruleset_id, version: (ruleset, digest),
    )
    record = _candidate_payload(
        {
            "kind": "source_anchor",
            "repo": "cann/hccl",
            "file": "src/hccl.cc",
            "line": 1,
        }
    )

    with pytest.raises(ValueError, match="custom_required"):
        candidate_record(workspace, record)

    assert (workspace / "candidates.jsonl").read_bytes() == b""


@pytest.mark.parametrize(
    "forbidden",
    [
        "expert_evidence",
        "evidence",
        "oracle",
        "release",
        "gold",
        "negative_solution",
    ],
)
def test_candidate_record_rejects_forbidden_fields_recursively(
    tmp_path, forbidden
):
    workspace = _create_tools_workspace(tmp_path)
    record = _candidate_payload(
        {
            "kind": "source_anchor",
            "repo": "cann/hccl",
            "file": "src/hccl.cc",
            "line": 1,
        },
        state="rejected",
        metadata={"nested": {forbidden: "host-only"}},
    )

    with pytest.raises(ValueError, match=forbidden):
        candidate_record(workspace, record)

    assert (workspace / "candidates.jsonl").read_bytes() == b""


def test_candidate_record_rejects_ruleset_prohibited_api_key_before_persistence(
    tmp_path,
):
    workspace = _create_tools_workspace(tmp_path)
    record = _candidate_payload(
        {
            "kind": "source_anchor",
            "repo": "cann/hccl",
            "file": "src/hccl.cc",
            "line": 1,
        },
        api_key="must-not-persist",
    )

    with pytest.raises(ValueError, match="api_key"):
        candidate_record(workspace, record)

    assert (workspace / "candidates.jsonl").read_bytes() == b""


def test_candidate_record_requires_checkout_head_at_pin_commit(
    tmp_path, monkeypatch
):
    repo, pinned_commit = _git_repo_with_files(
        tmp_path,
        {"src/hccl.cc": "line one\n"},
    )
    (repo / "src" / "hccl.cc").write_text(
        "line one\nline two\n",
        encoding="utf-8",
    )
    subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), "add", "src/hccl.cc"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            shutil.which("git") or "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Generation Tools Test",
            "-c",
            "user.email=generation-tools@example.invalid",
            "commit",
            "-q",
            "-m",
            "head moved",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(pinned_commit),
    )

    saved = candidate_record(
        workspace,
        _candidate_payload(
            {
                "kind": "source_anchor",
                "repo": "cann/hccl",
                "file": "src/hccl.cc",
                "line": 1,
                "commit": pinned_commit,
            }
        ),
    )

    assert saved["state"] == "needs_review"
    assert "HEAD mismatch" in saved["anchor_resolution"]["error"]


def test_scenario_validate_persists_removal_failure_then_raises(
    tmp_path, monkeypatch
):
    workspace = _create_tools_workspace(tmp_path)
    draft = scenario_to_dict(identifiable_scenario())
    draft["removal"]["removed_nodes"] = ["unrelated-node"]
    monkeypatch.setattr(recipe_module, "load_recipe", lambda ref: _fixture_recipe())

    with pytest.raises(ValueError, match="removed node"):
        scenario_validate(workspace, draft)

    record_path = workspace / "validation" / "fault.hccl.ei0006.001.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["ok"] is False
    assert record["scenario_id"] == "fault.hccl.ei0006.001"
    assert len(record["content_digest"]) == 64
    assert any("removed node" in error for error in record["errors"])


def test_scenario_validate_rejects_unresolved_chain_anchor_and_persists(
    tmp_path, monkeypatch
):
    repo, commit = _git_repo_with_files(tmp_path)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    monkeypatch.setattr(recipe_module, "load_recipe", lambda ref: _fixture_recipe())

    with pytest.raises(ValueError, match="source anchor"):
        scenario_validate(workspace, scenario_to_dict(identifiable_scenario()))

    record = json.loads(
        (
            workspace / "validation" / "fault.hccl.ei0006.001.json"
        ).read_text(encoding="utf-8")
    )
    assert record["ok"] is False
    assert record["errors"]
    assert "src/train.py" in "\n".join(record["errors"])


def test_scenario_validate_requires_checkout_head_at_pin_commit(
    tmp_path, monkeypatch
):
    files = {
        "src/train.py": "\n" * 41 + "def train_step():\n    return None\n",
        "src/hccl_transport.cc": "\n" * 87 + "void transport();\n",
        "src/hccl_socket_manager.cc": "\n" * 820 + "void socket();\n",
    }
    repo, pinned_commit = _git_repo_with_files(tmp_path, files)
    (repo / "README.md").write_text("head moved\n", encoding="utf-8")
    subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), "add", "README.md"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            shutil.which("git") or "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Generation Tools Test",
            "-c",
            "user.email=generation-tools@example.invalid",
            "commit",
            "-q",
            "-m",
            "head moved",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(pinned_commit),
    )
    monkeypatch.setattr(recipe_module, "load_recipe", lambda ref: _fixture_recipe())

    with pytest.raises(ValueError, match="HEAD mismatch"):
        scenario_validate(workspace, scenario_to_dict(identifiable_scenario()))

    record = json.loads(
        (
            workspace / "validation" / "fault.hccl.ei0006.001.json"
        ).read_text(encoding="utf-8")
    )
    assert record["ok"] is False
    assert "HEAD mismatch" in "\n".join(record["errors"])


def test_scenario_validate_freezes_normalized_draft_digest(
    tmp_path, monkeypatch
):
    files = {
        "src/train.py": "\n" * 41 + "def train_step():\n    return None\n",
        "src/hccl_transport.cc": "\n" * 87 + "void transport();\n",
        "src/hccl_socket_manager.cc": "\n" * 820 + "void socket();\n",
    }
    repo, commit = _git_repo_with_files(tmp_path, files)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    monkeypatch.setattr(recipe_module, "load_recipe", lambda ref: _fixture_recipe())
    draft = scenario_to_dict(identifiable_scenario())
    normalized = scenario_to_dict(scenario_from_dict(draft))
    expected_digest = canonical_digest(normalized)

    result = scenario_validate(workspace, draft)

    record_path = workspace / "validation" / "fault.hccl.ei0006.001.json"
    persisted = json.loads(record_path.read_text(encoding="utf-8"))
    assert result == persisted == {
        "ok": True,
        "scenario_id": "fault.hccl.ei0006.001",
        "content_digest": expected_digest,
        "errors": [],
    }


def test_scenario_validate_rejects_json_unsafe_draft_without_success_record(
    tmp_path, monkeypatch
):
    files = {
        "src/train.py": "\n" * 41 + "def train_step():\n    return None\n",
        "src/hccl_transport.cc": "\n" * 87 + "void transport();\n",
        "src/hccl_socket_manager.cc": "\n" * 820 + "void socket();\n",
    }
    repo, commit = _git_repo_with_files(tmp_path, files)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    draft = scenario_to_dict(identifiable_scenario())
    draft["retired_reason"] = object()
    monkeypatch.setattr(recipe_module, "load_recipe", lambda ref: _fixture_recipe())

    with pytest.raises(ValueError, match="canonical|supported type"):
        scenario_validate(workspace, draft)

    record = json.loads(
        (
            workspace / "validation" / "fault.hccl.ei0006.001.json"
        ).read_text(encoding="utf-8")
    )
    assert record["ok"] is False
    assert record["content_digest"] == ""
    assert record["errors"]


def test_scenario_validate_validation_record_is_write_once(
    tmp_path, monkeypatch
):
    files = {
        "src/train.py": "\n" * 41 + "def train_step():\n    return None\n",
        "src/hccl_transport.cc": "\n" * 87 + "void transport();\n",
        "src/hccl_socket_manager.cc": "\n" * 820 + "void socket();\n",
    }
    repo, commit = _git_repo_with_files(tmp_path, files)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    monkeypatch.setattr(recipe_module, "load_recipe", lambda ref: _fixture_recipe())
    draft = scenario_to_dict(identifiable_scenario())

    first = scenario_validate(workspace, draft)
    same = scenario_validate(workspace, draft)
    assert same == first

    changed = copy.deepcopy(draft)
    changed["causal_summary"] += " updated"
    with pytest.raises(ValueError, match="frozen|conflict"):
        scenario_validate(workspace, changed)

    persisted = json.loads(
        (
            workspace / "validation" / "fault.hccl.ei0006.001.json"
        ).read_text(encoding="utf-8")
    )
    assert persisted == first


def _write_scenario_draft(workspace: Path, draft: dict) -> Path:
    path = workspace / "drafts" / f"{draft['scenario_id']}.json"
    path.write_text(
        json.dumps(draft, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _validated_generation_drafts(
    tmp_path: Path,
    monkeypatch,
    *,
    families: tuple[str, ...] = ("build-handshake", "execution-sync"),
) -> tuple[Path, list[dict], Path, str]:
    files = {
        "src/train.py": "\n" * 41 + "def train_step():\n    return None\n",
        "src/hccl_transport.cc": "\n" * 87 + "void transport();\n",
        "src/hccl_socket_manager.cc": "\n" * 820 + "void socket();\n",
    }
    repo, commit = _git_repo_with_files(tmp_path, files)
    workspace = _create_tools_workspace(
        tmp_path,
        checkout_roots={"cann/hccl": str(repo)},
    )
    monkeypatch.setattr(
        "data_designer.pipelines.faultsrc.generation.tools._load_pin_entries",
        lambda request: _pin_entries(commit),
    )
    monkeypatch.setattr(recipe_module, "load_recipe", lambda ref: _fixture_recipe())
    drafts = []
    for index, family in enumerate(families, start=1):
        draft = scenario_to_dict(identifiable_scenario())
        draft["scenario_id"] = f"fault.hccl.ei0006.{index:03d}"
        draft["base_scene_group"] = draft["scenario_id"].rsplit(".", 1)[0]
        draft["family"] = family
        _ = _write_scenario_draft(workspace, draft)
        scenario_validate(workspace, draft)
        drafts.append(draft)
    return workspace, drafts, repo, commit


def test_pack_compile_writes_one_three_file_pack_per_family(
    tmp_path, monkeypatch
):
    workspace, drafts, _, _ = _validated_generation_drafts(tmp_path, monkeypatch)
    strategies = {
        "build-handshake": "inspect handshake logs before changing config",
        "execution-sync": "compare rank clocks before changing sync policy",
    }

    result = pack_compile(workspace, "batch-001", strategies)

    assert result["status"] == "generated_unreviewed"
    assert {pack["family"] for pack in result["packs"]} == {
        "build-handshake",
        "execution-sync",
    }
    for pack in result["packs"]:
        family = pack["family"]
        pack_dir = workspace / pack["pack_dir"]
        assert {path.name for path in pack_dir.iterdir()} == {
            "scenarios.json",
            "batch-delta.json",
            "strategies.json",
        }
        assert not (pack_dir / "evidence.json").exists()
        scenarios = json.loads(
            (pack_dir / "scenarios.json").read_text(encoding="utf-8")
        )
        expected_ids = sorted(
            draft["scenario_id"]
            for draft in drafts
            if draft["family"] == family
        )
        assert [scenario["scenario_id"] for scenario in scenarios] == expected_ids
        record = json.loads(
            (pack_dir / "batch-delta.json").read_text(encoding="utf-8")
        )
        assert record["schemaVersion"] == 1
        assert record["family"] == family
        assert record["expected_ids"] == expected_ids
        assert record["entry_codes"] == ["EI0006"]
        assert record["root_types"] == ["peer_process_exit"]
        assert json.loads(
            (pack_dir / "strategies.json").read_text(encoding="utf-8")
        ) == strategies


def test_pack_compile_rejects_edited_validated_draft(tmp_path, monkeypatch):
    workspace, drafts, _, _ = _validated_generation_drafts(
        tmp_path,
        monkeypatch,
        families=("build-handshake",),
    )
    edited = copy.deepcopy(drafts[0])
    edited["causal_summary"] += " edited after validation"
    _ = _write_scenario_draft(workspace, edited)

    with pytest.raises(ValueError, match="digest|unchanged"):
        pack_compile(
            workspace,
            "batch-edited",
            {"build-handshake": "inspect handshake logs"},
        )

    assert not (workspace / "bundle" / "packs" / "batch-edited").exists()


def test_pack_compile_rejects_unvalidated_draft(tmp_path, monkeypatch):
    workspace, drafts, _, _ = _validated_generation_drafts(
        tmp_path,
        monkeypatch,
        families=("build-handshake",),
    )
    unvalidated = copy.deepcopy(drafts[0])
    unvalidated["scenario_id"] = "fault.hccl.ei0006.002"
    unvalidated["base_scene_group"] = "fault.hccl.ei0006"
    _ = _write_scenario_draft(workspace, unvalidated)

    with pytest.raises(ValueError, match="validation"):
        pack_compile(
            workspace,
            "batch-unvalidated",
            {"build-handshake": "inspect handshake logs"},
        )

    assert not (workspace / "bundle" / "packs" / "batch-unvalidated").exists()


def test_pack_compile_requires_a_strategy_for_every_family(
    tmp_path, monkeypatch
):
    workspace, _, _, _ = _validated_generation_drafts(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="strategies"):
        pack_compile(
            workspace,
            "batch-missing-strategy",
            {"build-handshake": "inspect handshake logs"},
        )

    assert not (
        workspace / "bundle" / "packs" / "batch-missing-strategy"
    ).exists()


def test_generation_status_reports_scene_target_shortfall(
    tmp_path, monkeypatch
):
    workspace, drafts, _, _ = _validated_generation_drafts(
        tmp_path,
        monkeypatch,
        families=("build-handshake",),
    )
    pending = copy.deepcopy(drafts[0])
    pending["scenario_id"] = "fault.hccl.ei0006.002"
    pending["base_scene_group"] = "fault.hccl.ei0006"
    _ = _write_scenario_draft(workspace, pending)

    status = generation_status(workspace)

    assert status["scene_target_size"] == 20
    assert status["validated_count"] == 1
    assert status["shortfall"] == 19
    assert status["validated_ids"] == ["fault.hccl.ei0006.001"]
    assert status["pending_validation"] == ["fault.hccl.ei0006.002"]


def test_write_generation_manifest_binds_candidates_packs_and_scenarios(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("FAULTSRC_GENERATOR_ID", "generation-reviewer")
    monkeypatch.setenv("FAULTSRC_RUN_ID", "generation-run-001")
    workspace, drafts, _, commit = _validated_generation_drafts(
        tmp_path,
        monkeypatch,
    )
    candidate_record(
        workspace,
        _candidate_payload(
            {
                "kind": "source_anchor",
                "repo": "cann/hccl",
                "file": "src/train.py",
                "line": 42,
                "commit": commit,
            },
            candidate_id="candidate-manifest",
        ),
    )
    strategies = {
        "build-handshake": "inspect handshake logs",
        "execution-sync": "compare rank clocks",
    }
    pack_compile(workspace, "batch-manifest", strategies)

    manifest = write_generation_manifest(workspace)

    candidates_bytes = (workspace / "candidates.jsonl").read_bytes()
    assert manifest["schema_version"] == 1
    assert manifest["candidates_digest"] == hashlib.sha256(
        candidates_bytes
    ).hexdigest()
    assert manifest["request_digest"] == canonical_digest(
        GenerationRequest.from_mapping(
            json.loads(
                (workspace / "request.json").read_text(encoding="utf-8")
            )
        ).to_mapping()
    )
    ruleset_lock = json.loads(
        (workspace / "ruleset.lock.json").read_text(encoding="utf-8")
    )
    assert manifest["ruleset"]["digest"] == ruleset_lock["digest"]
    assert manifest["ruleset"]["id"] == RULESET_ID
    assert manifest["ruleset"]["version"] == RULESET_VERSION
    owner = json.loads(
        (workspace / ".workspace-owner.json").read_text(encoding="utf-8")
    )
    generator = manifest["generator"]
    assert generator["id"] == "generation-reviewer"
    assert generator["run_id"] == "generation-run-001"
    assert generator["started_at"] == owner["created_at"]
    started_at = datetime.fromisoformat(
        generator["started_at"].replace("Z", "+00:00")
    )
    finished_at = datetime.fromisoformat(
        generator["finished_at"].replace("Z", "+00:00")
    )
    assert started_at <= finished_at
    assert {pack["family"] for pack in manifest["packs"]} == {
        "build-handshake",
        "execution-sync",
    }
    for pack in manifest["packs"]:
        expected = {
            draft["scenario_id"]: canonical_digest(
                scenario_to_dict(scenario_from_dict(draft))
            )
            for draft in drafts
            if draft["family"] == pack["family"]
        }
        assert pack["scenario_digests"] == expected
        assert len(pack["content_digest"]) == 64
    assert (
        workspace / "bundle" / "generation-manifest.json"
    ).is_file()
    assert write_generation_manifest(workspace) == manifest
