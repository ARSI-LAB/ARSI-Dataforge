"""Gym-native publisher tests: one loadable package, no handoff transform."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import yaml
import pytest

from data_designer.integrations.gym import env_publish
from data_designer.pipelines.envsynth import artifacts, gates, gym_contract, package
from data_designer.pipelines.envsynth.profile_compilers import get_profile_compiler
from data_designer.pipelines.faultsrc import readiness
from data_designer.storage.catalog import ArtifactCatalog
from tests.envsynth.env_fixtures import run_template_build

TICKETS = [
    ("GD-2026-0001", "线路检修", "已审批"),
    ("GD-2026-0002", "停送电操作", "审核中"),
    ("GD-2026-0003", "缺陷处理", "草稿"),
]


@pytest.fixture(autouse=True)
def _isolate_publish_from_unrelated_term_coverage(monkeypatch):
    monkeypatch.setattr(gates, "_audit_vocabulary", lambda _bundle: ([], None))
    monkeypatch.setattr(gym_contract, "FORBIDDEN_PACKAGE_BYTES", ())


def _payload(compile_result_path, *, name="office-power"):
    return {
        "compileResultPath": str(compile_result_path),
        "name": name,
    }


def _gym_root(tmp_path: Path) -> Path:
    root = tmp_path / "gym"
    (root / "overlay").mkdir(parents=True)
    return root


def _run_publish(payload, gym_root, *, register=False):
    try:
        output = env_publish.publish(payload, Path(gym_root), register=register)
    except Exception as error:
        return SimpleNamespace(
            returncode=2,
            stdout="",
            stderr="{}: {}".format(type(error).__name__, error),
        )
    return SimpleNamespace(
        returncode=0,
        stdout=json.dumps(output, ensure_ascii=False),
        stderr="",
    )


def _assert_no_private_answers(value):
    if isinstance(value, dict):
        forbidden = {"gold", "gold_solution", "negative_solution"}
        assert not (set(value) & forbidden)
        for item in value.values():
            _assert_no_private_answers(item)
    elif isinstance(value, list):
        for item in value:
            _assert_no_private_answers(item)


def _snapshot_bytes(root: Path):
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _asset_zip(bench_dir: Path) -> Path:
    asset = bench_dir / "assets" / "package.zip"
    assert asset.is_file()
    return asset


def _write_oracle_sidecars(snapshot: dict) -> tuple[bytes, bytes]:
    release_dir = Path(snapshot["envRelease"]["assetDir"]).parent
    with zipfile.ZipFile(release_dir / package.ZIP_NAME) as archive:
        tasks_bytes = archive.read("tasks.jsonl")
        tasks = [
            json.loads(line)
            for line in tasks_bytes.decode("utf-8").splitlines()
            if line.strip()
        ]
    oracle_row = {
        "reference": {"diagnosis": "host-only-gold"},
        "task_id": tasks[0]["task_id"],
    }
    oracle = (
        json.dumps(
            oracle_row,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    pin = json.dumps(
        {
            "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(),
        },
        indent=2,
    ).encode("utf-8") + b"\n"
    (release_dir / "oracle.jsonl").write_bytes(oracle)
    (release_dir / "oracle.pin.json").write_bytes(pin)
    return oracle, pin


def _minimal_compile_release(tmp_path: Path) -> Path:
    release_dir = tmp_path / "compile-release" / "v1"
    package_dir = release_dir / "package"
    package_dir.mkdir(parents=True)
    (package_dir / "tasks.jsonl").write_bytes(
        b'{"task_id":"task-1","goal":"diagnose"}\n'
    )
    (release_dir / "release.json").write_text(
        json.dumps(
            {
                "refId": "compile-release",
                "version": 1,
                "fingerprint": "0123456789abcdef",
                "assetSha256": "a" * 64,
                "manifest": {
                    "ref_id": "compile-release",
                    "version": 1,
                    "profile": "neutral",
                    "fingerprint": "0123456789abcdef",
                },
                "gates": {"passed": True},
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return release_dir


def test_recompute_overlay_hashes_uses_gym_python(tmp_path, monkeypatch):
    gym_root = tmp_path / 'gym'
    tool = gym_root / 'scripts/refactor/update_overlay_manifest.py'
    tool.parent.mkdir(parents=True)
    tool.write_text('', encoding='utf-8')
    overlay = gym_root / '.overlay.publish-stage-test'
    overlay.mkdir()
    gym_python = gym_root / '.venv-wsl314/bin/python'
    gym_python.parent.mkdir(parents=True)
    gym_python.write_text('', encoding='utf-8')
    captured = {}

    def fake_run(command, **kwargs):
        captured['command'] = command
        captured['kwargs'] = kwargs

    monkeypatch.setattr(env_publish.subprocess, 'run', fake_run)

    env_publish._recompute_overlay_hashes(gym_root, overlay)

    assert captured['command'] == [
        str(gym_python),
        str(tool),
        '--overlay',
        str(overlay),
    ]


def test_publish_copies_oracle_sidecars_and_records_hashes(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="oracle-assets"
    )
    oracle, pin = _write_oracle_sidecars(snapshot)
    gym_root = _gym_root(tmp_path)
    result = _run_publish(_payload(compile_result_path), gym_root)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)

    bench_dir = gym_root / "overlay" / "benchmarks" / "synth-office-power"
    assets_dir = bench_dir / "assets"
    assert (assets_dir / "oracle.jsonl").read_bytes() == oracle
    assert (assets_dir / "oracle.pin.json").read_bytes() == pin
    with zipfile.ZipFile(_asset_zip(bench_dir)) as archive:
        assert "oracle.jsonl" not in archive.namelist()
        assert "oracle.pin.json" not in archive.namelist()

    expected = {
        "oracle.jsonl": {
            "path": "benchmarks/synth-office-power/assets/oracle.jsonl",
            "sha256": hashlib.sha256(oracle).hexdigest(),
        },
        "oracle.pin.json": {
            "path": "benchmarks/synth-office-power/assets/oracle.pin.json",
            "sha256": hashlib.sha256(pin).hexdigest(),
        },
    }
    assert output["sidecars"] == expected
    publish_record = json.loads(
        (bench_dir / "publish.json").read_text(encoding="utf-8")
    )
    assert publish_record["sidecars"] == expected

    before = _snapshot_bytes(gym_root)
    again = _run_publish(_payload(compile_result_path), gym_root)
    assert again.returncode == 0, again.stderr
    assert _snapshot_bytes(gym_root) == before


def test_publish_replaces_existing_oracle_sidecar_with_latest_bytes(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="oracle-tamper-assets"
    )
    oracle, pin = _write_oracle_sidecars(snapshot)
    gym_root = _gym_root(tmp_path)
    existing = (
        gym_root
        / "overlay"
        / "benchmarks"
        / "synth-office-power"
        / "assets"
        / "oracle.jsonl"
    )
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"tampered oracle\n")

    result = _run_publish(_payload(compile_result_path), gym_root)
    assert result.returncode == 0, result.stderr
    assert existing.read_bytes() == oracle
    assert (existing.parent / "oracle.pin.json").read_bytes() == pin


def test_publish_copies_one_gym_package_and_is_byte_idempotent(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="gym-assets"
    )
    gym_root = _gym_root(tmp_path)
    result = _run_publish(_payload(compile_result_path), gym_root)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["status"] == "published"
    assert output["runnable"] is True
    assert output["benchmark"] == "synth-office-power"
    assert output["item_count"] == snapshot["taskset"]["itemCount"]

    bench_dir = gym_root / "overlay" / "benchmarks" / "synth-office-power"
    assert "sidecars" not in output
    assert not (bench_dir / "assets" / "oracle.jsonl").exists()
    assert not (bench_dir / "assets" / "oracle.pin.json").exists()
    assert (bench_dir / "config.yaml").is_file()
    assert (bench_dir / "manifest.yaml").is_file()
    assert (bench_dir / "prepare.py").is_file()
    assert (bench_dir / "publish.json").is_file()
    assert (gym_root / "overlay/benchmarks/prompts/synth-office-power/agent.yaml").is_file()
    prompt = yaml.safe_load(
        (gym_root / "overlay/benchmarks/prompts/synth-office-power/agent.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert prompt == get_profile_compiler("office").agent_prompt("synth-office-power")
    assert not (bench_dir / "env").exists()
    assert not (bench_dir / "handoff.json").exists()

    asset_zip = _asset_zip(bench_dir)
    assert asset_zip.name == "package.zip"
    with zipfile.ZipFile(asset_zip) as archive:
        names = set(archive.namelist())
        assert {
            "manifest.json",
            "env_spec.json",
            "tasks.jsonl",
            "fs/snapshot.jsonl",
            "rules.yaml",
            "events.yaml",
            "npcs.yaml",
            "state/seed.jsonl",
            "grounding/index.jsonl",
            "llm_sim.yaml",
        } <= names
        tasks = [
            json.loads(line)
            for line in archive.read("tasks.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
    assert len(tasks) == snapshot["taskset"]["itemCount"]
    public_fields = {
        "task_id",
        "env_release",
        "goal",
        "success_check",
        "max_steps",
        "seed",
    }
    for task in tasks:
        assert set(task) == public_fields
        assert task["env_release"] == {
            "ref_id": snapshot["envRelease"]["refId"],
            "fingerprint": snapshot["envRelease"]["fingerprint"],
        }
        verifier = task["success_check"]["verifier_spec"]
        assert set(verifier) == {"kind", "payload"}
        assert verifier["kind"] == "state_assert"
        assert verifier["payload"]["checks"]
        _assert_no_private_answers(task)

    config = yaml.safe_load((bench_dir / "config.yaml").read_text(encoding="utf-8"))
    agent_key = "synth_office_power_agent"
    dataset = config[agent_key]["responses_api_agents"]["synth_env_agent"]["datasets"][0]
    assert dataset["type"] == "benchmark"
    assert dataset["jsonl_fpath"] == "benchmarks/synth-office-power/data/synth-office-power.jsonl"
    assert dataset["prepare_script"] == "benchmarks/synth-office-power/prepare.py"
    assert dataset["prompt_config"] == "benchmarks/prompts/synth-office-power/agent.yaml"

    manifest = yaml.safe_load((bench_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["kind"] == "benchmark"
    assert manifest["resources_server"] == "synth_env"
    assert manifest["agent_server"] == "synth_env_agent"
    assert manifest["datasets"][0]["jsonl_fpath"] == dataset["jsonl_fpath"]

    with zipfile.ZipFile(asset_zip) as archive:
        archive_tasks_bytes = archive.read("tasks.jsonl")
    prepared = subprocess.run(
        [sys.executable, str(bench_dir / "prepare.py")],
        capture_output=True,
        text=True,
    )
    assert prepared.returncode == 0, prepared.stderr
    data_path = bench_dir / "data" / "synth-office-power.jsonl"
    assert data_path.is_file()
    prepared_tasks = [
        json.loads(line)
        for line in data_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    archive_tasks = [
        json.loads(line)
        for line in archive_tasks_bytes.decode('utf-8').splitlines()
        if line.strip()
    ]
    assert prepared_tasks == [
        {**row, 'responses_create_params': {'input': row['goal']}}
        for row in archive_tasks
    ]

    before = _snapshot_bytes(gym_root)
    again = _run_publish(_payload(compile_result_path), gym_root)
    assert again.returncode == 0, again.stderr
    assert _snapshot_bytes(gym_root) == before


def test_publish_register_updates_overlay_and_package_paths(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="register-assets"
    )
    gym_root = _gym_root(tmp_path)
    overlay = gym_root / "overlay"
    (overlay / "overlay-manifest.yaml").write_text(
        yaml.safe_dump(
            {"schema_version": 2, "components": {}}, sort_keys=False, allow_unicode=True
        ),
        encoding="utf-8",
    )
    config_path = overlay / "resources_servers/synth_env/configs/synth_env.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(
            {"synth_env": {"resources_servers": {"synth_env": {}}}},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    tool = gym_root / "scripts/refactor/update_overlay_manifest.py"
    tool.parent.mkdir(parents=True)
    tool.write_text(
        (
            "import sys\n"
            "from pathlib import Path\n"
            "overlay = Path(sys.argv[sys.argv.index('--overlay') + 1])\n"
            "publish = overlay / 'benchmarks/synth-office-power/publish.json'\n"
            "if not publish.is_file():\n"
            "    raise SystemExit('publish.json must exist before hash recomputation')\n"
        ),
        encoding="utf-8",
    )

    result = _run_publish(_payload(compile_result_path), gym_root, register=True)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["registration"]["status"] == "registered"
    assert output["registration"]["component"] == "benchmarks/synth-office-power"

    overlay_manifest = yaml.safe_load(
        (overlay / "overlay-manifest.yaml").read_text(encoding="utf-8")
    )
    component = overlay_manifest["components"]["benchmarks/synth-office-power"]
    assert component["kind"] == "component"
    assert component["complete"] is True

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    paths = config["synth_env"]["resources_servers"]["synth_env"]["package_paths"]
    assert paths == [output["registration"]["packagePath"]]
    assert paths[0] == "benchmarks/synth-office-power/assets/package.zip"
    assert output["registration"]["fingerprint"] == snapshot["envRelease"]["fingerprint"]
    assert output["registration"]["refId"] == snapshot["envRelease"]["refId"]

    stale = "benchmarks/synth-office-power/assets/gym-env-package-v1-deadbeef.zip"
    paths.append(stale)
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    again = _run_publish(_payload(compile_result_path), gym_root, register=True)
    assert again.returncode == 0, again.stderr
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    paths = config["synth_env"]["resources_servers"]["synth_env"]["package_paths"]
    assert paths == [output["registration"]["packagePath"]]


def test_publish_overwrites_fixed_asset_and_removes_versioned_assets(tmp_path):
    first_tickets = TICKETS[:2]
    second_tickets = TICKETS + [("GD-2026-0004", "新增验证", "已审批")]
    _, first_snapshot, first_result = run_template_build(
        tmp_path,
        first_tickets,
        seed_name="seed-first",
        asset_name="first-assets",
        snapshot_name="first-snapshot.json",
    )
    _, second_snapshot, second_result = run_template_build(
        tmp_path,
        second_tickets,
        seed_name="seed-second",
        asset_name="second-assets",
        snapshot_name="second-snapshot.json",
    )
    gym_root = _gym_root(tmp_path)
    first = _run_publish(_payload(first_result, name="overwrite-test"), gym_root)
    second = _run_publish(_payload(second_result, name="overwrite-test"), gym_root)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr

    bench_dir = gym_root / "overlay" / "benchmarks" / "synth-overwrite-test"
    assets_dir = bench_dir / "assets"
    assert [path.name for path in sorted(assets_dir.glob("*.zip"))] == [
        "package.zip"
    ]
    expected_sha = hashlib.sha256(
        Path(second_snapshot["envRelease"]["assetDir"]).parent.joinpath(
            package.ZIP_NAME
        ).read_bytes()
    ).hexdigest()
    assert hashlib.sha256((assets_dir / "package.zip").read_bytes()).hexdigest() == expected_sha
    assert second_snapshot["envRelease"]["fingerprint"] != first_snapshot["envRelease"]["fingerprint"]


def test_publish_failure_after_staging_leaves_live_overlay_unchanged(
    tmp_path, monkeypatch
):
    _, _, first_result = run_template_build(
        tmp_path,
        TICKETS[:2],
        seed_name="staging-first-seed",
        asset_name="staging-first-assets",
        snapshot_name="staging-first.json",
    )
    _, _, second_result = run_template_build(
        tmp_path,
        TICKETS + [("GD-2026-0004", "new validation", "approved")],
        seed_name="staging-second-seed",
        asset_name="staging-second-assets",
        snapshot_name="staging-second.json",
    )
    gym_root = _gym_root(tmp_path)
    first = env_publish.publish(
        _payload(first_result, name="atomic-publish"), gym_root
    )
    assert first["status"] == "published"
    overlay = gym_root / "overlay"
    before = _snapshot_bytes(overlay)
    original_write_replace = env_publish._write_replace

    def injected_write(path, data, written, root):
        if path.name == "publish.json":
            raise env_publish.GymPublishError("injected after staging writes")
        return original_write_replace(path, data, written, root)

    monkeypatch.setattr(env_publish, "_write_replace", injected_write)
    with pytest.raises(env_publish.GymPublishError, match="injected"):
        env_publish.publish(
            _payload(second_result, name="atomic-publish"), gym_root
        )

    assert _snapshot_bytes(overlay) == before


def test_publish_recovers_interrupted_backup_before_next_publish(tmp_path):
    _, _, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="recovery-assets"
    )
    gym_root = _gym_root(tmp_path)
    first = _run_publish(_payload(compile_result_path), gym_root)
    assert first.returncode == 0, first.stderr
    overlay = gym_root / "overlay"
    before = _snapshot_bytes(overlay)
    backup = gym_root / ".overlay.publish-backup-interrupted"
    staged = gym_root / ".overlay.publish-stage-interrupted"
    marker = gym_root / ".overlay.publish-transaction.json"
    os.replace(overlay, backup)
    staged.mkdir()
    marker.write_text(
        json.dumps(
            {
                "schemaVersion": "env-gym-publish-transaction-v1",
                "phase": "backed_up",
                "target": str(overlay.resolve()),
                "staging": str(staged.resolve()),
                "backup": str(backup.resolve()),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    recovered = _run_publish(_payload(compile_result_path), gym_root)
    assert recovered.returncode == 0, recovered.stderr
    assert _snapshot_bytes(overlay) == before
    assert not backup.exists()
    assert not staged.exists()
    assert not marker.exists()


def test_publish_fails_closed_on_ambiguous_backup_state(tmp_path):
    _, _, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="ambiguous-assets"
    )
    gym_root = _gym_root(tmp_path)
    first = env_publish.publish(_payload(compile_result_path), gym_root)
    assert first["status"] == "published"
    overlay = gym_root / "overlay"
    before = _snapshot_bytes(overlay)
    for suffix in ("first", "second"):
        shutil.copytree(overlay, gym_root / ".overlay.publish-backup-{}".format(suffix))

    with pytest.raises(env_publish.GymPublishError, match="ambiguous"):
        env_publish.publish(_payload(compile_result_path), gym_root)

    assert _snapshot_bytes(overlay) == before


def test_build_compile_result_leaves_promoted_release_byte_identical(tmp_path):
    release_dir = _minimal_compile_release(tmp_path)
    before = _snapshot_bytes(release_dir)

    compile_result = env_publish.build_compile_result(release_dir)

    assert _snapshot_bytes(release_dir) == before
    compile_result_path = Path(compile_result["compileResultPath"])
    assert compile_result_path.is_file()
    assert release_dir not in compile_result_path.parents
    loaded = artifacts.load_compile_result(compile_result_path)
    assert loaded["envRelease"]["assetDir"] == str(release_dir / "package")
    assert (
        loaded["envRelease"]["fingerprint"]
        == json.loads((release_dir / "release.json").read_text(encoding="utf-8"))[
            "fingerprint"
        ]
    )
    release_metadata, taskset = artifacts.load_release_metadata(
        compile_result_path.parent
    )
    assert release_metadata["taskset"] == loaded["taskset"]
    assert taskset["tasks"][0]["task_id"] == "task-1"


def test_build_compile_result_failure_leaves_promoted_release_byte_identical(
    tmp_path, monkeypatch
):
    release_dir = _minimal_compile_release(tmp_path)
    before = _snapshot_bytes(release_dir)

    def fail_after_tasks(root, env_release, taskset):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        (root / artifacts.ENV_TASKS_FILE).write_bytes(b"partial compile output\n")
        raise OSError("injected compile write failure")

    monkeypatch.setattr(
        env_publish.artifacts,
        "write_release_metadata",
        fail_after_tasks,
    )

    with pytest.raises(
        (env_publish.GymPublishError, OSError),
        match="injected compile write failure",
    ):
        env_publish.build_compile_result(release_dir)

    assert _snapshot_bytes(release_dir) == before


def test_publish_release_uses_separate_compile_result_and_publishes(tmp_path):
    _, snapshot, _ = run_template_build(
        tmp_path, TICKETS, asset_name="publish-release-assets"
    )
    release_dir = Path(snapshot["envRelease"]["assetDir"]).parent
    for name in (
        artifacts.ENV_RELEASE_FILE,
        artifacts.ENV_TASKS_FILE,
        "compile-result.json",
    ):
        (release_dir / name).unlink(missing_ok=True)
    before = _snapshot_bytes(release_dir)
    gym_root = _gym_root(tmp_path)

    result = env_publish.publish_release(
        release_dir=release_dir,
        gym_root=gym_root,
        name="computed-release",
    )

    assert _snapshot_bytes(release_dir) == before
    compile_result_path = Path(result["compileResultPath"])
    assert compile_result_path.is_file()
    assert release_dir not in compile_result_path.parents
    loaded = artifacts.load_compile_result(compile_result_path)
    assert loaded["envRelease"]["assetDir"] == str(release_dir / "package")
    assert (
        loaded["envRelease"]["fingerprint"]
        == snapshot["envRelease"]["fingerprint"]
    )
    assert result["status"] == "published"
    assert (
        gym_root
        / "overlay"
        / "benchmarks"
        / "synth-computed-release"
        / "assets"
        / package.ZIP_NAME
    ).is_file()


def test_publisher_rejects_release_fingerprint_mismatch(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="mismatch-assets"
    )
    tampered = json.loads(compile_result_path.read_text(encoding="utf-8"))
    tampered["envRelease"]["fingerprint"] = "0" * 16
    tampered_path = tmp_path / "tampered-compile-result.json"
    tampered_path.write_text(
        json.dumps(tampered, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    result = _run_publish(_payload(tampered_path), _gym_root(tmp_path))
    assert result.returncode == 2
    assert "fingerprint" in result.stderr


def test_publisher_rejects_tampered_taskset_file(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="taskset-tamper-assets"
    )
    release_dir = Path(snapshot["envRelease"]["assetDir"]).parent
    taskset_path = release_dir / artifacts.ENV_TASKS_FILE
    taskset_payload = json.loads(taskset_path.read_text(encoding="utf-8"))
    taskset_payload["tasks"] = taskset_payload["tasks"][:-1]
    taskset_payload["itemCount"] = len(taskset_payload["tasks"])
    taskset_path.write_text(
        json.dumps(taskset_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    result = _run_publish(_payload(compile_result_path), _gym_root(tmp_path))
    assert result.returncode == 2
    assert "taskset" in result.stderr


def test_publisher_rejects_taskset_that_diverges_from_package(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="taskset-divergence-assets"
    )
    release_dir = Path(snapshot["envRelease"]["assetDir"]).parent
    taskset_path = release_dir / artifacts.ENV_TASKS_FILE
    taskset_payload = json.loads(taskset_path.read_text(encoding="utf-8"))
    taskset_payload["tasks"][0]["goal"] = "tampered goal that still validates"
    taskset_path.write_text(
        json.dumps(taskset_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    result = _run_publish(_payload(compile_result_path), _gym_root(tmp_path))
    assert result.returncode == 2
    assert "does not match" in result.stderr


def test_publish_rejects_unknown_payload_fields(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="unknown-field-assets"
    )
    payload = _payload(compile_result_path)
    payload["resourcesServer"] = {"type": "resources_servers", "name": "placeholder"}
    result = _run_publish(payload, _gym_root(tmp_path))
    assert result.returncode == 2
    assert "unknown fields" in result.stderr


def test_load_compile_result_rejects_explicit_stale_version(tmp_path):
    store_path = tmp_path / "artifacts"
    store = ArtifactCatalog(str(store_path))
    for version in (1, 2):
        release_payload = {
            "refId": "latest-only",
            "version": version,
            "fingerprint": "release-{}".format(version),
            "assetDir": str(tmp_path / "release-v{}".format(version) / "package"),
            "assetSha256": "{:064x}".format(version),
            "taskset": {
                "refId": "latest-only-env",
                "version": version,
                "fingerprint": "taskset-{}".format(version),
                "itemCount": 1,
            },
        }
        store.put_artifact(
            "env_release",
            "latest-only",
            version,
            release_payload,
            fingerprint="release-{}".format(version),
        )
    store.close()

    with pytest.raises(env_publish.GymPublishError, match="version selector"):
        env_publish.load_compile_result(
            {
                "storePath": str(store_path),
                "refId": "latest-only",
                "version": 1,
            }
        )


def test_load_compile_result_rejects_version_with_file_selector(tmp_path):
    with pytest.raises(env_publish.GymPublishError, match="version selector"):
        env_publish.load_compile_result(
            {
                "compileResultPath": str(tmp_path / "compile-result.json"),
                "version": 1,
            }
        )


def _quality_gate(name):
    gate = {
        "gate": name,
        "input_total": 1,
        "not_applicable": 0,
        "applicable_total": 1,
        "passed": 1,
        "failed": 0,
        "skipped_or_unexecuted": 0,
        "pass_rate": 1.0,
        "basis": "test evidence",
        "data_basis": readiness.GATE_DATA_BASIS[name],
    }
    if name == "VersionDrift":
        gate.update(
            {
                "not_applicable": 1,
                "applicable_total": 0,
                "passed": 0,
                "pass_rate": None,
            }
        )
    return gate


def _quality_release_payloads(
    release_root,
    *,
    release_mode="candidate",
    expert_status="passed",
):
    ref_id = "quality-fixture"
    manifest = {
        "ref_id": ref_id,
        "version": 1,
        "profile": "neutral",
    }
    package_files = {
        "manifest.json": json.dumps(manifest, sort_keys=True).encode("utf-8"),
        "tasks.jsonl": b'{"task_id":"task-1"}\n',
    }
    gate_records = [
        _quality_gate(name)
        for name in readiness.REQUIRED_GATES
    ]
    gates_by_name = {gate["gate"]: gate for gate in gate_records}
    if expert_status == "waived":
        gates_by_name["ExpertReview"].update(
            {
                "passed": 0,
                "skipped_or_unexecuted": 1,
                "pass_rate": 0.0,
            }
        )
    quality_levels = {
        "G1": "passed",
        "G2": "passed" if expert_status == "passed" else "conditional",
        "G3": "not_claimed",
    }
    release_grade = (
        "dataset-preview"
        if expert_status == "passed"
        else "preview-candidate"
    )
    quality = {
        "schemaVersion": env_publish.QUALITY_REPORT_SCHEMA_VERSION,
        "refId": ref_id,
        "version": 1,
        "release_grade": release_grade,
        "quality_levels": quality_levels,
        "digests": {
            "content_digest": env_publish.compute_content_digest(
                ref_id, "neutral", package_files
            ),
            "asset_sha256": "0" * 64,
        },
        "gates": gate_records,
        "expert_review": {
            "status": expert_status,
            "reviewed": 1 if expert_status == "passed" else 0,
            "sample_rate": 1.0,
        },
    }
    quality["publication_readiness"] = (
        readiness.evaluate_publication_readiness(
            quality,
            release_mode=release_mode,
        )
    )
    raw_release = {
        "quality": {
            "release_grade": release_grade,
            "quality_levels": quality_levels,
        },
        "release_mode": release_mode,
        "publishable": quality["publication_readiness"]["publishable"],
        "publication_readiness": quality["publication_readiness"],
    }
    return manifest, package_files, quality, raw_release


def _write_quality_release(release_root, quality, raw_release):
    quality_bytes = json.dumps(quality).encode("utf-8")
    (release_root / "quality_report.json").write_bytes(quality_bytes)
    raw_release["quality_report_sha256"] = hashlib.sha256(
        quality_bytes
    ).hexdigest()
    (release_root / "release.json").write_text(
        json.dumps(raw_release), encoding="utf-8"
    )


def test_quality_verification_rejects_tampered_leakage_result(tmp_path):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(release_root)
    )
    leakage = next(
        gate for gate in quality["gates"] if gate["gate"] == "Leakage"
    )
    leakage.update({"passed": 0, "failed": 1, "pass_rate": 0.0})
    _write_quality_release(release_root, quality, raw_release)

    with pytest.raises(env_publish.GymPublishError, match="Leakage"):
        env_publish._load_verified_quality(
            release_root,
            {"refId": "quality-fixture"},
            {"refId": "quality-fixture", "version": 1, "assetSha256": "0" * 64},
            manifest=manifest,
            package_files=package_files,
        )


def test_quality_verification_recomputes_gate_counts(tmp_path):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(release_root)
    )
    leakage = next(
        gate for gate in quality["gates"] if gate["gate"] == "Leakage"
    )
    leakage.update(
        {
            "input_total": 2,
            "applicable_total": 2,
            "passed": 1,
            "failed": 1,
            "pass_rate": 1.0,
        }
    )
    _write_quality_release(release_root, quality, raw_release)

    with pytest.raises(env_publish.GymPublishError, match="pass_rate"):
        env_publish._load_verified_quality(
            release_root,
            {"refId": "quality-fixture"},
            {"refId": "quality-fixture", "version": 1, "assetSha256": "0" * 64},
            manifest=manifest,
            package_files=package_files,
        )


def test_quality_verification_rejects_missing_publication_readiness(tmp_path):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(release_root)
    )
    quality.pop("publication_readiness")
    raw_release.pop("publication_readiness")
    _write_quality_release(release_root, quality, raw_release)

    with pytest.raises(
        env_publish.GymPublishError,
        match="publication readiness",
    ):
        env_publish._load_verified_quality(
            release_root,
            {"refId": "quality-fixture"},
            {"refId": "quality-fixture", "version": 1, "assetSha256": "0" * 64},
            manifest=manifest,
            package_files=package_files,
        )


def test_quality_verification_rejects_tampered_publication_readiness(tmp_path):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(release_root, release_mode="final")
    )
    quality["publication_readiness"]["publishable"] = False
    _write_quality_release(release_root, quality, raw_release)

    with pytest.raises(
        env_publish.GymPublishError,
        match="publication readiness",
    ):
        env_publish._load_verified_quality(
            release_root,
            {"refId": "quality-fixture"},
            {"refId": "quality-fixture", "version": 1, "assetSha256": "0" * 64},
            manifest=manifest,
            package_files=package_files,
        )


def test_quality_verification_rejects_tampered_gate_data_basis(tmp_path):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(release_root)
    )
    quality["gates"][0]["data_basis"] = "caller-asserted"
    _write_quality_release(release_root, quality, raw_release)

    with pytest.raises(env_publish.GymPublishError, match="data_basis"):
        env_publish._load_verified_quality(
            release_root,
            {"refId": "quality-fixture"},
            {"refId": "quality-fixture", "version": 1, "assetSha256": "0" * 64},
            manifest=manifest,
            package_files=package_files,
        )


def test_quality_verification_loads_candidate_but_rejects_final_waiver(
    tmp_path,
):
    release_root = tmp_path / "release"
    release_root.mkdir()
    manifest, package_files, quality, raw_release = (
        _quality_release_payloads(
            release_root,
            release_mode="candidate",
            expert_status="waived",
        )
    )
    _write_quality_release(release_root, quality, raw_release)

    summary = env_publish._load_verified_quality(
        release_root,
        {"refId": "quality-fixture"},
        {"refId": "quality-fixture", "version": 1, "assetSha256": "0" * 64},
        manifest=manifest,
        package_files=package_files,
    )
    assert summary["release_grade"] == "preview-candidate"

    raw_release["release_mode"] = "final"
    raw_release["publishable"] = True
    _write_quality_release(release_root, quality, raw_release)
    with pytest.raises(
        env_publish.GymPublishError,
        match="final release readiness",
    ):
        env_publish._load_verified_quality(
            release_root,
            {"refId": "quality-fixture"},
            {"refId": "quality-fixture", "version": 1, "assetSha256": "0" * 64},
            manifest=manifest,
            package_files=package_files,
        )


def test_publish_rejects_missing_overlay_checkout(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="missing-overlay-assets"
    )
    gym_root = tmp_path / "no-overlay"
    gym_root.mkdir()
    result = _run_publish(_payload(compile_result_path), gym_root)
    assert result.returncode == 2
    assert "overlay" in result.stderr


def test_prepare_script_carries_generated_marker():
    from data_designer.pipelines.envsynth import gym_contract

    script = gym_contract.prepare_script(
        "synth-x", zip_name="package.zip", data_name="synth-x.jsonl"
    )
    assert gym_contract.PREPARE_GENERATED_MARKER.encode("utf-8") in script


def test_publish_rejects_hand_edited_prepare_py(tmp_path):
    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="handedit-assets"
    )
    gym_root = _gym_root(tmp_path)
    bench_dir = gym_root / "overlay" / "benchmarks" / "synth-office-power"
    bench_dir.mkdir(parents=True)
    hand_edited = "# hand edited\nprint('custom')\n"
    (bench_dir / "prepare.py").write_text(hand_edited, encoding="utf-8")
    result = _run_publish(_payload(compile_result_path), gym_root)
    assert result.returncode == 2
    assert "prepare.py" in result.stderr
    assert "hand-edited" in result.stderr
    assert (bench_dir / "prepare.py").read_text(encoding="utf-8") == hand_edited


def test_publish_regenerates_stale_generated_prepare_py(tmp_path):
    from data_designer.pipelines.envsynth import gym_contract

    _, snapshot, compile_result_path = run_template_build(
        tmp_path, TICKETS, asset_name="stale-prepare-assets"
    )
    gym_root = _gym_root(tmp_path)
    first = _run_publish(_payload(compile_result_path), gym_root)
    assert first.returncode == 0, first.stderr
    bench_dir = gym_root / "overlay" / "benchmarks" / "synth-office-power"
    prepare_path = bench_dir / "prepare.py"
    stale = prepare_path.read_bytes() + b"\n# stale local drift\n"
    assert gym_contract.PREPARE_GENERATED_MARKER.encode("utf-8") in stale
    prepare_path.write_bytes(stale)
    again = _run_publish(_payload(compile_result_path), gym_root)
    assert again.returncode == 0, again.stderr
    assert prepare_path.read_bytes() == gym_contract.prepare_script(
        "synth-office-power",
        zip_name="package.zip",
        data_name="synth-office-power.jsonl",
        enforce_whitelist=False,
    )
