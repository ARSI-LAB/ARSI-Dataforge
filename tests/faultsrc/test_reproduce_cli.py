"""T4 (§12.2d): reproduce subcommand — verify recorded pins against checkout
HEADs (no automatic checkout), rebuild, and compare package bytes."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from data_designer.pipelines.envsynth.package import ZIP_NAME
from data_designer.pipelines.faultsrc import cli, provenance
from data_designer.pipelines.faultsrc.recipe import ReleaseRecipe

from tests.faultsrc.fixtures import identifiable_scenario, make_spec

MODULE = "reproduce_cli_test_recipe"


def _recipe() -> ReleaseRecipe:
    return ReleaseRecipe(
        name="reproduce-test",
        catalog_factory=lambda: (identifiable_scenario(),),
        spec_factory=make_spec,
        holdout_families=("build-handshake",),
        ref_id="faultsrc-repro-test",
        version=7,
        seed=11,
        release_mode="candidate",
        source_checkout_roots={"cann/hccl": Path("/tmp/pins/hccl")},
    )


def _install(monkeypatch, tmp_path) -> ReleaseRecipe:
    checkout = tmp_path / "pins" / "hccl"
    checkout.mkdir(parents=True, exist_ok=True)
    runtime = tmp_path / "pins" / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    recipe = dataclasses.replace(
        _recipe(),
        source_checkout_roots={"cann/hccl": checkout, "cann/runtime": runtime},
    )
    module = types.ModuleType(MODULE)
    module.RELEASE = recipe
    monkeypatch.setitem(sys.modules, MODULE, module)
    return recipe


def _fake_write(release_dir, scenarios, spec, *, payload=b"fixed-package", **kwargs):
    root = Path(release_dir)
    package = root / "package"
    package.mkdir(parents=True, exist_ok=True)
    (package / "tasks.jsonl").write_bytes(payload)
    (package / "manifest.json").write_bytes(b"{}")
    zip_bytes = b"zip:" + payload
    (root / ZIP_NAME).write_bytes(zip_bytes)
    record = {
        "refId": kwargs["ref_id"],
        "version": kwargs["version"],
        "assetSha256": hashlib.sha256(zip_bytes).hexdigest(),
    }
    if kwargs.get("provenance") is not None:
        record["provenance"] = dict(kwargs["provenance"])
    (root / "release.json").write_text(json.dumps(record), encoding="utf-8")
    return {"release": record}


def _published(tmp_path, recipe, **prov_overrides):
    prov = provenance.build_provenance(
        recipe.catalog_factory(), recipe.spec_factory(),
        recipe_name=recipe.name, seed=recipe.seed,
    )
    prov.update(prov_overrides)
    target = tmp_path / "published"
    _ = _fake_write(
        str(target), None, None,
        ref_id=recipe.ref_id, version=recipe.version, provenance=prov,
    )
    return target, prov


def _patch(monkeypatch, *, write_payload=b"fixed-package", head="a" * 40):
    monkeypatch.setattr(
        cli, "build_split_plan",
        lambda scenarios, *, holdout_families, root_coverage_policy=None: {
            "search_train": [], "validation": [], "holdout": ["x"],
        },
    )
    monkeypatch.setattr(
        cli.release, "write_release",
        lambda release_dir, scenarios, spec, **kwargs: _fake_write(
            release_dir, scenarios, spec, payload=write_payload, **kwargs
        ),
    )

    class _Completed:
        stdout = head + "\n"

    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: _Completed())


def _run(target):
    return cli.main(
        ["reproduce", "--release-dir", str(target), "--recipe", f"{MODULE}:RELEASE"]
    )


def test_reproduce_byte_identical(monkeypatch, tmp_path, capsys):
    recipe = _install(monkeypatch, tmp_path)
    _ = _published(tmp_path, recipe)
    target, prov = _
    _patch(monkeypatch)
    summary = _run(target)
    assert summary["reproduced"] is True
    assert summary["ref_id"] == recipe.ref_id
    assert summary["version"] == 7


def test_reproduce_marks_rebuild_as_reproduction_only(
    monkeypatch, tmp_path
):
    recipe = _install(monkeypatch, tmp_path)
    target, _ = _published(tmp_path, recipe)
    _patch(monkeypatch)
    captured = {}

    def capture_write(release_dir, scenarios, spec, **kwargs):
        captured.update(kwargs)
        return _fake_write(
            release_dir,
            scenarios,
            spec,
            payload=b"fixed-package",
            **kwargs,
        )

    monkeypatch.setattr(cli.release, "write_release", capture_write)

    _ = _run(target)

    assert captured["reproduction_only"] is True


def test_reproduce_requires_provenance(monkeypatch, tmp_path):
    recipe = _install(monkeypatch, tmp_path)
    target = tmp_path / "published"
    _ = _fake_write(str(target), None, None, ref_id=recipe.ref_id, version=7)
    _patch(monkeypatch)
    with pytest.raises(ValueError, match="provenance"):
        _ = _run(target)


def test_reproduce_rejects_pin_drift(monkeypatch, tmp_path):
    recipe = _install(monkeypatch, tmp_path)
    target, _ = _published(tmp_path, recipe, pins={"cann/hccl": "f" * 40})
    _patch(monkeypatch)
    with pytest.raises(ValueError, match="pins"):
        _ = _run(target)


def test_reproduce_rejects_scenario_data_drift(monkeypatch, tmp_path):
    recipe = _install(monkeypatch, tmp_path)
    target, _ = _published(tmp_path, recipe, scenario_data_digest="0" * 64)
    _patch(monkeypatch)
    with pytest.raises(ValueError, match="scenario data"):
        _ = _run(target)


def test_reproduce_detects_byte_mismatch(monkeypatch, tmp_path):
    recipe = _install(monkeypatch, tmp_path)
    target, _ = _published(tmp_path, recipe)
    _patch(monkeypatch, write_payload=b"different-package")
    with pytest.raises(ValueError, match="byte"):
        _ = _run(target)


def test_reproduce_rejects_checkout_head_mismatch(monkeypatch, tmp_path):
    recipe = _install(monkeypatch, tmp_path)
    target, _ = _published(tmp_path, recipe)
    _patch(monkeypatch, head="b" * 40)
    with pytest.raises(ValueError, match="HEAD"):
        _ = _run(target)
