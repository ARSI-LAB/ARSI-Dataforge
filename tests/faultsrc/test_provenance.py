"""T4 (§12.2d): opt-in provenance block, pin-history ledger, reproduce inputs.

Default builds must stay byte-identical to the pre-provenance packages; the
provenance asset only appears when explicitly requested.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.envsynth import package as env_package
from data_designer.pipelines.faultsrc import api, provenance

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
)


def _scenarios():
    return [identifiable_scenario(), ambiguous_scenario()]


def test_build_provenance_shape_and_determinism():
    scenarios = _scenarios()
    spec = make_spec()
    prov = provenance.build_provenance(
        scenarios, spec, recipe_name="full", seed=42
    )
    assert prov["schemaVersion"] == 1
    assert prov["recipe"] == {"name": "full", "seed": 42}
    assert prov["pins"] == {pin.repo: pin.commit for pin in spec.pins}
    assert prov["perturbation_operator_version"]
    assert prov["content_digest_exclusions"] == ["pinned_commit"]
    assert len(prov["scenario_data_digest"]) == 64
    again = provenance.build_provenance(scenarios, spec, recipe_name="full", seed=42)
    assert prov == again


def test_scenario_data_digest_tracks_content():
    scenarios = _scenarios()
    base = provenance.scenario_data_digest(scenarios)
    edited = [
        dataclasses.replace(scenarios[0], causal_summary="a different summary"),
        scenarios[1],
    ]
    assert provenance.scenario_data_digest(edited) != base


def test_append_pin_history_is_append_only(tmp_path):
    path = tmp_path / "ledger" / "pin-history.jsonl"
    entry = {
        "repo": "cann/hccl",
        "old_sha": "a" * 40,
        "new_sha": "b" * 40,
        "version": 8,
        "refreshedAt": "2026-12-01T00:00:00Z",
    }
    provenance.append_pin_history(path, [entry])
    provenance.append_pin_history(path, [dict(entry, version=9)])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["version"] for row in rows] == [8, 9]
    with pytest.raises(ValueError):
        provenance.append_pin_history(path, [{"repo": "cann/hccl"}])


def test_provenance_asset_is_opt_in():
    scenarios = _scenarios()
    spec = make_spec()
    plain = api.build_package(scenarios, spec, ref_id="faultsrc-prov-test")
    assert "audit/provenance.json" not in plain.files
    prov = provenance.build_provenance(scenarios, spec, recipe_name="full", seed=42)
    with_prov = api.build_package(
        scenarios, spec, ref_id="faultsrc-prov-test", provenance=prov
    )
    assert "audit/provenance.json" not in with_prov.files
    assert "audit/provenance.json" not in plain.files
    # Provenance is release metadata, not package content.
    for path, data in plain.files.items():
        if path in ("manifest.json", "tasks.jsonl", "audit/manifest.json"):
            continue
        assert with_prov.files[path] == data, path


def test_write_release_extra_record_merge_and_immutability(tmp_path):
    scenarios = _scenarios()
    bundle = api.build_package(scenarios, make_spec(), ref_id="faultsrc-prov-test")
    prov = provenance.build_provenance(scenarios, make_spec(), recipe_name="full", seed=42)
    target = tmp_path / "release"
    record = env_package.write_release(
        str(target), bundle, extra_record={"provenance": prov}
    )
    assert record["provenance"] == prov
    on_disk = json.loads((target / "release.json").read_text(encoding="utf-8"))
    assert on_disk["provenance"] == prov
    # Idempotent rewrite with the same extra record is allowed.
    env_package.write_release(str(target), bundle, extra_record={"provenance": prov})
    with pytest.raises(env_package.EnvPackageError):
        env_package.write_release(
            str(target), bundle, extra_record={"provenance": dict(prov, seed=99)}
        )
