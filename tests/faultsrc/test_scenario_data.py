"""Data-driven scenario layer: JSON round-trip fidelity and family loading.

The refactor invariant: every catalog scenario survives to_dict -> JSON ->
from_dict with exact dataclass equality (tuples restored, not lists).
"""

from __future__ import annotations

import json
import dataclasses
import os
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenario_data import (
    dump_family,
    load_family,
    scenario_from_dict,
    scenario_to_dict,
)
from data_designer.pipelines.faultsrc.chain import ChainStep, Clock
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.generator import RootCauseSpec
from data_designer.pipelines.faultsrc.removal import RetainedClue


def test_roundtrip_preserves_every_catalog_scenario():
    for scenario in load_recipe("full").catalog_factory():
        assert scenario_from_dict(scenario_to_dict(scenario)) == scenario


def test_roundtrip_through_json_bytes_preserves_types():
    for scenario in load_recipe("full").catalog_factory():
        revived = json.loads(json.dumps(scenario_to_dict(scenario), sort_keys=True))
        assert scenario_from_dict(revived) == scenario


def test_declared_tuple_fields_are_tuples_not_lists():
    # Independent expectation: the dataclass declarations, not the loader
    # output. Disabling tuple restoration must fail here even though the
    # round-trip equalities above would drift on both sides together.
    for scenario in load_recipe("full").catalog_factory():
        for name in ("competing_causes", "distinguishing_observables", "requested_observations"):
            assert isinstance(getattr(scenario, name), tuple), name
        assert isinstance(scenario.chain.steps, tuple)
        for step in scenario.chain.steps:
            assert isinstance(step, ChainStep)
            assert isinstance(step.evidence, AnchorRef)
        assert isinstance(scenario.chain.clock, Clock)
        assert isinstance(scenario.chain.clock.skew_by_rank, tuple)
        for pair in scenario.chain.clock.skew_by_rank:
            assert isinstance(pair, tuple)
        for name in ("removed_nodes", "removed_artifacts", "absence_signals", "retained_clues"):
            assert isinstance(getattr(scenario.removal, name), tuple), name
        for clue in scenario.removal.retained_clues:
            assert isinstance(clue, RetainedClue)
        assert isinstance(scenario.root_cause, RootCauseSpec)
        for name in ("types", "targets", "domains", "locations"):
            assert isinstance(getattr(scenario.root_cause, name), tuple), name
        assert isinstance(scenario.evidence_catalog, tuple)
        assert isinstance(scenario.replay_views, tuple)


def test_load_family_reads_canonical_data_file(tmp_path):
    scenario = load_recipe("full").catalog_factory()[0]
    (tmp_path / "fam.json").write_text(
        json.dumps([scenario_to_dict(scenario)], sort_keys=True), encoding="utf-8"
    )
    assert load_family("fam", data_dir=tmp_path) == (scenario,)


def test_load_family_rejects_non_list_payload(tmp_path):
    (tmp_path / "bad.json").write_text('{"scenario_id": "x"}', encoding="utf-8")
    try:
        load_family("bad", data_dir=tmp_path)
    except ValueError as exc:
        assert "list" in str(exc)
    else:
        raise AssertionError("expected ValueError for non-list payload")


def test_load_family_does_not_derive_deployment_topology_from_gold_location(tmp_path):
    scenario = next(
        item
        for item in load_recipe("full").catalog_factory()
        if "rank-" in item.root_cause.locations[0]
        and "node-" in item.root_cause.locations[0]
    )
    topology_path = (
        f"/data/evidence/{scenario.scenario_id}/topology/deployment-topology.json"
    )
    without_topology = dataclasses.replace(
        scenario,
        evidence_files={
            path: content
            for path, content in scenario.evidence_files.items()
            if path != topology_path
        },
        evidence_catalog=tuple(
            entry
            for entry in scenario.evidence_catalog
            if entry.get("kind") != "deployment_topology"
        ),
    )
    (tmp_path / "family.json").write_text(
        json.dumps([scenario_to_dict(without_topology)]), encoding="utf-8"
    )

    loaded = load_family("family", data_dir=tmp_path)[0]

    assert topology_path not in loaded.evidence_files
    assert not any(
        entry.get("kind") == "deployment_topology"
        for entry in loaded.evidence_catalog
    )


def test_load_family_does_not_inject_topology_for_control_plane_location(tmp_path):
    scenario = next(
        item
        for item in load_recipe("full").catalog_factory()
        if "ascend-operator.ranktable.control"
        in item.symptom.get("entry_codes", ())
    )
    control_plane = dataclasses.replace(
        scenario,
        evidence_files={
            path: content
            for path, content in scenario.evidence_files.items()
            if "deployment-topology" not in path
        },
        evidence_catalog=tuple(
            entry
            for entry in scenario.evidence_catalog
            if entry.get("kind") != "deployment_topology"
        ),
    )
    (tmp_path / "control.json").write_text(
        json.dumps([scenario_to_dict(control_plane)]), encoding="utf-8"
    )

    loaded = load_family("control", data_dir=tmp_path)[0]

    assert not any(
        entry.get("kind") == "deployment_topology"
        for entry in loaded.evidence_catalog
    )


@pytest.mark.parametrize("name", ["../escape", "nested/family", ".hidden", ".."])
def test_load_family_rejects_unsafe_names(tmp_path, name):
    outside = tmp_path.parent / "escape.json"
    outside.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="safe identifier"):
        load_family(name, data_dir=tmp_path)


@pytest.mark.parametrize(
    ("name", "escaped_name"),
    [
        ("../escape", ("escape.json",)),
        ("nested/family", ("nested", "family.json")),
        (".hidden", (".hidden.json",)),
        ("..", ("..json",)),
    ],
)
def test_dump_family_rejects_unsafe_names_without_writing_outside(
    tmp_path, name, escaped_name
):
    data_dir = tmp_path / "data"
    with pytest.raises(ValueError, match="safe identifier"):
        dump_family(name, [], data_dir=data_dir)

    assert not data_dir.exists()
    assert not (tmp_path / Path(*escaped_name)).exists()


def test_load_family_rejects_symlink_escape(tmp_path):
    outside = tmp_path.parent / "outside-family.json"
    outside.write_text("[]", encoding="utf-8")
    linked = tmp_path / "family.json"
    try:
        os.symlink(outside, linked)
    except OSError as error:
        pytest.skip("symlink creation is unavailable: {}".format(error))

    with pytest.raises(ValueError, match="symlink"):
        load_family("family", data_dir=tmp_path)


def test_batch_style_name_roundtrips(tmp_path):
    scenario = load_recipe("full").catalog_factory()[0]
    path = dump_family("batch_2026-001", [scenario], data_dir=tmp_path)

    assert path == tmp_path / "batch_2026-001.json"
    assert load_family("batch_2026-001", data_dir=tmp_path) == (scenario,)
