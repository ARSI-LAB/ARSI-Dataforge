"""Data-driven scenario layer: JSON round-trip fidelity and family loading.

The refactor invariant: every catalog scenario survives to_dict -> JSON ->
from_dict with exact dataclass equality (tuples restored, not lists).
"""

from __future__ import annotations

import json

from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenario_data import (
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
