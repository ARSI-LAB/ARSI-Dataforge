"""§12.3 retired mechanism: markers live in the frozen data files, the loader
filters them, IDs are never deleted, and the active set drives the split."""

from __future__ import annotations

import dataclasses
import json

import pytest

from data_designer.pipelines.faultsrc.scenario_data import (
    dump_family,
    load_family,
    scenario_from_dict,
    scenario_to_dict,
)
from tests.faultsrc.fixtures import identifiable_scenario


def _payloads():
    active = scenario_to_dict(identifiable_scenario())
    gone = scenario_to_dict(identifiable_scenario())
    gone["scenario_id"] = "fault.demo.gone.001"
    gone["retired"] = True
    gone["retired_reason"] = "anchor text removed upstream (GONE)"
    return [active, gone]


def test_scenario_defaults_to_active():
    scenario = identifiable_scenario()
    assert scenario.retired is False
    assert scenario.retired_reason == ""


def test_roundtrip_preserves_retirement_marker():
    payload = _payloads()[1]
    scenario = scenario_from_dict(payload)
    assert scenario.retired is True
    assert scenario.retired_reason == payload["retired_reason"]
    restored = scenario_to_dict(scenario)
    assert restored["retired"] is True
    assert restored["retired_reason"] == payload["retired_reason"]


def test_load_family_filters_retired_by_default(tmp_path):
    path = tmp_path / "demo.json"
    path.write_text(json.dumps(_payloads(), ensure_ascii=False), encoding="utf-8")
    active = load_family("demo", data_dir=tmp_path)
    assert [s.scenario_id for s in active] == [identifiable_scenario().scenario_id]
    every = load_family("demo", data_dir=tmp_path, include_retired=True)
    assert len(every) == 2
    assert {s.scenario_id for s in every} == {
        identifiable_scenario().scenario_id, "fault.demo.gone.001"
    }


def test_retired_marker_survives_dump(tmp_path):
    scenarios = [scenario_from_dict(p) for p in _payloads()]
    dump_family("demo", scenarios, data_dir=tmp_path)
    rows = json.loads((tmp_path / "demo.json").read_text(encoding="utf-8"))
    assert rows[1]["retired"] is True
    assert rows[1]["scenario_id"] == "fault.demo.gone.001"  # ID kept, not deleted


def test_retirement_reason_required_when_retired():
    payload = _payloads()[1]
    payload["retired_reason"] = ""
    with pytest.raises(ValueError, match="retired_reason"):
        scenario_from_dict(payload)
