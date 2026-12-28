"""Gang partial-start expert follow-up checks."""

from __future__ import annotations

from functools import lru_cache

from data_designer.pipelines.faultsrc.package import project_scenarios
from data_designer.pipelines.faultsrc.recipe import load_recipe


@lru_cache(maxsize=1)
def _snapshot():
    recipe = load_recipe("full")
    catalog = tuple(recipe.catalog_factory())
    family = tuple(
        scenario
        for scenario in catalog
        if scenario.family == "gang-partial-start"
    )
    bundle = project_scenarios(
        family,
        recipe.spec_factory(),
        scenario_validator=lambda scenario, spec: None,
    )
    tasks = {task["task_id"]: task for task in bundle["tasks"]}
    return {scenario.scenario_id: scenario for scenario in catalog}, tasks


def test_vc_gp_201_negative_and_competing_causes_fit_projected_vocab():
    scenarios, tasks = _snapshot()
    scenario = scenarios["fault.vc.gp.201"]
    instruction = tasks["fault.vc.gp.201"]["instruction"]
    vocab_line = next(
        line
        for line in instruction.splitlines()
        if line.startswith("- root_cause_types: ")
    )
    public_vocab = set(vocab_line.split(": ", 1)[1].split(", "))

    assert set(scenario.competing_causes) <= public_vocab
    assert set(scenario.negative_submission["root_cause_types"]) <= public_vocab
    assert scenario.negative_submission["root_cause_types"] != list(
        scenario.root_cause.types
    )
    assert set(scenario.competing_causes) == {
        "device_plugin_alloc_failure",
        "queue_quota_insufficient",
    }
    assert scenario.negative_submission["root_cause_types"] == [
        "device_plugin_alloc_failure"
    ]
    assert scenario.negative_submission["domains"] == ["D5"]

    public_text = "\n".join(scenario.evidence_files.values())
    assert 'status: "True"' in public_text
    assert "Failed to pull image" in public_text
    assert "Back-off pulling image" in public_text
