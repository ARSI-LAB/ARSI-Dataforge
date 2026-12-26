"""Recipe scoring contract."""

from __future__ import annotations

import pytest

from data_designer.pipelines.faultsrc.recipe import ReleaseRecipe
from tests.faultsrc.fixtures import ambiguous_scenario, make_spec


def _recipe(**overrides):
    values = {
        "name": "test",
        "catalog_factory": lambda: (ambiguous_scenario(),),
        "spec_factory": make_spec,
        "holdout_families": ("build-handshake",),
        "ref_id": "faultsrc-recipe-test",
        "version": 1,
    }
    values.update(overrides)
    return ReleaseRecipe(**values)


def test_recipe_scoring_defaults_to_frozen_pass_score():
    assert _recipe().scoring == {"pass_score": 0.7}


def test_recipe_scoring_validates_pass_score():
    with pytest.raises(ValueError, match="pass_score"):
        _ = _recipe(scoring={"pass_score": 1.1})
