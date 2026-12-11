"""Committed byte-contract guard for the frozen scenario data (design §8).

Package projections serialize mappings in insertion order; re-exporting
``scenarios/data/*.json`` with sorted keys once drifted the published bytes.
This test pins the published v8 identity through a deterministic full-catalog
build so any key-order or content drift in the data files fails here. It needs
neither source clones nor expert evidence: both only affect release-side
verification and the gate report, never the package bytes. v8 lays evidence out
as the Ascend FaultDiag log-collection archive (FD canonical filenames under
process_log/, dl_log/, device_log/, topology/, configs/, ...).
"""

from data_designer.pipelines.faultsrc import api
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenarios.catalog import validate_combined_scenario
from data_designer.pipelines.faultsrc.scenarios.strategies import REFERENCE_STRATEGIES
from data_designer.pipelines.faultsrc.split import build_split_plan

PUBLISHED_FINGERPRINT = "6c5b21683a294bae"
PUBLISHED_TASKS_SHA256 = "d68f747e3a1b42a07a72fc7d3aa5ebfe7bd7f334bfdd763cc4a00893e56e9ee9"
PUBLISHED_ASSET_SHA256 = "ba6eabcabec30e2543e0f6dcde4585891847e0b078c9552fea7c1bc0560741b4"


def test_full_catalog_build_matches_published_v8_bytes():
    recipe = load_recipe("full")
    catalog = recipe.catalog_factory()
    spec = recipe.spec_factory()
    plan = build_split_plan(catalog, holdout_families=list(recipe.holdout_families))
    bundle = api.build_package(
        catalog,
        spec,
        ref_id="ascend-faultsrc",
        version=8,
        seed=42,
        strategies=REFERENCE_STRATEGIES,
        split_plan=plan,
        scenario_validator=validate_combined_scenario,
    )
    assert bundle.manifest["fingerprint"] == PUBLISHED_FINGERPRINT
    assert bundle.manifest["tasks_sha256"] == PUBLISHED_TASKS_SHA256
    assert bundle.asset_sha256 == PUBLISHED_ASSET_SHA256
