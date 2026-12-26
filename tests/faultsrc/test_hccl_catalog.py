"""S0 authored scenario catalog must pass the frozen budget/quality gate.

The catalog is human-authored content anchored to the verified S0 anchor
catalog; these tests freeze the gate contract, not the per-scenario answers.
"""

from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.catalog import (
    catalog_report,
    validate_s0_catalog,
    S0_VERIFIED_SINGLETON_CODES,
)
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios


def _spec():
    return ascend.make_spec(
        pins=ascend.s0_pins(ascend.S0_VERIFIED_CREDENTIALS), vocab=ascend.S0_VOCAB
    )


def test_catalog_passes_s0_gate():
    scenarios = build_scenarios()
    validate_s0_catalog(scenarios, _spec())


def test_catalog_report_covers_budget():
    report = catalog_report(build_scenarios())
    assert 15 <= report["total"] <= 20
    assert set(report["by_family"]) == set(ascend.S0_FAMILIES)
    assert 1 <= report["ambiguous"] <= 2
    for level in ("L1", "L2", "L3"):
        assert report["by_difficulty"].get(level, 0) >= 1
    assert report["by_grade"] == {"source-anchored": report["total"]}


def test_catalog_covers_entry_code_and_asymmetry_budget():
    """§7.2: 3-5 entry codes, >=3 scenarios and >=2 root types per code,
    >=2 multi-rank-asymmetric scenarios in build-handshake/execution-sync.
    Verified singleton codes (EI0016) are an explicit, bounded exemption."""
    report = catalog_report(build_scenarios())
    by_code = report["by_entry_code"]
    assert 3 <= len(by_code) <= 5
    for code, count in by_code.items():
        if code in S0_VERIFIED_SINGLETON_CODES:
            continue
        assert count >= 3, code
        assert len(report["root_causes_by_entry_code"][code]) >= 2, code
    for family in ("build-handshake", "execution-sync"):
        assert report["asymmetric_by_family"].get(family, 0) >= 2, family
    assert report["by_difficulty"].get("L3", 0) >= 2


def test_catalog_report_tracks_environmental_roots():
    scenarios = build_scenarios()
    report = catalog_report(scenarios)
    expected = sum(1 for s in scenarios if s.chain.steps[0].environmental_event)
    assert expected >= 1
    assert report["environmental_roots"] == expected
    assert report["environmental_ratio"] == expected / report["total"]


def test_chain_source_anchors_reference_verified_repos():
    for scenario in build_scenarios():
        for step in scenario.chain.steps:
            if step.evidence.kind == "source_anchor":
                assert step.evidence.repo in ascend.S0_VERIFIED_CREDENTIALS, (
                    scenario.scenario_id,
                    step.evidence.repo,
                )


def test_ambiguous_gold_abstains_and_negative_guesses():
    ambiguous = [s for s in build_scenarios() if s.ambiguous]
    assert ambiguous
    for scenario in ambiguous:
        gold = scenario.gold_submission()
        assert gold["status"] == "insufficient_evidence"
        assert gold["root_cause_types"] == []
        assert gold["requested_observations"]
        assert scenario.negative_submission["status"] == "concluded"
        assert scenario.negative_submission["root_cause_types"]
