"""Anchor-quality gate: entry reports and root causes must be white-box anchored.

Design §6.1: every entry-code report step carries a verified source anchor;
the root-cause step carries a source anchor unless it is an explicitly
declared environmental event (process exit, link down, app divergence),
which may fall back to a doc anchor. Doc anchors must never silently stand
in for code anchors.
"""

from __future__ import annotations

import dataclasses

import pytest

from data_designer.pipelines.faultsrc.chain import ChainStep
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.scenarios.ascend import S0_ROOT_CAUSE_ANCHORS
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.validators import validate_scenario

from tests.faultsrc.fixtures import identifiable_scenario, make_spec


def _replace_step(scenario, index, **updates):
    steps = tuple(
        dataclasses.replace(step, **updates) if step.step == index else step
        for step in scenario.chain.steps
    )
    return dataclasses.replace(
        scenario, chain=dataclasses.replace(scenario.chain, steps=steps)
    )


def test_fixture_entry_step_is_source_anchored_and_marked():
    scenario = identifiable_scenario()
    entry = scenario.chain.steps[-1]
    assert entry.entry_code == "EI0006"
    assert entry.evidence.kind == "source_anchor"
    validate_scenario(scenario, make_spec())


def test_entry_step_with_doc_anchor_is_rejected():
    scenario = _replace_step(
        identifiable_scenario(), 2,
        evidence=AnchorRef(kind="doc_anchor", ref="ei0006-doc"),
    )
    with pytest.raises(ValueError, match="entry"):
        validate_scenario(scenario, make_spec())


def test_entry_code_outside_symptom_codes_is_rejected():
    scenario = _replace_step(identifiable_scenario(), 2, entry_code="EI0002")
    with pytest.raises(ValueError, match="entry_code"):
        validate_scenario(scenario, make_spec())


def test_symptom_entry_code_must_be_covered_by_a_chain_step():
    scenario = _replace_step(identifiable_scenario(), 2, entry_code="")
    with pytest.raises(ValueError, match="EI0006"):
        validate_scenario(scenario, make_spec())


def test_root_step_doc_anchor_without_declaration_is_rejected():
    scenario = _replace_step(
        identifiable_scenario(), 0,
        evidence=AnchorRef(kind="doc_anchor", ref="ei0006-doc"),
    )
    with pytest.raises(ValueError, match="root"):
        validate_scenario(scenario, make_spec())


def test_parser_anchored_root_is_allowed_at_parser_grade():
    anchor = AnchorRef(
        kind="parser_anchor",
        repo="ascend/memcache",
        ref="libubsio-loader@v1",
    )
    scenario = _replace_step(
        identifiable_scenario(),
        0,
        evidence=anchor,
    )
    scenario = dataclasses.replace(scenario, evidence_grade="parser-anchored")
    validate_scenario(scenario, make_spec())


def test_log_anchored_root_is_allowed_at_report_grade():
    anchor = AnchorRef(
        kind="log_anchor",
        ref="closed-component-log@2026-11-26",
    )
    scenario = _replace_step(
        identifiable_scenario(),
        0,
        evidence=anchor,
    )
    scenario = dataclasses.replace(scenario, evidence_grade="report-derived")
    validate_scenario(scenario, make_spec())


def test_expert_anchor_cannot_support_root_cause_by_itself():
    scenario = _replace_step(
        identifiable_scenario(),
        0,
        evidence=AnchorRef(kind="expert_anchor", ref="review-note-42"),
    )
    with pytest.raises(ValueError, match="root"):
        validate_scenario(scenario, make_spec())


def test_root_step_doc_anchor_with_environmental_declaration_passes():
    scenario = _replace_step(
        identifiable_scenario(), 0,
        evidence=AnchorRef(kind="doc_anchor", ref="ei0006-doc"),
        environmental_event=True,
    )
    validate_scenario(scenario, make_spec())


def test_environmental_declaration_on_non_root_step_is_rejected():
    scenario = _replace_step(identifiable_scenario(), 1, environmental_event=True)
    with pytest.raises(ValueError, match="environmental"):
        validate_scenario(scenario, make_spec())


def test_environmental_declaration_requires_doc_anchor():
    scenario = _replace_step(identifiable_scenario(), 0, environmental_event=True)
    with pytest.raises(ValueError, match="environmental"):
        validate_scenario(scenario, make_spec())


def test_chain_step_field_types_are_validated():
    base = identifiable_scenario().chain.steps[0]
    with pytest.raises(ValueError):
        dataclasses.replace(base, entry_code=6).validate()
    with pytest.raises(ValueError):
        dataclasses.replace(base, environmental_event="yes").validate()


def test_s0_root_cause_anchors_are_verified_source_anchors():
    assert S0_ROOT_CAUSE_ANCHORS
    for root_type, anchor in S0_ROOT_CAUSE_ANCHORS.items():
        anchor.validate()
        assert anchor.kind == "source_anchor", root_type
        assert anchor.repo == "cann/hcomm", root_type
        assert isinstance(anchor.line, int) and anchor.line > 0, root_type
        assert anchor.function.strip(), root_type


def test_s0_catalog_entry_and_root_steps_are_white_box_anchored():
    for scenario in build_scenarios():
        root = scenario.chain.steps[0]
        assert root.evidence.kind == "source_anchor" or (
            root.environmental_event and root.evidence.kind == "doc_anchor"
        ), scenario.scenario_id
        for step in scenario.chain.steps:
            if step.entry_code:
                assert step.evidence.kind == "source_anchor", (
                    scenario.scenario_id, step.node
                )
        covered = {step.entry_code for step in scenario.chain.steps if step.entry_code}
        assert set(scenario.symptom["entry_codes"]) <= covered, scenario.scenario_id


def test_entry_anchor_must_belong_to_verified_code_catalog():
    verified = AnchorRef(
        kind="source_anchor", repo="cann/hcomm",
        file="src/legacy/ascend910/algorithm/impl/resource_manager/hccl_socket_manager.cc",
        line=821, function="HcclSocketManager::WaitLinkEstablish",
    )
    spec = dataclasses.replace(make_spec(), entry_anchors={"EI0006": (verified,)})
    # The synthetic fixture entry anchor is not the verified one -> rejected.
    with pytest.raises(ValueError, match="verified"):
        validate_scenario(identifiable_scenario(), spec)


def test_entry_anchor_catalog_identity_ignores_frozen_proof_fields():
    entry = identifiable_scenario().chain.steps[-1].evidence
    verified = dataclasses.replace(
        entry,
        expected_text="return strings.Contains(faultCode, code)",
        expected_guard="code != \"\"",
    )
    spec = dataclasses.replace(make_spec(), entry_anchors={"EI0006": (verified,)})

    validate_scenario(identifiable_scenario(), spec)


def test_environmental_declaration_outside_allowlist_is_rejected():
    spec = dataclasses.replace(make_spec(), environmental_root_types=("slow_node",))
    scenario = _replace_step(
        identifiable_scenario(), 0,
        evidence=AnchorRef(kind="doc_anchor", ref="ei0006-doc"),
        environmental_event=True,
    )
    with pytest.raises(ValueError, match="environmental"):
        validate_scenario(scenario, spec)


def test_s0_environmental_allowlist_covers_catalog_declarations():
    from data_designer.pipelines.faultsrc.scenarios.ascend import S0_ENVIRONMENTAL_ROOT_TYPES

    for scenario in build_scenarios():
        root = scenario.chain.steps[0]
        if root.environmental_event:
            assert set(scenario.root_cause.types) <= set(S0_ENVIRONMENTAL_ROOT_TYPES), (
                scenario.scenario_id
            )


def test_spec_rejects_invalid_entry_anchor_entries():
    spec = dataclasses.replace(
        make_spec(), entry_anchors={"EI0006": (AnchorRef(kind="source_anchor"),)}
    )
    with pytest.raises(ValueError, match="entry_anchors"):
        spec.validate()


def test_spec_rejects_environmental_root_types_outside_vocab():
    spec = dataclasses.replace(
        make_spec(), environmental_root_types=("not_a_root_type",)
    )
    with pytest.raises(ValueError, match="environmental_root_types"):
        spec.validate()
