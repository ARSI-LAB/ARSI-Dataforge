"""Causal chain + clock model and root-cause removal boundary checks."""

import dataclasses

import pytest

from data_designer.pipelines.faultsrc.chain import CausalChain, ChainStep, Clock
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.removal import RemovalSpec, RetainedClue


def _anchor(kind="source_anchor"):
    if kind == "source_anchor":
        return AnchorRef(kind=kind, repo="cann/hccl", file="a.cc", line=1)
    return AnchorRef(kind=kind, ref="doc")


def _step(index, node, kind="source_anchor", timestamp_ms=None, rank=""):
    return ChainStep(
        step=index,
        node=node,
        domain="D4",
        component="hccl",
        evidence=_anchor(kind),
        rank=rank,
        timestamp_ms=timestamp_ms,
    )


def _chain():
    return CausalChain(
        steps=(
            _step(0, "rc.peer_process_exit", timestamp_ms=1000, rank="rank-3"),
            _step(1, "peer_absent_at_handshake", timestamp_ms=2000, rank="rank-0"),
            _step(2, "ei0006_all_ranks", kind="doc_anchor", timestamp_ms=3000),
        ),
        clock=Clock(mode="single_reference", timezone="UTC", skew_ms=0),
    )


def test_chain_validates_and_grades_by_weakest_anchor():
    chain = _chain()
    chain.validate()
    assert chain.grade == "source-anchored"
    mixed = CausalChain(
        steps=(_step(0, "rc", kind="log_anchor"), _step(1, "symptom")),
        clock=Clock(),
    )
    mixed.validate()
    assert mixed.grade == "report-derived"


def test_chain_requires_contiguous_order_and_unique_nodes():
    with pytest.raises(ValueError):
        CausalChain(steps=(_step(0, "a"), _step(2, "b")), clock=Clock()).validate()
    with pytest.raises(ValueError):
        CausalChain(steps=(_step(0, "a"), _step(1, "a")), clock=Clock()).validate()
    with pytest.raises(ValueError):
        CausalChain(steps=(), clock=Clock()).validate()


def test_chain_timestamps_must_be_causally_ordered():
    with pytest.raises(ValueError):
        CausalChain(
            steps=(
                _step(0, "a", timestamp_ms=2000),
                _step(1, "b", timestamp_ms=1000),
            ),
            clock=Clock(),
        ).validate()


def test_chain_can_mark_root_after_entry_reporter():
    steps = (
        dataclasses.replace(
            _step(0, "entry_reporter", timestamp_ms=1000),
            entry_code="EI0006",
        ),
        _step(1, "rc.ranktable_not_ready", timestamp_ms=2000),
        _step(2, "fallback_exit", timestamp_ms=3000),
    )
    chain = CausalChain(steps=steps, clock=Clock(), root_step_index=1)
    chain.validate()
    assert chain.root_step.step == 1
    assert chain.root_node == "rc.ranktable_not_ready"
    _removal(removed_nodes=("rc.ranktable_not_ready",)).validate(chain)

    with pytest.raises(ValueError, match="root_step_index"):
        CausalChain(steps=steps, clock=Clock(), root_step_index=3).validate()


def test_s0_clock_is_single_reference_with_zero_skew():
    Clock().validate()
    with pytest.raises(ValueError):
        Clock(mode="single_reference", skew_ms=5).validate()
    with pytest.raises(ValueError):
        Clock(mode="per_rank").validate()


def _removal(**extra):
    spec = {
        "removed_nodes": ("rc.peer_process_exit",),
        "removed_artifacts": ("rank-3-crash-stack",),
        "retained_clues": (
            RetainedClue(
                id="ev.rank3.handshake_absence",
                kind="absence_signal",
                target="rank-3",
                expected="handshake log",
            ),
        ),
        "absence_signals": ("rank-3-silent",),
    }
    spec.update(extra)
    return RemovalSpec(**spec)


def test_removal_accepts_precise_boundary():
    _removal().validate(_chain())


def test_removal_must_remove_the_root_node():
    with pytest.raises(ValueError):
        _removal(removed_nodes=("peer_absent_at_handshake",)).validate(_chain())
    with pytest.raises(ValueError):
        _removal(removed_nodes=("not_in_chain",)).validate(_chain())


def test_removal_requires_sufficient_clues():
    with pytest.raises(ValueError):
        _removal(retained_clues=(), absence_signals=()).validate(_chain())


def test_removal_artifacts_and_clues_must_be_disjoint():
    with pytest.raises(ValueError):
        _removal(removed_artifacts=("ev.rank3.handshake_absence",)).validate(_chain())
