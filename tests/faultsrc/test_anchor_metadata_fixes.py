"""Regression checks for shared source-pin metadata."""

from __future__ import annotations

from data_designer.pipelines.faultsrc.scenarios.ascend import (
    S1_ROOT_CAUSE_ANCHORS,
)


def test_huge_page_shared_anchor_points_to_huge_only_branch():
    anchor = S1_ROOT_CAUSE_ANCHORS["huge_page_policy_misconfig"]

    assert anchor.repo == "cann/runtime"
    assert anchor.file.endswith("/api_impl_memory.cc")
    assert anchor.line == 355
    assert anchor.function == "ApiImpl::DevMalloc"
