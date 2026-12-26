"""Kernel object contracts: source pins, anchors, evidence-grade mapping."""

import pytest

from data_designer.pipelines.faultsrc.error_sites import (
    AnchorRef,
    ErrorSite,
    grade_for_anchor_kinds,
)
from data_designer.pipelines.faultsrc.source_pins import SourcePin


def _pin(**extra):
    pin = {
        "repo": "cann/hccl",
        "url": "https://gitcode.com/cann/hccl",
        "tag": "v0.1-test",
        "commit": "a" * 40,
        "license": "reviewed",
        "build_id": "build-1",
        "version_string": "0.1.0",
    }
    pin.update(extra)
    return SourcePin(**pin)


def test_source_pin_accepts_complete_record():
    pin = _pin()
    pin.validate()
    assert pin.repo == "cann/hccl"


def test_source_pin_rejects_missing_credentials():
    for field in ("repo", "url", "commit", "license"):
        with pytest.raises(ValueError, match=field):
            _pin(**{field: ""}).validate()


def test_source_anchor_requires_repo_file_and_position():
    AnchorRef(kind="source_anchor", repo="cann/hccl", file="src/a.cc", line=10).validate()
    AnchorRef(kind="source_anchor", repo="cann/hccl", file="src/a.cc", function="f").validate()
    with pytest.raises(ValueError):
        AnchorRef(kind="source_anchor", repo="cann/hccl", file="src/a.cc").validate()
    with pytest.raises(ValueError):
        AnchorRef(kind="source_anchor", file="src/a.cc", line=10).validate()


def test_non_source_anchors_require_their_own_reference():
    AnchorRef(kind="doc_anchor", ref="error-code-doc").validate()
    AnchorRef(kind="parser_anchor", repo="mind-cluster", ref="parser.py").validate()
    AnchorRef(kind="log_anchor", ref="incident-2026-001").validate()
    AnchorRef(kind="replay_anchor", ref="replay-2026-001").validate()
    AnchorRef(kind="calibration_anchor", ref="calibration-2026-001").validate()
    with pytest.raises(ValueError):
        AnchorRef(kind="doc_anchor").validate()
    with pytest.raises(ValueError):
        AnchorRef(kind="unknown_anchor", ref="x").validate()


def test_grade_mapping_is_frozen():
    assert grade_for_anchor_kinds(["source_anchor"]) == "source-anchored"
    assert grade_for_anchor_kinds(["source_anchor", "doc_anchor"]) == "source-anchored"
    assert grade_for_anchor_kinds(["source_anchor", "parser_anchor"]) == "parser-anchored"
    assert grade_for_anchor_kinds(["source_anchor", "log_anchor"]) == "report-derived"
    assert grade_for_anchor_kinds(["parser_anchor", "log_anchor"]) == "report-derived"
    assert grade_for_anchor_kinds(["replay_anchor"]) == "log-replay"
    assert grade_for_anchor_kinds(["calibration_anchor"]) == "calibrated"


def test_expert_anchor_cannot_stand_alone():
    with pytest.raises(ValueError):
        grade_for_anchor_kinds(["expert_anchor"])
    assert grade_for_anchor_kinds(["expert_anchor", "source_anchor"]) == "source-anchored"
    with pytest.raises(ValueError):
        grade_for_anchor_kinds([])


def test_error_site_requires_code_template_domain_and_anchor():
    site = ErrorSite(
        code="EI0006",
        message_template="connect timeout",
        domain="D4",
        anchor=AnchorRef(kind="source_anchor", repo="cann/hccl", file="a.cc", line=1),
    )
    site.validate()
    with pytest.raises(ValueError):
        ErrorSite(code="", message_template="t", domain="D4", anchor=site.anchor).validate()
    with pytest.raises(ValueError):
        ErrorSite(code="EI0006", message_template="t", domain="D4", anchor=None).validate()
