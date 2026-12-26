"""Shared fixtures for faultsrc contract tests."""

import pytest


@pytest.fixture()
def frozen_stage_registry(monkeypatch):
    """Isolate frozen S1/S2 stage contracts from the initial catalog stage.

    The production full recipe registers the initial catalog stage after S2.
    Tests that assert the frozen-stage contract (stage order, final-release
    latest-stage rule) must not depend on that initial stage.
    """
    from data_designer.pipelines.faultsrc.scenarios import batch_manifest

    monkeypatch.setattr(
        batch_manifest,
        "_STAGE_REGISTRY",
        {
            key: value
            for key, value in batch_manifest._STAGE_REGISTRY.items()
            if key in ("S1", "S2")
        },
    )
