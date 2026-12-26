"""Manifest-derived expectations shared by S1 batch tests."""

from __future__ import annotations

from data_designer.pipelines.faultsrc.scenarios.batch_manifest import S1_BATCH_MANIFEST


def expected_s1_count_through(batch_id: str) -> int:
    """Return the frozen S1 count through the named batch, inclusive."""
    end = next(
        (
            index
            for index, batch in enumerate(S1_BATCH_MANIFEST)
            if batch.batch_id == batch_id
        ),
        None,
    )
    if end is None:
        raise ValueError(f"unknown S1 batch {batch_id!r}")
    return sum(batch.expected_count for batch in S1_BATCH_MANIFEST[: end + 1])
