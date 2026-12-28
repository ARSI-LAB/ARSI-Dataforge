"""Release version allocation + content dedup ledger (design §12.6).

Opt-in ``--auto-version``: identical reproducible inputs reuse the latest
version for the ref; changed inputs allocate max+1. The ledger is
registry-side (``release-history.jsonl``), never inside the public package.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from data_designer.pipelines.faultsrc import release_ledger
from data_designer.pipelines.faultsrc.ledger_lock import (
    DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS,
    append_jsonl_batch,
    ledger_lock,
)
from data_designer.pipelines.faultsrc.split import SPLIT_PLAN_SCHEMA_VERSION
from tests.faultsrc.fixtures import identifiable_scenario, scenario_variant


def _plan():
    return {
        "schemaVersion": SPLIT_PLAN_SCHEMA_VERSION,
        "search_train": [identifiable_scenario().scenario_id],
        "validation": [],
        "holdout": [],
        "holdout_families": [],
        "ambiguity_coverage": "none",
    }


def _key(scenarios=None, plan=None, **overrides):
    kwargs = dict(
        strategies={"build-handshake": "review evidence before concluding"},
        seed=42,
        perturbation_operator_version="op-v1",
    )
    kwargs.update(overrides)
    return release_ledger.content_key(
        [identifiable_scenario()] if scenarios is None else scenarios,
        _plan() if plan is None else plan,
        **kwargs,
    )


def _entry(version, *, ref="ascend-faultsrc", key="k"):
    return {
        "version": version,
        "refId": ref,
        "contentKey": key,
        "fingerprint": "0123456789abcdef",
        "releasedAt": "2026-12-01T00:00:00+00:00",
    }


def test_content_key_is_deterministic():
    assert _key() == _key()
    assert len(_key()) == 64


def test_content_key_changes_with_scenario_content():
    assert _key() != _key(scenarios=[scenario_variant(1)])


def test_content_key_changes_with_split_assignment():
    moved = _plan()
    moved["search_train"] = []
    moved["validation"] = [identifiable_scenario().scenario_id]
    assert _key() != _key(plan=moved)


def test_content_key_changes_with_seed():
    assert _key() != _key(seed=43)


def test_content_key_changes_with_strategies():
    assert _key() != _key(strategies={"build-handshake": "different strategy"})
    assert _key() != _key(strategies=None)


def test_content_key_changes_with_perturbation_operator_version():
    assert _key() != _key(perturbation_operator_version="op-v2")


def test_content_key_changes_with_pass_score():
    assert _key() != _key(pass_score=0.8)


def test_content_key_changes_with_build_inputs():
    assert _key() != _key(
        build_inputs={
            "release_mode": "final",
            "holdout_families": ["build-handshake"],
        }
    )


def test_content_key_changes_with_expert_review_evidence_and_provenance():
    expert_review = {"mode": "required", "sampleRate": 1.0}
    provenance = {
        "schemaVersion": 1,
        "recipe": {"name": "ascend-faultsrc", "seed": 42},
        "expert_evidence_digest": "a" * 64,
    }

    baseline = _key(
        expert_review=expert_review,
        expert_evidence_digest="a" * 64,
        provenance=provenance,
    )

    assert baseline != _key(
        expert_review={"mode": "waived", "sampleRate": 1.0},
        expert_evidence_digest="a" * 64,
        provenance=provenance,
    )
    assert baseline != _key(
        expert_review=expert_review,
        expert_evidence_digest="b" * 64,
        provenance={**provenance, "expert_evidence_digest": "b" * 64},
    )
    assert baseline != _key(
        expert_review=expert_review,
        expert_evidence_digest="a" * 64,
        provenance={**provenance, "pins": {"cann/hccl": "deadbeef"}},
    )


def test_release_ledger_exports_recovery_api():
    assert {
        "abort_release_version",
        "load_pending_release_reservations",
        "ReleaseReservationBlockedError",
        "resume_release_version",
    } <= set(release_ledger.__all__)


def test_load_missing_file_returns_empty(tmp_path):
    assert release_ledger.load_release_history(tmp_path / "absent.jsonl") == []


def test_append_and_load_roundtrip(tmp_path):
    path = tmp_path / "release-history.jsonl"
    release_ledger.append_release_history(path, [_entry(1), _entry(2, key="k2")])
    loaded = release_ledger.load_release_history(path)
    assert loaded == [_entry(1), _entry(2, key="k2")]
    release_ledger.append_release_history(path, [_entry(3, key="k3")])
    assert len(release_ledger.load_release_history(path)) == 3


def test_append_rejects_same_ref_version_with_different_payload(tmp_path):
    path = tmp_path / "release-history.jsonl"
    original = _entry(1)
    release_ledger.append_release_history(path, [original])
    before = path.read_bytes()
    conflict = {**original, "fingerprint": "fedcba9876543210"}

    with pytest.raises(
        release_ledger.ReleaseHistoryConflictError,
        match=r"ascend-faultsrc.*version=1|version=1.*ascend-faultsrc",
    ):
        release_ledger.append_release_history(path, [conflict])

    assert path.read_bytes() == before
    assert release_ledger.load_release_history(path) == [original]


def test_append_same_identity_ignores_released_at_and_is_noop(tmp_path):
    path = tmp_path / "release-history.jsonl"
    original = _entry(1)
    release_ledger.append_release_history(path, [original])
    before = path.read_bytes()
    replay = {**original, "releasedAt": "2026-12-02T00:00:00+00:00"}

    release_ledger.append_release_history(path, [replay])

    assert path.read_bytes() == before
    assert release_ledger.load_release_history(path) == [original]


def test_load_rejects_conflicting_existing_duplicate_without_rewrite(tmp_path):
    path = tmp_path / "release-history.jsonl"
    original = _entry(1)
    conflict = {**original, "fingerprint": "fedcba9876543210"}
    payload = (
        json.dumps(original, sort_keys=True) + "\n"
        + json.dumps(conflict, sort_keys=True) + "\n"
    ).encode("utf-8")
    path.write_bytes(payload)

    with pytest.raises(
        release_ledger.ReleaseHistoryConflictError,
        match=r"line 1.*line 2|line 2.*line 1",
    ):
        release_ledger.load_release_history(path)

    assert path.read_bytes() == payload


def test_finalize_rejects_conflict_with_an_existing_epoch(tmp_path):
    path = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )
    recorded = _entry(reservation.version, key="k")
    release_ledger.append_release_history(path, [recorded])
    before = path.read_bytes()
    conflicting = {**recorded, "fingerprint": "fedcba9876543210"}

    with pytest.raises(
        release_ledger.ReleaseHistoryConflictError,
        match=r"ascend-faultsrc.*version=1|version=1.*ascend-faultsrc",
    ):
        reservation.finalize([conflicting])

    assert path.read_bytes() == before


def test_append_rejects_invalid_entries(tmp_path):
    path = tmp_path / "release-history.jsonl"
    with pytest.raises(ValueError):
        release_ledger.append_release_history(path, [])
    missing = _entry(1)
    del missing["contentKey"]
    with pytest.raises(ValueError, match="contentKey"):
        release_ledger.append_release_history(path, [missing])
    with pytest.raises(ValueError, match="integer"):
        release_ledger.append_release_history(path, [_entry("1")])
    assert not path.exists()


def test_load_rejects_malformed_line(tmp_path):
    path = tmp_path / "release-history.jsonl"
    path.write_text("not-json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        release_ledger.load_release_history(path)


def test_empty_history_allocates_version_one():
    assert release_ledger.allocate_version(
        [], ref_id="ascend-faultsrc", content_key="k"
    ) == (1, False)


def test_same_content_reuses_latest_version():
    history = [_entry(7, key="k"), _entry(9, key="k")]
    assert release_ledger.allocate_version(
        history, ref_id="ascend-faultsrc", content_key="k"
    ) == (9, True)


def test_changed_content_increments_from_global_max():
    history = [_entry(7, key="old"), _entry(9, key="old")]
    assert release_ledger.allocate_version(
        history, ref_id="ascend-faultsrc", content_key="new"
    ) == (10, False)


def test_reuse_only_matches_latest_entry_for_ref():
    history = [_entry(1, key="old"), _entry(2, key="current")]
    assert release_ledger.allocate_version(
        history, ref_id="ascend-faultsrc", content_key="old"
    ) == (3, False)


def test_other_ref_never_reuses_but_versions_stay_monotonic():
    history = [_entry(5, ref="other-ref", key="k")]
    assert release_ledger.allocate_version(
        history, ref_id="ascend-faultsrc", content_key="k"
    ) == (6, False)


def test_reservation_releases_lock_before_build_and_finalizes_later(tmp_path):
    path = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )

    with ledger_lock(path, timeout_seconds=0.1):
        pass

    pending = release_ledger.load_pending_release_reservations(path)
    assert [item.reservation_id for item in pending] == [
        reservation.reservation_id
    ]
    reservation.finalize([_entry(reservation.version, key="k")])
    assert release_ledger.load_release_history(path) == [
        _entry(reservation.version, key="k")
    ]
    assert release_ledger.load_pending_release_reservations(path) == []


def test_reservation_survives_context_exit_and_can_be_resumed(tmp_path):
    path = tmp_path / "release-history.jsonl"
    with release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    ) as reservation:
        reservation_id = reservation.reservation_id

    resumed = release_ledger.resume_release_version(path, reservation_id)
    resumed.finalize([_entry(resumed.version, key="k")])

    assert [entry["version"] for entry in release_ledger.load_release_history(path)] == [
        resumed.version
    ]
    assert release_ledger.load_pending_release_reservations(path) == []


@pytest.mark.parametrize("operation", ["finalize", "roll_forward"])
def test_reservation_uses_caller_timeout_for_ledger_lock(
    tmp_path, monkeypatch, operation
):
    path = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )
    real_ledger_lock = release_ledger.ledger_lock
    observed_timeouts = []

    @contextmanager
    def recording_ledger_lock(
        target,
        *,
        timeout_seconds=DEFAULT_LEDGER_LOCK_TIMEOUT_SECONDS,
    ):
        observed_timeouts.append(timeout_seconds)
        with real_ledger_lock(target, timeout_seconds=timeout_seconds):
            yield

    monkeypatch.setattr(release_ledger, "ledger_lock", recording_ledger_lock)

    if operation == "finalize":
        reservation.finalize(
            [_entry(reservation.version, key="k")],
            timeout_seconds=0.25,
        )
    else:
        with pytest.raises(RuntimeError, match="completion intent|rebuild|abort"):
            reservation.roll_forward(timeout_seconds=0.25)

    assert observed_timeouts
    assert observed_timeouts[-1] <= 0.25


def test_higher_epoch_finalize_fails_closed_behind_an_earlier_pending(tmp_path):
    path = tmp_path / "release-history.jsonl"
    earlier = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="earlier",
    )
    later = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="later",
    )

    with pytest.raises(RuntimeError, match="earlier|order|pending|committed"):
        later.finalize(
            [_entry(later.version, key="later")],
            timeout_seconds=0,
        )

    assert release_ledger.load_release_history(path) == []

    earlier.abort()
    later.finalize([_entry(later.version, key="later")])

    assert release_ledger.load_release_history(path) == [
        _entry(later.version, key="later")
    ]
    assert release_ledger.load_pending_release_reservations(path) == []


def test_finalized_reservation_rolls_forward_and_resume_is_idempotent(
    tmp_path, monkeypatch
):
    path = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )
    _ = _entry(reservation.version, key="k")
    entry = _

    with monkeypatch.context() as patcher:
        def fail_append(*args, **kwargs):
            raise OSError("simulated crash before ledger append")

        patcher.setattr(
            release_ledger,
            "append_jsonl_batch_unlocked",
            fail_append,
        )
        with pytest.raises(OSError, match="simulated crash"):
            reservation.finalize([entry])

    assert release_ledger.load_release_history(path) == []
    assert release_ledger.load_pending_release_reservations(path)[0].state == (
        "finalized"
    )

    with pytest.raises(ValueError, match="epoch mismatch"):
        release_ledger.resume_release_version(
            path,
            reservation.reservation_id,
            expected_version=reservation.version + 1,
        )
    assert release_ledger.load_pending_release_reservations(path)[0].state == (
        "finalized"
    )

    resumed = release_ledger.resume_release_version(
        path,
        reservation.reservation_id,
        expected_version=reservation.version,
    )
    resumed.roll_forward()
    second = release_ledger.resume_release_version(
        path,
        reservation.reservation_id,
        expected_version=reservation.version,
    )
    second.roll_forward()

    assert release_ledger.load_release_history(path) == [entry]
    assert release_ledger.load_pending_release_reservations(path) == []


def test_reserved_reservation_has_no_roll_forward_intent(tmp_path):
    path = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )

    with pytest.raises(RuntimeError, match="completion intent|rebuild|abort"):
        release_ledger.resume_release_version(
            path,
            reservation.reservation_id,
        ).roll_forward()

    assert release_ledger.load_pending_release_reservations(path) == [reservation]
    assert release_ledger.load_release_history(path) == []


def test_abort_release_version_is_idempotent_and_validates_reservation_id_epoch(
    tmp_path,
):
    path = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )

    with pytest.raises(ValueError, match="epoch|version"):
        release_ledger.abort_release_version(
            path,
            reservation.reservation_id,
            expected_version=reservation.version + 1,
        )
    with pytest.raises(ValueError, match="not found"):
        release_ledger.abort_release_version(path, "unknown-id")

    aborted = release_ledger.abort_release_version(
        path,
        reservation.reservation_id,
        expected_version=reservation.version,
    )
    repeated = release_ledger.abort_release_version(
        path,
        reservation.reservation_id,
        expected_version=reservation.version,
    )

    assert aborted.state == "aborted"
    assert repeated.state == "aborted"
    assert release_ledger.load_pending_release_reservations(path) == []
    assert release_ledger.load_release_history(path) == []


def test_reservation_abort_removes_pending_without_append(tmp_path):
    path = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )

    reservation.abort()

    assert release_ledger.load_pending_release_reservations(path) == []
    assert release_ledger.load_release_history(path) == []
    with pytest.raises(RuntimeError, match="aborted"):
        reservation.finalize([_entry(reservation.version, key="k")])


def test_finalize_is_idempotent_after_append_before_pending_cleanup(tmp_path):
    path = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )
    entry = _entry(reservation.version, key="k")
    release_ledger.append_release_history(path, [entry])

    reservation.finalize([entry])

    assert release_ledger.load_release_history(path) == [entry]
    assert release_ledger.load_pending_release_reservations(path) == []


def test_load_repairs_only_an_incomplete_final_jsonl_line(tmp_path):
    path = tmp_path / "release-history.jsonl"
    valid = json.dumps(_entry(1), sort_keys=True) + "\n"
    path.write_bytes(valid.encode("utf-8") + b'{"version":2')

    assert release_ledger.load_release_history(path) == [_entry(1)]
    assert path.read_bytes() == valid.encode("utf-8")


def test_load_rejects_malformed_nonfinal_jsonl_line_without_repair(tmp_path):
    path = tmp_path / "release-history.jsonl"
    valid = json.dumps(_entry(1), sort_keys=True) + "\n"
    original = b"not-json\n" + valid.encode("utf-8")
    path.write_bytes(original)

    with pytest.raises(ValueError, match="line 1"):
        release_ledger.load_release_history(path)
    assert path.read_bytes() == original


def _record_fsynced_directories(monkeypatch, paths):
    real_fsync = os.fsync
    synced = set()

    def record(descriptor):
        try:
            target = Path(os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            target = None
        if target is not None:
            synced.add(target)
        return real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", record)
    return synced


def test_pending_record_replacement_fsyncs_pending_directory(
    tmp_path, monkeypatch
):
    path = tmp_path / "release-history.jsonl"
    (tmp_path / ".locks").mkdir()
    synced = _record_fsynced_directories(monkeypatch, [path])

    release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )

    pending_directory = tmp_path / ".pending" / path.name
    assert pending_directory.resolve() in synced


def test_first_jsonl_append_fsyncs_ledger_parent(tmp_path, monkeypatch):
    path = tmp_path / "release-history.jsonl"
    (tmp_path / ".locks").mkdir()
    synced = _record_fsynced_directories(monkeypatch, [path])

    append_jsonl_batch(path, [_entry(1)])

    assert path.parent.resolve() in synced


def test_pending_record_filename_must_match_reservation_id(tmp_path):
    path = tmp_path / "release-history.jsonl"
    reservation = release_ledger.reserve_release_version(
        path,
        ref_id="ascend-faultsrc",
        content_key="k",
    )
    record_path = release_ledger._pending_record_path(
        path,
        reservation.reservation_id,
    )
    mismatched = record_path.with_name("different-id.json")
    record_path.replace(mismatched)

    with pytest.raises(ValueError, match="filename.*ID"):
        release_ledger.load_pending_release_reservations(path)


def test_ledger_symlink_is_rejected_without_touching_linkee(tmp_path):
    outside = tmp_path / "outside.jsonl"
    outside.write_text(json.dumps(_entry(1)) + "\n", encoding="utf-8")
    path = tmp_path / "release-history.jsonl"
    try:
        path.symlink_to(outside)
    except OSError as error:
        pytest.skip(f"symlink creation is unavailable: {error}")

    with pytest.raises(OSError, match="symlink|regular"):
        release_ledger.append_release_history(path, [_entry(2, key="k2")])

    assert outside.read_text(encoding="utf-8") == json.dumps(_entry(1)) + "\n"
