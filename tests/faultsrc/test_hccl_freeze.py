"""S0 frozen adaptation data: vocab, per-family strategies, 11-repo scope (plan Task 3)."""

from __future__ import annotations

import pytest

from data_designer.pipelines.faultsrc.scenarios import ascend

from tests.faultsrc.fixtures import VOCAB

_REQUIRED_SECTIONS = (
    "## Entry symptom",
    "## Evidence checks (ordered)",
    "## Ruling out competing causes",
    "## Submission",
)

_S0_REPO_ORDER = (
    "cann/hccl",
    "cann/hcomm",
    "cann/runtime",
    "cann/driver",
    "Ascend/pytorch",
    "ascend-device-plugin",
    "ascend-docker-runtime",
    "ascend-for-volcano",
    "volcano-sh/volcano",
    "noded",
    "npu-exporter",
)


def test_s0_vocab_covers_fixture_vocab_and_is_frozen_sorted():
    vocab = ascend.S0_VOCAB
    assert set(vocab) == {"root_cause_types", "root_cause_targets", "locations"}
    for key, words in VOCAB.items():
        assert set(words) <= set(vocab[key]), key
    types = vocab["root_cause_types"]
    assert list(types) == sorted(set(types))
    assert len(types) == 22
    assert vocab["root_cause_targets"] == tuple(
        f"rank-{i}" for i in range(16)
    ) + (
        "ascendjob/train-job",
        "ascend-device-plugin/node-a",
        "ascend-device-plugin/node-b",
        "ascend-device-plugin/node-c",
        "ascend-device-plugin/node-d",
    )
    locations = vocab["locations"]
    assert len(locations) == 70
    assert locations == tuple(
        f"node-{node}/rank-{rank}/process"
        for node in "abcd"
        for rank in range(16)
    ) + (
        "cluster/control-plane/volcano-scheduler",
        "cluster/control-plane/volcano-webhook",
        "node-a/device-plugin",
        "node-b/device-plugin",
        "node-c/device-plugin",
        "node-d/device-plugin",
    )


def test_s0_strategies_cover_exactly_s0_families_with_required_sections():
    strategies = ascend.S0_STRATEGIES
    assert set(strategies) == set(ascend.S0_FAMILIES)
    for family, text in strategies.items():
        assert text.startswith(f"# {family} reference strategy")
        assert "reference strategy" in text
        for section in _REQUIRED_SECTIONS:
            assert section in text, (family, section)


def test_s0_repos_are_eleven_unique_entries():
    repos = ascend.S0_REPOS
    assert len(repos) == 11
    assert tuple(entry["repo"] for entry in repos) == _S0_REPO_ORDER
    assert len({entry["repo"] for entry in repos}) == 11
    for entry in repos:
        assert entry["url"].startswith(("https://gitcode.com/", "https://gitee.com/", "https://github.com/"))


def _credentials():
    return {
        entry["repo"]: {"commit": "b" * 40, "license": "Apache-2.0"}
        for entry in ascend.S0_REPOS
    }


def test_s0_pins_builds_eleven_validated_pins():
    pins = ascend.s0_pins(_credentials())
    assert len(pins) == 11
    assert tuple(pin.repo for pin in pins) == _S0_REPO_ORDER
    for pin, entry in zip(pins, ascend.S0_REPOS):
        assert pin.url == entry["url"]
        assert pin.validate() is pin


def test_s0_pins_rejects_partial_credentials():
    missing_repo = _credentials()
    del missing_repo["npu-exporter"]
    with pytest.raises(ValueError):
        ascend.s0_pins(missing_repo)

    missing_commit = _credentials()
    del missing_commit["cann/hccl"]["commit"]
    with pytest.raises(ValueError):
        ascend.s0_pins(missing_commit)

    empty_license = _credentials()
    empty_license["cann/runtime"]["license"] = "  "
    with pytest.raises(ValueError):
        ascend.s0_pins(empty_license)


def test_s0_pins_rejects_non_mapping_credential_value():
    creds = _credentials()
    creds["cann/hccl"] = "b" * 40
    with pytest.raises(ValueError):
        ascend.s0_pins(creds)
