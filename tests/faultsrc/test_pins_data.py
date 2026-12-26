"""T1 (§12.2a): pins live in scenarios/data/pins.json; code constants derive
from the data file and must keep the exact frozen credential values."""

from __future__ import annotations

import json

import pytest

from data_designer.pipelines.faultsrc import source_pins
from data_designer.pipelines.faultsrc.scenarios import pins_data
from data_designer.pipelines.faultsrc.scenarios.pins_data import (
    load_pin_credentials,
    load_pin_entries,
)
from data_designer.pipelines.faultsrc.source_pins import (
    LICENSE_EVIDENCE,
    SourcePin,
)

_CANN = "CANN Open Software License Agreement Version 2.0"
_MIND_CLUSTER = "https://gitee.com/ascend/mind-cluster"
_MC_SHA = "97641a5566914158b9c0eb227c05a223d275e68d"

# Frozen baseline verified against upstream repos (refreshed 2026-12-01, first
# §12.3 refresh-pins; clones checked out HEAD == pin in WP-B); the data file
# must reproduce these values byte-for-byte or the release identity drifts.
FROZEN_PINS = {
    "cann/hccl": ("https://gitcode.com/cann/hccl", "ff0df24fff49766524344812703b4fdf249a48ea", _CANN),
    "cann/hcomm": ("https://gitcode.com/cann/hcomm", "c28c798a928c72b1ef3c327e8a0734573c2d282d", _CANN),
    "cann/runtime": ("https://gitcode.com/cann/runtime", "a61c61a5ce740ff164e04fd0dca952e24b9dade2", _CANN),
    "cann/driver": (
        "https://gitcode.com/cann/driver",
        "5e01f20effd15433bfcb6d59353f43ca4e708b7d",
        "CANN Open Software License Agreement Version 2.0 OR GPL-2.0 (dual, see LICENSES/)",
    ),
    "Ascend/pytorch": ("https://gitcode.com/Ascend/pytorch", "d968fdf48343906ecc14065b153f557f53825439", "BSD-3-Clause"),
    "ascend-device-plugin": (_MIND_CLUSTER, _MC_SHA, "Apache-2.0"),
    "ascend-docker-runtime": (_MIND_CLUSTER, _MC_SHA, "Apache-2.0"),
    "ascend-for-volcano": (_MIND_CLUSTER, _MC_SHA, "Apache-2.0"),
    "volcano-sh/volcano": ("https://github.com/volcano-sh/volcano", "2006640ed881e632119eedb9d3fac82819402301", "Apache-2.0"),
    "noded": (_MIND_CLUSTER, _MC_SHA, "Apache-2.0"),
    "npu-exporter": (_MIND_CLUSTER, _MC_SHA, "Apache-2.0"),
    "clusterd": (_MIND_CLUSTER, _MC_SHA, "Apache-2.0"),
    "taskd": (_MIND_CLUSTER, _MC_SHA, "Apache-2.0"),
    "ascend-operator": (_MIND_CLUSTER, _MC_SHA, "Apache-2.0"),
    "MindIE-LLM": ("https://gitcode.com/Ascend/MindIE-LLM", "ec48dcdccefa0fb0d8b48f6d967edd76aeea58c8", "MulanPSL-2.0"),
    "MindSpeed-RL": ("https://gitcode.com/Ascend/MindSpeed-RL", "adb494ad777ef4314bca717b56983feb67a41ea4", "MIT"),
    "cann/ops-nn": ("https://gitcode.com/cann/ops-nn", "d07537b8c8b9ec16c34a89ae5e122bda34e1e212", _CANN),
}

FROZEN_LICENSE_EVIDENCE_DIGESTS = {
    "cann/hccl": "8eaf9593fb3ff323ece95393ea418250f253a3b61e898bfee68f6be8751044d4",
    "cann/hcomm": "45fbf5a3d41614d17a730d1d170b63c4393464c956d7bd8239b3f819d6ae1315",
    "cann/runtime": "06ec5e0f45e9090bd0d21f17621ca2bc7a19416a57615a13ac6c49505a9aa8a7",
    "cann/driver": "071438dcc6347df4aa20eb64b00fdcd8cfb160e58092ecc89e37ca71097bb030",
    "Ascend/pytorch": "10a7c165b0076a350d4bda738aeae06121cb1f5b2fa4b1098d35357808f4f1cc",
    "ascend-device-plugin": "0f42819eb1ff7cca4cfadb9a205eb113e9b46c574707c3fa5a211f26aba34f44",
    "ascend-docker-runtime": "57a23908addf8b59693660407c1536668ccaa876f216b83cfb83645aaf189183",
    "ascend-for-volcano": "e87f148e8aa4f1a0bacd1f346308921a2eb60f00a1ce55b291434d5e00d5a1e1",
    "volcano-sh/volcano": "6ca8c60f1221f36a32d045b9628128b408f7ae0305addba4f0caaa2aacbd30de",
    "noded": "3db168f713c964b23f82bbd514b1de0f5414635b477b926eec139b600e88d88d",
    "npu-exporter": "7ffcadc23005b33c797158e5215fa90a1eae0ce0db437089d44e0c24039f9dea",
    "clusterd": "33ba07e9f246df0f95b24803cd45bdfe0d165d3cc0baf5594040cc22f8cb3e03",
    "taskd": "33ba07e9f246df0f95b24803cd45bdfe0d165d3cc0baf5594040cc22f8cb3e03",
    "ascend-operator": "c54c7266790f0393fef4406b803d20c6cdf9d3a5d09de8c28a9aff3862ba4fe4",
    "MindIE-LLM": "669e1097c6e4341d25bc0867f3612069a3efb940598f60c5a98b037dc5b440dc",
    "MindSpeed-RL": "dbcfb60b7bb8e44dee6cb0851ec9df75d2029091c1bee770bb08318026271b84",
    "cann/ops-nn": "06ec5e0f45e9090bd0d21f17621ca2bc7a19416a57615a13ac6c49505a9aa8a7",
}


def _pins_payload() -> dict:
    return {
        "schemaVersion": 1,
        "repos": {
            repo: {"url": url, "commit": commit, "license": license_id}
            for repo, (url, commit, license_id) in FROZEN_PINS.items()
        },
    }


def _write_payload(tmp_path, payload) -> object:
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_loader_matches_frozen_baseline():
    entries = load_pin_entries()
    assert set(entries) == set(FROZEN_PINS)
    for repo, (url, commit, license_id) in FROZEN_PINS.items():
        assert entries[repo] == {
            "url": url,
            "commit": commit,
            "license": license_id,
            "license_evidence_sha256": FROZEN_LICENSE_EVIDENCE_DIGESTS[repo],
        }, repo


def test_credentials_projection():
    creds = load_pin_credentials()
    assert creds == {
        repo: {"commit": commit, "license": license_id}
        for repo, (_url, commit, license_id) in FROZEN_PINS.items()
    }


def test_ascend_constants_derive_from_data():
    from data_designer.pipelines.faultsrc.scenarios import ascend

    creds = load_pin_credentials()
    assert ascend.S0_VERIFIED_CREDENTIALS == {
        entry["repo"]: creds[entry["repo"]] for entry in ascend.S0_REPOS
    }
    assert ascend.S1B3_VERIFIED_CREDENTIALS == {
        entry["repo"]: creds[entry["repo"]] for entry in ascend.S1B3_REPOS
    }
    assert ascend.S1B11_VERIFIED_CREDENTIALS == {
        **ascend.S1B10_VERIFIED_CREDENTIALS,
        "ascend-operator": creds["ascend-operator"],
    }
    assert ascend.S1B12_VERIFIED_CREDENTIALS == {
        **ascend.S1B11_VERIFIED_CREDENTIALS,
        "MindIE-LLM": creds["MindIE-LLM"],
    }
    assert ascend.S1B13_VERIFIED_CREDENTIALS == {
        **ascend.S1B12_VERIFIED_CREDENTIALS,
        "MindSpeed-RL": creds["MindSpeed-RL"],
    }


def test_aclnn_pin_derives_from_data():
    from data_designer.pipelines.faultsrc.scenarios.aclnn import S2_ACLNN_SOURCE_PIN

    entry = load_pin_entries()["cann/ops-nn"]
    assert S2_ACLNN_SOURCE_PIN.repo == "cann/ops-nn"
    assert S2_ACLNN_SOURCE_PIN.url == entry["url"]
    assert S2_ACLNN_SOURCE_PIN.commit == entry["commit"]
    assert S2_ACLNN_SOURCE_PIN.license == entry["license"]


def test_loader_rejects_bad_payloads(tmp_path):
    path = tmp_path / "pins.json"
    path.write_text(json.dumps({"schemaVersion": 2, "repos": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_pin_entries(path)
    path.write_text(json.dumps({"schemaVersion": 1, "repos": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_pin_entries(path)
    path.write_text(
        json.dumps({"schemaVersion": 1, "repos": {"r": {"url": "u", "commit": "", "license": "l"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_pin_entries(path)
    path.write_text(
        json.dumps({"schemaVersion": 1, "repos": {"r": {"url": "u", "commit": "c"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_pin_entries(path)


@pytest.mark.parametrize(
    "commit",
    (
        "a" * 39,
        "a" * 41,
        "A" * 40,
        "g" * 40,
        "a" * 63,
        "a" * 65,
    ),
)
def test_loader_rejects_noncanonical_commit_digest(tmp_path, commit):
    payload = _pins_payload()
    payload["repos"]["cann/hccl"]["commit"] = commit

    with pytest.raises(ValueError, match="commit"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_accepts_lowercase_sha256_commit(tmp_path):
    payload = _pins_payload()
    payload["repos"]["cann/hccl"]["commit"] = "a" * 64

    entries = load_pin_entries(_write_payload(tmp_path, payload))

    assert entries["cann/hccl"]["commit"] == "a" * 64


@pytest.mark.parametrize(
    "url",
    (
        "http://gitcode.com/cann/hccl",
        "https://example.invalid/cann/hccl",
        "https://gitcode.com/cann/not-hccl",
        "https://gitcode.com/cann/hccl?redirect=evil",
    ),
)
def test_loader_rejects_noncanonical_repository_url(tmp_path, url):
    payload = _pins_payload()
    payload["repos"]["cann/hccl"]["url"] = url

    with pytest.raises(ValueError, match="url|URL"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_rejects_unknown_repository(tmp_path):
    payload = _pins_payload()
    payload["repos"]["unknown/repo"] = {
        "url": "https://gitcode.com/unknown/repo",
        "commit": "a" * 40,
        "license": "Apache-2.0",
    }

    with pytest.raises(ValueError, match="repository|repo"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_rejects_license_drift_for_known_repository(tmp_path):
    payload = _pins_payload()
    payload["repos"]["cann/hccl"]["license"] = "MIT"

    with pytest.raises(ValueError, match="license"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_accepts_explicit_frozen_license_evidence_digest(tmp_path):
    payload = _pins_payload()
    payload["repos"]["cann/hccl"]["license_evidence_sha256"] = (
        FROZEN_LICENSE_EVIDENCE_DIGESTS["cann/hccl"]
    )

    entries = load_pin_entries(_write_payload(tmp_path, payload))

    assert entries["cann/hccl"]["license_evidence_sha256"] == (
        FROZEN_LICENSE_EVIDENCE_DIGESTS["cann/hccl"]
    )


def test_loader_rejects_malformed_license_evidence_digest(tmp_path):
    payload = _pins_payload()
    payload["repos"]["cann/hccl"]["license_evidence_sha256"] = "NOT-A-DIGEST"

    with pytest.raises(ValueError, match="license_evidence_sha256"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_accepts_explicit_reviewed_license_evidence_digest(tmp_path):
    payload = _pins_payload()
    payload["repos"]["cann/hccl"]["license_evidence_sha256"] = "a" * 64

    entries = load_pin_entries(_write_payload(tmp_path, payload))

    assert entries["cann/hccl"]["license_evidence_sha256"] == "a" * 64


def test_loader_validates_every_entry_in_zero_overlap_custom_pins(tmp_path):
    payload = {
        "schemaVersion": 1,
        "repos": {
            "forged/repository": {
                "url": "https://example.invalid/forged/repository",
                "commit": "a" * 40,
                "license": "Apache-2.0",
            }
        },
    }

    with pytest.raises(ValueError, match="registered source repository"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_rejects_unknown_top_level_field(tmp_path):
    payload = _pins_payload()
    payload["generatedAt"] = "2026-12-14"

    with pytest.raises(ValueError, match="field"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_rejects_boolean_schema_version(tmp_path):
    payload = _pins_payload()
    payload["schemaVersion"] = True

    with pytest.raises(ValueError, match="schemaVersion"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_rejects_unknown_entry_field(tmp_path):
    payload = _pins_payload()
    payload["repos"]["cann/hccl"]["tag"] = "v0.1"

    with pytest.raises(ValueError, match="field"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_rejects_incomplete_repository_coverage(tmp_path):
    payload = _pins_payload()
    del payload["repos"]["cann/hccl"]

    with pytest.raises(ValueError, match="coverage|missing"):
        load_pin_entries(_write_payload(tmp_path, payload))


def test_loader_rejects_repository_outside_license_evidence(
    tmp_path,
    monkeypatch,
):
    repo = "unknown/repo"
    url = "https://gitcode.com/unknown/repo"
    payload = _pins_payload()
    payload["repos"][repo] = {
        "url": url,
        "commit": "a" * 40,
        "license": "Apache-2.0",
    }
    monkeypatch.setitem(source_pins.SOURCE_REPOSITORY_URLS, repo, url)
    monkeypatch.setitem(source_pins.SOURCE_REPOSITORY_LICENSES, repo, "Apache-2.0")

    assert set(LICENSE_EVIDENCE) == set(FROZEN_PINS)
    with pytest.raises(ValueError, match="coverage|unknown"):
        load_pin_entries(_write_payload(tmp_path, payload))


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("commit", "not-a-sha"),
        ("url", "http://gitcode.com/cann/hccl"),
        ("repo", "unknown/repo"),
    ),
)
def test_source_pin_validate_rejects_malformed_credentials(field, value):
    values = {
        "repo": "cann/hccl",
        "url": "https://gitcode.com/cann/hccl",
        "commit": "a" * 40,
        "license": "CANN Open Software License Agreement Version 2.0",
    }
    values[field] = value

    with pytest.raises(ValueError, match=field):
        SourcePin(**values).validate()
