"""Controller-owned integration contracts across release, API, and quality."""

from __future__ import annotations

import hashlib
import json
import zipfile

from data_designer.pipelines.faultsrc import release
from tests.faultsrc.fixtures import (
    ambiguous_scenario_at,
    make_spec,
    scenario_variant,
)


def test_candidate_release_without_split_measures_internal_quality(tmp_path):
    target = tmp_path / "release"
    strategies = {
        "build-handshake": "inspect the retained handshake evidence",
        "execution-sync": "compare the recorded rank progress evidence",
    }

    result = release.write_release(
        str(target),
        [scenario_variant(1), ambiguous_scenario_at(3)],
        make_spec(),
        ref_id="faultsrc-control-candidate",
        release_mode="candidate",
        strategies=strategies,
        private_audit_dir=str(target / "private-audit"),
    )

    with zipfile.ZipFile(target / "package.zip") as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    assert "audit/split_plan.json" not in files
    assert json.loads(files["manifest.json"])["profile"] == "neutral"

    quality = json.loads(
        (target / "quality_report.json").read_text(encoding="utf-8")
    )
    solvability = next(
        gate for gate in quality["gates"] if gate["gate"] == "Solvability"
    )
    assert solvability["not_applicable"] == 0
    assert solvability["failed"] == 0
    assert solvability["passed"] == len(strategies)

    zip_bytes = (target / "package.zip").read_bytes()
    assert result["determinism"]["asset_sha256"] == hashlib.sha256(
        zip_bytes
    ).hexdigest()
    assert quality["digests"]["asset_sha256"] == hashlib.sha256(
        zip_bytes
    ).hexdigest()
