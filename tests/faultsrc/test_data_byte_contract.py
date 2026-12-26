"""Committed byte-contract guard for the frozen scenario data (design §8/§12).

Package projections serialize mappings in insertion order; re-exporting
``scenarios/data/*.json`` with sorted keys once drifted the published bytes.
This test pins the de-versioned reference *data* identity through a
deterministic full-catalog build so any key-order or content drift in the data
files fails here. It needs neither source clones nor expert evidence: both only affect
release-side verification and the gate report, never the package bytes.
Evidence uses the Ascend FaultDiag log-collection archive layout (canonical
filenames under process_log/, device_log/, dl_log/, environment_check/,
pymotor_vllm_log/, topology/, and configs/).

Code-identity carriers are normalized before hashing because they legitimately
evolve with any generator code edit (``generator.code_hash`` covers every
envsynth source file, and the Gym fingerprint covers that audit manifest):

* ``audit/manifest.json`` -> ``generator.code_hash`` / ``gates``
* ``audit/task_metadata.json`` -> ``package_fingerprint``
* ``manifest.json`` -> ``fingerprint`` / ``tasks_sha256``
* ``tasks.jsonl`` -> per-row ``env_release.fingerprint``

Every other byte must stay identical to the de-versioned reference build.
The reference is the current full catalog package; split IDs and counts come
from the generated split plan rather than a frozen distribution. Task rows
carry only ref_id + fingerprint identity; version labels are not part of the
package surface.
"""

import hashlib
import json

from data_designer.pipelines.faultsrc import api
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenarios.catalog import validate_combined_scenario
from data_designer.pipelines.faultsrc.scenarios.strategies import REFERENCE_STRATEGIES
from data_designer.pipelines.faultsrc.split import build_split_plan

# Normalized identities derived from the current de-versioned reference build.
REFERENCE_DATA_TASKS_SHA256 = "0b20ecc870762ecc10836d37c5928f8bb06c77bc4ec1414e9b1cb5dfec25b400"
REFERENCE_DATA_TREE_SHA256 = "cb5d370dc02e3816be9106ffc6aabc000fd5073617dcff26bea156695aef1652"

_MARK = "<code-identity>"


def _canonical(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _normalize(path: str, data: bytes) -> bytes:
    if path == "tasks.jsonl":
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line]
        for row in rows:
            row["env_release"]["fingerprint"] = _MARK
        return b"\n".join(_canonical(row) for row in rows) + b"\n"
    if path == "audit/manifest.json":
        obj = json.loads(data)
        obj["generator"]["code_hash"] = _MARK
        obj["gates"] = _MARK
        return _canonical(obj)
    if path == "audit/task_metadata.json":
        obj = json.loads(data)
        obj["package_fingerprint"] = _MARK
        return _canonical(obj)
    if path == "manifest.json":
        obj = json.loads(data)
        obj["fingerprint"] = _MARK
        obj["tasks_sha256"] = _MARK
        return _canonical(obj)
    return data


def test_manifest_normalization_preserves_result_contract():
    baseline = {
        "fingerprint": "fingerprint",
        "result_contract": "faultsrc-diagnosis-v1",
        "tasks_sha256": "tasks",
    }
    changed = {
        **baseline,
        "result_contract": "faultsrc-diagnosis-v2",
    }

    assert _normalize(
        "manifest.json", _canonical(baseline)
    ) != _normalize("manifest.json", _canonical(changed))


def test_full_catalog_build_matches_current_data_bytes():
    recipe = load_recipe("full")
    catalog = recipe.catalog_factory()
    spec = recipe.spec_factory()
    plan = build_split_plan(catalog, holdout_families=list(recipe.holdout_families))
    bundle = api.build_package(
        catalog,
        spec,
        ref_id="ascend-faultsrc",
        seed=42,
        surface="terminal",
        strategies=REFERENCE_STRATEGIES,
        split_plan=plan,
        scenario_validator=validate_combined_scenario,
    )
    files = {
        path: data if isinstance(data, bytes) else data.encode("utf-8")
        for path, data in bundle.files.items()
    }
    tasks_digest = hashlib.sha256(_normalize("tasks.jsonl", files["tasks.jsonl"]))
    assert tasks_digest.hexdigest() == REFERENCE_DATA_TASKS_SHA256
    tree_digest = hashlib.sha256()
    for path in sorted(files):
        tree_digest.update(path.encode("utf-8"))
        tree_digest.update(b"\0")
        tree_digest.update(_normalize(path, files[path]))
        tree_digest.update(b"\n")
    assert tree_digest.hexdigest() == REFERENCE_DATA_TREE_SHA256
