"""Holdout identifier perturbation at build time (design §10 anti-memorization).

The shipped holdout tasks are the perturbed twins of the canonical catalog
entries (same frozen scenario ids, same 19-task budget); train/validation
tasks stay canonical. The operator is the validated involution from
variants.py, so the canonical catalog remains recoverable for audit.
"""

import json

from data_designer.pipelines.faultsrc import api, release
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.split import build_split_plan
from data_designer.pipelines.faultsrc.variants import (
    OPERATOR_VERSION,
    perturb_holdout,
    perturb_identifiers,
)


def _spec():
    return ascend.make_spec(
        pins=ascend.s0_pins(ascend.S0_VERIFIED_CREDENTIALS), vocab=ascend.S0_VOCAB
    )


def _strategies():
    return {fam: ascend.S0_STRATEGIES[fam] for fam in ascend.S0_FAMILIES}


def _plan(scenarios):
    return build_split_plan(scenarios, holdout_families=["execution-sync"])


def _snapshot_paths(bundle):
    return {
        json.loads(line)["path"]
        for line in bundle.files["fs/snapshot.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    }


def test_perturb_holdout_replaces_only_holdout_members():
    scenarios = build_scenarios()
    plan = _plan(scenarios)
    holdout = set(plan["holdout"])
    assert holdout
    out = perturb_holdout(scenarios, plan)
    assert [sc.scenario_id for sc in out] == [sc.scenario_id for sc in scenarios]
    for base, new in zip(scenarios, out):
        if base.scenario_id in holdout:
            assert new != base
            assert perturb_identifiers(new) == base
        else:
            assert new is base


def test_build_package_perturbs_holdout_workspace_and_audit():
    scenarios = build_scenarios()
    plan = _plan(scenarios)
    spec = _spec()
    canonical = api.build_package(
        scenarios, spec, ref_id="ascend-faultsrc-s0", version=9,
        surface="terminal",
        strategies=_strategies(),
    )
    perturbed = api.build_package(
        scenarios, spec, ref_id="ascend-faultsrc-s0", version=9,
        surface="terminal",
        strategies=_strategies(), split_plan=plan,
    )
    assert "audit/holdout_perturbation.json" not in canonical.files
    record = json.loads(perturbed.files["audit/holdout_perturbation.json"])
    assert record["operator_version"] == OPERATOR_VERSION
    assert record["perturbed_task_ids"] == sorted(plan["holdout"])

    holdout = set(plan["holdout"])
    canon_paths = _snapshot_paths(canonical)
    pert_paths = _snapshot_paths(perturbed)
    canon_holdout = {p for p in canon_paths if any(t in p for t in holdout)}
    pert_holdout = {p for p in pert_paths if any(t in p for t in holdout)}
    assert canon_holdout != pert_holdout
    assert (canon_paths - canon_holdout) == (pert_paths - pert_holdout)
    # es001 keeps a rank-2 heartbeat file canonically; rank-2 maps to rank-0.
    assert "/data/evidence/fault.hccl.ei0002.001/configs/rank-2.heartbeat" in canon_holdout
    assert "/data/evidence/fault.hccl.ei0002.001/configs/rank-0.heartbeat" in pert_holdout

    canon_gold = {
        sc.scenario_id: sc.gold_submission()
        for sc in scenarios
    }
    holdout_ids = set(plan["holdout"])
    for line in perturbed.files["audit/anchors/holdout.jsonl"].decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = row["anchor_id"].removeprefix("anchor-")
        if task_id not in holdout_ids:
            continue
        gold = row["gold_solution"]
        base_gold = canon_gold[task_id]
        if base_gold["status"] == "concluded":
            assert gold["root_cause_targets"] != base_gold["root_cause_targets"]
        assert gold["root_cause_types"] == base_gold["root_cause_types"]
        assert gold["status"] == base_gold["status"]


def test_release_reports_use_perturbed_holdout(tmp_path):
    scenarios = build_scenarios()
    plan = _plan(scenarios)
    result = release.write_release(
        str(tmp_path / "rel"),
        scenarios,
        _spec(),
        ref_id="ascend-faultsrc-s0",
        version=9,
        strategies=_strategies(),
        split_plan=plan,
        private_audit_dir=str(tmp_path / "audit"),
    )
    assert result["determinism"]["identical"] is True
    package_dir = tmp_path / "rel" / "package"
    assert not (package_dir / "audit" / "holdout_perturbation.json").exists()
    cf = json.loads(
        (tmp_path / "audit" / "counterfactual_records.json").read_text(encoding="utf-8")
    )
    assert cf["summary"]["failed"] == 0
    assert cf["summary"]["unexecuted"] == 0
    # The reference_consistency fixture ran on the perturbed holdout twins.
    holdout = set(plan["holdout"])
    for record in cf["records"]:
        if record["scenario_id"] in holdout:
            fixture = next(
                f for f in record["fixtures"]
                if f["fixture_id"] == "reference_consistency"
            )
            assert fixture["passed"] is True
