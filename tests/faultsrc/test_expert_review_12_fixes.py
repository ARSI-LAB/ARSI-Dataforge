"""Regression locks for the 200-catalog expert-review repair set.

Twelve tasks failed the 200-catalog expert gate (9 symptom leaks, 2 underdetermined
attributions, 1 identifier contradiction) and ten more carried symptom leaks the
machine lint caught (including two the expert review missed). This file locks the
repaired observation-only symptom summaries and shallow ``list_ranks`` replays so a
later rebuild cannot silently write the leaks back (the root cause of the repeated
gate failures). Deep evidence files legitimately keep mechanism text and are not
locked here.
"""

from __future__ import annotations

from functools import lru_cache

import pytest

from data_designer.pipelines.faultsrc.leakage import symptom_leakage
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.validators import validate_scenario


# Observation-only symptom summaries frozen after the expert-review repair.
REPAIRED_SUMMARIES = {
    "fault.mindcluster.aic8009.004": (
        "rank-3 reports AIC bus error 80C98009 at 13:06:00 and HBM UCE 80E01801 "
        "at 13:06:05; device-plugin and clusterd log different handling at "
        "13:06:06 and 13:06:07, and the processed fault list contains only "
        "80E01801"
    ),
    "fault.ic.ei0016.201": (
        "communicator initialization fails with EI0016 on rank-1 and rank-2 "
        "while both processes remain alive"
    ),
    "fault.vc.gp.202": (
        "one scheduled member never starts; peers report handshake timeouts"
    ),
    "fault.driver.el0021.001": (
        "device open fails with EL0020 on rank-6 while rank-5 is running on "
        "device-5 and device-6 stays idle"
    ),
    "fault.ic.ei0002.002": (
        "ranks 0/1/2 time out at collective index 41; rank-3 heartbeat is alive, "
        "its last completed task is index 40 and its device utilization is 0%"
    ),
    "fault.ic.ei0006.201": (
        "distributed job times out during socket handshake; one rank silent"
    ),
    "fault.mindcluster.opctl.002": (
        "the training job remains Pending and no ranktable is generated"
    ),
    "fault.mindcluster.swld0852.205": (
        "rank-2 reports a switch link-down; the current switch CM has no "
        "matching entry, while recovery and retry status are inconsistent"
    ),
    "fault.mindcluster.wsub8605.006": (
        "81078605 persists on rank-5 for 31 seconds, then the recovery branch "
        "runs for 61 seconds"
    ),
    "fault.mindie.flow.204": (
        "rank-1 prefill returns HTTP 424 while an equivalent rank-2 request "
        "enqueues successfully"
    ),
    "fault.mindspeed.flow.204": (
        "rank-3 fails during rollout parallel initialization after training has "
        "reached the rollout stage; the inference parallel group is not "
        "initialized"
    ),
    "fault.vc.queue01.002": (
        "the training job remains pending with no worker pods or ranktable"
    ),
    "fault.mindcluster.opctl.201": (
        "the training job remains Pending and no ranktable is generated"
    ),
    "fault.mindcluster.aic8009.006": (
        "rank-1 reports AIC bus error 80C98009 and the fault vanishes from the "
        "processed list without a handling record"
    ),
    "fault.ic.ei0017.003": (
        "rank-7 fails communicator initialization with EI0016 while peer ranks "
        "complete"
    ),
    "fault.ic.ei0016.001": (
        "rank-1 fails host interface lookup with EI0001 during communicator build"
    ),
    "fault.mindcluster.uce1801.001": (
        "rank-0 reports UCE fault 80E01801 and the job exits without resuming"
    ),
    "fault.mindcluster.taskdflow.003": (
        "rank-2 taskd registration never completes and ownership remains "
        "indeterminate"
    ),
    "fault.mindcluster.hostcqe4c1f.002": (
        "rank-1 reports Host CQE 4C1F8608; its handling record is delayed while "
        "a concurrent link-down 81078603 is present"
    ),
    "fault.mindcluster.ld8603.003": (
        "rank-1 reports link-down 81078603 alongside HCCL fault 8C1F860B; both "
        "faults remain in the processing queue"
    ),
    "fault.vc.queue01.201": (
        "the training job remains pending with no worker pods or ranktable"
    ),
    "fault.mindcluster.wsub8605.004": (
        "rank-3 reports 81078605 in four separate windows over 14 minutes; "
        "the 17:19 window lasts 34 seconds and the other three last 17, 12, "
        "and 29 seconds"
    ),
}

# Shallow list_ranks replays cleaned to observable status (no mechanism).
REPAIRED_REPLAYS = {
    "fault.mindcluster.opctl.201": "rank-3 pending\n",
    "fault.mindcluster.aic8009.006": "rank-1 fault 80C98009, processed list empty\n",
    "fault.mindcluster.uce1801.001": "rank-0 fault 80E01801, job exits\n",
    "fault.mindcluster.taskdflow.003": "rank-2 taskd unavailable; owner=indeterminate\n",
    "fault.mindcluster.hostcqe4c1f.002": (
        "rank-1 host CQE 4C1F8608 delayed; link-down 81078603 present\n"
    ),
    "fault.mindcluster.ld8603.003": "rank-1 faults 81078603 + 8C1F860B retained\n",
    "fault.mindcluster.opctl.002": "rank-2 pending\n",
    "fault.mindcluster.swld0852.205": (
        "rank-2 switch link-down reported; retry cache entry absent\n"
    ),
    "fault.mindcluster.wsub8605.006": (
        "rank-5 81078605 persists for 31s; recovery branch runs 61s\n"
    ),
    "fault.mindie.flow.204": "rank-1 prefill HTTP 424 | rank-2 prefill HTTP 200\n",
    "fault.mindspeed.flow.204": (
        "rank-3 rollout parallel initialization fails; peers wait\n"
    ),
    "fault.vc.queue01.002": (
        "ascendjob/train-job pending; no worker pods or ranktable\n"
    ),
    "fault.mindcluster.wsub8605.004": (
        "rank-3 81078605 four windows over 14 minutes; only the 34s window "
        "crosses FaultTimeout 30\n"
    ),
}

# Mechanism substrings that must no longer appear in the shallow replay.
FORBIDDEN_REPLAY_MECHANISM = {
    "fault.mindcluster.opctl.201": "jobinfo build",
    "fault.mindcluster.opctl.002": "jobinfo build",
    "fault.mindcluster.aic8009.006": "diagnosis window",
    "fault.mindcluster.uce1801.001": "demoted",
    "fault.mindcluster.taskdflow.003": "retries exhausted",
    "fault.mindcluster.hostcqe4c1f.002": "timeout-trigger",
    "fault.mindcluster.ld8603.003": "caches cleared",
    "fault.mindcluster.swld0852.205": "cache cleared by FaultType",
    "fault.mindcluster.wsub8605.006": "FaultTime reset",
    "fault.mindie.flow.204": "enqueue rejected",
    "fault.mindspeed.flow.204": "split-tp",
    "fault.vc.queue01.002": "minAvailable 6 exceeds",
    "fault.mindcluster.wsub8605.004": "duration crossing",
}


@lru_cache(maxsize=1)
def _recipe():
    return load_recipe("full")


@lru_cache(maxsize=1)
def _catalog_by_id():
    return {sc.scenario_id: sc for sc in _recipe().catalog_factory()}


@pytest.mark.parametrize("scenario_id", sorted(REPAIRED_SUMMARIES))
def test_repaired_summary_is_observation_only_and_valid(scenario_id: str):
    scenario = _catalog_by_id()[scenario_id]
    assert scenario.symptom["summary"] == REPAIRED_SUMMARIES[scenario_id]
    assert symptom_leakage(scenario) == ()
    validate_scenario(scenario, _recipe().spec_factory())


@pytest.mark.parametrize("scenario_id", sorted(REPAIRED_REPLAYS))
def test_repaired_shallow_replay_is_observable(scenario_id: str):
    scenario = _catalog_by_id()[scenario_id]
    stdouts = [view["stdout"] for view in scenario.replay_views]
    assert REPAIRED_REPLAYS[scenario_id] in stdouts
    joined = "\n".join(stdouts)
    assert FORBIDDEN_REPLAY_MECHANISM[scenario_id] not in joined


def test_ei0006_201_exit_binds_to_the_oracle_rank4():
    scenario = _catalog_by_id()["fault.ic.ei0006.201"]
    assert scenario.root_cause.targets == ("rank-4",)
    public = "\n".join(scenario.evidence_files.values())
    assert "job-worker-4" in public
    assert "job-worker-3" not in public


def test_repair_set_covers_twenty_two_distinct_tasks():
    assert len(REPAIRED_SUMMARIES) == 22
    assert len(set(REPAIRED_SUMMARIES)) == 22
