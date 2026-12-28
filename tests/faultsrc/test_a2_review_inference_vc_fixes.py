"""A2 expert-review regressions for inference, operator, and VC scenarios."""

from __future__ import annotations

import json
from functools import lru_cache

import pytest

from data_designer.pipelines.faultsrc import variants
from data_designer.pipelines.faultsrc.recipe import load_recipe
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor
from data_designer.pipelines.faultsrc.validators import validate_scenario
from tests.faultsrc.pin_roots import pinned_repo


MINDSPEED_PATH = (
    "mindspeed_rl/models/rollout/vllm_adapter/vllm_parallel_state.py"
)
MINDSPEED_GUARD = (
    "if train_tensor_model_parallel_size < "
    "infer_tensor_model_parallel_size or "
    "train_tensor_model_parallel_size % "
    "infer_tensor_model_parallel_size != 0:"
)
MINDSPEED_RAISE_TEXT = (
    "raise ValueError(\n"
    '                f"Can\'t gather train tp size '
    "{train_tensor_model_parallel_size} to infer tp size "
    '{infer_tensor_model_parallel_size}")'
)
MINDSPEED_RELATION_TEXT = MINDSPEED_GUARD + "\n            " + MINDSPEED_RAISE_TEXT

KUBERNETES_IMAGE_PULL_BACKOFF_REF = (
    "kubernetes/website@c28dcd8393562ddc6adf89b920ad3c396166a31b:"
    "content/en/docs/concepts/containers/images.md#imagepullbackoff"
)
KUBERNETES_IMAGE_PULL_BACKOFF_TEXT = (
    "The status `ImagePullBackOff` means that a container could not start "
    "because Kubernetes\ncould not pull a container image"
)

STALE_SPLIT_TERMS = (
    "get_split_tp_group_ranks",
    "Can't split",
    "split-tp",
    "dp*train_tp",
    "8 % 3",
    "with train dp size 2",
)


@lru_cache(maxsize=1)
def _recipe():
    return load_recipe("full")


@lru_cache(maxsize=1)
def _catalog_by_id():
    return {
        scenario.scenario_id: scenario
        for scenario in _recipe().catalog_factory()
    }


def _scenario(scenario_id: str):
    return _catalog_by_id()[scenario_id]


def _validate(scenario) -> None:
    validate_scenario(scenario, _recipe().spec_factory())


def _public_text(scenario) -> str:
    parts = [
        scenario.causal_summary,
        scenario.symptom["summary"],
        *scenario.evidence_files.values(),
        *(entry.get("description", "") for entry in scenario.evidence_catalog),
        *(view["stdout"] for view in scenario.replay_views),
        *scenario.removal.removed_content.values(),
        *scenario.distinguishing_observables,
        *scenario.removal.removed_nodes,
        *scenario.removal.removed_artifacts,
        *scenario.removal.absence_signals,
        *scenario.root_cause.types,
        *scenario.root_cause.targets,
        *scenario.root_cause.domains,
        *scenario.root_cause.locations,
    ]
    for clue in scenario.removal.retained_clues:
        parts.extend((clue.id, clue.target, clue.expected))
    for entry in scenario.evidence_catalog:
        parts.extend(
            str(entry.get(key, ""))
            for key in ("id", "path", "description", "target", "expected")
        )
    for step in scenario.chain.steps:
        parts.extend(
            (
                step.rank,
                step.node,
                step.component,
                step.evidence.ref,
                step.evidence.file,
                step.evidence.function,
                step.evidence.expected_text,
                step.evidence.expected_guard,
            )
        )
    return "\n".join(parts)


@pytest.mark.parametrize(
    ("scenario_id", "rank", "node"),
    [
        ("fault.mindspeed.flow.004", "rank-1", "node-b"),
        ("fault.mindspeed.flow.202", "rank-2", "node-d"),
        ("fault.mindspeed.flow.206", "rank-4", "node-c"),
    ],
)
def test_mindspeed_flow_uses_reachable_allgather_rejection(
    scenario_id: str, rank: str, node: str
):
    scenario = _scenario(scenario_id)
    steps = scenario.chain.steps

    assert len(steps) == 2
    assert (
        steps[0].node,
        steps[0].evidence.repo,
        steps[0].evidence.file,
        steps[0].evidence.line,
        steps[0].evidence.function,
        steps[0].evidence.expected_guard,
        steps[0].evidence.expected_text,
    ) == (
        "rc.allgather_tp_group_relation",
        "MindSpeed-RL",
        MINDSPEED_PATH,
        171,
        "get_allgather_tp_group_ranks",
        "",
        MINDSPEED_RELATION_TEXT,
    )
    assert (
        steps[1].node,
        steps[1].entry_code,
        steps[1].evidence.line,
        steps[1].evidence.function,
        steps[1].evidence.expected_guard,
        steps[1].evidence.expected_text,
    ) == (
        "allgather_tp_group_rejected",
        "mindspeed.train_infer.sync",
        172,
        "get_allgather_tp_group_ranks",
        MINDSPEED_GUARD,
        MINDSPEED_RAISE_TEXT,
    )
    assert tuple(scenario.removal.removed_nodes) == (
        "rc.allgather_tp_group_relation",
    )

    clues = {
        clue.id: clue
        for clue in scenario.removal.retained_clues
    }
    assert "ev.ms.split.error" not in clues
    assert clues["ev.ms.allgather.error"].expected == (
        "ValueError: Can't gather train tp size 4 to infer tp size 3"
    )

    rollout_log = scenario.evidence_files[
        f"/data/evidence/{scenario_id}/configs/rollout-parallel.log"
    ]
    assert "line 172, in get_allgather_tp_group_ranks" in rollout_log
    assert (
        "ValueError: Can't gather train tp size 4 to infer tp size 3"
        in rollout_log
    )

    removed = "\n".join(scenario.removal.removed_content.values())
    assert f"{rank} parallel layout ledger:" in removed
    assert "train_tp = 4" in removed
    assert "train_tp % infer_tp(3) = 1 != 0" in removed
    assert "get_allgather_tp_group_ranks raises before any inference group" in removed
    assert scenario.root_cause.targets == (rank,)
    assert scenario.root_cause.locations == (f"{node}/{rank}/process",)

    rendered = _public_text(scenario)
    for stale in STALE_SPLIT_TERMS:
        assert stale not in rendered
    assert "get_allgather_tp_group_ranks" in rendered
    assert "allgather" in rendered.lower()
    _validate(scenario)

    repo = pinned_repo("mindspeed-rl")
    if repo.is_dir():
        commit = load_pin_entries()["MindSpeed-RL"]["commit"]
        resolve_source_anchor(steps[0].evidence, repo, commit=commit)
        resolve_source_anchor(steps[1].evidence, repo, commit=commit)


def test_opaq_m04_002_uses_reachable_dtype_support_gate():
    scenario = _scenario("fault.opaq.m04.002")
    steps = scenario.chain.steps
    root = steps[0].evidence

    assert len(steps) == 2
    assert (
        steps[0].node,
        root.repo,
        root.file,
        root.line,
        root.function,
        root.expected_guard,
        root.expected_text,
    ) == (
        "rc.bf16_weightnz_capability",
        "cann/ops-nn",
        "matmul/mat_mul_v3/op_host/op_api/aclnn_matmul.cpp",
        103,
        "CheckWeightNzDtypeValid",
        "",
        "OP_CHECK_DTYPE_NOT_SUPPORT(self, dtypeList, return false);",
    )
    assert (
        steps[1].evidence.line,
        steps[1].evidence.function,
        steps[1].evidence.expected_text,
    ) == (
        951,
        "aclnnMatmulWeightNzGetWorkspaceSize",
        "CHECK_RET(ret == ACLNN_SUCCESS, ret);",
    )

    removed = "\n".join(scenario.removal.removed_content.values())
    assert "aclnn_matmul.cpp:118" not in removed
    assert "aclnn_matmul.cpp:103" in removed
    assert "DAV_2002" in removed
    assert "118-123" in removed
    assert "unreachable" in removed.lower()

    absence = json.loads(
        scenario.evidence_files[
            "/data/evidence/fault.opaq.m04.002/configs/absence.json"
        ]
    )
    assert absence["parameter_families"] == {
        "bf16_capability_checked": True,
        "shape_checked": False,
        "weight_stride_checked": False,
    }
    assert absence["stage_progress"] == {
        "executor_created": False,
        "infershape_entered": False,
        "launcher_entered": False,
        "workspace_size_entered": True,
    }
    assert "ev.absence" in scenario.gold_submission()["evidence_refs"]
    _validate(scenario)

    repo = pinned_repo("ops-nn")
    if repo.is_dir():
        commit = load_pin_entries()["cann/ops-nn"]["commit"]
        resolve_source_anchor(steps[0].evidence, repo, commit=commit)
        resolve_source_anchor(steps[1].evidence, repo, commit=commit)


def test_vc_gp_201_uses_pinned_imagepullbackoff_doc_and_rank4_worker():
    scenario = _scenario("fault.vc.gp.201")
    doc_anchor = scenario.chain.steps[0].evidence

    assert (
        doc_anchor.kind,
        doc_anchor.repo,
        doc_anchor.file,
        doc_anchor.line,
        doc_anchor.function,
        doc_anchor.ref,
        doc_anchor.expected_text,
        doc_anchor.expected_guard,
    ) == (
        "doc_anchor",
        "",
        "",
        None,
        "",
        KUBERNETES_IMAGE_PULL_BACKOFF_REF,
        KUBERNETES_IMAGE_PULL_BACKOFF_TEXT,
        "",
    )
    assert scenario.chain.steps[0].rank == "rank-4"
    assert scenario.root_cause.targets == ("rank-4",)
    assert scenario.root_cause.locations == ("node-d/rank-4/process",)

    pod_status = scenario.evidence_files[
        "/data/evidence/fault.vc.gp.201/topology/pod-status.yaml"
    ]
    kubelet = scenario.evidence_files[
        "/data/evidence/fault.vc.gp.201/kubelet-events.log"
    ]
    removed = "\n".join(scenario.removal.removed_content.values())
    for text in (pod_status, kubelet, removed):
        assert "job-worker-4" in text
        assert "job-worker-3" not in text
    assert 'status: "True"' in pod_status
    assert "Failed to pull image" in kubelet
    assert "Back-off pulling image" in kubelet

    topology = json.loads(
        scenario.evidence_files[
            "/data/evidence/fault.vc.gp.201/topology/deployment-topology.json"
        ]
    )
    assert topology["server_list"] == [
        {
            "device": [{"rank_id": "4"}],
            "server_id": "node-d",
        }
    ]
    assert set(scenario.competing_causes) == {
        "device_plugin_alloc_failure",
        "queue_quota_insufficient",
    }
    negative = scenario.negative_submission
    assert negative["root_cause_types"] == ["device_plugin_alloc_failure"]
    assert negative["domains"] == ["D5"]
    _validate(scenario)


def test_vc_gp_202_canonical_and_perturbed_identity_are_consistent():
    scenario = _scenario("fault.vc.gp.202")
    pod_path = "/data/evidence/fault.vc.gp.202/topology/pod-status.yaml"
    topology_path = (
        "/data/evidence/fault.vc.gp.202/topology/deployment-topology.json"
    )
    pod_status = scenario.evidence_files[pod_path]
    canonical_text = "\n".join(
        (
            pod_status,
            *scenario.removal.removed_content.values(),
            *scenario.evidence_files.values(),
        )
    )

    assert "job-worker-3" in pod_status
    assert "job-worker-2" not in canonical_text
    assert scenario.root_cause.targets == ("rank-3",)
    assert scenario.root_cause.locations == ("node-d/rank-3/process",)
    topology = json.loads(scenario.evidence_files[topology_path])
    assert topology["server_list"] == [
        {
            "device": [{"rank_id": "3"}],
            "server_id": "node-d",
        }
    ]
    _validate(scenario)

    twin = variants.perturb_identifiers(scenario)
    twin_pod_path = next(
        path for path in twin.evidence_files if path.endswith("pod-status.yaml")
    )
    twin_topology_path = next(
        path
        for path in twin.evidence_files
        if path.endswith("deployment-topology.json")
    )
    assert "pod: job-worker-1" in twin.evidence_files[twin_pod_path]
    assert "nodeName: node-c" in twin.evidence_files[twin_pod_path]
    assert twin.root_cause.targets == ("rank-1",)
    assert twin.root_cause.locations == ("node-c/rank-1/process",)
    twin_topology = json.loads(twin.evidence_files[twin_topology_path])
    assert twin_topology["server_list"] == [
        {
            "device": [{"rank_id": "1"}],
            "server_id": "node-c",
        }
    ]
    twin_removed = "\n".join(twin.removal.removed_content.values())
    assert "rank-1" in twin_removed
    assert "job-worker-1" in twin_removed
    assert "job-worker-3" not in twin_removed
    _validate(twin)


def test_vc_queue01_201_is_job_level_admission_rejection():
    scenario = _scenario("fault.vc.queue01.201")
    steps = scenario.chain.steps

    assert [step.rank for step in steps] == ["", ""]
    assert all(step.evidence.repo == "volcano-sh/volcano" for step in steps)
    assert [
        (step.evidence.file, step.evidence.line, step.evidence.function)
        for step in steps
    ] == [
        (
            "pkg/webhooks/admission/jobs/validate/admit_job.go",
            180,
            "validateJobCreate",
        ),
        (
            "pkg/webhooks/admission/jobs/validate/admit_job.go",
            212,
            "validateJobCreate",
        ),
    ]
    assert steps[0].evidence.expected_text == (
        "if totalReplicas < job.Spec.MinAvailable {"
    )
    assert steps[1].evidence.expected_text == "reviewResponse.Allowed = false"
    assert tuple(scenario.removal.removed_nodes) == (
        "rc.invalid_job_min_available",
    )
    assert tuple(scenario.removal.removed_artifacts) == (
        "sealed-job-min-available-spec",
    )

    clues = {
        clue.id: (clue.kind, clue.target, clue.expected)
        for clue in scenario.removal.retained_clues
    }
    assert clues == {
        "ev.admission.error": (
            "error_report",
            "ascendjob/train-job",
            "ascendjob/train-job admission error at "
            "cluster/control-plane/volcano-webhook names job minAvailable "
            "greater than total replicas",
        ),
        "ev.job.spec": (
            "config",
            "ascendjob/train-job",
            "ascendjob/train-job job minAvailable 6 exceeds total replicas 4",
        ),
        "ev.pods.absent": (
            "absence_signal",
            "ascendjob/train-job",
            "no worker pods and no ranktable exist for ascendjob/train-job",
        ),
    }
    assert dict(scenario.removal.removed_content) == {
        "sealed-job-min-available-spec": (
            "ascendjob/train-job admission ledger at "
            "cluster/control-plane/volcano-webhook: job minAvailable=6 and "
            "total task replicas=4; the job webhook rejects the job before "
            "any pod or PodGroup is created\n"
        )
    }
    assert (
        scenario.root_cause.types,
        scenario.root_cause.targets,
        scenario.root_cause.domains,
        scenario.root_cause.locations,
    ) == (
        ("volcano_config_error",),
        ("ascendjob/train-job",),
        ("D3",),
        ("cluster/control-plane/volcano-webhook",),
    )

    assert scenario.evidence_files == {
        "/data/evidence/fault.vc.queue01.201/configs/admission.log": (
            "job: ascendjob/train-job\n"
            "component: cluster/control-plane/volcano-webhook\n"
            "Error from server: admission webhook denied the request: "
            "job 'minAvailable' should not be greater than total replicas "
            "in tasks;\n"
        ),
        "/data/evidence/fault.vc.queue01.201/configs/job-spec.yaml": (
            "metadata:\n"
            "  name: ascendjob/train-job\n"
            "spec:\n"
            "  minAvailable: 6\n"
            "  tasks:\n"
            "  - name: worker\n"
            "    replicas: 4\n"
            "    queue: train-a\n"
        ),
        "/data/evidence/fault.vc.queue01.201/configs/absence.txt": (
            "job: ascendjob/train-job\n"
            "pod_created=false\n"
            "ranktable_generated=false\n"
        ),
        "/data/evidence/fault.vc.queue01.201/topology/deployment-topology.json": (
            '{"schema_version":"deployment-topology/v1","server_list":['
            '{"device":[{"rank_id":"0"}],"server_id":"node-a"}],'
            '"source":{"kind":"authored_deployment_snapshot",'
            '"revision":"faultsrc-scenario-data-v1"}}\n'
        ),
    }
    catalog_description = {
        entry['id']: entry['description']
        for entry in scenario.evidence_catalog
    }
    assert catalog_description == {
        "ev.admission.error": (
            "ascendjob/train-job admission rejection at "
            "cluster/control-plane/volcano-webhook"
        ),
        "ev.job.spec": "ascendjob/train-job job minAvailable and total task replicas",
        "ev.pods.absent": (
            "no worker pods or ranktable were created for ascendjob/train-job"
        ),
        "ev.topology.deployment": (
            "authoritative device-to-host deployment topology"
        ),
    }
    assert scenario.replay_views[0]["stdout"] == (
        "ascendjob/train-job admission denied: job minAvailable 6 exceeds "
        "total replicas 4\n"
    )
    assert scenario.causal_summary == (
        "job admission at cluster/control-plane/volcano-webhook rejects "
        "ascendjob/train-job because its job-level minAvailable 6 exceeds "
        "total task replicas 4, so no worker pod is created"
    )
    assert scenario.causal_summary != _scenario(
        "fault.vc.queue01.002"
    ).causal_summary
    negative = scenario.negative_submission
    assert (
        negative["root_cause_types"],
        negative["root_cause_targets"],
        negative["domains"],
        negative["locations"],
        negative["evidence_refs"],
    ) == (
        ["queue_quota_insufficient"],
        ["ascendjob/train-job"],
        ["D3"],
        ["cluster/control-plane/volcano-webhook"],
        ["ev.job.spec"],
    )
    assert scenario.base_scene_group == "fault.vc.queue01.201"

    rendered = _public_text(scenario)
    assert "rank-1" not in rendered
    assert "node-c" not in rendered
    _validate(scenario)

    repo = pinned_repo("volcano")
    if repo.is_dir():
        commit = load_pin_entries()["volcano-sh/volcano"]["commit"]
        resolve_source_anchor(steps[0].evidence, repo, commit=commit)
        resolve_source_anchor(steps[1].evidence, repo, commit=commit)
