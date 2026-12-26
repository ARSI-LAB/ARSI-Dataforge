"""FD log-collection archive layout mapping (fd_layout).

Pins the basename -> archive-path contract: host plogs carry a decodable rank
in the pid, canonical branches hold the right file families, and every shipped
evidence path lands under a real Ascend FaultDiag archive branch.
"""

from __future__ import annotations

import re

import pytest

from data_designer.pipelines.faultsrc import fd_layout
from data_designer.pipelines.faultsrc.recipe import load_recipe


def test_host_plog_pid_round_trips_rank_and_salt():
    for rank in range(fd_layout.PLOG_PID_MAX_RANK + 1):
        pid = fd_layout.plog_pid(rank, 7)
        assert fd_layout.plog_rank(pid) == rank
        assert fd_layout.plog_salt(pid) == 7


def test_plog_pid_rejects_out_of_range_rank():
    with pytest.raises(ValueError):
        fd_layout.plog_pid(fd_layout.PLOG_PID_MAX_RANK + 1, 0)


def test_rank_plog_maps_to_canonical_fd_filename():
    rel = fd_layout.fd_relative_path("fault.hccl.ei0006.001", "rank-2.plog")
    assert re.fullmatch(r"process_log/debug/plog/plog-\d+_\d+\.log", rel)
    assert fd_layout.is_host_plog(rel)
    assert fd_layout.rank_of_plog(rel) == 2


def test_generic_plog_has_no_rank_encoding():
    rel = fd_layout.fd_relative_path("fault.hccl.ei0002.001", "peers.plog")
    assert fd_layout.is_host_plog(rel)
    assert fd_layout.rank_of_plog(rel) is None


def test_legacy_rank_plog_name_still_decodes():
    assert fd_layout.is_host_plog("logs/rank-3.plog")
    assert fd_layout.rank_of_plog("logs/rank-3.plog") == 3


@pytest.mark.parametrize(
    "basename,expected",
    [
        ("messages", "messages"),
        ("dmesg", "dmesg"),
        ("kubelet-events.log", "kubelet-events.log"),
        ("entry-times.log", "process_log/run/entry-times.log"),
        ("op_call.json", "process_log/operation/op_call.json"),
        ("npu-smi-memory.txt", "environment_check/npu-smi-memory.txt"),
        ("prefill-request.log", "pymotor_vllm_log/prefill-request.log"),
        ("rollout-config.json", "configs/rollout-config.json"),
        ("ranktable.json", "topology/ranktable.json"),
        ("node-a.allocatable", "topology/node-a.allocatable"),
        ("absence.json", "configs/absence.json"),
    ],
)
def test_known_basenames_route_to_archive_branches(basename, expected):
    assert fd_layout.fd_relative_path("fault.x.001", basename) == expected


@pytest.mark.parametrize(
    "basename,prefix",
    [
        ("device-plugin.log", "dl_log/devicePlugin/devicePlugin-"),
        ("clusterd.log", "dl_log/clusterd/clusterd-"),
        ("ascend-operator.log", "dl_log/ascend-operator/ascend-operator-"),
        ("dmi-msg-sender.log", "dl_log/noded/noded-"),
        ("runtime-hook.log", "dl_log/ascend-docker-runtime/hook-run-"),
    ],
)
def test_mindcluster_basenames_use_canonical_filenames(basename, prefix):
    rel = fd_layout.fd_relative_path("fault.x.001", basename)
    assert rel.startswith(prefix)
    assert rel.endswith(".log")


def test_evidence_path_prefixes_the_task_collection_root():
    rel = fd_layout.fd_relative_path("fault.x.001", "ranktable.json")
    assert fd_layout.evidence_path("fault.x.001", "ranktable.json") == (
        "{}/fault.x.001/{}".format(fd_layout.COLLECTION_ROOT, rel)
    )


def test_mapping_is_deterministic_per_task():
    first = fd_layout.fd_relative_path("fault.x.001", "rank-1.plog")
    second = fd_layout.fd_relative_path("fault.x.001", "rank-1.plog")
    assert first == second


def test_shipped_evidence_paths_use_only_archive_branches():
    root_names = {"messages", "dmesg", "sysmonitor.log", "dmidecode.txt",
                  "kubelet-events.log", "msrun-master.log"}
    branches = (
        "process_log/", "dl_log/", "device_log/", "environment_check/",
        "pymotor_vllm_log/", "topology/", "configs/",
    )
    for scenario in load_recipe("full").catalog_factory():
        marker = "/{}/".format(scenario.scenario_id)
        for path in scenario.evidence_files:
            rel = path.split(marker, 1)[-1]
            assert rel in root_names or rel.startswith(branches), (
                scenario.scenario_id, rel,
            )
        for entry in scenario.evidence_catalog:
            if not entry["path"]:
                continue
            rel = entry["path"].split(marker, 1)[-1]
            assert rel in root_names or rel.startswith(branches), (
                scenario.scenario_id, entry["id"], rel,
            )
            if entry["kind"] != "absence_signal":
                assert entry["path"] in scenario.evidence_files, (
                    scenario.scenario_id, entry["id"], entry["path"],
                )
