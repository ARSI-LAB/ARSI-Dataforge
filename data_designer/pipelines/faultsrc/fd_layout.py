"""Ascend FaultDiag (ascend-fd) log-collection archive layout.

A real diagnosis bundle is assembled by the ascend-fd log collector into a
fixed tree (see the FaultDiag ``02_log_collection`` doc). This module maps the
synthetic evidence basenames onto that tree so a generated environment package
mirrors the archive a human would actually receive:

    <collection root>/
      messages, dmesg, sysmonitor.log, dmidecode.txt, rank-<id>.log  # host
      process_log/debug/plog/plog-<pid>_<unix>.log                   # CANN host
      process_log/run/entry-times.log
      process_log/operation/op_call.json
      device_log/...                                                 # device
      dl_log/<component>/<component>-<unix>.log                      # MindCluster
      environment_check/                                             # NPU/host metrics
      pymotor_vllm_log/                                              # MindIE-Motor/vLLM
      configs/                                                       # non-log config
      topology/                                                      # ranktable/pod/topology

Only true logs land in the FD log directories. Configuration and state records
go to ``configs/``; ranktable/pod/topology records go to ``topology/``.

Host CANN plogs are one file per process. The FD filename carries a pid but no
rank, so the deterministic pid encodes the emitting rank (``plog_pid`` /
``plog_rank``). ``variants.py`` rewrites the pid together with the rank, so
forward-consistency can keep resolving the reporting rank from the file name.

The mapping is pure and deterministic: given a task id and a basename it always
yields the same archive-relative path, so authored data is stable across builds.
"""

from __future__ import annotations

import hashlib
import re

COLLECTION_ROOT = "/data/evidence"  # keep in sync with package.EVIDENCE_ROOT

# Host plog pid encodes the emitting rank in a small, decodable band:
#   pid = BASE + rank * STRIDE + salt,  salt in [0, STRIDE)
# Generic (non-rank) plogs use a disjoint band starting at GENERIC_PID_BASE.
PLOG_PID_BASE = 17000
PLOG_PID_STRIDE = 100
PLOG_PID_MAX_RANK = 15
GENERIC_PID_BASE = 20000
GENERIC_PID_SPAN = 10000

# Plausible collection epoch (2025-11-20T03:56:36Z); filenames stay deterministic.
_TS_BASE = 1763610996
_TS_SPAN = 100000

_RANK_PLOG_NAME = re.compile(r"^rank-(?P<rank>\d+)\.plog$")
_PLOG_NAME = re.compile(r"^plog-(?P<pid>\d+)_(?P<ts>\d+)\.log$")

# MindCluster component logs -> (dl_log subdir, canonical filename stem).
# clusterd/taskd/ascend-operator are MindCluster components whose logs live under
# the same /var/log/mindx-dl collector root, so they share the dl_log archive
# even though the reference page only enumerates six subdirectories.
_DL_COMPONENTS = {
    "device-plugin": ("devicePlugin", "devicePlugin"),
    "clusterd": ("clusterd", "clusterd"),
    "taskd": ("taskd", "taskd"),
    "taskd-master": ("taskd", "taskd-master"),
    "ascend-operator": ("ascend-operator", "ascend-operator"),
    "task-observer": ("ascend-operator", "task-observer"),
    "dmi-msg-sender": ("noded", "noded"),
    "vcjob-admission": ("volcano-scheduler", "volcano-scheduler"),
    "queue-events": ("volcano-scheduler", "volcano-scheduler"),
    "container-mounts": ("ascend-docker-runtime", "runtime-run"),
    "runtime-hook": ("ascend-docker-runtime", "hook-run"),
}

# NPU/host monitoring records collected into environment_check/.
_ENVIRONMENT_CHECK = frozenset({
    "npu-smi-memory.txt",
    "npu-smi-procs.txt",
    "host-meminfo.txt",
    "host-hugepage-info.txt",
    "hugepage-pool.txt",
    "hdc-mem-stats.txt",
})

# Inference-serving (MindIE-Motor / vLLM / PD-disaggregation) runtime logs.
_PYMOTOR_VLLM = frozenset({
    "prefill-request.log",
    "prefill-runtime.log",
    "prefill-ingress.json",
    "callback-dispatch.json",
    "callback-wait.json",
    "dispatch-state.json",
    "peer-adaptor.log",
    "peer-callback.log",
    "peer-container.log",
    "peer-dispatch.log",
    "peer-parallel.log",
    "peer-request.log",
    "weight-container.log",
    "weight-adaptor.log",
    "parallel-group.log",
})

# The few pymotor-adjacent names that are configuration, not runtime logs.
_PYMOTOR_CONFIG = frozenset({
    "weight-container-config.json",
    "adaptor-registry.json",
    "rollout-config.json",
})

# Host-side logs that live at the collection root.
_ROOT_HOST = frozenset({
    "messages",
    "dmesg",
    "sysmonitor.log",
    "dmidecode.txt",
    "kubelet-events.log",
    "msrun-master.log",
})

# Topology / object-state records.
_TOPOLOGY = frozenset({
    "ranktable.json",
    "pod-status.yaml",
    "podgroup.yaml",
    "pod-assignments.txt",
    "ascendjob-status.yaml",
    "jobinfo.txt",
    "container-bindings.txt",
})

_ALLOCATABLE = re.compile(r"^node-.+\.allocatable$")


def _digest(task_id: str, basename: str) -> bytes:
    return hashlib.sha1("{}\0{}".format(task_id, basename).encode("utf-8")).digest()


def _timestamp(digest: bytes) -> int:
    return _TS_BASE + int.from_bytes(digest[4:9], "big") % _TS_SPAN


def plog_pid(rank: int, salt: int) -> int:
    """Encode a rank and a stable low salt into a host-plog pid."""
    if not 0 <= rank <= PLOG_PID_MAX_RANK:
        raise ValueError(f"rank {rank!r} outside host-plog encoding range")
    return PLOG_PID_BASE + rank * PLOG_PID_STRIDE + (salt % PLOG_PID_STRIDE)


def plog_rank(pid: int) -> int | None:
    """Recover the emitting rank from a host-plog pid; None when not encoded."""
    offset = pid - PLOG_PID_BASE
    if 0 <= offset < (PLOG_PID_MAX_RANK + 1) * PLOG_PID_STRIDE:
        return offset // PLOG_PID_STRIDE
    return None


def plog_salt(pid: int) -> int:
    return pid % PLOG_PID_STRIDE


def _host_plog_path(task_id: str, basename: str, rank: int | None) -> str:
    digest = _digest(task_id, basename)
    if rank is None:
        pid = GENERIC_PID_BASE + int.from_bytes(digest[:4], "big") % GENERIC_PID_SPAN
    else:
        pid = plog_pid(rank, digest[4])
    return "process_log/debug/plog/plog-{}_{}.log".format(pid, _timestamp(digest))


def fd_relative_path(task_id: str, basename: str) -> str:
    """Map an evidence basename to its path relative to the task collection root."""
    if basename in _ROOT_HOST:
        return basename

    rank_match = _RANK_PLOG_NAME.match(basename)
    if rank_match:
        return _host_plog_path(task_id, basename, int(rank_match.group("rank")))
    if basename.endswith(".plog"):
        return _host_plog_path(task_id, basename, None)

    if basename == "entry-times.log":
        return "process_log/run/entry-times.log"
    if basename == "op_call.json":
        return "process_log/operation/op_call.json"

    stem = basename.rsplit(".", 1)[0]
    component = _DL_COMPONENTS.get(stem)
    if component is not None:
        subdir, canonical = component
        return "dl_log/{}/{}-{}.log".format(
            subdir, canonical, _timestamp(_digest(task_id, basename))
        )

    if basename in _ENVIRONMENT_CHECK:
        return "environment_check/" + basename
    if basename in _PYMOTOR_VLLM:
        return "pymotor_vllm_log/" + basename
    if basename in _PYMOTOR_CONFIG:
        return "configs/" + basename

    if basename in _TOPOLOGY or _ALLOCATABLE.match(basename):
        return "topology/" + basename

    return "configs/" + basename


def evidence_path(task_id: str, basename: str) -> str:
    """Absolute virtual evidence path under the task's collection root."""
    return "{}/{}/{}".format(COLLECTION_ROOT, task_id, fd_relative_path(task_id, basename))


def is_host_plog(path: str) -> bool:
    """True for a host CANN plog in either the legacy or FD filename form."""
    name = path.rsplit("/", 1)[-1]
    return name.endswith(".plog") or _PLOG_NAME.match(name) is not None


def rank_of_plog(path: str) -> int | None:
    """Recover the emitting rank from a host-plog path (legacy or FD name)."""
    name = path.rsplit("/", 1)[-1]
    rank_match = _RANK_PLOG_NAME.match(name)
    if rank_match:
        return int(rank_match.group("rank"))
    plog_match = _PLOG_NAME.match(name)
    if plog_match:
        return plog_rank(int(plog_match.group("pid")))
    return None


__all__ = [
    "COLLECTION_ROOT",
    "GENERIC_PID_BASE",
    "GENERIC_PID_SPAN",
    "PLOG_PID_BASE",
    "PLOG_PID_MAX_RANK",
    "PLOG_PID_STRIDE",
    "evidence_path",
    "fd_relative_path",
    "is_host_plog",
    "plog_pid",
    "plog_rank",
    "plog_salt",
    "rank_of_plog",
]
