"""S0 evidence texts must reconstruct the pinned-source log formats exactly.

Agent pre-review (2026-11-25) found fabricated print sites and message formats
in the authored catalog. These tests pin the corrected texts to the verified
hcomm source lines (pinned commit a9e93f8) so a regression fails the suite.
"""

import json

from data_designer.pipelines.faultsrc import fd_layout
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios


def _by_id():
    return {s.scenario_id: s for s in build_scenarios()}


def _text(scenario, name):
    suffix = "/" + fd_layout.fd_relative_path(scenario.scenario_id, name)
    for path, content in scenario.evidence_files.items():
        if path.endswith(suffix):
            return content
    raise AssertionError("{} not found in {}".format(name, scenario.scenario_id))


# EI0015: topoinfo_exchange_agent.cc GetConnection (:459) + PrintSocketTimeoutReasons
_EI0015_CASES = (
    ("fault.hccl.ei0015.003", "rank-2.plog", "192.168.1.10", "192.168.2.10"),
    ("fault.hccl.ei0015.004", "rank-0.plog", "192.168.2.11", "192.168.1.10"),
    ("fault.hccl.ei0015.005", "rank-0.plog", "192.168.1.11", "192.168.1.10"),
)


def test_ei0015_timeout_line_matches_pinned_format():
    scenarios = _by_id()
    for tid, plog, _server, _local in _EI0015_CASES:
        text = _text(scenarios[tid], plog)
        assert "topoinfo_exchange_agent.cc:459" in text, tid
        assert "topo exchange agent get socket timeout! timeout[120 s]" in text, tid
        # The pinned format carries no server[...] suffix on the timeout line.
        timeout_line = next(l for l in text.splitlines() if "get socket timeout" in l)
        assert "server[" not in timeout_line, tid


def test_ei0015_reason_lines_carry_server_and_local_ip():
    scenarios = _by_id()
    for tid, plog, server, local in _EI0015_CASES:
        text = _text(scenarios[tid], plog)
        assert "topoinfo_exchange_agent.cc:433" in text, tid
        assert "current rank connect to server timeout, maybe due to following reasons:" in text, tid
        assert "topoinfo_exchange_agent.cc:435" in text, tid
        assert "1. local host ip is [{}], server host ip and port is [{}:60000]".format(local, server) in text, tid
        assert "topoinfo_exchange_agent.cc:440" in text, tid
        assert "2. Check whether any other exceptions have occurred on server[{}]".format(server) in text, tid


def test_ei0002_line_matches_print_base_error_log():
    text = _text(_by_id()["fault.hccl.ei0002.001"], "peers.plog")
    # PrintBaseErrorLog lives in the pub header, not task_exception_handler.cc:890.
    assert "task_exception_handler_pub.h:26" in text
    assert "task_exception_handler.cc:890" not in text
    assert "[TaskExecStage][Timeout][HOST_TS]" in text
    assert "Task run failed, base information is streamID:[2], taskID[21], taskType[Notify Wait], " in text
    assert "tag[AllReduce_group_0], AlgType(level 0-1-2):[ring-ring-ring]." in text


def test_entry_logs_use_verified_sites_and_rootinfo_fields():
    scenarios = _by_id()
    bh002 = _text(scenarios["fault.hccl.ei0006.002"], "entry-times.log")
    assert "op_base.cc:1244" in bh002
    assert "op_base.cc:1292" not in bh002
    assert "Entry-HcclCommInitRootInfoInner:ranks[4], rank[0], rootinfo: host ip[" in bh002
    bh004 = _text(scenarios["fault.hccl.ei0015.004"], "entry-times.log")
    assert "op_base_host.cc:814" in bh004
    assert "Entry-HcclGetRootInfo:rootInfo[" in bh004
    assert "op_base.cc:858" not in bh004


def test_es003_cqe_uses_verified_err_info_site():
    text = _text(_by_id()["fault.hccl.ei0002.003"], "rank-2.cqe")
    assert "rdma_resource_manager.cc:174" in text
    assert "[GetCqeErrInfoByQpn] Err Cqe status[12], qpn[21], time[" in text
    assert text.startswith("[INFO]")
    assert "error cqe: status[12] sq_head[21]" not in text


def _ranktable_rank_for_ip(scenario, ip):
    table = json.loads(_text(scenario, "ranktable.json"))
    for server in table["server_list"]:
        for device in server["device"]:
            if device["device_ip"] == ip:
                return device["rank_id"]
    raise AssertionError(ip + " absent from ranktable")


def test_bh004_late_rank_is_the_rootinfo_owner():
    s = _by_id()["fault.hccl.ei0015.004"]
    entry = _text(s, "entry-times.log")
    # rank-3 (pid 3079955) owns rootinfo: GetRootInfo early, CommInit 200s late.
    assert "HCCL(3079955,python3):2025-11-20-11:56:30" in entry
    assert "Entry-HcclGetRootInfo" in entry
    assert "HCCL(3079955,python3):2025-11-20-11:59:56" in entry
    # Peers connect to rank-3's host; the EI0015 server IP must resolve to rank-3.
    assert _ranktable_rank_for_ip(s, "192.168.2.11") == "3"
    assert "server host ip and port is [192.168.2.11:60000]" in _text(s, "rank-0.plog")
    assert s.root_cause.targets == ("rank-3",)


def test_bh005_exited_rank_is_the_rootinfo_owner():
    s = _by_id()["fault.hccl.ei0015.005"]
    entry = _text(s, "entry-times.log")
    # rank-1 (pid 3079953) generated rootinfo before exiting.
    assert "HCCL(3079953,python3):2025-11-20-11:56:30" in entry
    assert "Entry-HcclGetRootInfo" in entry
    assert _ranktable_rank_for_ip(s, "192.168.1.11") == "1"
    assert "server host ip and port is [192.168.1.11:60000]" in _text(s, "rank-0.plog")
    assert s.root_cause.targets == ("rank-1",)
