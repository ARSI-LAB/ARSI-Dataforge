"""Ascend adaptation: D1-D7 fault domains, S0 families, tools and budgets.

Source: design §1.5 (domains), §3.5 (S0 families), §4.2 (execution surface and
tool catalog), §5.5c (danger patterns hard requirement). Component/version
facts must be re-verified against pinned repositories before real packaging.
"""

from __future__ import annotations

from typing import Any, Mapping

from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.generator import ScenarioSpec
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_credentials
from data_designer.pipelines.faultsrc.source_pins import (
    SourcePin,
    license_evidence_for,
)

DOMAINS: dict[str, str] = {
    "D1": "作业与框架域",
    "D2": "推理服务与传输数据面域",
    "D3": "集群控制域",
    "D4": "CANN 计算与通信域",
    "D5": "Driver/Device 域",
    "D6": "Host 与硬件互连域",
    "D7": "带外与交换侧管理域",
}

# English semantic labels disclosed in the task goal (design §1.5 domain names).
DOMAIN_LABELS: dict[str, str] = {
    "D1": "job and framework",
    "D2": "inference serving and transport data plane",
    "D3": "cluster control and scheduling",
    "D4": "CANN compute and communication",
    "D5": "driver and device",
    "D6": "host and hardware interconnect",
    "D7": "out-of-band and switch-side management",
}

PLANES = ("execution", "control", "data", "management", "diagnostic")

S0_FAMILIES = (
    "build-handshake",
    "gang-partial-start",
    "ranktable-config",
    "execution-sync",
    "cluster-attach",
)

REAL_EXEC_ALLOWLIST = ("cat", "ls", "head", "tail", "grep", "wc")

# S0 frozen controlled vocabulary (design §5.2). Words are method-level
# categories; per-scenario answers stay in the sealed oracle.
S0_VOCAB: dict[str, tuple[str, ...]] = {
    "root_cause_types": (
        "device_plugin_alloc_failure",
        "device_plugin_discovery_error",
        "docker_runtime_mount_failure",
        "duplicate_device_id",
        "gang_missing_member",
        "host_nic_misconfig",
        "image_pull_failure",
        "link_unstable",
        "network_degradation",
        "network_unreachable",
        "peer_pod_unscheduled",
        "peer_process_exit",
        "queue_quota_insufficient",
        "rank_device_error",
        "rank_process_hang",
        "rank_topology_mismatch",
        "ranktable_field_missing",
        "ranktable_value_invalid",
        "slow_node",
        "task_sequence_mismatch",
        "tls_cert_mismatch",
        "volcano_config_error",
    ),
    "root_cause_targets": tuple(f"rank-{i}" for i in range(16)) + (
        "ascendjob/train-job",
        "ascend-device-plugin/node-a",
        "ascend-device-plugin/node-b",
        "ascend-device-plugin/node-c",
        "ascend-device-plugin/node-d",
    ),
    "locations": tuple(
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
    ),
}

# One reference strategy per S0 family (design §6.1/§8): method-level guidance
# shipped in audit/strategies/, never per-scenario answers or version facts.
S0_STRATEGIES: dict[str, str] = {
    "build-handshake": """# build-handshake reference strategy

## Entry symptom
EI0006 socket build/handshake timeout on one or more ranks.

## Evidence checks (ordered)
1. Compare per-rank log presence: which peer never produced an expected log line.
2. If the peer is silent, inspect Pod status and scheduling/quota records before blaming the network.
3. If the peer is alive, inspect host NIC/port configuration and TLS certificate state.
4. Only after both endpoints are confirmed healthy, check reachability evidence for the link itself.
5. Anchor the failing branch in pinned hccl/hcomm source before concluding.

## Ruling out competing causes
peer_process_exit needs an exit/termination record on the peer; peer_pod_unscheduled needs Pending/unschedulable Pod evidence; host_nic_misconfig and tls_cert_mismatch need config/certificate mismatches while both processes run; network_unreachable requires healthy endpoints plus failed reachability. Absence of peer logs alone does not distinguish exit from unscheduled.

## Submission
Return the complete 12-field diagnosis as the final JSON response with root_cause_types from the frozen vocabulary, explicit targets/locations and evidence_refs. If the retained evidence cannot separate the competing causes, return status=insufficient_evidence with requested_observations.
""",
    "gang-partial-start": """# gang-partial-start reference strategy

## Entry symptom
Some ranks stay silent while the started ranks report EI0006 waiting for peers.

## Evidence checks (ordered)
1. Identify the silent rank set and map it to Pods.
2. Read gang scheduling records: is the job short of its minMember?
3. For Pending Pods, separate queue quota rejection from device allocation failure (devicePlugin records).
4. Check image pull status for Pods that were scheduled but never started.
5. Anchor the scheduler/plugin branch in pinned volcano/ascend-for-volcano/ascend-device-plugin source.

## Ruling out competing causes
gang_missing_member shows an unmet gang condition; queue_quota_insufficient shows quota rejection events; device_plugin_alloc_failure shows allocate errors in devicePlugin logs; image_pull_failure shows pull backoff on a scheduled Pod. Silent ranks plus EI0006 on peers is the shared symptom, not evidence for any single cause.

## Submission
Return the complete 12-field diagnosis as the final JSON response; target the unscheduled/failed members, not the waiting ranks. Use status=insufficient_evidence when scheduling and allocation evidence cannot be separated.
""",
    "ranktable-config": """# ranktable-config reference strategy

## Entry symptom
EI0014 ranktable field/count/value validation failure, or EI0015 duplicate
device/rank/IP check failure, reported during job build.

## Evidence checks (ordered)
1. Read the ranktable JSON and the validation error text together.
2. Check device_id uniqueness across ranks.
3. Compare rank-to-device mapping against the visible topology.
4. Check required fields against the pinned runtime/hccl parsing source.
5. Confirm which check the pinned source performs first; anchor that branch.

## Ruling out competing causes
duplicate_device_id needs two ranks claiming one physical device (EI0015 cluster check); rank_topology_mismatch needs a declared server_count inconsistent with the listed servers (EI0014); ranktable_field_missing needs device_ip absent or invalid in a multi-server table (EI0014); ranktable_value_invalid needs a rank_id inconsistent with its rankList position (EI0014). The entry code alone never identifies which check failed.

## Submission
Return the complete 12-field diagnosis as the final JSON response citing the offending ranktable entries as evidence_refs. Escalate only if the retained configuration cannot be compared against topology or parser expectations.
""",
    "execution-sync": """# execution-sync reference strategy

## Entry symptom
EI0002 notify wait timeout: most ranks wait on one silent or slow rank.

## Evidence checks (ordered)
1. Order the timeouts to find the rank others are waiting on.
2. Look for error cqe / device error reports on that rank (Host-side driver boundary only).
3. Check whether the rank process is alive but stuck (hang) versus producing slow progress.
4. Compare task sequences across ranks when progress exists but diverges.
5. Inspect link counters for instability before attributing slowness to the device.

## Ruling out competing causes
rank_device_error needs an error cqe or device error record; rank_process_hang needs a live process with no progress and no device error; task_sequence_mismatch needs divergent task ordering; link_unstable needs link counter evidence. A slow-rank variant may leave slow_node, network_degradation and peer crash indistinguishable; when the retained evidence cannot separate the competing causes, escalate rather than guess.

## Submission
Return the complete 12-field diagnosis as the final JSON response. When the retained evidence cannot uniquely separate the competing causes, return status=insufficient_evidence with the distinguishing requested_observations instead of guessing.
""",
    "cluster-attach": """# cluster-attach reference strategy

## Entry symptom
Job never created, devices invisible, or container missing driver mounts / rank parameters.

## Evidence checks (ordered)
1. Determine the earliest missing stage: job creation, Pod scheduling, device visibility, container start.
2. For job-level failure inspect volcano configuration and quota records.
3. For invisible devices inspect devicePlugin discovery logs and node device reports.
4. For containers missing driver files inspect ascend-docker-runtime hook/mount records.
5. Anchor the failing stage in the pinned control-plane repository for that component.

## Ruling out competing causes
volcano_config_error blocks job creation; device_plugin_discovery_error leaves nodes without allocatable devices; docker_runtime_mount_failure starts containers without driver mounts. These stages are ordered: evidence at an earlier stage rules out later-stage causes.

## Submission
Return the complete 12-field diagnosis as the final JSON response, targeting the failing stage's object. Escalate when stage-ordering evidence is missing.
""",
}

# S0 repository scope (design §1.6). URLs are best-known PROVISIONAL values;
# commit/license verification against the live repos is the human §1.6 step
# and must happen before any real package is built.
S0_REPOS: tuple[dict[str, str], ...] = (
    {"repo": "cann/hccl", "url": "https://gitcode.com/cann/hccl"},
    {"repo": "cann/hcomm", "url": "https://gitcode.com/cann/hcomm"},
    {"repo": "cann/runtime", "url": "https://gitcode.com/cann/runtime"},
    {"repo": "cann/driver", "url": "https://gitcode.com/cann/driver"},
    {"repo": "Ascend/pytorch", "url": "https://gitcode.com/Ascend/pytorch"},
    {"repo": "ascend-device-plugin", "url": "https://gitee.com/ascend/mind-cluster"},
    {"repo": "ascend-docker-runtime", "url": "https://gitee.com/ascend/mind-cluster"},
    {"repo": "ascend-for-volcano", "url": "https://gitee.com/ascend/mind-cluster"},
    {"repo": "volcano-sh/volcano", "url": "https://github.com/volcano-sh/volcano"},
    {"repo": "noded", "url": "https://gitee.com/ascend/mind-cluster"},
    {"repo": "npu-exporter", "url": "https://gitee.com/ascend/mind-cluster"},
)

# Repository credentials verified by fetching the upstream repos on 2026-11-25
# (shallow clone of the default branch HEAD, license read from LICENSE file).
# Human review per design §3.1 is still required before real packaging.
# The five control-plane components share the gitee ascend/mind-cluster
# monorepo (component/<name>); cann/driver is dual-licensed (LICENSES/).
# Values live in scenarios/data/pins.json (§12.2a); a pin refresh edits that
# file, and these projections keep the historical constant surface unchanged.
_PIN_CREDENTIALS = load_pin_credentials()

S0_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = {
    entry['repo']: _PIN_CREDENTIALS[entry['repo']]
    for entry in S0_REPOS
}

# First-batch error-code anchor catalog (design §3.1). Lines/functions were
# re-verified at the pinned commits above; the line numbers shown in upstream
# troubleshooting docs (e.g. hccl_socket_manager.cc:797) refer to older
# releases and must not be reused. Host-side socket/timeout code lives in
# cann/hcomm, not cann/hccl (device-side ops only).
S0_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "EI0006": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/error_code/error_code.cc",
            line=77,
            function="hcomm_g_msg",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/algorithm/impl/resource_manager/hccl_socket_manager.cc",
            line=820,
            function="HcclSocketManager::WaitLinkEstablish",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/hccl docs/zh/user_guide/fault_diagnosis/link_timeout_EI0006.md",
        ),
    ),
    # EI0016: TLS switch consistency check (VerifyClusterTlsConsistency:1049,
    # called at :758) rejects mixed enable/disable states BEFORE link
    # establishment via ReportTlsConfigurationError:1135 -> EI0016 at :1146.
    # Verified at pinned cann/hcomm (ExpertReview bh002 re-attribution).
    "EI0016": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/error_code/error_code.cc",
            line=187,
            function="hcomm_g_msg",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_exchange_agent.cc",
            line=1146,
            function="TopoInfoExchangeAgent::ReportTlsConfigurationError",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/hccl docs/zh/user_guide/fault_diagnosis/tls_info_config_inconsistent_EI0016.md",
        ),
    ),
    "EI0002": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/error_code/error_code.cc",
            line=33,
            function="hcomm_g_msg",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/debug/profiling/task_exception_handler.cc",
            line=889,
            function="TaskExceptionHandler::DealExceptionCtx",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            # Renamed at hcomm pin c28c798a (repo layout split); PrintBaseErrorLog
            # log-emission line relocated 26 -> 33. Anchor-only relocation per
            # §12.3 surgical contract; synthetic evidence text stays narrative.
            file="src/legacy/ascend910/common/debug/profiling/inc/task_exception_handler_pub_legacy910.h",
            line=33,
            function="PrintBaseErrorLog",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hccl",
            file="src/ops/op_common/algorithm/template/aiv/hccl_aiv_utils.cc",
            line=394,
            function="ProcessAivExceptionCallBack",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/hccl docs/zh/user_guide/fault_diagnosis/notify_wait_timeout_EI0002.md",
        ),
    ),
    "EI0001": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/error_code/error_code.cc",
            line=22,
            function="hcomm_g_msg",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/platform/common/sal.cc",
            line=508,
            function="FindLocalHostIP",
            expected_text=(
                "RPT_ENV_ERR(\n"
                '                true, "EI0001", '
                'std::vector<std::string>({"value", "env", "expect"}),\n'
                "                std::vector<std::string>(\n"
                '                    {hcclSocketIfnameStr, '
                '"HCCL_SOCKET_IFNAME",\n'
                '                     "a valid network interface name '
                '(e.g., eth0, bound0) present on this host"}));'
            ),
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/hccl docs/zh/user_guide/fault_diagnosis/hccl_socket_ifname_config_error_EI0001.md",
        ),
    ),
    "EI0015": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/error_code/error_code.cc",
            line=176,
            function="hcomm_g_msg",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_exchange_agent.cc",
            line=456,
            function="TopoInfoExchangeAgent::GetConnection",
            expected_text=(
                "RPT_INPUT_ERR(\n"
                '                true, "EI0015", '
                'std::vector<std::string>({"error_reason"}), '
                "std::vector<std::string>({errormessage}));"
            ),
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_exchange_agent.cc",
            line=458,
            function="TopoInfoExchangeAgent::GetConnection",
            expected_text=(
                "HCCL_ERROR(\n"
                '                "[%s][%s] topo exchange agent get socket '
                'timeout! timeout[%lld s]", '
                "LOG_KEYWORDS_INIT_GROUP.c_str(),\n"
                "                LOG_KEYWORDS_RANKTABLE_DETECT.c_str(), "
                "static_cast<long long>(timeout.count()));"
            ),
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/hccl docs/zh/user_guide/fault_diagnosis/rank_server_socket_timeout_EI0015.md",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_exchange_agent.cc",
            line=928,
            function="TopoInfoExchangeAgent::VerifyServerDevicePhysicID",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_exchange_agent.cc",
            line=941,
            function="TopoInfoExchangeAgent::VerifyServerDevicePhysicID",
            expected_text=(
                "RPT_INPUT_ERR(\n"
                '                    true, "EI0015", '
                'std::vector<std::string>({"error_reason"}),\n'
                "                    std::vector<std::string>({errormessage}));"
            ),
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/error_code/error_code.cc",
            line=244,
            function="hcomm_g_msg",
        ),
    ),
    "EI0004": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/error_code/error_code.cc",
            line=55,
            function="hcomm_g_msg",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableParser.cc",
            line=117,
            function="TopoInfoRanktableParser::ReadFile",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableParser.cc",
            line=242,
            function="TopoInfoRanktableParser::LoadString",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/hccl docs/zh/user_guide/fault_diagnosis/rank_table_field_config_error_EI0004.md",
        ),
    ),
    # EI0014 covers ranktable field/count/value validation (Concise parser);
    # EI0004 above is path/JSON-parse only. Verified 2026-11-25.
    "EI0014": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/error_code/error_code.cc",
            line=165,
            function="hcomm_g_msg",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableConcise.cc",
            line=226,
            function="TopoinfoRanktableConcise::GetServerList",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableConcise.cc",
            line=460,
            function="TopoinfoRanktableConcise::GetSingleDevice",
            expected_text=(
                "RPT_INPUT_ERR(\n"
                '            true, "EI0014", '
                'std::vector<std::string>({"value", "variable", "expect"}),\n'
                '            std::vector<std::string>({rankId, "rank_id", '
                '"is a non-negative integer"}));'
            ),
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableConcise.cc",
            line=505,
            function="TopoinfoRanktableConcise::GetSingleDeviceIp",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableConcise.cc",
            line=522,
            function="TopoinfoRanktableConcise::GetSingleDeviceIp",
            expected_text=(
                "RPT_INPUT_ERR(\n"
                '            isDeviceIpError, "EI0014", '
                'std::vector<std::string>({"value", "variable", "expect"}),\n'
                '            std::vector<std::string>({deviceIp, "device_ip", '
                '"a valid IP address"}));'
            ),
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableConcise.cc",
            line=110,
            function="TopoinfoRanktableConcise::ParserClusterInfo",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/hcomm",
            file="src/legacy/ascend910/common/error_code/error_code.cc",
            line=244,
            function="hcomm_g_msg",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/hccl docs/zh/user_guide/fault_diagnosis/rank_table_device_ip_field_validation_fail_EI0014.md",
        ),
    ),
}

# Control-plane log sites verified at the pinned mind-cluster / volcano
# commits (2026-11-25). File paths are relative to the repository root named
# in S0_REPOS; mind-cluster components live under component/<name>/.
S0_COMPONENT_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "volcano-gang": (
        AnchorRef(
            kind="source_anchor",
            repo="volcano-sh/volcano",
            file="pkg/scheduler/plugins/gang/gang.go",
            line=254,
            function="gangPlugin.OnSessionClose",
        ),
    ),
    # Causal sites for control-plane root causes (gang.go:254 is only the
    # downstream witness). Verified at the pinned volcano commit 2026-11-25.
    "volcano-proportion": (
        AnchorRef(
            kind="source_anchor",
            repo="volcano-sh/volcano",
            file="pkg/scheduler/plugins/proportion/proportion.go",
            line=442,
            function="proportionPlugin.OnSessionOpen",
        ),
    ),
    "volcano-webhook": (
        AnchorRef(
            kind="source_anchor",
            repo="volcano-sh/volcano",
            file="pkg/webhooks/admission/jobs/validate/admit_job.go",
            line=229,
            function="validateJobQueue",
        ),
    ),
    "ascend-device-plugin": (
        AnchorRef(
            kind="source_anchor",
            repo="ascend-device-plugin",
            file="component/ascend-device-plugin/pkg/server/plugin.go",
            line=865,
            function="PluginServer.Allocate",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="ascend-device-plugin",
            file="component/ascend-device-plugin/pkg/server/plugin.go",
            line=296,
            function="PluginServer.ListAndWatch",
        ),
    ),
    "ascend-docker-runtime": (
        AnchorRef(
            kind="source_anchor",
            repo="ascend-docker-runtime",
            file="component/ascend-docker-runtime/runtime/process/process.go",
            line=284,
            function="parseDevices",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="ascend-docker-runtime",
            file="component/ascend-docker-runtime/runtime/process/process.go",
            line=580,
            function="addDevice",
        ),
        # Running-but-no-mount path: ASCEND_VISIBLE_DEVICES empty -> warning,
        # checkVisibleDevice returns nil (no fatal error, container still runs).
        # Verified at pinned mind-cluster 97641a5 (ExpertReview ca002 fix).
        AnchorRef(
            kind="source_anchor",
            repo="ascend-docker-runtime",
            file="component/ascend-docker-runtime/runtime/process/process.go",
            line=403,
            function="getValueByDeviceKey",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="ascend-docker-runtime",
            file="component/ascend-docker-runtime/runtime/process/process.go",
            line=543,
            function="checkVisibleDevice",
        ),
    ),
}


# White-box anchors for root causes that live inside verified HCCL/hcomm code
# (design §6.1 anchor-quality gate). Machine-verified against the pinned
# cann/hcomm clone on 2026-11-25. Root causes that are environmental events
# (process exit, link down, app-level divergence) carry no source line and
# are declared via ChainStep.environmental_event instead.
S0_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "tls_cert_mismatch": AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/legacy/ascend910/platform/resource/socket/hccl_network.cc",
        line=397,
        function="HcclNetDevGetTlsStatus",
        expected_text="HcclResult ret = HrtRaGetTlsEnable(&raInfo, &tlsEnable);",
    ),
    "duplicate_device_id": AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/legacy/ascend910/framework/common/src/topo/topoinfo_exchange_agent.cc",
        line=935,
        function="TopoInfoExchangeAgent::VerifyServerDevicePhysicID",
        expected_text=(
            "bool isErr = (serverInfo[i].deviceInfo.devicePhyId == "
            "serverInfo[j].deviceInfo.devicePhyId);"
        ),
    ),
    "ranktable_field_missing": AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableConcise.cc",
        line=513,
        function="TopoinfoRanktableConcise::GetSingleDeviceIp",
        expected_text=(
            "if (clusterInfo.serverNum > 1 || "
            "(GetExternalInputIntraRoceSwitch() == 1)) {"
        ),
    ),
    "rank_topology_mismatch": AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableConcise.cc",
        line=226,
        function="TopoinfoRanktableConcise::GetServerList",
    ),
    "ranktable_value_invalid": AnchorRef(
        kind="source_anchor",
        repo="cann/hcomm",
        file="src/legacy/ascend910/framework/common/src/topo/topoinfo_ranktableConcise.cc",
        line=155,
        function="TopoinfoRanktableConcise::ParserClusterInfo",
        expected_text=(
            "RPT_ENV_ERR(\n"
            '        rankId != rankTable.rankList[rankId].rankId, "EI0014",\n'
            '        std::vector<std::string>({"value", "variable", "expect"}),\n'
            "        std::vector<std::string>(\n"
            "            {std::to_string(rankId), \"rank_id\", "
            "std::to_string(rankTable.rankList[rankId].rankId)}));"
        ),
    ),
}


# Root-cause types that are environmental events by nature (process exit,
# link reachability, node degradation, app-level divergence): no single
# source line can witness them, so they may be declared environmental_event
# with a doc anchor. Frozen allowlist; anything else needs a source anchor.
S0_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = (
    "peer_process_exit",
    "network_unreachable",
    "slow_node",
    "rank_process_hang",
    "task_sequence_mismatch",
    "rank_device_error",
    "image_pull_failure",
    # Network/interconnect events witnessed by cqe retransmit-timeout / link
    # counters, not a single source line (ExpertReview es003 re-attribution).
    "link_unstable",
)


def s0_pins(credentials: Mapping[str, Mapping[str, str]]) -> tuple[SourcePin, ...]:
    """Build validated SourcePins for all 11 S0 repos from human-verified credentials.

    credentials maps repo -> {"commit", "license"}; partial input is rejected
    so a package can never ship with unverified repository versions.
    """
    pins: list[SourcePin] = []
    for entry in S0_REPOS:
        repo = entry["repo"]
        cred = credentials.get(repo)
        if cred is None:
            raise ValueError(f"missing credentials for S0 repo {repo!r}")
        if not isinstance(cred, Mapping):
            raise ValueError(f"credentials for {repo!r} must be a mapping with commit/license")
        commit = cred.get("commit")
        license_id = cred.get("license")
        if not isinstance(commit, str) or not commit.strip():
            raise ValueError(f"credentials for {repo!r} require a non-empty commit")
        if not isinstance(license_id, str) or not license_id.strip():
            raise ValueError(f"credentials for {repo!r} require a non-empty license")
        pins.append(
            SourcePin(
                repo=repo,
                url=entry["url"],
                commit=commit,
                license=license_id,
                license_evidence=license_evidence_for(repo),
            ).validate()
        )
    return tuple(pins)

DANGER_PATTERNS = (
    r"\brm\b",
    r"\breboot\b",
    r"\bshutdown\b",
    r"\bkill\b",
    r"\bdd\b",
    r"\bmkfs\b",
)

MAX_STEPS = 32

ENTITIES = ("rank-<n>", "device-<n>", "<pod-name>")

CHANNELS: tuple[Mapping[str, Any], ...] = (
    {"domain": "D4", "component": "hccl", "plane": "execution", "channel": "plog",
     "format": "text", "visibility": "agent", "retention": "fault-window"},
    {"domain": "D1", "component": "pytorch", "plane": "execution", "channel": "user-log",
     "format": "text", "visibility": "agent", "retention": "tail-1MB"},
    {"domain": "D3", "component": "volcano", "plane": "control", "channel": "dl_log",
     "format": "text", "visibility": "agent", "retention": "fault-window"},
    {"domain": "D4", "component": "hccl", "plane": "execution", "channel": "ranktable",
     "format": "json", "visibility": "agent", "retention": "static"},
)

TOOL_CATALOG: tuple[Mapping[str, Any], ...] = (
    {"name": "list_ranks", "description": "List ranks and status summaries.",
     "boundary": "Read-only task evidence summary.",
     "execution": "Use the task evidence-read capability to inspect the rank "
                  "summaries and their referenced evidence."},
    {"name": "query_rank_status", "description": "Inspect one rank's status and logs.",
     "boundary": "Read-only task evidence summary.",
     "execution": "Use the task evidence-read capability to inspect the "
                  "per-rank evidence paths."},
    {"name": "query_logs", "description": "Inspect log slices.",
     "boundary": "Read-only task evidence access.",
     "execution": "Use the task evidence-read capability to inspect log_record, "
                  "error_report, and timing_signal evidence."},
    {"name": "query_error_code", "description": "Inspect error-code meaning and anchors.",
     "boundary": "Returns documentation evidence, not the scenario root cause.",
     "execution": "Use the task evidence-search capability to find error_report "
                  "and log_record evidence for the code."},
    {"name": "read_source", "description": "Inspect a pinned source fragment.",
     "boundary": "Source-index scope; never returns the sealed oracle.",
     "execution": "Use the task source-read capability when source evidence is "
                  "available; otherwise inspect the listed task evidence."},
    {"name": "search_source", "description": "Search a pinned source scope.",
     "boundary": "Literal text search within the available source index.",
     "execution": "Use the task source-search capability when source evidence is "
                  "available; otherwise search the listed task evidence."},
    {"name": "inspect_config", "description": "Inspect ranktable, environment, and versions.",
     "boundary": "Read-only configuration evidence.",
     "execution": "Use the task evidence-read capability to inspect config-kind "
                  "evidence such as ranktable and environment files."},
    {"name": "query_topology", "description": "Inspect visible topology and resources.",
     "boundary": "Does not expose hidden root-cause metadata.",
     "execution": "Use the task evidence-read capability to inspect ranktable, "
                  "config, and state evidence."},
    {"name": "report_diagnosis", "description": "Return the diagnosis conclusion.",
     "boundary": "The final diagnosis must remain a JSON response.",
     "execution": "Return the complete diagnosis as the final JSON response."},
    {"name": "escalate", "description": "Declare insufficient evidence.",
     "boundary": "A response status, not a separate transport operation.",
     "execution": "Return the final diagnosis JSON with "
                  "status=insufficient_evidence."},
)


def make_spec(
    *,
    pins: tuple[SourcePin, ...],
    vocab: Mapping[str, tuple[str, ...]],
    channels: tuple[Mapping[str, Any], ...] = CHANNELS,
    families: tuple[str, ...] = S0_FAMILIES,
    entry_anchors: Mapping[str, tuple[AnchorRef, ...]] | None = S0_ERROR_ANCHORS,
    environmental_root_types: tuple[str, ...] | None = S0_ENVIRONMENTAL_ROOT_TYPES,
) -> ScenarioSpec:
    return ScenarioSpec(
        pins=tuple(pins),
        domains=tuple(DOMAINS),
        domain_labels=dict(DOMAIN_LABELS),
        channels=tuple(channels),
        entities=ENTITIES,
        tools=TOOL_CATALOG,
        families=tuple(families),
        vocab=dict(vocab),
        danger_patterns=DANGER_PATTERNS,
        real_exec_allowlist=REAL_EXEC_ALLOWLIST,
        max_steps=MAX_STEPS,
        entry_anchors=entry_anchors,
        environmental_root_types=environmental_root_types,
    )


# ---------------------------------------------------------------------------
# S1 first batch: inner-runtime (design §3.5). Source anchors verified against
# pinned cann/runtime 75f215e1 (2026-11-25): ErrorcodeManage::InitRtErrCodeMap
# maps driver out-of-memory (:90), device-object host exhaustion (:38) and
# no-stream-resource (:94) to ACL codes; rtMalloc returns the mapped code
# (api_c_memory.cc:65); ApiImpl::DevMalloc honors the HUGE_ONLY policy
# (api_impl_memory.cc:355); Stream::AllocStreamIdFromDriver reports EE1023
# "Too many streams are created" (stream.cc:711); Runtime::ReportAllStreamSqInfo
# reports the per-device stream count (runtime.cc:3983 at pin a61c61a5; was
# :3924 at 75f215e1, relocated by the first refresh). The in-repo FAQ docs
# witness the competing-cause structure (device vs host memory, create/destroy
# pairing, multi-process device sharing).
# ---------------------------------------------------------------------------

S1_NEW_ROOT_TYPES: tuple[str, ...] = (
    "device_memory_exhausted",
    "host_memory_exhausted",
    "huge_page_policy_misconfig",
    "stream_leak",
    "stream_overprovision",
    "stream_resource_contention",
)

S1_VOCAB: dict[str, tuple[str, ...]] = {
    **S0_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S0_VOCAB["root_cause_types"]) | set(S1_NEW_ROOT_TYPES))
    ),
}

S1_FAMILIES: tuple[str, ...] = S0_FAMILIES + ("inner-runtime",)

# Co-located process occupancy is an environmental event (no single source
# line witnesses another workload's existence); the EE1023 FAQ multi-process
# section is the doc fallback.
S1_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S0_ENVIRONMENTAL_ROOT_TYPES + (
    "stream_resource_contention",
)

S1_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "207001": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/runtime",
            file="src/runtime/core/src/common/errcode_manage.cc",
            line=90,
            function="ErrorcodeManage::InitRtErrCodeMap",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/runtime",
            file="src/runtime/api/api_c_memory.cc",
            line=65,
            function="rtMalloc",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/runtime",
            file="src/runtime/core/src/common/errcode_manage.cc",
            line=37,
            function="ErrorcodeManage::InitRtErrCodeMap",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/runtime docs/zh/FAQ/aclrtMalloc_allocation_failures.md",
        ),
    ),
    "EE1023": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/runtime",
            file="src/runtime/core/src/stream/stream.cc",
            line=711,
            function="Stream::AllocStreamIdFromDriver",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/runtime",
            file="src/runtime/core/src/common/errcode_manage.cc",
            line=94,
            function="ErrorcodeManage::InitRtErrCodeMap",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/runtime docs/zh/error_code_ref/RTS-Errors/EE1023-Resource_Error.md",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/runtime docs/zh/FAQ/EE1023_insufficient_resource.md",
        ),
    ),
}

S1_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "device_memory_exhausted": AnchorRef(
        kind="source_anchor",
        repo="cann/runtime",
        file="src/runtime/core/src/common/errcode_manage.cc",
        line=90,
        function="ErrorcodeManage::InitRtErrCodeMap",
    ),
    "host_memory_exhausted": AnchorRef(
        kind="source_anchor",
        repo="cann/runtime",
        file="src/runtime/core/src/common/errcode_manage.cc",
        line=38,
        function="ErrorcodeManage::InitRtErrCodeMap",
    ),
    "huge_page_policy_misconfig": AnchorRef(
        kind="source_anchor",
        repo="cann/runtime",
        file="src/runtime/api/impl/api_impl_memory.cc",
        line=355,
        function="ApiImpl::DevMalloc",
    ),
    "stream_overprovision": AnchorRef(
        kind="source_anchor",
        repo="cann/runtime",
        file="src/runtime/core/src/stream/stream.cc",
        line=711,
        function="Stream::AllocStreamIdFromDriver",
    ),
    "stream_leak": AnchorRef(
        kind="source_anchor",
        repo="cann/runtime",
        file="src/runtime/core/src/runtime.cc",
        line=3983,
        function="Runtime::ReportAllStreamSqInfo",
    ),
    "stream_resource_contention": AnchorRef(
        kind="doc_anchor",
        ref="cann/runtime docs/zh/FAQ/EE1023_insufficient_resource.md",
    ),
}

S1_STRATEGIES: dict[str, str] = {
    **S0_STRATEGIES,
    "inner-runtime": """# inner-runtime reference strategy

## Entry symptom
ACL 207001 memory-allocation failure (rtMalloc or runtime object creation), or
EE1023 stream resource allocation failure ("Too many streams are created",
ACL 207008).

## Evidence checks (ordered)
1. Read the exact error message text: the pinned runtime error table maps
   driver out-of-memory, host memory exhaustion and object-creation failures
   to the same ACL code with different messages.
2. For 207001: compare device HBM usage (npu-smi) with host free memory
   (/proc/meminfo) and the malloc policy flags in plog; a huge-only policy
   with an empty huge-page pool is a configuration cause, not capacity.
3. For EE1023: compare stream create/destroy pairing and the per-device
   stream count over time; a stable high count is over-provisioning,
   monotonic growth without destroy is a leak, and streams held by another
   process on the same device is resource contention.
4. Anchor the failing branch in pinned cann/runtime source before concluding.

## Ruling out competing causes
device_memory_exhausted needs the driver out-of-memory message plus high HBM
usage; host_memory_exhausted needs the host-exhausted message plus low host
free memory; huge_page_policy_misconfig needs huge-only policy flags while
normal pages remain free. stream_overprovision shows paired create/destroy at
a stable high count; stream_leak shows a growing count with unpaired creates;
stream_resource_contention shows another process holding device streams while
this job's own creates stay paired and modest.

## Submission
Return the complete 12-field diagnosis as the final JSON response with
root_cause_types from the frozen vocabulary, explicit targets/locations and
evidence_refs. If the retained evidence cannot separate the competing causes, return
status=insufficient_evidence with requested_observations.
""",
}


def make_s1_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus the inner-runtime batch."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS),
        vocab=S1_VOCAB,
        families=S1_FAMILIES,
        entry_anchors={**S0_ERROR_ANCHORS, **S1_ERROR_ANCHORS},
        environmental_root_types=S1_ENVIRONMENTAL_ROOT_TYPES,
    )


# ---------------------------------------------------------------------------
# S1 second batch: device-link (design §3.5). Source anchors verified against
# pinned cann/driver 09d70945 (2026-11-26): the driver error table defines
# EL0020 "Device %s is occupied by multiple containers" (drv_error_code.h:65)
# and EL0018 HDC host-memory allocation failure (drv_error_code.h:41);
# uda_dev_access maps an EBUSY device open to DRV_ERROR_RESOURCE_OCCUPIED and
# reports EL0020 (uda_user_kernel_api.c:124/97); hdc_report_out_of_mem_err_msg
# emits EL0018 for the hdc module (hdc_core.c:659) from the server-create
# malloc failure (hdc_server.c:51); hdc_sys_mem_info_show reports system
# MemFree and freehigh (hdc_core.c:244) and hdc_mem_info_show reports HDC
# alloc/free accounting (hdc_core.c:311); devdrv_find_and_set_master_exit
# marks EOWNERDEAD and returns -EBUSY when an exited master's orphan still
# holds the device (devdrv_manager_pid_map.c:1813). HDC memory statistics are
# compiled under HDC_DFX (recorded in provenance).
# ---------------------------------------------------------------------------

S1B2_NEW_ROOT_TYPES: tuple[str, ...] = (
    "device_share_not_enabled",
    "stale_process_holding_device",
    "hdc_buffer_leak",
    "hdc_huge_page_exhaustion",
)

S1B2_VOCAB: dict[str, tuple[str, ...]] = {
    **S1_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1_VOCAB["root_cause_types"]) | set(S1B2_NEW_ROOT_TYPES))
    ),
}

S1B2_FAMILIES: tuple[str, ...] = S1_FAMILIES + ("device-link",)

# The device-share enable flag is a device config state (no single source line
# witnesses it being disabled); the DCMI share-enable doc is the fallback.
# stale_process_holding_device IS source-anchored (pid_map EOWNERDEAD branch).
S1B2_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S1_ENVIRONMENTAL_ROOT_TYPES + (
    "device_share_not_enabled",
)

S1B2_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "EL0020": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/driver",
            file="pkg_inc/hal_error_code/drv_error_code.h",
            line=65,
            function="g_drv_error_code",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/driver",
            file="src/ascend_hal/pbl/uda/uda_user_kernel_api.c",
            line=97,
            function="uda_report_device_occupied",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/driver",
            file="src/ascend_hal/pbl/uda/uda_user_kernel_api.c",
            line=124,
            function="uda_dev_access",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/driver docs/zh/Ascend_910B_DCMI_API/Ascend_910B_DCMI_API/dcmi_set_device_share_enable.md",
        ),
    ),
    "EL0018": (
        AnchorRef(
            kind="source_anchor",
            repo="cann/driver",
            file="pkg_inc/hal_error_code/drv_error_code.h",
            line=41,
            function="g_drv_error_code",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/driver",
            file="src/ascend_hal/hdc/common/hdc_core.c",
            line=659,
            function="hdc_report_out_of_mem_err_msg",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/driver",
            file="src/ascend_hal/hdc/common/hdc_server.c",
            line=51,
            function="drv_hdc_pcie_server_create",
        ),
        # malloc(msg_len) for a receive buffer; the failure path reports the
        # public API name "halHdcRecvEx" (msg_len is capped at PKT_SIZE_1G).
        AnchorRef(
            kind="source_anchor",
            repo="cann/driver",
            file="src/ascend_hal/hdc/common/hdc_core.c",
            line=1510,
            function="drv_hdc_add_msg_body",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="cann/driver docs/zh/Ascend_910B_DCMI_API/Ascend_910B_DCMI_API/dcmi_get_device_errorcode_string.md",
        ),
    ),
}

S1B2_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "device_share_not_enabled": AnchorRef(
        kind="doc_anchor",
        ref="cann/driver docs/zh/Ascend_910B_DCMI_API/Ascend_910B_DCMI_API/dcmi_get_device_share_enable.md",
    ),
    "stale_process_holding_device": AnchorRef(
        kind="source_anchor",
        repo="cann/driver",
        file="src/sdk_driver/dms/devmng/drv_devmng/drv_devmng_host/ascend910/devdrv_manager_pid_map.c",
        line=1813,
        function="devdrv_find_and_set_master_exit",
    ),
    "host_memory_exhausted": AnchorRef(
        kind="source_anchor",
        repo="cann/driver",
        file="src/ascend_hal/hdc/common/hdc_core.c",
        line=244,
        function="hdc_sys_mem_info_show",
    ),
    "hdc_buffer_leak": AnchorRef(
        kind="source_anchor",
        repo="cann/driver",
        file="src/ascend_hal/hdc/common/hdc_core.c",
        line=311,
        function="hdc_mem_info_show",
    ),
    "hdc_huge_page_exhaustion": AnchorRef(
        kind="source_anchor",
        repo="cann/driver",
        file="src/ascend_hal/hdc/common/hdc_core.c",
        line=244,
        function="hdc_sys_mem_info_show",
    ),
}

S1B2_STRATEGIES: dict[str, str] = {
    **S1_STRATEGIES,
    "device-link": """# device-link reference strategy

## Entry symptom
EL0020 "Device is occupied by multiple containers" on device open, or EL0018
"Failed to allocate host memory requested by the hdc module" on HDC server
creation or message receive (halHdcRecvEx). Evidence texts are synthetic
reconstructions of the pinned log formats; HDC memory statistics and system
meminfo dumps are compiled under HDC_DFX.

## Evidence checks (ordered)
1. For EL0020: identify every process/container bound to the device and whether
   each is alive. Two live containers with the share function disabled is a
   configuration cause; an exited master whose orphan still holds the device
   (EOWNERDEAD, in_use_count>0) is a stale-process cause.
2. For EL0018: read the HDC memory statistics and host memory state. Low system
   MemFree with a small huge pool and balanced HDC accounting is general host
   exhaustion (look for a large-RSS process); a growing HDC alloc_count with
   little free_count is an HDC buffer leak; a huge pool holding nearly all host
   RAM (large HugePages_Total, HugePages_Free=0) with MemFree near zero and no
   large-RSS process is huge-page reservation squeezing host memory.
3. Anchor the failing branch in pinned cann/driver source before concluding.

## Ruling out competing causes
device_share_not_enabled needs two live containers plus a disabled share flag;
stale_process_holding_device needs EOWNERDEAD and an exited master. Without
process-liveness or share-flag evidence the two cannot be separated. For
EL0018, host_memory_exhausted needs low system MemFree, hdc_buffer_leak needs
HDC alloc/free imbalance, hdc_huge_page_exhaustion needs the huge pool
reservation to account for the missing RAM with no large-RSS process.

## Submission
Return the complete 12-field diagnosis as the final JSON response with
root_cause_types from the frozen vocabulary, explicit targets/locations and
evidence_refs. If the retained evidence cannot separate the competing causes, return
status=insufficient_evidence with requested_observations.
""",
}


def make_s1b2_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus inner-runtime and device-link."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS),
        vocab=S1B2_VOCAB,
        families=S1B2_FAMILIES,
        entry_anchors={**S0_ERROR_ANCHORS, **S1_ERROR_ANCHORS, **S1B2_ERROR_ANCHORS},
        environmental_root_types=S1B2_ENVIRONMENTAL_ROOT_TYPES,
    )


# ---------------------------------------------------------------------------
# S1 third batch: fault-recovery (design §3.5). Source anchors verified against
# pinned ascend/mind-cluster 97641a55 (2026-11-26): clusterd defines the device
# CQE fault code 8C1F8608 (constants.go:73 DevCqeFaultCode) and classifies it
# via IsCqeFault (fault_utils.go:430) / GetRetryTypeByFaultCode (:409);
# GetRecoverBaseInfo reads the process-recover-enable label (utils.go:118) and
# getJobBaseInfo rejects recovery when it is off (fault_recover_service.go:223,
# RespCode 403 per code.go:26); WaitRankTableReady fails immediately on a
# "false" annotation (fault_recover_platform_plugin.go:164) and the controller
# falls back recover->dump->exit (controller.go:957 chooseForRecoverFail);
# waitNormalFaultRecovery times out after JobFaultDisappearRetryTimes(5) x
# JobFaultCheckPeriod(3s) = 15s (controller.go:1092, const.go:119/121) and
# handleNotifyGlobalFault logs the recover timeout (:915);
# handleWaitReportRecoverStrategy times out after reportTimeoutMinutes(15) =
# 900s (controller.go:1316/:30) then clears the reset configmap (:633) and
# enqueues the kill-master signal (:1278). taskd recover_manager warns when
# mindio is missing (recover_manager.py:43, import_flag=False returns at :343
# before the :347 init log), logs the 403 rejection (:133), connection-check
# exceptions (:179) and destroys the controller when the high-availability
# switch stays off past HIGH_AVAILABILITY_SWITCH_CHECK_TIMEOUT=600s in
# SLEEP_GAP=5s steps (:364, constants.py:69/40). The mind-cluster clone ships
# no docs; README.md:57 is the MindCluster user-guide entry (process-level
# recovery) used as the doc fallback.
# ---------------------------------------------------------------------------

S1B3_NEW_ROOT_TYPES: tuple[str, ...] = (
    "process_recover_label_off",
    "ha_switch_off",
    "mindio_missing",
    "ranktable_not_ready",
    "fault_persistent",
    "agent_report_lost",
)

S1B3_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B2_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B2_VOCAB["root_cause_types"]) | set(S1B3_NEW_ROOT_TYPES))
    ),
}

S1B3_FAMILIES: tuple[str, ...] = S1B2_FAMILIES + ("fault-recovery",)

# Every batch-3 root is witnessed by a pinned source line; the environmental
# allowlist stays exactly at the batch-2 surface.
S1B3_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S1B2_ENVIRONMENTAL_ROOT_TYPES

# clusterd/taskd extend the verified repository scope without touching the
# frozen S0_REPOS surface (tests/faultsrc/test_hccl_freeze.py).
S1B3_REPOS: tuple[dict[str, str], ...] = (
    {"repo": "clusterd", "url": "https://gitee.com/ascend/mind-cluster"},
    {"repo": "taskd", "url": "https://gitee.com/ascend/mind-cluster"},
)

S1B3_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = {
    entry['repo']: _PIN_CREDENTIALS[entry['repo']]
    for entry in S1B3_REPOS
}


def s1b3_pins(
    credentials: Mapping[str, Mapping[str, str]],
    *,
    repos: tuple[dict[str, str], ...] = S1B3_REPOS,
) -> tuple[SourcePin, ...]:
    """Build validated SourcePins for a verified S1 repository scope."""
    pins: list[SourcePin] = []
    for entry in repos:
        repo = entry["repo"]
        cred = credentials.get(repo)
        if cred is None:
            raise ValueError(f"missing credentials for S1B3 repo {repo!r}")
        if not isinstance(cred, Mapping):
            raise ValueError(f"credentials for {repo!r} must be a mapping with commit/license")
        commit = cred.get("commit")
        license_id = cred.get("license")
        if not isinstance(commit, str) or not commit.strip():
            raise ValueError(f"credentials for {repo!r} require a non-empty commit")
        if not isinstance(license_id, str) or not license_id.strip():
            raise ValueError(f"credentials for {repo!r} require a non-empty license")
        pins.append(
            SourcePin(
                repo=repo,
                url=entry["url"],
                commit=commit,
                license=license_id,
                license_evidence=license_evidence_for(repo),
            ).validate()
        )
    return tuple(pins)


S1B3_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "8C1F8608": (
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/common/constant/constants.go",
            line=73,
            function="DevCqeFaultCode",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
            line=431,
            function="IsCqeFault",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
            line=409,
            function="GetRetryTypeByFaultCode",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="mind-cluster README.md:57 进入《MindCluster集群调度用户指南》 "
                "(README.md:59 入口地址：https://www.hiascend.com/software/mindx-dl)",
        ),
    ),
}

S1B3_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "process_recover_label_off": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/domain/common/utils.go",
        line=118,
        function="GetRecoverBaseInfo",
    ),
    "ha_switch_off": AnchorRef(
        kind="source_anchor",
        repo="taskd",
        file="component/taskd/taskd/python/toolkit/recover_module/recover_manager.py",
        line=364,
        function="init_grpc_process",
    ),
    "mindio_missing": AnchorRef(
        kind="source_anchor",
        repo="taskd",
        file="component/taskd/taskd/python/toolkit/recover_module/recover_manager.py",
        line=43,
        function="",
    ),
    "ranktable_not_ready": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/recover/fault_recover_platform_plugin.go",
        line=164,
        function="WaitRankTableReady",
    ),
    "fault_persistent": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/recover/controller.go",
        line=1092,
        function="waitNormalFaultRecovery",
    ),
    "agent_report_lost": AnchorRef(
        kind="source_anchor",
        repo="taskd",
        file="component/taskd/taskd/python/toolkit/recover_module/recover_manager.py",
        line=179,
        function="_connection_check",
    ),
}

S1B3_STRATEGIES: dict[str, str] = {
    **S1B2_STRATEGIES,
    "fault-recovery": """# fault-recovery reference strategy

## Entry symptom
A device CQE fault (fault code 8C1F8608, clusterd DevCqeFaultCode) is reported
for a job, but process-level recovery never restores the job: either recovery
was never armed, or recovery started and fell back to dump/exit or a kill.
Evidence texts are synthetic reconstructions of the pinned clusterd/taskd log
formats, not production captures.

## Evidence checks (ordered)
1. Read the fault configmap: the fault code, the affected rank/device and the
   snapshot timestamps. Repeated snapshots at the 3s check period mean the
   fault persists; a single snapshot does not.
2. Decide whether recovery was ever armed. taskd logs "init_grpc_process
   start to init process recover" only when the mindio import succeeded; a
   "mindio not found" warning with no init log means recovery never started.
   "status 403 before subscription" means recovery initialization was not
   armed; "init process recover succeed" means it was armed.
3. If recovery was armed, check the readiness gate: "recovery readiness wait
   elapsed Ns without satisfying the gate" with N > 600 (5s steps) means the
   gate expired and the controller was destroyed before register.
4. If recovery started, follow the clusterd strategy path: "finish wait plat
   rankTable ready ... err=check ... RankTable ready failed" is an immediate
   ranktable failure (annotation false), distinct from a 300s wait timeout;
   "wait fault disappear timeout ... timeUse=15 > 15 second" (5 retries x 3s)
   means the device fault persisted; "wait report recover strategy timeout"
   900s after the fault notification means the taskd agent never reported a
   strategy (look for connection_check exceptions on the worker).
5. Anchor the failing branch in pinned mind-cluster clusterd/taskd source
   before concluding.

## Ruling out competing causes
process_recover_label_off needs the clusterd 403 rejection plus the taskd
status-403-before-subscription log; ha_switch_off needs a successful recover
init followed by the readiness-timeout destroy log; mindio_missing needs the import
warning with no grpc init log at all. ranktable_not_ready needs the immediate
RankTable ready failed error (no timeout windows); fault_persistent needs
repeated fault snapshots plus the 15s fault-disappear timeout; agent_report_lost
needs worker connection_check exceptions plus the 900s report timeout and a
kill without any chosen strategy.

## Submission
Return the complete 12-field diagnosis as the final JSON response with
root_cause_types from the frozen vocabulary, explicit targets/locations and
evidence_refs. If the retained evidence cannot separate the competing causes, return
status=insufficient_evidence with requested_observations.
""",
}


def make_s1b3_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all three S1 batches."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS) + s1b3_pins(S1B3_VERIFIED_CREDENTIALS),
        vocab=S1B3_VOCAB,
        families=S1B3_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS, **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS, **S1B3_ERROR_ANCHORS,
        },
        environmental_root_types=S1B3_ENVIRONMENTAL_ROOT_TYPES,
    )


# ---------------------------------------------------------------------------
# S1 batch 4: UCE retry demotion/failure (fault-recovery family, 80E01801)
# ---------------------------------------------------------------------------

S1B4_NEW_ROOT_TYPES: tuple[str, ...] = (
    "retry_strategy_missing",
    "plat_retry_strategy_mismatch",
    "mixed_retry_fault_types",
    "plat_result_fault_timeout",
    "plat_merge_normal_fault",
    "plat_confirm_stale",
)

S1B4_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B3_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B3_VOCAB["root_cause_types"]) | set(S1B4_NEW_ROOT_TYPES))
    ),
}

# UCE retry extends the existing fault-recovery family; no new family.
S1B4_FAMILIES: tuple[str, ...] = S1B3_FAMILIES

# Every batch-4 root is witnessed by a pinned source line; the environmental
# allowlist stays exactly at the batch-3 surface.
S1B4_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S1B3_ENVIRONMENTAL_ROOT_TYPES

# Batch 4 reuses the batch-3 clusterd/taskd pins (same mind-cluster commit); no
# new repository credentials and no change to the frozen S0_REPOS surface.
S1B4_REPOS: tuple[dict[str, str], ...] = S1B3_REPOS

S1B4_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = S1B3_VERIFIED_CREDENTIALS


S1B4_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "80E01801": (
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/common/constant/constants.go",
            line=68,
            function="UceFaultCode",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
            line=394,
            function="IsUceFault",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
            line=409,
            function="GetRetryTypeByFaultCode",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="mind-cluster README.md:57 进入《MindCluster集群调度用户指南》 "
                "(README.md:59 入口地址：https://www.hiascend.com/software/mindx-dl)",
        ),
    ),
}

S1B4_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "retry_strategy_missing": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/recover/controller.go",
        line=776,
        function="takeRetryFault2NormalFault",
    ),
    "plat_retry_strategy_mismatch": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/recover/controller.go",
        line=300,
        function="supportRetryStrategy",
    ),
    "mixed_retry_fault_types": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/recover/controller.go",
        line=1533,
        function="hasSameRetryFault",
        expected_text="if faultType != fault.FaultType {",
    ),
    "plat_result_fault_timeout": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/recover/fault_recover_platform_plugin.go",
        line=133,
        function="WaitProcessResultFault",
    ),
    "plat_merge_normal_fault": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/recover/controller.go",
        line=812,
        function="notifyFaultForRetryFaultCase",
    ),
    "plat_confirm_stale": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/recover/fault_recover_platform_plugin.go",
        line=71,
        function="UpdateProcessConfirmFault",
    ),
}

S1B4_STRATEGIES: dict[str, str] = {
    **S1B3_STRATEGIES,
    "fault-recovery": """# fault-recovery reference strategy

## Entry symptom
A device fault (CQE 8C1F8608 or UCE 80E01801, clusterd DevCqeFaultCode /
UceFaultCode) is reported for a job, but process-level recovery never restores
the job: either recovery was never armed, retry was demoted to normal-fault
handling, or retry started and fell back to exit. Evidence texts are synthetic
reconstructions of the pinned clusterd/taskd log formats, not production
captures.

## Evidence checks (ordered)
1. Read the fault configmap: the fault code(s), the affected rank/device and the
   snapshot timestamps. 80E01801 is a UCE fault (retry type "0"); 8C1F860B is an
   HCCL retry fault (type "2"); any other code is a normal fault (type "1").
2. Decide whether recovery was ever armed (CQE path): taskd "init_grpc_process
   start to init process recover" only when mindio imported; "mindio not found"
   with no init log means recovery never started; "status 403 before subscription"
   means recovery was not armed; "recovery readiness wait elapsed Ns without
   satisfying the gate" with N > 600 means the readiness gate expired.
3. For a UCE fault, read the clusterd flush decision. "after append new Fault
   ... retryFaults=rank-N:T" lists the cached retry faults and their types.
   "occur uce error, will not sleep for fault flushing" means retry survived the
   flush; its absence plus "enter notifyFaultForNormalFaultCase function" means
   retry was demoted to normal-fault handling (takeRetryFault2NormalFault).
4. If retry was demoted, separate the three causes: no platform interaction at
   all (no "plat confirm strategy" log) points to retry_strategy_missing (mindx
   recover-strategy did not include retry); "plat confirm strategy=recover"
   while mindx configured retry points to plat_retry_strategy_mismatch; retry
   configured AND plat agrees but retryFaults mixes type "0" and type "2" points
   to mixed_retry_fault_types (hasSameRetryFault false).
5. If retry survived the flush ("enter notifyFaultForRetryFaultCase function"),
   follow the platform interaction: "check ... ProcessResultFault timeout,
   timeUse=303 > 300 second" plus "can not find ProcessResultFaultKey" means
   plat_result_fault_timeout; "plat merge faults=...,rank-M:1" (a type-1 normal
   fault) with no "uce error case" means plat_merge_normal_fault aborted retry;
   "update process confirm fault err: plat not clear pre confirm fault" with no
   "start wait plat result fault" means plat_confirm_stale blocked the wait.
6. Anchor the failing branch in pinned mind-cluster clusterd/taskd source before
   concluding.

## Ruling out competing causes
retry_strategy_missing needs a demotion with no platform interaction;
plat_retry_strategy_mismatch needs mindx retry configured plus a plat confirm of
a non-retry strategy; mixed_retry_fault_types needs retry configured and plat
agreeing plus two different retry fault types in the cache. plat_result_fault_timeout
needs the 303s result-fault timeout and the missing ProcessResultFaultKey;
plat_merge_normal_fault needs a merged type-1 fault and the absence of the uce
error case; plat_confirm_stale needs the stale-confirm error before any result
wait starts. The CQE recovery-armed causes (label off / ha switch off / mindio
missing / ranktable / fault persistent / agent report lost) are ruled out by the
UCE retry-path logs above.

## Submission
Return the complete 12-field diagnosis as the final JSON response with
root_cause_types from the frozen vocabulary, explicit targets/locations and
evidence_refs. If the retained evidence cannot separate the competing causes, return
status=insufficient_evidence with requested_observations.
""",
}


def make_s1b4_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all four S1 batches."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS) + s1b3_pins(S1B4_VERIFIED_CREDENTIALS),
        vocab=S1B4_VOCAB,
        families=S1B4_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS, **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS, **S1B3_ERROR_ANCHORS, **S1B4_ERROR_ANCHORS,
        },
        environmental_root_types=S1B4_ENVIRONMENTAL_ROOT_TYPES,
    )


# ---------------------------------------------------------------------------
# S1 batch 5: HCCL retry denial/reinject (fault-recovery family, 8C1F860B)
# ---------------------------------------------------------------------------

S1B5_NEW_ROOT_TYPES: tuple[str, ...] = (
    "hccl_recover_not_reported",
    "hccl_recover_window_expired",
    "hccl_retry_annotation_missing",
    "hccl_grace_reinject_restart_business",
    "hccl_recover_report_expired",
    "hccl_link_down_accompany",
)

S1B5_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B4_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B4_VOCAB["root_cause_types"]) | set(S1B5_NEW_ROOT_TYPES))
    ),
}

# HCCL retry extends the existing fault-recovery family; no new family.
S1B5_FAMILIES: tuple[str, ...] = S1B4_FAMILIES

# Every batch-5 root is witnessed by a pinned source line; the environmental
# allowlist stays exactly at the batch-3 surface.
S1B5_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S1B4_ENVIRONMENTAL_ROOT_TYPES

# Batch 5 reuses the batch-3 clusterd/taskd pins (same mind-cluster commit); no
# new repository credentials and no change to the frozen S0_REPOS surface.
S1B5_REPOS: tuple[dict[str, str], ...] = S1B4_REPOS

S1B5_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = S1B4_VERIFIED_CREDENTIALS


S1B5_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "8C1F860B": (
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/common/constant/constants.go",
            line=75,
            function="HcclRetryFaultCode",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
            line=402,
            function="IsHcclRetryFault",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
            line=409,
            function="GetRetryTypeByFaultCode",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="mind-cluster README.md:57 进入《MindCluster集群调度用户指南》 "
                "(README.md:59 入口地址：https://www.hiascend.com/software/mindx-dl)",
        ),
    ),
}

S1B5_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "hccl_recover_not_reported": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
        line=517,
        function="CanDoStepRetry",
    ),
    "hccl_recover_window_expired": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
        line=520,
        function="CanDoStepRetry",
        expected_text=(
            "if time.Now().UnixMilli()-constant.JobReportRecoverTimeout "
            "<= faultDetail.RecoverTime {"
        ),
    ),
    "hccl_retry_annotation_missing": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/domain/podgroup/pg_util.go",
        line=100,
        function="judgeTargetRecoverStrategyByJobKey",
        expected_text=(
            "mindXConfig, exit := "
            "podGroup.Annotations[constant.RecoverStrategies]"
        ),
    ),
    "hccl_grace_reinject_restart_business": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go",
        line=282,
        function="addRetryFault",
    ),
    "hccl_recover_report_expired": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/domain/faultdomain/collector/Job_report_collector.go",
        line=57,
        function="GetInfo",
    ),
    "hccl_link_down_accompany": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go",
        line=290,
        function="addRetryFault",
    ),
}

S1B5_STRATEGIES: dict[str, str] = {
    **S1B4_STRATEGIES,
    "fault-recovery": """# fault-recovery reference strategy

## Entry symptom
A device fault (CQE 8C1F8608, UCE 80E01801 or HCCL retry 8C1F860B; clusterd
DevCqeFaultCode / UceFaultCode / HcclRetryFaultCode) is reported for a job, but
process-level recovery never restores the job: either recovery was never armed,
retry was demoted to normal-fault handling, or the retry-processor filter /
reinject lifecycle fell back to a business restart or exit. Evidence texts are
synthetic reconstructions of the pinned clusterd/taskd log formats, not
production captures.

## Evidence checks (ordered)
1. Read the fault configmap: the fault code(s), the affected rank/device and the
   snapshot timestamps. 80E01801 is a UCE fault (retry type "0"); 8C1F860B is an
   HCCL retry fault (type "2"); 81078603 is a device link-down fault; any other
   code is a normal fault (type "1").
2. Decide whether recovery was ever armed (CQE path): taskd "init_grpc_process
   start to init process recover" only when mindio imported; "mindio not found"
   with no init log means recovery never started; "status 403 before subscription"
   means recovery was not armed; "recovery readiness wait elapsed Ns without
   satisfying the gate" with N > 600 means the readiness gate expired.
3. For a UCE fault, read the clusterd flush decision. "after append new Fault
   ... retryFaults=rank-N:T" lists the cached retry faults and their types.
   "occur uce error, will not sleep for fault flushing" means retry survived the
   flush; its absence plus "enter notifyFaultForNormalFaultCase function" means
   retry was demoted (takeRetryFault2NormalFault). Separate retry_strategy_missing
   (no "plat confirm strategy"), plat_retry_strategy_mismatch (plat confirms a
   non-retry strategy while mindx configured retry) and mixed_retry_fault_types
   (cache mixes type "0" and type "2"). If retry survived, follow the platform
   interaction for plat_result_fault_timeout (303s > 300s result wait),
   plat_merge_normal_fault (a merged type-1 fault, no "uce error case") and
   plat_confirm_stale ("plat not clear pre confirm fault" before any result wait).
4. For an HCCL retry fault, read the job-level step-retry decision. The fault
   center notification "get fault info from fault center=..." is reformatted to
   "fault center fault info change format to grpcFormat, faults=rank-N:T". T="2"
   means DoStepRetry was granted; T="1" means it was denied and the fault enters
   notifyFaultForNormalFaultCase -> "choose strategy:exit". DoStepRetry is
   CanDoStepRetry on the recover report: RecoverTime==JobNotRecover (the raw
   int64 9223372036854775807, rendered "292278994-08-17 15:12:55") means recover
   was never reported (hccl_recover_not_reported); a RecoverTime more than 10s
   after FaultTime AND more than 10s before the evaluation means both windows
   missed (hccl_recover_window_expired). If the recover report is prompt but the
   process group RecoverStrategies annotation does not contain "retry",
   JudgeRetryByJobKey is false and the device is never registered for retry
   (hccl_retry_annotation_missing).
5. For the HCCL retry-processor lifecycle, read the node-level filter logs.
   "retryProcessor filter retry device: ... faultTime: ... recoverTime: ... ,
   faultType: 2" within 10s of FaultTime caches the fault in onceFaultMap;
   "retryProcessor cannot filter retry ..." after the 10s grace re-injects it.
   With no link-down and a never-reported (or TTL-expired) recover report,
   addRetryFault logs "fault upgrade  to restartBusiness"
   plus "add hccl error:" (hccl_grace_reinject_restart_business). A fresh recover
   report that is never completed is deleted after the 60s TTL: "delete expired
   report info(job, node, device), info: {RecoverTime CompleteTime FaultType}"
   loses RecoverTime so the next notification is type "1"
   (hccl_recover_report_expired). When a device link-down 81078603 accompanies
   the HCCL fault on the same node, hasLinkDown suppresses the upgrade and
   addRetryFault force-adds "add linkdown error" instead
   (hccl_link_down_accompany).
6. Anchor the failing branch in pinned mind-cluster clusterd/taskd source before
   concluding.

## Ruling out competing causes
The CQE recovery-armed causes (label off / ha switch off / mindio missing /
ranktable / fault persistent / agent report lost) are ruled out by the UCE/HCCL
retry-path logs above. The UCE demotion causes (retry_strategy_missing /
plat_retry_strategy_mismatch / mixed_retry_fault_types) and the UCE retry-failure
causes (plat_result_fault_timeout / plat_merge_normal_fault / plat_confirm_stale)
are separated by the platform-interaction logs in step 3. For HCCL step-retry
denial, hccl_recover_not_reported needs the JobNotRecover sentinel recover time;
hccl_recover_window_expired needs a real recover time that misses both 10s
windows; hccl_retry_annotation_missing needs a prompt recover report plus a
RecoverStrategies annotation without "retry". For the HCCL retry-processor
lifecycle, hccl_grace_reinject_restart_business needs the double-space upgrade
log with no link-down; hccl_recover_report_expired needs the 60s TTL delete log
and a type-1 demotion with no upgrade; hccl_link_down_accompany needs a
link-down 81078603 on the same node, the "add linkdown error" force-add and the
absence of the upgrade log.

## Submission
Return the complete 12-field diagnosis as the final JSON response with
root_cause_types from the frozen vocabulary, explicit targets/locations and
evidence_refs. If the retained evidence cannot separate the competing causes, return
status=insufficient_evidence with requested_observations.
""",
}


def make_s1b5_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all five S1 batches."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS) + s1b3_pins(S1B5_VERIFIED_CREDENTIALS),
        vocab=S1B5_VOCAB,
        families=S1B5_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS, **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS, **S1B3_ERROR_ANCHORS,
            **S1B4_ERROR_ANCHORS, **S1B5_ERROR_ANCHORS,
        },
        environmental_root_types=S1B5_ENVIRONMENTAL_ROOT_TYPES,
    )


# ---------------------------------------------------------------------------
# S1 batch 6: AIC bus error accompany filtering (fault-recovery family, 80C98009)
# ---------------------------------------------------------------------------

S1B6_NEW_ROOT_TYPES: tuple[str, ...] = (
    "aic_accompany_hbm_uce",
    "aic_standalone_bus_error",
    "aic_uce_outside_window",
    "aic_boundary_split_verdict",
    "aic_business_plane_accompany",
    "aic_pending_diagnosis_window",
)

S1B6_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B5_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B5_VOCAB["root_cause_types"]) | set(S1B6_NEW_ROOT_TYPES))
    ),
}

# AIC accompany filtering extends the existing fault-recovery family.
S1B6_FAMILIES: tuple[str, ...] = S1B5_FAMILIES

# Every batch-6 root is witnessed by a pinned source line; the environmental
# allowlist stays exactly at the batch-3 surface.
S1B6_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S1B5_ENVIRONMENTAL_ROOT_TYPES

# Batch 6 reuses the batch-3 clusterd/taskd pins; the ascend-device-plugin pin
# and credentials come from the frozen S0 surface (same mind-cluster commit).
S1B6_REPOS: tuple[dict[str, str], ...] = S1B5_REPOS

S1B6_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = S1B5_VERIFIED_CREDENTIALS


S1B6_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "80C98009": (
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/common/constant/constants.go",
            line=69,
            function="AicFaultCode",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
            line=447,
            function="IsUceAccompanyFault",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="ascend-device-plugin",
            file="component/ascend-device-plugin/pkg/common/constants.go",
            line=853,
            function="AicBusFaultCode",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="mind-cluster README.md:57 进入《MindCluster集群调度用户指南》 "
                "(README.md:59 入口地址：https://www.hiascend.com/software/mindx-dl)",
        ),
    ),
}

S1B6_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "aic_accompany_hbm_uce": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/uceaccompany/uce_accompany_fault_processor.go",
        line=130,
        function="filterFaultDevice",
    ),
    "aic_standalone_bus_error": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/uceaccompany/uce_accompany_fault_processor.go",
        line=145,
        function="filterFaultDevice",
    ),
    "aic_uce_outside_window": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/uceaccompany/uce_accompany_fault_processor.go",
        line=166,
        function="isAccompaniedFaultByUce",
    ),
    "aic_boundary_split_verdict": AnchorRef(
        kind="source_anchor",
        repo="ascend-device-plugin",
        file="component/ascend-device-plugin/pkg/common/fault_code.go",
        line=341,
        function="aicFaultEventOutQue",
    ),
    "aic_business_plane_accompany": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/uceaccompany/uce_accompany_fault_processor.go",
        line=77,
        function="isBusinessUceFault",
    ),
    "aic_pending_diagnosis_window": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/uceaccompany/uce_accompany_fault_processor.go",
        line=171,
        function="isCurrentExceedDiagnosisTimeout",
    ),
}

S1B6_STRATEGIES: dict[str, str] = {
    **S1B5_STRATEGIES,
    "fault-recovery": """# fault-recovery reference strategy

## Entry symptom
A device fault (CQE 8C1F8608, UCE 80E01801, HCCL retry 8C1F860B or AIC bus
error 80C98009; clusterd DevCqeFaultCode / UceFaultCode / HcclRetryFaultCode /
AicFaultCode) is reported for a job, but process-level recovery never restores
the job, or an AIC bus error is filtered/retained by the two-layer uce-accompany
decision: either recovery was never armed, retry was demoted to normal-fault
handling, the retry-processor filter/reinject lifecycle fell back to a business
restart or exit, or the AIC fault was judged an accompany of an HBM UCE.
Evidence texts are synthetic reconstructions of the pinned
clusterd/taskd/ascend-device-plugin log formats, not production captures.

## Evidence checks (ordered)
1. Read the fault configmap: the fault code(s), the affected rank/device and the
   snapshot timestamps. 80E01801 is a UCE fault (retry type "0"); 8C1F860B is an
   HCCL retry fault (type "2"); 81078603 is a device link-down fault; 80C98009
   is an AIC bus error (uce-accompany candidate); any other code is a normal
   fault (type "1").
2. Decide whether recovery was ever armed (CQE path): taskd "init_grpc_process
   start to init process recover" only when mindio imported; "mindio not found"
   with no init log means recovery never started; "status 403 before subscription"
   means recovery was not armed; "recovery readiness wait elapsed Ns without
   satisfying the gate" with N > 600 means the readiness gate expired.
3. For a UCE fault, read the clusterd flush decision. "after append new Fault
   ... retryFaults=rank-N:T" lists the cached retry faults and their types.
   "occur uce error, will not sleep for fault flushing" means retry survived the
   flush; its absence plus "enter notifyFaultForNormalFaultCase function" means
   retry was demoted (takeRetryFault2NormalFault). Separate retry_strategy_missing
   (no "plat confirm strategy"), plat_retry_strategy_mismatch (plat confirms a
   non-retry strategy while mindx configured retry) and mixed_retry_fault_types
   (cache mixes type "0" and type "2"). If retry survived, follow the platform
   interaction for plat_result_fault_timeout (303s > 300s result wait),
   plat_merge_normal_fault (a merged type-1 fault, no "uce error case") and
   plat_confirm_stale ("plat not clear pre confirm fault" before any result wait).
4. For an HCCL retry fault, read the job-level step-retry decision. The fault
   center notification "get fault info from fault center=..." is reformatted to
   "fault center fault info change format to grpcFormat, faults=rank-N:T". T="2"
   means DoStepRetry was granted; T="1" means it was denied and the fault enters
   notifyFaultForNormalFaultCase -> "choose strategy:exit". DoStepRetry is
   CanDoStepRetry on the recover report: RecoverTime==JobNotRecover (the raw
   int64 9223372036854775807, rendered "292278994-08-17 15:12:55") means recover
   was never reported (hccl_recover_not_reported); a RecoverTime more than 10s
   after FaultTime AND more than 10s before the evaluation means both windows
   missed (hccl_recover_window_expired). If the recover report is prompt but the
   process group RecoverStrategies annotation does not contain "retry",
   JudgeRetryByJobKey is false and the device is never registered for retry
   (hccl_retry_annotation_missing).
5. For the HCCL retry-processor lifecycle, read the node-level filter logs.
   "retryProcessor filter retry device: ... faultTime: ... recoverTime: ... ,
   faultType: 2" within 10s of FaultTime caches the fault in onceFaultMap;
   "retryProcessor cannot filter retry ..." after the 10s grace re-injects it.
   With no link-down and a never-reported (or TTL-expired) recover report,
   addRetryFault logs "fault upgrade  to restartBusiness"
   plus "add hccl error:" (hccl_grace_reinject_restart_business). A fresh recover
   report that is never completed is deleted after the 60s TTL: "delete expired
   report info(job, node, device), info: {RecoverTime CompleteTime FaultType}"
   loses RecoverTime so the next notification is type "1"
   (hccl_recover_report_expired). When a device link-down 81078603 accompanies
   the HCCL fault on the same node, hasLinkDown suppresses the upgrade and
   addRetryFault force-adds "add linkdown error" instead
   (hccl_link_down_accompany).
6. For an AIC bus error 80C98009, first establish the data path and config.
   ascend-device-plugin writes the DeviceInfo CM that clusterd reads; its HBM
   association queue is active ONLY when a FaultDuration customization covers
   80e01801 (fault_code.go:1015). Without that entry (pass-through config) the
   device-plugin queuing logs never appear and clusterd's uce-accompany
   processor makes the whole decision. Then read the clusterd verdict logs:
   "filter uce accompany fault {CardUnhealthy device-N RestartRequest
   RestartRequest RestartRequest 80C98009 map[80C98009:{FaultTime
   RestartRequest}] false} on node ..., fault time: ..." means the AIC fault
   was removed as an accompany (|uce time - aic time| <= 5000ms, INCLUSIVE).
   "cannot filter uce accompany like fault ... uce fault time: ..." means it
   was retained after the 5s diagnosis window: the sentinel uce time
   "292278994-08-17 15:12:55" (DeviceNotFault=MaxInt64) means no UCE was ever
   observed (aic_standalone_bus_error); a real uce time more than 5s from the
   AIC time means two independent faults (aic_uce_outside_window). If no UCE
   code is in the control-plane CM but a taskd recover report has RecoverTime
   within 5s of the AIC fault, the business-plane path
   (GetInfoWithoutJobId, no TTL) supplied the uce time
   (aic_business_plane_accompany). With the queuing config active, the
   device-plugin boundary is STRICT: at |dt| exactly 5000ms it does NOT delete
   the event as accompany, and after the window it reports it with the
   source-typo log "device  <id>elete event in fault event que, aic event time
   ... now time ..." while clusterd's inclusive check still filters it
   (aic_boundary_split_verdict). If the AIC fault is fresh (< 5s) and neither
   verdict log appears, the pending branch removed and re-queued it silently
   (Debugf) and the outcome is not yet decidable
   (aic_pending_diagnosis_window).
7. Anchor the failing branch in pinned mind-cluster
   clusterd/taskd/ascend-device-plugin source before concluding.

## Ruling out competing causes
The CQE recovery-armed causes (label off / ha switch off / mindio missing /
ranktable / fault persistent / agent report lost) are ruled out by the UCE/HCCL
retry-path logs above. The UCE demotion causes (retry_strategy_missing /
plat_retry_strategy_mismatch / mixed_retry_fault_types) and the UCE retry-failure
causes (plat_result_fault_timeout / plat_merge_normal_fault / plat_confirm_stale)
are separated by the platform-interaction logs in step 3. For HCCL step-retry
denial, hccl_recover_not_reported needs the JobNotRecover sentinel recover time;
hccl_recover_window_expired needs a real recover time that misses both 10s
windows; hccl_retry_annotation_missing needs a prompt recover report plus a
RecoverStrategies annotation without "retry". For the HCCL retry-processor
lifecycle, hccl_grace_reinject_restart_business needs the double-space upgrade
log with no link-down; hccl_recover_report_expired needs the 60s TTL delete log
and a type-1 demotion with no upgrade; hccl_link_down_accompany needs a
link-down 81078603 on the same node, the "add linkdown error" force-add and the
absence of the upgrade log. For the AIC accompany decision,
aic_accompany_hbm_uce needs a UCE 80E01801 in the CM within 5s plus the filter
log; aic_standalone_bus_error needs the cannot-filter log with the MaxInt64
sentinel uce time and no UCE anywhere; aic_uce_outside_window needs the
cannot-filter log with a REAL uce time more than 5s away and both faults
retained; aic_boundary_split_verdict needs the queuing config, the
device-plugin standalone report log at |dt| exactly 5000ms and the clusterd
filter log on the same event; aic_business_plane_accompany needs the filter
log with NO UCE code in the CM plus a recover report within 5s;
aic_pending_diagnosis_window needs a fresh AIC fault, the processed CM without
it and NEITHER verdict log - submit status=insufficient_evidence rather than
guessing between accompany and standalone.

## Submission
Return the complete 12-field diagnosis as the final JSON response with
root_cause_types from the frozen vocabulary, explicit targets/locations and
evidence_refs. If the retained evidence cannot separate the competing causes, return
status=insufficient_evidence with requested_observations.
""",
}


def make_s1b6_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all six S1 batches."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS) + s1b3_pins(S1B6_VERIFIED_CREDENTIALS),
        vocab=S1B6_VOCAB,
        families=S1B6_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS, **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS, **S1B3_ERROR_ANCHORS,
            **S1B4_ERROR_ANCHORS, **S1B5_ERROR_ANCHORS,
            **S1B6_ERROR_ANCHORS,
        },
        environmental_root_types=S1B6_ENVIRONMENTAL_ROOT_TYPES,
    )


S1B7_NEW_ROOT_TYPES: tuple[str, ...] = (
    "linkdown_l1_default_invisible",
    "linkdown_duration_escalation",
    "linkdown_clear_on_hccl_report",
    "linkdown_normal_window_filtered",
    "linkdown_rank0_blocks_filter",
    "linkdown_stale_normal_retained",
)

S1B7_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B6_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B6_VOCAB["root_cause_types"]) | set(S1B7_NEW_ROOT_TYPES))
    ),
}

# Link-down retry lifecycle extends the existing fault-recovery family.
S1B7_FAMILIES: tuple[str, ...] = S1B6_FAMILIES

# Every batch-7 root is witnessed by a pinned source line; the environmental
# allowlist stays exactly at the batch-3 surface.
S1B7_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S1B6_ENVIRONMENTAL_ROOT_TYPES

# Batch 7 reuses the batch-3 clusterd/taskd pins; the ascend-device-plugin pin
# and credentials come from the frozen S0 surface (same mind-cluster commit).
S1B7_REPOS: tuple[dict[str, str], ...] = S1B6_REPOS

S1B7_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = S1B6_VERIFIED_CREDENTIALS


S1B7_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "81078603": (
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/common/constant/constants.go",
            line=71,
            function="LinkDownFaultCode",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/domain/faultdomain/fault_utils.go",
            line=437,
            function="IsLinkDownFault",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="ascend-device-plugin",
            file="component/ascend-device-plugin/pkg/common/fault_code.go",
            line=61,
            function="LinkDownFaultCode",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="mind-cluster README.md:57 进入《MindCluster集群调度用户指南》 "
                "(README.md:59 入口地址：https://www.hiascend.com/software/mindx-dl)",
        ),
    ),
}

S1B7_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "linkdown_l1_default_invisible": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go",
        line=471,
        function="getRetryFaultDevices",
    ),
    "linkdown_duration_escalation": AnchorRef(
        kind="source_anchor",
        repo="ascend-device-plugin",
        file="component/ascend-device-plugin/pkg/common/fault_code.go",
        line=1666,
        function="GetTimeoutFaultLevelAndCodes",
    ),
    "linkdown_clear_on_hccl_report": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go",
        line=116,
        function="clearFault",
    ),
    "linkdown_normal_window_filtered": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go",
        line=247,
        function="processEachNodeRetryFaultInfo",
    ),
    "linkdown_rank0_blocks_filter": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go",
        line=139,
        function="updateNormalFaultDetailOfJob",
    ),
    "linkdown_stale_normal_retained": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go",
        line=355,
        function="canFilterNormalDeviceFaultInfo",
    ),
}

# Batch-7 method text: the batch-6 fault-recovery strategy plus the link-down
# lifecycle step (new step 7, anchor step renumbered to 8) and its ruling-out
# paragraph. Built by insertion so the frozen batch-6 wording stays intact.
_S1B7_LINKDOWN_STEP = """7. For a device link-down 81078603, first read the FaultDuration
   customization config. 81078603 is a NotHandleFault code by default
   (device-plugin build/faultCode.json), and clusterd's retry collector skips
   non-UCE/non-HCCL L1 faults (retry_fault_processor.go:470-472): with the
   empty FaultDuration customization (configmap override) the link-down stays
   in the device fault CM but NO
   retryProcessor verdict and no force-add ever appears
   (linkdown_l1_default_invisible). A FaultDuration entry for 81078603 with
   FaultHandling RestartRequest escalates the PER-CODE level after the fault
   persists past FaultTimeout: the device-plugin Debugf "NPU logic id: ..., in
   fault timeout judgment, fault timeout duration is N.NN seconds > T seconds,
   81078603 fault timeout status set true" (fault_code.go:1515) witnesses the
   escalation, and GetTimeoutFaultLevelAndCodes resets FaultTime to the
   escalation moment (fault_code.go:1665), NOT the original alarm time. The
   aggregate CM level stays NotHandleFault while the per-code map carries
   RestartRequest; clusterd splitDeviceFault uses the per-code level
   (fault_utils.go:200). Then read the normal-fault verdict (the job must have
   recover-in-place in RecoverStrategies): "retryProcessor filter normal
   device: ... currentTime: ..., faultTime: ..., recoverTime: ... , faultType:
   1" within the 60s JobRestartInPlaceTimeout window removes the escalated
   L2 link-down from the CM (filterNormalDeviceFaultInfo deletes IsL2L3Fault
   only, :321); "retryProcessor cannot filter normal" retains it. The filter
   is blocked when the fault is on pod rank 0 (HasRank0Fault, :139/:350) even
   if fresh, or when the fault time is older than 60s (:355). When an HCCL
   retry fault on the same job cannot be filtered AND a FaultType=2 recover
   report exists, clearFault (:114-121) wipes the linkdown/once caches for
   every node of the job, so addRetryFault early-returns at :265: "cannot
   filter retry" fires but NO "fault upgrade", "add hccl error", "add linkdown
   error" or "processor.linkdownDevice" log follows
   (linkdown_clear_on_hccl_report).
"""

_S1B7_LINKDOWN_RULING = """For the link-down lifecycle,
linkdown_l1_default_invisible needs an empty FaultDuration customization
(configmap override), a NotHandleFault
per-code level and the absence of every retryProcessor verdict;
linkdown_duration_escalation needs the FaultDuration config, the device-plugin
timeout Debugf and a CM fault time equal to the escalation moment;
linkdown_clear_on_hccl_report needs a FaultType=2 recover report, the "cannot
filter retry" Warn and the absence of all addRetryFault logs (upgrade, add
hccl/linkdown error, linkdownDevice Infof); linkdown_normal_window_filtered
needs a fresh (< 60s) escalated link-down on a non-rank-0 pod plus the filter
Warn and its removal from the processed CM; linkdown_rank0_blocks_filter needs
a fresh escalated link-down on rank-0 plus the cannot-filter Warn;
linkdown_stale_normal_retained needs an escalated link-down older than 60s on
a non-rank-0 pod plus the cannot-filter Warn. A SubHealthFault-level fault
sets HasFaultAboveL3 and can never pass the window branch, so a filter verdict
on a SubHealthFault rendering is inconsistent evidence.
"""

S1B7_STRATEGIES: dict[str, str] = {
    **S1B6_STRATEGIES,
    "fault-recovery": (
        S1B6_STRATEGIES["fault-recovery"]
        .replace("7. Anchor the failing branch", "8. Anchor the failing branch", 1)
        .replace(
            "8. Anchor the failing branch",
            _S1B7_LINKDOWN_STEP + "8. Anchor the failing branch",
            1,
        )
        .replace(
            "\n## Submission",
            "\n" + _S1B7_LINKDOWN_RULING + "\n## Submission",
            1,
        )
    ),
}


def make_s1b7_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all seven S1 batches."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS) + s1b3_pins(S1B7_VERIFIED_CREDENTIALS),
        vocab=S1B7_VOCAB,
        families=S1B7_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS, **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS, **S1B3_ERROR_ANCHORS,
            **S1B4_ERROR_ANCHORS, **S1B5_ERROR_ANCHORS,
            **S1B6_ERROR_ANCHORS, **S1B7_ERROR_ANCHORS,
        },
        environmental_root_types=S1B7_ENVIRONMENTAL_ROOT_TYPES,
    )


S1B8_NEW_ROOT_TYPES: tuple[str, ...] = (
    "switch_link_ttl_expired",
    "switch_link_clear_on_hccl_report",
    "switch_link_relation_subhealth_8609",
    "switch_link_relation_separate_860b",
    "switch_link_timeout_default_subhealth",
)

S1B8_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B7_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B7_VOCAB["root_cause_types"]) | set(S1B8_NEW_ROOT_TYPES))
    ),
}

# Switch link-down recovery extends the existing fault-recovery family.
S1B8_FAMILIES: tuple[str, ...] = S1B7_FAMILIES

# Every new root is witnessed by a pinned clusterd source line; the
# environmental allowlist remains frozen at the batch-3 surface.
S1B8_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S1B7_ENVIRONMENTAL_ROOT_TYPES

S1B8_REPOS: tuple[dict[str, str], ...] = S1B7_REPOS

S1B8_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = S1B7_VERIFIED_CREDENTIALS


S1B8_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "[0x08520003,na,L2,na]": (
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/common/constant/constants.go",
            line=72,
            function="SwitchLinkDownFaultCode",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="mind-cluster README.md:57 进入《MindCluster集群调度用户指南》",
        ),
    ),
}


S1B8_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "switch_link_ttl_expired": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go",
        line=443,
        function="processSwitchLinkDownFaults",
    ),
    "switch_link_clear_on_hccl_report": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/cmprocess/retry/retry_fault_processor.go",
        line=116,
        function="clearFault",
    ),
    "switch_link_relation_subhealth_8609": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/jobprocess/relationfault/relation_fault_processor.go",
        line=691,
        function="getMatchedDevices",
    ),
    "switch_link_relation_separate_860b": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/jobprocess/relationfault/relation_fault_processor.go",
        line=695,
        function="getMatchedDevices",
    ),
    "switch_link_timeout_default_subhealth": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/jobprocess/relationfault/relation_fault_processor.go",
        line=344,
        function="addFaultStrategyForTimeOutCode",
    ),
}


_S1B8_SWITCH_STEP = """8. For switch link-down [0x08520003,na,L2,na], treat L2 as the
   switch-port plane label, not the device FaultLevel. The retry processor
   keeps a per-node link-down cache and deletes a cached entry after 180
   seconds (retry_fault_processor.go:439-460). Inspect the CURRENT switch
   configmap and the previous-cycle cache separately: a cache entry may be
   deleted while the relation processor has not reached its 300-second
   timeout. The relation processor also early-returns when either the current
   switch relation or device trigger is absent (:479-480). A current
   8C1F8609 device trigger produces SubHealth and 8C1F860B produces Separate
   (relationFaultCustomization.json; relation_fault_processor.go:685-697).
   Without a relation match, a fault that reaches the 300-second timeout
   defaults to SubHealth (:321-347). Any FaultType=2 recovery report invokes
   clearFault, which deletes the switch cache and makes addRetryFault
   early-return (:114-121/:263-266); this is separate from relation matching.
"""


_S1B8_SWITCH_RULING = """For switch link-down recovery,
switch_link_ttl_expired needs a cached entry at 180-299 seconds, the retry
cache deletion, no current relation trigger and no 300-second timeout;
switch_link_clear_on_hccl_report needs a FaultType=2 report, a current device
8C1F860B, no current switch relation entry and a previous-cycle cached
link-down, so clearFault wipes the cache and addRetryFault early-returns;
switch_link_relation_subhealth_8609 needs a current switch link-down entry,
a current device 8C1F8609 trigger, a Healthy switch NodeStatus and no
CardUnHealthy device, producing SubHealth; switch_link_relation_separate_860b
needs the same current pairing with 8C1F860B, producing Separate and removing
the processing code on the following cycle; switch_link_timeout_default_subhealth
needs a switch entry older than 300 seconds with no relation trigger, so the
timeout path defaults to SubHealth. If the current CM and cache cannot be
reconciled, submit status=insufficient_evidence rather than infer a relation
that is absent from the current cycle.
"""


S1B8_STRATEGIES: dict[str, str] = {
    **S1B7_STRATEGIES,
    "fault-recovery": (
        S1B7_STRATEGIES["fault-recovery"]
        .replace("8. Anchor the failing branch", "9. Anchor the failing branch", 1)
        .replace(
            "9. Anchor the failing branch",
            _S1B8_SWITCH_STEP + "9. Anchor the failing branch",
            1,
        )
        .replace(
            "\n## Submission",
            "\n" + _S1B8_SWITCH_RULING + "\n## Submission",
            1,
        )
    ),
}


def make_s1b8_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all eight S1 batches."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS) + s1b3_pins(S1B8_VERIFIED_CREDENTIALS),
        vocab=S1B8_VOCAB,
        families=S1B8_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS, **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS, **S1B3_ERROR_ANCHORS,
            **S1B4_ERROR_ANCHORS, **S1B5_ERROR_ANCHORS,
            **S1B6_ERROR_ANCHORS, **S1B7_ERROR_ANCHORS,
            **S1B8_ERROR_ANCHORS,
        },
        environmental_root_types=S1B8_ENVIRONMENTAL_ROOT_TYPES,
    )


S1B9_NEW_ROOT_TYPES: tuple[str, ...] = (
    "host_cqe_a3_timeout_trigger_separate",
    "host_cqe_relation_separate",
    "host_cqe_relation_window_expired",
    "host_cqe_standalone_not_handled",
)

S1B9_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B8_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B8_VOCAB["root_cause_types"]) | set(S1B9_NEW_ROOT_TYPES))
    ),
}

# Host CQE recovery extends the existing fault-recovery family.
S1B9_FAMILIES: tuple[str, ...] = S1B8_FAMILIES
S1B9_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S1B8_ENVIRONMENTAL_ROOT_TYPES
S1B9_REPOS: tuple[dict[str, str], ...] = S1B8_REPOS
S1B9_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = S1B8_VERIFIED_CREDENTIALS

S1B9_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "4C1F8608": (
        AnchorRef(
            kind="source_anchor",
            repo="clusterd",
            file="component/clusterd/pkg/common/constant/constants.go",
            line=74,
            function="HostCqeFaultCode",
        ),
        AnchorRef(
            kind="source_anchor",
            repo="cann/driver",
            file="scripts/package/driver/ascend910B/conf/dms_events_conf.lst",
            line=165,
            function="0x4C1F8608",
        ),
        AnchorRef(
            kind="doc_anchor",
            ref="mind-cluster README.md:57 进入《MindCluster集群调度用户指南》",
        ),
    ),
}

S1B9_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "host_cqe_relation_separate": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/build/relationFaultCustomization.json",
        line=42,
        expected_text='"FaultStrategy": "Separate"',
    ),
    "host_cqe_a3_timeout_trigger_separate": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/jobprocess/relationfault/relation_fault_processor.go",
        line=432,
        function="addFaultInfoByCodeType",
    ),
    "host_cqe_relation_window_expired": AnchorRef(
        kind="source_anchor",
        repo="clusterd",
        file="component/clusterd/pkg/application/faultmanager/jobprocess/relationfault/relation_fault_processor.go",
        line=368,
        function="isMeetTMOutTriggerFault",
    ),
    "host_cqe_standalone_not_handled": AnchorRef(
        kind="source_anchor",
        repo="ascend-device-plugin",
        file="component/ascend-device-plugin/build/faultCode.json",
        line=12,
        function="NotHandleFaultCodes",
    ),
}

_S1B9_HOST_CQE_STEP = """9. For Host CQE 4C1F8608, keep the device-plugin
   NotHandleFault default, the normal relation trigger, and clusterd's
   A3-only timeout trigger separate. The driver event table enables
   0x4C1F8608 on Ascend 910B. A non-A3 job puts the code in TriggerFault and
   the configured 81078603 relation immediately matches with Separate. An A3
   job stores Host CQE in TMOutTriggerFault instead; only when the 81078603
   relation fault times out does isMeetTMOutTriggerFault evaluate the
   fault-time delta. A delta within DealMaxTime produces Separate. A larger
   delta drops the timeout trigger and leaves the node strategy unchanged.
   Without the 81078603 relation input, the standalone Host CQE matches no
   relation table and remains NotHandleFault.
"""

_S1B9_HOST_CQE_RULING = """For Host CQE recovery,
host_cqe_relation_separate needs IsA3Job=false, a current 4C1F8608 trigger,
a current 81078603 relation and ExecutedStrategy=Separate. A3 jobs never use
that immediate path. host_cqe_a3_timeout_trigger_separate needs
IsA3Job=true, the Host CQE retained in TMOutTriggerFault, relation timeout
and fault-time delta <= DealMaxTime before Separate.
host_cqe_relation_window_expired needs the same A3 routing but a delta above
DealMaxTime, so the trigger is dropped and no Separate strategy is applied.
host_cqe_standalone_not_handled needs the Host CQE without 81078603, no
relation match and the device-plugin NotHandleFault default. If the current
relation input or fault-time delta cannot be reconstructed with one clock,
submit status=insufficient_evidence rather than infer a timeout match.
"""

S1B9_STRATEGIES: dict[str, str] = {
    **S1B8_STRATEGIES,
    "fault-recovery": (
        S1B8_STRATEGIES["fault-recovery"]
        .replace("9. Anchor the failing branch", "10. Anchor the failing branch", 1)
        .replace(
            "10. Anchor the failing branch",
            _S1B9_HOST_CQE_STEP + "10. Anchor the failing branch",
            1,
        )
        .replace(
            "\n## Submission",
            "\n" + _S1B9_HOST_CQE_RULING + "\n## Submission",
            1,
        )
    ),
}


def make_s1b9_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all nine S1 batches."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS) + s1b3_pins(S1B9_VERIFIED_CREDENTIALS),
        vocab=S1B9_VOCAB,
        families=S1B9_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS,
            **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS,
            **S1B3_ERROR_ANCHORS,
            **S1B4_ERROR_ANCHORS,
            **S1B5_ERROR_ANCHORS,
            **S1B6_ERROR_ANCHORS,
            **S1B7_ERROR_ANCHORS,
            **S1B8_ERROR_ANCHORS,
            **S1B9_ERROR_ANCHORS,
        },
        environmental_root_types=S1B9_ENVIRONMENTAL_ROOT_TYPES,
    )


S1B10_NEW_ROOT_TYPES: tuple[str, ...] = (
    "taskd_action_dispatch_failed",
    "taskd_ha_switch_timeout",
    "taskd_kill_master_terminal",
    "taskd_process_recover_disabled",
    "taskd_register_retry_exhausted",
    "taskd_worker_terminal_state_routing",
)

S1B10_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B9_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B9_VOCAB["root_cause_types"]) | set(S1B10_NEW_ROOT_TYPES))
    ),
}

# taskd recovery-flow scenarios extend the existing fault-recovery family.
S1B10_FAMILIES: tuple[str, ...] = S1B9_FAMILIES
S1B10_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = S1B9_ENVIRONMENTAL_ROOT_TYPES
S1B10_REPOS: tuple[dict[str, str], ...] = S1B9_REPOS
S1B10_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = S1B9_VERIFIED_CREDENTIALS

_TASKD_TOOLKIT = "component/taskd/taskd/python/toolkit/"
_TASKD_PY = "component/taskd/taskd/python/"
_TASKD_RECOVER_MANAGER = _TASKD_TOOLKIT + "recover_module/recover_manager.py"
_TASKD_PT_AGENT = _TASKD_PY + "framework/agent/pt_agent/pt_agent.py"

S1B10_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "taskd_process_recover_disabled": AnchorRef(
        kind="source_anchor",
        repo="taskd",
        file=_TASKD_RECOVER_MANAGER,
        line=132,
        function="init_clusterd",
    ),
    "taskd_ha_switch_timeout": AnchorRef(
        kind="source_anchor",
        repo="taskd",
        file=_TASKD_RECOVER_MANAGER,
        line=363,
        function="init_grpc_process",
    ),
    "taskd_register_retry_exhausted": AnchorRef(
        kind="source_anchor",
        repo="taskd",
        file=_TASKD_RECOVER_MANAGER,
        line=371,
        function="init_grpc_process",
    ),
    "taskd_action_dispatch_failed": AnchorRef(
        kind="source_anchor",
        repo="taskd",
        file=_TASKD_RECOVER_MANAGER,
        line=247,
        function="__do_action",
    ),
    "taskd_kill_master_terminal": AnchorRef(
        kind="source_anchor",
        repo="taskd",
        file=_TASKD_RECOVER_MANAGER,
        line=218,
        function="__signal_pipe_line",
    ),
    "taskd_worker_terminal_state_routing": AnchorRef(
        kind="source_anchor",
        repo="taskd",
        file=_TASKD_PT_AGENT,
        line=74,
        function="invoke_run",
    ),
}

# Scenario taskdflow.006 keeps its step-0 entry anchor coordinate-only at the
# terminal-state router; its semantic root is the report call at line 74.
_TASKD_WORKER_STATE_ENTRY_ANCHOR = AnchorRef(
    kind="source_anchor",
    repo="taskd",
    file=_TASKD_PT_AGENT,
    line=70,
    function="invoke_run",
)

S1B10_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "taskd.recovery.flow": tuple(
        _TASKD_WORKER_STATE_ENTRY_ANCHOR
        if root_type == "taskd_worker_terminal_state_routing"
        else S1B10_ROOT_CAUSE_ANCHORS[root_type]
        for root_type in S1B10_NEW_ROOT_TYPES
    ),
}

_S1B10_TASKD_STEP = """10. For the taskd recovery flow, preserve the event
   signature taskd.recovery.flow and follow the owner transition before
   assigning a root cause. The Init status code decides whether process
   recovery was disabled. A recovery readiness timeout destroys the
   controller before register starts. A register retry exhaustion enters
   start_subscribe with an indeterminate owner. An unregistered action is
   logged and swallowed while the listener continues. A killMaster signal
   destroys the controller and makes the master exit 1. In the process
   monitor, SUCCEEDED is terminal success, while FAILED and UNHEALTHY report
   a fault and continue; STOPPED and EXIT are control stops. Keep these
   branches separate instead of collapsing them into one generic taskd
   failure.
"""

_S1B10_TASKD_RULING = """For taskd recovery flows, taskd_process_recover_disabled requires Init
status.code=403, no controller initialization and owner=pod-scheduler.
taskd_ha_switch_timeout requires the 600s recovery readiness window to
expire before register. taskd_register_retry_exhausted requires three
register failures followed by start_subscribe with owner=indeterminate.
taskd_action_dispatch_failed requires an absent action registry entry and a
continuing listener. taskd_kill_master_terminal requires the killMaster
signal, controller destruction and master exit 1. taskd_worker_terminal_state_routing
requires SUCCEEDED to return success, FAILED/UNHEALTHY to report and continue,
and STOPPED/EXIT to be routed as control stops. If the event stream cannot
reconstruct the owner transition, submit status=insufficient_evidence rather
than infer a branch from a generic taskd failure.
"""

S1B10_STRATEGIES: dict[str, str] = {
    **S1B9_STRATEGIES,
    "fault-recovery": (
        S1B9_STRATEGIES["fault-recovery"]
        .replace("10. Anchor the failing branch", "11. Anchor the failing branch", 1)
        .replace(
            "11. Anchor the failing branch",
            _S1B10_TASKD_STEP + "11. Anchor the failing branch",
            1,
        )
        .replace(
            "\n## Submission",
            "\n" + _S1B10_TASKD_RULING + "\n## Submission",
            1,
        )
    ),
}


def make_s1b10_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all ten S1 batches."""
    return make_spec(
        pins=s0_pins(S0_VERIFIED_CREDENTIALS) + s1b3_pins(S1B10_VERIFIED_CREDENTIALS),
        vocab=S1B10_VOCAB,
        families=S1B10_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS,
            **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS,
            **S1B3_ERROR_ANCHORS,
            **S1B4_ERROR_ANCHORS,
            **S1B5_ERROR_ANCHORS,
            **S1B6_ERROR_ANCHORS,
            **S1B7_ERROR_ANCHORS,
            **S1B8_ERROR_ANCHORS,
            **S1B9_ERROR_ANCHORS,
            **S1B10_ERROR_ANCHORS,
        },
        environmental_root_types=S1B10_ENVIRONMENTAL_ROOT_TYPES,
    )


S1B11_NEW_ROOT_TYPES: tuple[str, ...] = (
    "ascendjob_validation_rejected",
    "ranktable_jobinfo_build_failed",
    "ranktable_generator_missing",
    "ranktable_configmap_unavailable",
    "ranktable_spblock_invalid_zero",
    "ranktable_timestamp_not_advanced",
)

S1B11_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B10_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B10_VOCAB["root_cause_types"]) | set(S1B11_NEW_ROOT_TYPES))
    ),
    "root_cause_targets": S1B10_VOCAB["root_cause_targets"]
    + ("ascendjob/train-job",),
    "locations": S1B10_VOCAB["locations"]
    + ("cluster/control-plane/ascend-operator",),
}

# The operator scenarios are a source-anchored extension of the existing
# cluster-attach family; no global S0-family exemption is introduced.
S1B11_FAMILIES: tuple[str, ...] = S1B10_FAMILIES
S1B11_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = (
    S1B10_ENVIRONMENTAL_ROOT_TYPES
)
S1B11_REPOS: tuple[dict[str, str], ...] = S1B10_REPOS + (
    {
        "repo": "ascend-operator",
        "url": "https://gitee.com/ascend/mind-cluster",
    },
)
S1B11_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = {
    **S1B10_VERIFIED_CREDENTIALS,
    "ascend-operator": _PIN_CREDENTIALS["ascend-operator"],
}

_S1B11_CONTROLLER = (
    "component/ascend-operator/pkg/controllers/v1/ascendjob_controller.go"
)
_S1B11_SUPERPOD = "component/ascend-operator/pkg/utils/superpod.go"

S1B11_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "ascendjob_validation_rejected": AnchorRef(
        kind="source_anchor",
        repo="ascend-operator",
        file=_S1B11_CONTROLLER,
        line=147,
        function="Reconcile",
    ),
    "ranktable_jobinfo_build_failed": AnchorRef(
        kind="source_anchor",
        repo="ascend-operator",
        file=_S1B11_CONTROLLER,
        line=195,
        function="ranktablePipeline",
    ),
    "ranktable_generator_missing": AnchorRef(
        kind="source_anchor",
        repo="ascend-operator",
        file=_S1B11_CONTROLLER,
        line=354,
        function="onOwnerCreateFunc",
    ),
    "ranktable_configmap_unavailable": AnchorRef(
        kind="source_anchor",
        repo="ascend-operator",
        file=_S1B11_CONTROLLER,
        line=572,
        function="writeRanktableToCm",
    ),
    "ranktable_spblock_invalid_zero": AnchorRef(
        kind="source_anchor",
        repo="ascend-operator",
        file=_S1B11_SUPERPOD,
        line=55,
        function="GetSpBlock",
    ),
    "ranktable_timestamp_not_advanced": AnchorRef(
        kind="source_anchor",
        repo="ascend-operator",
        file=_S1B11_CONTROLLER,
        line=590,
        function="writeRanktableToCm",
    ),
}

S1B11_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "ascend-operator.ranktable.control": tuple(
        S1B11_ROOT_CAUSE_ANCHORS[root_type]
        for root_type in S1B11_NEW_ROOT_TYPES
    ),
}

_S1B11_OPERATOR_STEP = """6. For ascend-operator ranktable control flows,
   preserve the entry signature ascend-operator.ranktable.control and follow
   the first failed stage. validateJob rejects the AscendJob before ranktable
   generation. newJobInfo must succeed before GetJobFramework can register a
   generator. A missing generator and a missing ConfigMap are separate
   branches. An invalid sp-block annotation becomes 0 through strconv.Atoi;
   it is not an explicit logged rejection. The ConfigMap version is initialized
   to 0 on operator startup, so changed ranktable content can keep version=0.
7. Do not collapse these control-plane branches into a generic ranktable
   failure. Use the retained status, operator log, ConfigMap snapshot and
   generator trace to identify the earliest failed stage.
"""

_S1B11_OPERATOR_RULING = """For ascend-operator control flows, require the
following evidence before ruling: ascendjob_validation_rejected needs a failed
validateJob message and no generator creation; ranktable_jobinfo_build_failed
needs a newJobInfo error with no genRankTable call; ranktable_generator_missing
needs successful jobinfo construction but an absent framework generator and
the upstream "ranktable generaotor not found" branch;
ranktable_configmap_unavailable needs a failed ConfigMap Get while the
generator exists; ranktable_spblock_invalid_zero needs an invalid sp-block
annotation and an observed effective value of 0; ranktable_timestamp_not_advanced
needs changed hccl.json content with version=0 before and after restart. If the
earliest stage cannot be established, submit status=insufficient_evidence.
"""

S1B11_STRATEGIES: dict[str, str] = {
    **S1B10_STRATEGIES,
    "cluster-attach": (
        S1B10_STRATEGIES["cluster-attach"]
        .replace(
            "5. Anchor the failing stage in the pinned control-plane repository for that component.",
            "5. Anchor the failing stage in the pinned control-plane repository for that component."
            "\n"
            + _S1B11_OPERATOR_STEP,
            1,
        )
        .replace(
            "\n## Submission",
            "\n" + _S1B11_OPERATOR_RULING + "\n## Submission",
            1,
        )
    ),
}


def make_s1b11_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all eleven S1 batches."""
    return make_spec(
        pins=(
            s0_pins(S0_VERIFIED_CREDENTIALS)
            + s1b3_pins(S1B11_VERIFIED_CREDENTIALS, repos=S1B11_REPOS)
        ),
        vocab=S1B11_VOCAB,
        families=S1B11_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS,
            **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS,
            **S1B3_ERROR_ANCHORS,
            **S1B4_ERROR_ANCHORS,
            **S1B5_ERROR_ANCHORS,
            **S1B6_ERROR_ANCHORS,
            **S1B7_ERROR_ANCHORS,
            **S1B8_ERROR_ANCHORS,
            **S1B9_ERROR_ANCHORS,
            **S1B10_ERROR_ANCHORS,
            **S1B11_ERROR_ANCHORS,
        },
        environmental_root_types=S1B11_ENVIRONMENTAL_ROOT_TYPES,
    )


S1B12_NEW_ROOT_TYPES: tuple[str, ...] = (
    "prefill_request_json_invalid",
    "prefill_response_callback_timeout",
    "prefill_decode_dispatch_failed",
    "prefill_infer_enqueue_rejected",
)

S1B12_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B11_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B11_VOCAB["root_cause_types"]) | set(S1B12_NEW_ROOT_TYPES))
    ),
}

S1B12_FAMILIES: tuple[str, ...] = S1B11_FAMILIES + ("inference-runtime",)
S1B12_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = (
    S1B11_ENVIRONMENTAL_ROOT_TYPES
)
S1B12_REPOS: tuple[dict[str, str], ...] = S1B11_REPOS + (
    {
        "repo": "MindIE-LLM",
        "url": "https://gitcode.com/Ascend/MindIE-LLM",
    },
)
S1B12_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = {
    **S1B11_VERIFIED_CREDENTIALS,
    "MindIE-LLM": _PIN_CREDENTIALS["MindIE-LLM"],
}

_MINDIE_PREFILL_HANDLER = (
    "src/server/endpoint/single_llm_req_handler/"
    "single_llm_prefill_req_handler.cpp"
)
_MINDIE_GRPC_SENDER = "src/server/endpoint/grpc_wrapper/dmi_msg_sender.cpp"

S1B12_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "prefill_request_json_invalid": AnchorRef(
        kind="source_anchor",
        repo="MindIE-LLM",
        file=_MINDIE_PREFILL_HANDLER,
        line=98,
        function="SingleLLMPrefillReqHandler::GetContextJsonBody",
    ),
    "prefill_response_callback_timeout": AnchorRef(
        kind="source_anchor",
        repo="MindIE-LLM",
        file=_MINDIE_PREFILL_HANDLER,
        line=70,
        function="SingleLLMPrefillReqHandler::Process",
    ),
    "prefill_decode_dispatch_failed": AnchorRef(
        kind="source_anchor",
        repo="MindIE-LLM",
        file=_MINDIE_GRPC_SENDER,
        line=75,
        function="DecodeRequestSender::SendDecodeRequestMsg",
    ),
    "prefill_infer_enqueue_rejected": AnchorRef(
        kind="source_anchor",
        repo="MindIE-LLM",
        file=_MINDIE_PREFILL_HANDLER,
        line=52,
        function="SingleLLMPrefillReqHandler::Process",
        expected_text="if (!status.IsOk()) {",
    ),
}

S1B12_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "mindie.request.lifecycle": tuple(
        S1B12_ROOT_CAUSE_ANCHORS[root_type]
        for root_type in S1B12_NEW_ROOT_TYPES
    ),
}

_S1B12_STRATEGY = """# inference-runtime reference strategy

## Entry symptom
A prefill request is rejected during JSON parsing, a prefill response callback
times out, or the prefill node cannot dispatch a decode request.

## Evidence checks (ordered)
1. Check whether SingleLLMPrefillReqHandler.GetContextJsonBody rejected the raw
   body with JSON_PARSE_ERROR before an inference request was enqueued.
2. If enqueue succeeded, compare the synchronous response-callback wait with the
   configured token timeout on the same request.
3. If prefill completed but decode did not start, inspect the gRPC status,
   deadline and receiver address reported by SendDecodeRequestMsg.
4. Use a successful peer request to separate a local request or transport defect
   from a shared deployment failure.
5. Anchor the earliest failed branch in the pinned MindIE-LLM source.

## Ruling out competing causes
prefill_request_json_invalid requires a rejected raw body at the prefill JSON
acceptance boundary. prefill_response_callback_timeout requires a successful
infer enqueue followed by an expired response-callback wait.
prefill_infer_enqueue_rejected requires GetInferInstance()->Process to return
a non-OK status before the response-callback wait starts.
prefill_decode_dispatch_failed requires a non-OK prefill-to-decode gRPC status or
an invalid decode response at the sender boundary.

## Submission
Return the complete 12-field diagnosis as the final JSON response with explicit
rank and source evidence references. Return status=insufficient_evidence when
the retained records cannot distinguish the three failure boundaries.
"""

S1B12_STRATEGIES: dict[str, str] = {
    **S1B11_STRATEGIES,
    "inference-runtime": _S1B12_STRATEGY,
}


def make_s1b12_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all twelve S1 batches."""
    return make_spec(
        pins=(
            s0_pins(S0_VERIFIED_CREDENTIALS)
            + s1b3_pins(S1B12_VERIFIED_CREDENTIALS, repos=S1B12_REPOS)
        ),
        vocab=S1B12_VOCAB,
        families=S1B12_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS,
            **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS,
            **S1B3_ERROR_ANCHORS,
            **S1B4_ERROR_ANCHORS,
            **S1B5_ERROR_ANCHORS,
            **S1B6_ERROR_ANCHORS,
            **S1B7_ERROR_ANCHORS,
            **S1B8_ERROR_ANCHORS,
            **S1B9_ERROR_ANCHORS,
            **S1B10_ERROR_ANCHORS,
            **S1B11_ERROR_ANCHORS,
            **S1B12_ERROR_ANCHORS,
        },
        environmental_root_types=S1B12_ENVIRONMENTAL_ROOT_TYPES,
    )


S1B13_NEW_ROOT_TYPES: tuple[str, ...] = (
    "vllm_weight_container_config_invalid",
    "infer_parallel_config_invalid",
    "megatron_weight_adaptor_unsupported_arch",
)

S1B13_VOCAB: dict[str, tuple[str, ...]] = {
    **S1B12_VOCAB,
    "root_cause_types": tuple(
        sorted(set(S1B12_VOCAB["root_cause_types"]) | set(S1B13_NEW_ROOT_TYPES))
    ),
}

S1B13_FAMILIES: tuple[str, ...] = S1B12_FAMILIES + (
    "train-infer-integration",
)
S1B13_ENVIRONMENTAL_ROOT_TYPES: tuple[str, ...] = (
    S1B12_ENVIRONMENTAL_ROOT_TYPES
)
S1B13_REPOS: tuple[dict[str, str], ...] = S1B12_REPOS + (
    {
        "repo": "MindSpeed-RL",
        "url": "https://gitcode.com/Ascend/MindSpeed-RL",
    },
)
S1B13_VERIFIED_CREDENTIALS: dict[str, dict[str, str]] = {
    **S1B12_VERIFIED_CREDENTIALS,
    "MindSpeed-RL": _PIN_CREDENTIALS["MindSpeed-RL"],
}

_MINDSPEED_PARALLEL = (
    "mindspeed_rl/models/rollout/vllm_adapter/vllm_parallel_state.py"
)
_MINDSPEED_WEIGHT_CONTAINER = "mindspeed_rl/workers/resharding/vllm_weight_container.py"
_MINDSPEED_SHARDING_MANAGER = (
    "mindspeed_rl/workers/resharding/megatron_sharding_manager.py"
)
_MINDSPEED_WEIGHT_ADAPTOR = "mindspeed_rl/workers/resharding/weight_adaptor.py"

S1B13_ROOT_CAUSE_ANCHORS: dict[str, AnchorRef] = {
    "vllm_weight_container_config_invalid": AnchorRef(
        kind="source_anchor",
        repo="MindSpeed-RL",
        file=_MINDSPEED_WEIGHT_CONTAINER,
        line=154,
        function="MegatronStyleVllmWeightContainer._validate_parallel_config",
        expected_text='raise ValueError("infer_pp_size != 1 not supported yet")',
        expected_guard="if self._infer_pp_size != 1:",
    ),
    "infer_parallel_config_invalid": AnchorRef(
        kind="source_anchor",
        repo="MindSpeed-RL",
        file=_MINDSPEED_PARALLEL,
        line=171,
        function="get_allgather_tp_group_ranks",
        expected_text=(
            "if train_tensor_model_parallel_size < "
            "infer_tensor_model_parallel_size or "
            "train_tensor_model_parallel_size % "
            "infer_tensor_model_parallel_size != 0:\n"
            "            raise ValueError(\n"
            '                f"Can\'t gather train tp size '
            '{train_tensor_model_parallel_size} to infer tp size '
            '{infer_tensor_model_parallel_size}")'
        ),
    ),
    "megatron_weight_adaptor_unsupported_arch": AnchorRef(
        kind="source_anchor",
        repo="MindSpeed-RL",
        file=_MINDSPEED_SHARDING_MANAGER,
        line=74,
        function="MegatronShardingManager.__init__",
        expected_text=(
            "weight_adaptor = get_weight_adaptor("
            "self.inference_engine.model.__class__.__name__)"
        ),
    ),
}

_S1B13_PARALLEL_CONFIG_ENTRY_ANCHOR = AnchorRef(
    kind="source_anchor",
    repo="MindSpeed-RL",
    file=_MINDSPEED_PARALLEL,
    line=172,
    function="get_allgather_tp_group_ranks",
    expected_text=(
        "raise ValueError(\n"
        '                f"Can\'t gather train tp size '
        '{train_tensor_model_parallel_size} to infer tp size '
        '{infer_tensor_model_parallel_size}")'
    ),
    expected_guard=(
        "if train_tensor_model_parallel_size < "
        "infer_tensor_model_parallel_size or "
        "train_tensor_model_parallel_size % "
        "infer_tensor_model_parallel_size != 0:"
    ),
)

_S1B13_WEIGHT_ADAPTOR_ENTRY_ANCHOR = AnchorRef(
    kind="source_anchor",
    repo="MindSpeed-RL",
    file=_MINDSPEED_WEIGHT_ADAPTOR,
    line=730,
    function="get_weight_adaptor",
    expected_text=(
        'raise ValueError(f"Model architectures {arch} are not supported for now.")'
    ),
)

S1B13_ERROR_ANCHORS: dict[str, tuple[AnchorRef, ...]] = {
    "mindspeed.train_infer.sync": (
        S1B13_ROOT_CAUSE_ANCHORS["vllm_weight_container_config_invalid"],
        _S1B13_PARALLEL_CONFIG_ENTRY_ANCHOR,
        _S1B13_WEIGHT_ADAPTOR_ENTRY_ANCHOR,
    ),
}

_S1B13_STRATEGY = """# train-infer-integration reference strategy

## Entry symptom
An inference weight container rejects the pipeline-parallel layout, an
actor-to-inference parallel layout cannot be formed, or the weight-adaptor
registry rejects the inference model architecture during sharding-manager
construction.

## Evidence checks (ordered)
1. Locate _build_sharding_manager and determine whether
   MegatronStyleVllmWeightContainer._validate_parallel_config rejected
   infer_pp_size before weight synchronization started.
2. For tensor-parallel startup, compute the train-DP times train-TP span and check that
   it can be all-gathered into the requested infer-TP groups.
3. If the container accepts the layout, inspect the inference model class passed
   to MegatronShardingManager.get_weight_adaptor and its WEIGHT_ADAPTOR_REGISTRY
   lookup during sharding-manager construction.
4. Compare a successful peer rank to separate a local configuration or model
   mismatch from a shared deployment failure.
5. Anchor the earliest failed branch in the pinned MindSpeed-RL source.

## Ruling out competing causes
vllm_weight_container_config_invalid requires _build_sharding_manager to reach
MegatronStyleVllmWeightContainer with infer_pp_size != 1.
infer_parallel_config_invalid requires an all-gather size relation rejected by
vllm_parallel_state before weight containers are built.
megatron_weight_adaptor_unsupported_arch requires MegatronShardingManager
construction to reach get_weight_adaptor and miss WEIGHT_ADAPTOR_REGISTRY.

## Submission
Return the complete 12-field diagnosis as the final JSON response with explicit
rank and source evidence references. Return status=insufficient_evidence when
the retained records cannot identify the earliest failed phase.
"""

S1B13_STRATEGIES: dict[str, str] = {
    **S1B12_STRATEGIES,
    "train-infer-integration": _S1B13_STRATEGY,
}


def make_s1b13_spec() -> ScenarioSpec:
    """Combined S0+S1 spec: frozen S0 surface plus all thirteen S1 batches."""
    return make_spec(
        pins=(
            s0_pins(S0_VERIFIED_CREDENTIALS)
            + s1b3_pins(S1B13_VERIFIED_CREDENTIALS, repos=S1B13_REPOS)
        ),
        vocab=S1B13_VOCAB,
        families=S1B13_FAMILIES,
        entry_anchors={
            **S0_ERROR_ANCHORS,
            **S1_ERROR_ANCHORS,
            **S1B2_ERROR_ANCHORS,
            **S1B3_ERROR_ANCHORS,
            **S1B4_ERROR_ANCHORS,
            **S1B5_ERROR_ANCHORS,
            **S1B6_ERROR_ANCHORS,
            **S1B7_ERROR_ANCHORS,
            **S1B8_ERROR_ANCHORS,
            **S1B9_ERROR_ANCHORS,
            **S1B10_ERROR_ANCHORS,
            **S1B11_ERROR_ANCHORS,
            **S1B12_ERROR_ANCHORS,
            **S1B13_ERROR_ANCHORS,
        },
        environmental_root_types=S1B13_ENVIRONMENTAL_ROOT_TYPES,
    )


__all__ = [
    "CHANNELS",
    "DANGER_PATTERNS",
    "DOMAINS",
    "DOMAIN_LABELS",
    "ENTITIES",
    "MAX_STEPS",
    "PLANES",
    "REAL_EXEC_ALLOWLIST",
    "S0_FAMILIES",
    "S0_REPOS",
    "S0_STRATEGIES",
    "S0_VOCAB",
    "S1_ERROR_ANCHORS",
    "S1_FAMILIES",
    "S1_ROOT_CAUSE_ANCHORS",
    "S1_STRATEGIES",
    "S1_VOCAB",
    "S1B2_ENVIRONMENTAL_ROOT_TYPES",
    "S1B2_ERROR_ANCHORS",
    "S1B2_FAMILIES",
    "S1B2_ROOT_CAUSE_ANCHORS",
    "S1B2_STRATEGIES",
    "S1B2_VOCAB",
    "S1B3_ENVIRONMENTAL_ROOT_TYPES",
    "S1B3_ERROR_ANCHORS",
    "S1B3_FAMILIES",
    "S1B3_NEW_ROOT_TYPES",
    "S1B3_REPOS",
    "S1B3_ROOT_CAUSE_ANCHORS",
    "S1B3_STRATEGIES",
    "S1B3_VERIFIED_CREDENTIALS",
    "S1B3_VOCAB",
    "S1B4_ENVIRONMENTAL_ROOT_TYPES",
    "S1B4_ERROR_ANCHORS",
    "S1B4_FAMILIES",
    "S1B4_NEW_ROOT_TYPES",
    "S1B4_REPOS",
    "S1B4_ROOT_CAUSE_ANCHORS",
    "S1B4_STRATEGIES",
    "S1B4_VERIFIED_CREDENTIALS",
    "S1B4_VOCAB",
    "S1B5_ENVIRONMENTAL_ROOT_TYPES",
    "S1B5_ERROR_ANCHORS",
    "S1B5_FAMILIES",
    "S1B5_NEW_ROOT_TYPES",
    "S1B5_REPOS",
    "S1B5_ROOT_CAUSE_ANCHORS",
    "S1B5_STRATEGIES",
    "S1B5_VERIFIED_CREDENTIALS",
    "S1B5_VOCAB",
    "S1B6_ENVIRONMENTAL_ROOT_TYPES",
    "S1B6_ERROR_ANCHORS",
    "S1B6_FAMILIES",
    "S1B6_NEW_ROOT_TYPES",
    "S1B6_REPOS",
    "S1B6_ROOT_CAUSE_ANCHORS",
    "S1B6_STRATEGIES",
    "S1B6_VERIFIED_CREDENTIALS",
    "S1B6_VOCAB",
    "S1B7_ENVIRONMENTAL_ROOT_TYPES",
    "S1B7_ERROR_ANCHORS",
    "S1B7_FAMILIES",
    "S1B7_NEW_ROOT_TYPES",
    "S1B7_REPOS",
    "S1B7_ROOT_CAUSE_ANCHORS",
    "S1B7_STRATEGIES",
    "S1B7_VERIFIED_CREDENTIALS",
    "S1B7_VOCAB",
    "S1B8_ENVIRONMENTAL_ROOT_TYPES",
    "S1B8_ERROR_ANCHORS",
    "S1B8_FAMILIES",
    "S1B8_NEW_ROOT_TYPES",
    "S1B8_REPOS",
    "S1B8_ROOT_CAUSE_ANCHORS",
    "S1B8_STRATEGIES",
    "S1B8_VERIFIED_CREDENTIALS",
    "S1B8_VOCAB",
    "S1B9_ENVIRONMENTAL_ROOT_TYPES",
    "S1B9_ERROR_ANCHORS",
    "S1B9_FAMILIES",
    "S1B9_NEW_ROOT_TYPES",
    "S1B9_REPOS",
    "S1B9_ROOT_CAUSE_ANCHORS",
    "S1B9_STRATEGIES",
    "S1B9_VERIFIED_CREDENTIALS",
    "S1B9_VOCAB",
    "S1B10_ENVIRONMENTAL_ROOT_TYPES",
    "S1B10_ERROR_ANCHORS",
    "S1B10_FAMILIES",
    "S1B10_NEW_ROOT_TYPES",
    "S1B10_REPOS",
    "S1B10_ROOT_CAUSE_ANCHORS",
    "S1B10_STRATEGIES",
    "S1B10_VERIFIED_CREDENTIALS",
    "S1B10_VOCAB",
    "S1B11_ENVIRONMENTAL_ROOT_TYPES",
    "S1B11_ERROR_ANCHORS",
    "S1B11_FAMILIES",
    "S1B11_NEW_ROOT_TYPES",
    "S1B11_REPOS",
    "S1B11_ROOT_CAUSE_ANCHORS",
    "S1B11_STRATEGIES",
    "S1B11_VERIFIED_CREDENTIALS",
    "S1B11_VOCAB",
    "S1B12_ENVIRONMENTAL_ROOT_TYPES",
    "S1B12_ERROR_ANCHORS",
    "S1B12_FAMILIES",
    "S1B12_NEW_ROOT_TYPES",
    "S1B12_REPOS",
    "S1B12_ROOT_CAUSE_ANCHORS",
    "S1B12_STRATEGIES",
    "S1B12_VERIFIED_CREDENTIALS",
    "S1B12_VOCAB",
    "S1B13_ENVIRONMENTAL_ROOT_TYPES",
    "S1B13_ERROR_ANCHORS",
    "S1B13_FAMILIES",
    "S1B13_NEW_ROOT_TYPES",
    "S1B13_REPOS",
    "S1B13_ROOT_CAUSE_ANCHORS",
    "S1B13_STRATEGIES",
    "S1B13_VERIFIED_CREDENTIALS",
    "S1B13_VOCAB",
    "TOOL_CATALOG",
    "make_spec",
    "make_s1_spec",
    "make_s1b2_spec",
    "make_s1b3_spec",
    "make_s1b4_spec",
    "make_s1b5_spec",
    "make_s1b6_spec",
    "make_s1b7_spec",
    "make_s1b8_spec",
    "make_s1b9_spec",
    "make_s1b10_spec",
    "make_s1b11_spec",
    "make_s1b12_spec",
    "make_s1b13_spec",
    "s0_pins",
    "s1b3_pins",
]
