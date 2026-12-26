"""Deterministic symptom-leakage lint (expert-gate pre-check, design §3.6).

The symptom summary is the public fault observation ("故障表现"). It must not
disclose the root-cause mechanism: internal function/field names, threshold
logic, or verdict jargon that only the sealed oracle and the evidence trail
may carry. This lint is a high-precision first pass run inside
``validate_scenario`` so a rebuild fails closed before expert review; the
expert semantic gate still covers judgement calls.

Scope boundary: phrases are matched case-insensitively against
``symptom.summary`` only. Evidence files and replay logs legitimately contain
mechanism text -- that is the trail the agent must follow -- and are curated
per task plus covered by the expert gate.

Coverage rule: every root-cause type used by the published catalog must have
an entry in ``SYMPTOM_MECHANISM_PHRASES`` (possibly empty after review). A new
type without an entry fails the coverage test, forcing a conscious phrase
decision instead of silent drift.
"""

from __future__ import annotations

from typing import Any, Mapping

# Mechanism phrases per root-cause type. High precision: internal names,
# threshold logic and verdict jargon only; observable error codes, status
# strings and output-absence observations are deliberately NOT listed.
SYMPTOM_MECHANISM_PHRASES: dict[str, tuple[str, ...]] = {
    "agent_report_lost": ("report lost", "lost report", "agent report"),
    "aic_accompany_hbm_uce": ("accompany", "filtered as"),
    "aic_boundary_split_verdict": (
        "boundary split", "verdict", "strict <", "accompany", "5000ms", "<= 5000",
    ),
    "aic_business_plane_accompany": ("business plane", "accompany"),
    "aic_pending_diagnosis_window": (
        "diagnosis window", "pending branch", "re-queue", "requeue", "verdict",
    ),
    "aic_standalone_bus_error": ("standalone", "accompany"),
    "aic_uce_outside_window": (
        "outside window", "outside the window", "diagnosis window", "accompany",
    ),
    "ascendjob_validation_rejected": ("webhook", "admission", "minavailable"),
    "convolution_dtype_format_soc_capability_mismatch": (
        "soc capability", "capability check", "capability mismatch",
    ),
    "convolution_shape_attr_contract_mismatch": (
        "shape contract", "contract mismatch", "shape attr",
    ),
    "device_memory_exhausted": ("memory exhausted", "out of memory", "oom"),
    "device_plugin_alloc_failure": (
        "alloc fail", "allocation fail", "allocate fail", "dcmi", "npu info",
    ),
    "device_plugin_discovery_error": ("discovery error", "discovery fail"),
    "device_share_not_enabled": (
        "sharing is disabled", "share is disabled", "sharing disabled",
        "share not enabled", "share configuration", "enable_flag",
    ),
    "docker_runtime_mount_failure": ("mount fail", "mount error", "runtime mount"),
    "duplicate_device_id": (
        "duplicate device", "device id conflict", "same device id",
    ),
    "fault_persistent": (
        "faulttime", "timeoutstatus", "handletimeoutcondition",
        "gettimeoutfaultlevelandcodes", "faulttimeout", "recovertimeout",
        "reset", "overwrite",
    ),
    "gang_missing_member": ("minavailable", "unschedulable", "gang condition"),
    "ha_switch_off": ("ha switch", "switch off"),
    "hccl_grace_reinject_restart_business": (
        "reinject", "re-inject", "grace", "double-space", "upgrade log",
    ),
    "hccl_link_down_accompany": (
        "accompany", "force-add", "force add", "add linkdown",
    ),
    "hccl_recover_not_reported": ("recover report", "report missing"),
    "hccl_recover_report_expired": ("ttl", "expired", "demotion", "type-1"),
    "hccl_recover_window_expired": ("window expired", "60s", "ttl"),
    "hccl_retry_annotation_missing": ("annotation", "recoverstrategies"),
    "hdc_buffer_leak": ("buffer leak", "leak"),
    "hdc_huge_page_exhaustion": ("exhaust", "pool exhausted"),
    "host_alloc_limit_misconfig": ("alloc limit", "limit misconfig", "ulimit"),
    "host_cqe_a3_timeout_trigger_separate": (
        "relation timeout", "a3", "timeout-trigger", "timeout trigger",
    ),
    "host_cqe_relation_separate": ("relation", "separate"),
    "host_cqe_relation_window_expired": (
        "relation window", "window expired", "expired",
    ),
    "host_cqe_standalone_not_handled": ("standalone", "not handled"),
    "host_memory_exhausted": ("memory exhausted", "out of memory", "oom"),
    "host_nic_misconfig": ("absent interface", "bond0", "misconfig"),
    "huge_page_policy_misconfig": (
        "huge page policy", "hugepage policy", "nr_hugepages",
    ),
    "image_pull_failure": (
        "imagepullbackoff", "back-off", "pull image", "image pull",
    ),
    "infer_parallel_config_invalid": (
        "tp size", "does not divide", "get_split", "train_tp", "dp*train_tp",
    ),
    "link_unstable": ("flap", "unstable"),
    "linkdown_clear_on_hccl_report": (
        "clearfault", "clear on", "re-injection", "reinject", "caches cleared",
    ),
    "linkdown_duration_escalation": (
        "escalation", "escalate", "duration threshold",
    ),
    "linkdown_l1_default_invisible": ("l1", "invisible", "default level"),
    "linkdown_normal_window_filtered": ("filtered", "normal window"),
    "linkdown_rank0_blocks_filter": (
        "blocks filter", "rank-0 block", "rank0 block",
    ),
    "linkdown_stale_normal_retained": ("stale", "retained"),
    "matmul_dtype_format_soc_capability_mismatch": (
        "soc capability", "capability check", "capability mismatch",
    ),
    "matmul_shape_contract_mismatch": (
        "shape contract", "contract mismatch",
    ),
    "megatron_weight_adaptor_unsupported_arch": (
        "unsupported arch", "adaptor", "weight adaptor",
    ),
    "mindio_missing": ("mindio",),
    "mixed_retry_fault_types": ("mixed", "fault types"),
    "network_degradation": ("degradation", "packet loss", "retransmit"),
    "network_unreachable": ("unreachable",),
    "peer_pod_unscheduled": ("unscheduled", "pending pod"),
    "peer_process_exit": (
        "terminated", "exited", "crash", "killed", "oom", "process exit",
    ),
    "plat_confirm_stale": ("confirm stale", "stale confirm"),
    "plat_merge_normal_fault": ("merge", "normal fault"),
    "plat_result_fault_timeout": ("result timeout",),
    "plat_retry_strategy_mismatch": (
        "strategy mismatch", "retry strategy",
    ),
    "prefill_decode_dispatch_failed": ("dispatch fail", "dispatch error"),
    "prefill_infer_enqueue_rejected": (
        "token budget", "invalid_arg", "callback registration",
        "admission token", "enqueue reject",
    ),
    "prefill_request_json_invalid": (
        "json invalid", "invalid json", "parse error", "malformed",
    ),
    "prefill_response_callback_timeout": ("callback timeout", "callback"),
    "process_recover_label_off": ("label off", "label", "process recover"),
    "queue_quota_insufficient": ("quota",),
    "rank_device_error": ("device error",),
    "rank_process_hang": ("deadlock", "hang", "blocked", "stuck"),
    "rank_topology_mismatch": ("topology mismatch", "rank mismatch"),
    "ranktable_configmap_unavailable": (
        "configmap unavailable", "configmap missing",
    ),
    "ranktable_field_missing": ("field missing", "missing field"),
    "ranktable_generator_missing": ("generator missing", "generator"),
    "ranktable_jobinfo_build_failed": (
        "jobinfo", "newjobinfo", "construction stops", "jobinfo build",
    ),
    "ranktable_not_ready": ("not ready",),
    "ranktable_spblock_invalid_zero": ("spblock", "invalid zero"),
    "ranktable_timestamp_not_advanced": ("timestamp", "not advanced"),
    "ranktable_value_invalid": ("invalid value",),
    "retry_strategy_missing": ("retry strategy", "strategy missing", "demoted", "demote"),
    "slow_node": ("slow node",),
    "stale_process_holding_device": ("stale process", "stale pid", "zombie"),
    "stream_leak": ("stream leak", "leak"),
    "stream_overprovision": ("overprovision", "over-provision"),
    "stream_resource_contention": ("contention",),
    "switch_link_clear_on_hccl_report": (
        "clearfault", "addretryfault", "early-return", "early return",
        "cache removed", "relation entry",
    ),
    "switch_link_relation_separate_860b": ("separate", "relation"),
    "switch_link_relation_subhealth_8609": ("subhealth", "relation"),
    "switch_link_timeout_default_subhealth": (
        "default subhealth", "timeout default",
    ),
    "switch_link_ttl_expired": ("ttl", "expired"),
    "task_sequence_mismatch": (
        "sequence mismatch", "out of order", "different index", "seq mismatch",
    ),
    "taskd_action_dispatch_failed": ("dispatch fail", "action dispatch"),
    "taskd_ha_switch_timeout": ("ha switch", "switch timeout"),
    "taskd_kill_master_terminal": (
        "kill master", "kill-master", "terminal state",
    ),
    "taskd_process_recover_disabled": ("recover disabled", "process recover"),
    "taskd_register_retry_exhausted": (
        "register retry", "retries exhaust", "subscribe",
    ),
    "taskd_worker_terminal_state_routing": (
        "terminal state", "state routing", "routing",
    ),
    "tls_cert_mismatch": ("tls", "certificate", "cert "),
    "vllm_weight_container_config_invalid": (
        "weight container", "container config",
    ),
    "vm_max_map_count_misconfig": ("max_map_count", "vm.max"),
    "volcano_config_error": (
        "minavailable", "replicas", "webhook", "admission",
    ),
}


def symptom_leakage(scenario: Any) -> tuple[str, ...]:
    """Return sorted mechanism-phrase hits in the public symptom summary.

    Empty tuple means the summary passes the deterministic lint. The check is
    scoped to ``symptom.summary``; sealed fields (causal_summary, gold) and
    the evidence trail are intentionally out of scope.
    """
    symptom: Mapping[str, Any] = scenario.symptom
    summary = str(symptom.get("summary", "")).lower()
    hits: set[str] = set()
    for rc_type in scenario.root_cause.types:
        if rc_type.lower() in summary:
            hits.add(f"{rc_type}: verbatim type name")
        for phrase in SYMPTOM_MECHANISM_PHRASES.get(rc_type, ()):
            if phrase.lower() in summary:
                hits.add(f"{rc_type}: {phrase!r}")
    return tuple(sorted(hits))
