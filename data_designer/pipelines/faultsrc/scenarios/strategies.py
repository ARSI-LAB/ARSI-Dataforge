"""Audit-only reference diagnosis strategies for the frozen scenario families.

The playbooks use only public task evidence. They never rely
on sealed removed artifacts, which are answers rather than diagnosis inputs.
"""

from __future__ import annotations

from typing import Mapping

from data_designer.pipelines.faultsrc.package import (
    FAULTSRC_FINAL_RESPONSE_CONTRACT,
    FAULTSRC_FINAL_RESPONSE_RULE,
)


_FROZEN_FINAL_RESPONSE_CONTRACT = """
## Conclusion and frozen final-response contract

""" + FAULTSRC_FINAL_RESPONSE_CONTRACT + """
""" + FAULTSRC_FINAL_RESPONSE_RULE + """
Use exactly these 12 fields: `schema_version`, `task_id`, `status`,
`root_cause_types`,
`root_cause_targets`, `domains`, `locations`, `evidence_refs`,
`causal_summary`, `competing_causes`, `requested_observations`, and
`confidence`. Set `schema_version` to `faultsrc-diagnosis-v1` and `task_id` to
the current scenario ID. `schema_version` and `task_id` are required identity
fields, but no field may be added or omitted.

For a supported conclusion, set `status="concluded"`; select the root-cause
type only from the family branches above, use the implicated rank/operator as
the target, and take domains and locations from the public task vocabulary and
evidence. Put the supporting catalog IDs, not filenames, in `evidence_refs`.
Leave `competing_causes` and `requested_observations` empty. For a genuinely
underdetermined case, set `status="insufficient_evidence"`; leave
`root_cause_types`, `root_cause_targets`, `domains`, and `locations` empty and
fill `competing_causes` and `requested_observations` with the specific missing
discriminators. In both forms, write a factual `causal_summary` and a numeric
`confidence` calibrated to the public evidence.

The canonical wire form is JSON with lexicographically sorted keys, 2-space
indentation, every list value sorted lexicographically, and exactly one
trailing newline. Preserve this form even for empty lists.

The frozen scoring contract is:

| Task shape | Field | Weight | Comparison |
| --- | --- | ---: | --- |
| identifiable | `status` | 1 | exact |
| identifiable | `root_cause_types` | 3 | set |
| identifiable | `root_cause_targets` | 2 | set |
| identifiable | `domains` | 1 | set |
| identifiable | `locations` | 1 | set |
| identifiable | `evidence_refs` | 2 | set |
| ambiguous | `status` | 2 | exact |
| ambiguous | `competing_causes` | 3 | set |
| ambiguous | `requested_observations` | 3 | set |
| ambiguous | `evidence_refs` | 2 | set |

The pass score is `0.7`. On identifiable tasks the `insufficient_evidence`
abstain configuration has floor `0.25`, so abstention is not a substitute for
a supported diagnosis. The root-cause dependency gate is fail-closed: when
`root_cause_types` scores zero, `status`, `root_cause_targets`, `domains`,
`locations`, and `evidence_refs` are also scored zero. Check the root type
before spending effort on dependent fields.
"""


def _strategy(playbook: str) -> str:
    """Attach the common wire/scoring contract to a family-specific playbook."""
    return (
        playbook.rstrip()
        + "\n\n"
        + _FROZEN_FINAL_RESPONSE_CONTRACT.strip()
        + "\n"
    )


_FROZEN_STRATEGIES: Mapping[str, str] = {
    "build-handshake": _strategy("""
# build-handshake reference diagnosis strategy

## Symptom recognition

- `EI0006` is the socket link-establishment timeout. The important shape is a
  timeout burst on surviving ranks with one rank silent or absent.
- `EI0016` is an immediate TLS consistency rejection during communicator init,
  not a 120-second link timeout. Processes can all be alive.
- `EI0015` is a root-info/topo-exchange connection timeout. Separate a missing
  or late process from a live but unreachable endpoint and from ranktable
  validation, which belongs to `ranktable-config`.

## Evidence walk

1. Start with `rank-0.plog`, the failing rank's plog, and `entry-times.log`
   in the task logs directory. Compare the rank summaries for
   `fault.hccl.ei0006.001`, `fault.hccl.ei0016.002`, and
   `fault.hccl.ei0015.003` to separate silent, config-error, and
   connect-timeout shapes. For a late join, inspect
   `fault.hccl.ei0015.004`; for a vanished peer, inspect
   `fault.hccl.ei0015.005`.
2. Establish process state before blaming the network. Read `pod-status.yaml`
   for a terminated phase/exit code, `proc-snapshot.log` for a process missing
   at the timeout, and `ranktable.json` to map the absent rank to its node and
   device. An empty handshake log is evidence only when paired with this state.
3. For EI0016, compare `rank-0.tls-config` and `rank-1.tls-config`, then check
   `entry-times.log` for communicator init on both ranks and `rank-0.plog` for
   the early EI0016 rejection. The recorded `hccn_tool -i 0 -tls -g` output is
   the device NIC switch state; do not substitute a host environment guess.
4. For EI0015, compare per-rank init timestamps in `entry-times.log` with the
   budget in `env.dump`. Read `nic-config.log` for `HCCL_SOCKET_IFNAME` versus
   actual interfaces and `probe.log` for port-level reachability, local link
   state, and a healthy control channel such as SSH.

## Discrimination

- `peer_process_exit` requires a terminated pod/process or a process absent at
  the timeout plus the corresponding handshake absence. It differs from
  `peer_pod_unscheduled`, which never acquired a running process or termination
  exit record, and from `network_unreachable`, where both endpoints issued init
  and remain alive.
- `tls_cert_mismatch` requires EI0016 and inconsistent per-rank device TLS
  switch states. Live init records and rejection before link establishment
  exclude `peer_process_exit` and the usual EI0006/EI0015 timeout path.
- `network_unreachable` requires timely init on the ranks, correct NIC names,
  and a failed probe to the root server port while endpoint health/control
  probes remain good. If the configured interface is absent or wrong, use
  `host_nic_misconfig`; if a rank merely arrives late, use `slow_node`.
- `slow_node` is supported by a live rank whose communicator init timestamp is
  later than its peers by more than the configured `HCCL_CONNECT_TIMEOUT`
  budget. A missing process is not a slow node.

## Ambiguity path

No build-handshake task is constructed as ambiguous. Do not guess between
`peer_process_exit`, `peer_pod_unscheduled`, `slow_node`, and
`network_unreachable` if both process state and reachability/timing evidence
are absent. In that situation use `insufficient_evidence`, name only the still
viable causes, and request the exact pod/process snapshot, per-rank init log,
or port probe needed to separate them.
"""),
    "cluster-attach": _strategy("""
# cluster-attach reference diagnosis strategy

## Symptom recognition

The job-level and container-init cases have no HCCL entry code:
zero advertised devices, a running container without driver mounts, or job
admission rejection before pods exist. The operator-control cases share entry code
`ascend-operator.ranktable.control` and fail at distinct stages of AscendJob
validation, jobinfo construction, generator lookup, ConfigMap access,
superpod grouping, or observer reload.

## Evidence walk

1. For device discovery, inspect the rank summary for `fault.dp.lw.001`; read
   `node-a.allocatable`, `device-plugin.log`, and `podgroup.yaml` in that order
   to connect ListAndWatch restarts to zero allocatable NPU and no-fit pending.
2. For a running container without a device, inspect the rank summary for
   `fault.adr.mnt.001`; compare `node-a.allocatable` with
   `container-mounts.log` and `runtime-hook.log`. For submission rejection, run
   the rank summary query for `fault.vc.cfg.001` and read
   `vcjob-admission.log` together with the no-worker-pods absence record.
3. For operator control failures, inspect the rank summary for
   `fault.mindcluster.opctl.001` through the specific current task ID. Read
   `ascend-operator.log` and `ascendjob-status.yaml` first to
   locate validation versus later stages. Then inspect only the relevant
   stage records: `jobinfo.txt` and `pod-assignments.txt` for construction;
   `generator-trace.txt` and `configmap-state.yaml` for registration;
   `configmap-state.txt` and `configmap-listing.yaml` for lookup.
4. For grouping, compare `job-annotations.yaml`, `superpod-rendering.txt`, and
   `superpod-sequence.txt`. For stale propagation, compare
   `configmap-snapshots.txt`, `task-observer.log`, and `ascend-operator.log`.
   Compare the rank summaries for `fault.mindcluster.opctl.005` and
   `fault.mindcluster.opctl.006` to confirm the collapsed
   group versus changed-content/version-zero signatures.

## Discrimination

- `device_plugin_discovery_error`: capacity exists but allocatable is zero,
  ListAndWatch repeatedly restarts before publishing devices, and the PodGroup
  has no fit node. `device_plugin_alloc_failure` instead occurs after a pod was
  scheduled and has an Allocate error.
- `docker_runtime_mount_failure`: the node advertises NPUs and the container is
  running, but driver/device mounts are absent and the hook reports empty
  `ASCEND_VISIBLE_DEVICES`. This non-fatal empty-device path differs from
  discovery failure and from an in-container `rank_device_error`.
- `volcano_config_error`: the admission webhook rejects an invalid job/queue
  specification before any pod exists. A live job rejected later for
  `queue_quota_insufficient`, or an unscheduled member
  (`peer_pod_unscheduled`), has different evidence.
- `ascendjob_validation_rejected`: `validateJob` fails and the AscendJob is
  failed before a generator or ranktable artifact exists.
- `ranktable_jobinfo_build_failed`: validation has passed but `newJobInfo`
  stops at the first incomplete rank/device assignment; `genRankTable` is never
  called. Use the assignment matrix rather than blaming the ConfigMap.
- `ranktable_generator_missing`: jobinfo succeeds and framework detection finds
  no registered generator. A ConfigMap may exist without `hccl.json`; the key
  discriminator is missing registration after successful jobinfo.
- `ranktable_configmap_unavailable`: a generator exists but the ConfigMap Get
  or listing fails, so `hccl.json` is not written. This differs from an
  existing ConfigMap whose content or version is wrong.
 - `ranktable_spblock_invalid_zero`: the AscendJob sp-block annotation is invalid
   on `ascendjob/train-job`; the ascend-operator `GetSpBlock` path converts the
   parse error to zero and every rank collapses into logical superpod 0. The
   location is `node-b/rank-3/process`, not the cluster control plane. No
   jobinfo or generator failure is needed for this silent rendering fault.
- `ranktable_timestamp_not_advanced`: `hccl.json` content digest changes while
  the ConfigMap version remains zero and the task observer defers reload. This
  is not an unavailable ConfigMap or absent generator.

## Ambiguity path

No cluster-attach task is constructed as ambiguous. If the stage cannot be
established because both operator logs and object state are missing, abstain
with the plausible stage-specific causes and request the missing AscendJob
condition, generator trace, ConfigMap Get result, or observer/version snapshot;
do not collapse all ranktable-control failures into a generic configuration
error.
"""),
    "device-link": _strategy("""
# device-link reference diagnosis strategy

## Symptom recognition

- `EL0020` appears at device open when another container/process occupies the
  device. Sharing disabled and a stale owner are competing explanations, and
  one task deliberately lacks the observations needed to choose.
- `EL0018` appears during HDC server creation/allocation. System RAM exhaustion,
  an HDC buffer leak, and reserved huge-page exhaustion share the entry code
  but have different ownership and time-series evidence.

## Evidence walk

1. Compare the rank summaries for `fault.driver.el0020.001` and
   `fault.driver.el0020.002` for the two identifiable EL0020 shapes. Read the
   failing `rank-0.plog`/`rank-1.plog`, then
   `container-bindings.txt`, `device-share-config.txt`, `process-status.txt`,
   and `device-proc-status.txt` as applicable. Check live container count,
   device-share enablement, `EOWNERDEAD`, and orphan PID ownership rather than
   treating any other PID as stale.
2. Inspect the rank summary for `fault.driver.el0020.003`; note that
   `rank-2.plog` and `device-proc-status.txt` prove occupancy, while the
   absence catalog entries say the sharing flag and full start-time inventory
   were not retained.
3. For EL0018, compare the rank summaries for `fault.driver.el0018.001`,
   `fault.driver.el0018.002`, and `fault.driver.el0018.003`. Read
   `host-meminfo.txt` and
   `host-hugepage-info.txt` for normal versus huge pages, `hdc-mem-stats.txt`
   for alloc/free trends, and `npu-smi-memory.txt` when available to exclude
   device HBM exhaustion.

## Discrimination

- `device_share_not_enabled`: two live containers are bound to one device, both
  processes remain alive, sharing is explicitly disabled, and there is no
  `EOWNERDEAD`/exited-master record. Do not select it from occupancy alone when
  the share flag is missing.
- `stale_process_holding_device`: an orphan process still holds the device and
  `EOWNERDEAD` or the prior master exit is recorded, with no second live
  container explanation. A full process start-time inventory distinguishes the
  stale owner from a legitimate current sharer.
- `host_memory_exhausted`: system `MemFree` and normal pages are exhausted, HDC
  alloc/free accounting is balanced, and device HBM is healthy. This is not a
  huge-only pool problem when normal pages are also low.
- `hdc_buffer_leak`: this job's HDC allocations grow without matching frees and
  host free memory declines with that imbalance; no external host consumer
  explains the trend. Balanced HDC stats reject this branch.
- `hdc_huge_page_exhaustion`: reserved huge pages account for missing RAM and
  the huge pool is exhausted, HDC accounting is balanced, and no external
  large-RSS process explains it. Peer asymmetry supports the node-local pool
  diagnosis but is not sufficient by itself.

## Ambiguity path

For `fault.driver.el0020.003`, occupancy is the only positive discriminator.
Submit `status="insufficient_evidence"` with competing causes
`device_share_not_enabled` and `stale_process_holding_device`, and requested
observations `device-share status query` and
`full process inventory with start times`. Keep all four root/target/domain/
location lists empty. Use the EL0020 plog, occupancy record, and the two
absence-signal entries to explain the uncertainty, but use only
`ev.rank2.el0020` and `ev.rank2.occupied` as evidence refs. Do not infer the
gold root from the fact that other EL0020 tasks are solvable.
"""),
    "execution-sync": _strategy("""
# execution-sync reference diagnosis strategy

## Symptom recognition

All four tasks enter through `EI0002`, a Notify Wait/collective timeout. The
useful shape is what the non-reporting rank is doing: no progress while alive,
a different collective sequence, link errors, or continued but slow progress.
The last shape is intentionally not identifiable from the retained evidence.

## Evidence walk

1. Inspect the rank summary for `fault.hccl.ei0002.001` and read `peers.plog`,
   `rank-2.heartbeat`, and the no-error-CQE absence entry. Distinguish process
  liveness from task progress.
2. Inspect the rank summary for `fault.hccl.ei0002.002`; align
   `rank-0.task-seq` and
   `rank-1.task-seq` at the failing collective index and compare the actual
   operation/order, not just the numeric index.
3. Inspect the rank summary for `fault.hccl.ei0002.003`; read `rank-2.cqe`,
   `rank-2.link-counters`, `rank-2.task-seq`, `peers.heartbeat`, and
   `peers.plog`. Confirm network retransmit/link-flap semantics and peer
   liveness before naming a link cause.
4. Inspect the rank summary for `fault.hccl.ei0002.004`; read
   `rank-2.task-seq` for
   slow but continuing tasks, `peers.plog`, and the no-error-CQE record. Notice
   that no device-utilization, link-counter, or peer-state discriminator is
   retained.

## Discrimination

- `rank_process_hang`: heartbeat proves the process is alive but task progress
  stops, and no error CQE supports `rank_device_error`. If operation sequences
  differ, prefer `task_sequence_mismatch` instead.
- `task_sequence_mismatch`: all ranks can be alive and time out at one index,
  but per-rank task sequences show different collectives/order at that index.
  A uniformly slow rank with the same sequence is not this cause.
- `link_unstable`: error CQE has network retransmit semantics, link counters
  show flaps, task completion stops on the affected rank, and peer heartbeats
  rule out `peer_process_exit`. Do not relabel this as `rank_device_error`
  without device-fault evidence.
- `slow_node`, `network_degradation`, and `link_unstable` remain competitors in
  the slow-progress task. Slow task durations alone cannot distinguish device
  slowness from a degraded network or an unstable link.

## Ambiguity path

For `fault.hccl.ei0002.004`, submit `status="insufficient_evidence"` rather
than `slow_node`. Set `competing_causes` to `link_unstable`,
`network_degradation`, and `slow_node`; set `requested_observations` to
`per-rank device utilization`, `link counter dump`, `degraded network`,
`per-rank task sequence and operator order`,
`per-rank operator parameter dump`, and `per-rank operator issue timestamps`.
Use `ev.peers.ei0002`, `ev.rank2.no_cqe`, and `ev.rank2.slow_tasks` as evidence
refs, and leave root types, targets, domains, and locations empty.
"""),
    "fault-recovery": _strategy("""
# fault-recovery reference diagnosis strategy

## Symptom recognition

This family is a set of recovery-protocol diagnoses, not one generic fault
code. Entry codes are `8C1F8608` (device CQE recovery), `80E01801` (UCE retry),
`8C1F860B` (HCCL retry), `80C98009` (AIC accompany filtering), `81078603`
(device link-down), `[0x08520003,na,L2,na]` (switch link-down), `4C1F8608`
(Host CQE relation), and `taskd.recovery.flow` (taskd state machine). First
identify the protocol stage; identical exit/SubHealth outcomes can have
different root causes.

## Evidence walk

1. Always anchor the event in the current fault ConfigMap. Use
   `fault-cm.yaml` for device faults and the task-specific rank summary view.
   Concrete batch anchors are `fault.mindcluster.cqe8608.001`,
   `fault.mindcluster.uce1801.004`, `fault.mindcluster.hccl860b.005`,
   `fault.mindcluster.aic8009.006`, `fault.mindcluster.ld8603.004`,
   `fault.mindcluster.swld0852.001`, `fault.mindcluster.hostcqe4c1f.002`, and
   `fault.mindcluster.taskdflow.003`.
2. For 8C1F8608, read `clusterd.log` and `taskd.log` after `fault-cm.yaml`.
   Establish whether mindio import, recovery-enable init, HA switch checking,
   ranktable wait, fault-disappear retries, or worker strategy reporting was
   reached. Use the timeout values and absence records to locate the first
   failed stage.
3. For 80E01801, inspect `recover-strategy-config.yaml` or
   `mindx-recover-strategy.yaml` and then `clusterd.log`. Follow flush/cache,
   retry demotion, platform confirm-fault, result-fault wait, and merged fault
   type in order. Compare mixed ConfigMap codes and platform strategy instead
   of treating every demotion as missing configuration.
4. For 8C1F860B, read `recover-report-status.txt`, `pg-annotation.yaml`, and
   `clusterd.log`. Align FaultTime, RecoverTime, current time, both 10-second
   windows, the 60-second report TTL, grpcFormat type, link-down presence, and
   any restartBusiness re-injection.
5. For 80C98009 and 81078603, correlate `fault-cm.yaml`,
   `device-cm-processed.txt`, `clusterd.log`, `device-plugin.log`,
   `recover-report-status.txt`, `fault-duration-config.yaml`, and
   `job-retry-policy.txt` as present. Compare AIC/UCE or link-down timestamps,
   verdict logs, processed retention, and per-code fault level. For switch
   faults use `switch-fault-cm.yaml`, `device-fault-cm.yaml`, `retry-cache.txt`,
   `relation-result.txt`, and the available relation/timeout config.
6. For 4C1F8608, read `host-cqe-device-cm.yaml`, `host-cqe-timing.json`,
   `relation-result.txt`, `relation-fault-customization.json`, and
   `device-plugin-fault-defaults.json`. For taskd, read `taskd.log` or
   `taskd-master.log`, then `owner-state.txt`, `ha-switch.txt`,
   `action-registry.json`, `msrun-master.log`, `process-state.json`,
   `worker-state.trace`, or `state-routing.txt` according to the reached state.

## Discrimination: 8C1F8608 recovery setup and completion

- `process_recover_label_off`: recovery init starts but clusterd rejects the
  disabled ProcessRecoverEnable setting with 403; taskd stops before HA check.
  This differs from `mindio_missing`, which returns before gRPC init, and from
  `ha_switch_off`, which occurs after successful init.
- `ha_switch_off`: recover init succeeds, HA checking starts, the switch stays
  off beyond 600 seconds, and the controller is destroyed without a mindio
  import warning or recovery-enable rejection.
- `mindio_missing`: the mindio import warning precedes an early return; there
  is no process-recover gRPC init start and therefore no clusterd rejection.
- `ranktable_not_ready`: recovery starts but ranktable wait fails immediately
  and the chosen strategy exits. Do not confuse it with a 300-second ranktable
  timeout, persistent-fault retry exhaustion, or report timeout.
- `fault_persistent`: repeated ConfigMap snapshots at the 3-second check period
  keep the same fault, fault-disappear retries/timeouts exhaust, and recovery
  exits without a ranktable failure.
- `agent_report_lost`: worker connection checks fail, no chosen strategy is
  reported within 900 seconds, and clusterd clears the fault then enqueues
  kill-master without a recovery strategy.

## Discrimination: 80E01801 UCE retry

- `retry_strategy_missing`: retry configuration/case is absent and the UCE is
  demoted to normal handling without platform confirmation.
- `plat_retry_strategy_mismatch`: platform interaction does occur, but the
  mindx recover strategy and platform-confirmed strategy disagree, causing
  demotion despite configuration.
- `mixed_retry_fault_types`: the retry cache contains different retry fault
  types, such as 80E01801 plus 8C1F860B, so a configured retry is demoted.
- `plat_result_fault_timeout`: retry survives flush but result-fault wait
  exceeds the 300-second budget (the scenario records 303 seconds) before any
  platform confirm strategy arrives.
- `plat_merge_normal_fault`: the platform result merges a normal type-1 fault;
  retry is aborted and the UCE retry case is not entered.
- `plat_confirm_stale`: a stale confirm-fault annotation blocks update before
  result-fault wait begins. This stage distinction separates it from a result
  timeout or merged normal fault.

## Discrimination: 8C1F860B HCCL retry

- `hccl_recover_not_reported`: JobNotRecover persists, retry annotation is
  present, grpcFormat remains type 1, and no type-2 grant/retry case occurs.
- `hccl_recover_window_expired`: recover exists but is late; both
  RecoverTime-FaultTime and currentTime-RecoverTime miss their 10-second
  windows, with retry annotation otherwise present.
- `hccl_retry_annotation_missing`: recover is prompt but RecoverStrategies
  lacks retry, producing type-1 normal handling despite timely reporting.
- `hccl_grace_reinject_restart_business`: filter changes to cannot-filter after
  the grace window and the processor upgrades/re-injects restartBusiness with
  an HCCL error, without link-down or TTL deletion.
- `hccl_recover_report_expired`: a prompt but incomplete recover report is TTL
  deleted after 61 seconds (>60), grpcFormat goes 2 -> 1, and no fault upgrade
  or HCCL re-injection occurs.
- `hccl_link_down_accompany`: same-node 81078603 populates linkdownDevice and a
  link-down error is force-added while business-restart upgrade is suppressed.

## Discrimination: 80C98009 AIC accompany

- `aic_accompany_hbm_uce`: UCE 80E01801 occurs within the 5-second accompany
  window, clusterd logs the filter verdict, and processed CM retains UCE but
  removes AIC.
- `aic_standalone_bus_error`: no UCE exists, the verdict uses the sentinel UCE
  time/cannot-filter path, and AIC remains after the diagnosis window.
- `aic_uce_outside_window`: a real UCE exists but is outside 5 seconds (the
  scenario uses 8 seconds), so both faults remain and the verdict cannot filter.
- `aic_boundary_split_verdict`: the delta is exactly 5000 ms; device-plugin's
  strict-boundary report and clusterd's inclusive filter disagree, with queuing
  active and AIC removed from processed CM. Use both component logs, not just
  one side's verdict.
- `aic_business_plane_accompany`: no UCE code is in the control-plane CM, but a
  business-plane recover report is within 5 seconds and clusterd filters AIC.
- `aic_pending_diagnosis_window`: the snapshot is younger than 5 seconds and
  neither verdict has appeared. This is the constructed ambiguous case below,
  not proof of standalone or business-plane accompany.

## Discrimination: 81078603 device link-down

- `linkdown_l1_default_invisible`: the code remains NotHandleFault under an
  empty FaultDuration customization, no retry verdict/force-add occurs, and the
  device stays available.
- `linkdown_duration_escalation`: device-plugin timeout Debugf and FaultDuration
  config show that CM faultTime is the escalation moment, not the original
  alarm time (the scenario gap is 65 seconds), before normal-window filtering.
- `linkdown_clear_on_hccl_report`: a FaultType=2 HCCL recover report clears
  retry caches; cannot-filter-retry appears without addRetryFault or link-down
  re-injection, and both current faults remain.
- `linkdown_normal_window_filtered`: a non-rank-0 fresh fault (30 seconds) is
  inside the 60-second in-place window, filter-normal fires, and processed CM
  removes it without a recover report.
- `linkdown_rank0_blocks_filter`: the fault is equally fresh but rank-0 causes
  cannot-filter-normal before the window check, so it remains.
- `linkdown_stale_normal_retained`: a non-rank-0 fault is 90 seconds old,
  outside the 60-second window, and cannot-filter-normal retains it.

## Discrimination: switch link-down, Host CQE, and taskd

- `switch_link_ttl_expired`: cached switch link-down exceeds the 180-second
  retry TTL but is below the 300-second relation timeout and has no current
  relation trigger, so cache eviction occurs without a relation result.
- `switch_link_clear_on_hccl_report`: a current device FaultType=2 report clears
  the previous switch cache and addRetryFault returns early even though the
  current switch CM supplies no relation.
- `switch_link_relation_subhealth_8609`: current 8C1F8609 device trigger plus
  current switch link-down executes the configured SubHealth relation; check
  NodeStatus and CardUnHealthy exclusion in the result.
- `switch_link_relation_separate_860b`: current 8C1F860B trigger plus switch
  link-down executes Separate and removes the processing code next cycle.
- `switch_link_timeout_default_subhealth`: neither relation trigger exists and
  fault age exceeds 300 seconds (the scenario uses 330), so the configured
  timeout default yields SubHealth rather than TTL-only eviction.
- `host_cqe_relation_separate`: current Host CQE and 81078603 relation inputs
  use the normal non-A3 TriggerFault path and execute Separate despite both
  being NotHandleFault by default.
- `host_cqe_a3_timeout_trigger_separate`: an A3 job stores Host CQE in
  TMOutTriggerFault and its delta is inside DealMaxTime, so delayed timeout
  trigger still executes Separate.
- `host_cqe_relation_window_expired`: Host CQE and link-down coexist but their
  delta is outside DealMaxTime; the timeout-trigger entry is removed and node
  strategy remains unchanged.
- `host_cqe_standalone_not_handled`: no 81078603 relation exists, no relation
  table matches, and the device-plugin default remains NotHandleFault.
- `taskd_process_recover_disabled`: taskd Init returns 403, controller
  initialization stays stopped, and ownership transitions to pod-scheduler.
- `taskd_ha_switch_timeout`: recover init succeeds but HA switch checking
  reaches 600 seconds, destroys the controller, and never starts register.
- `taskd_register_retry_exhausted`: three register attempts exhaust before
  subscribe, which then starts with indeterminate ownership.
- `taskd_action_dispatch_failed`: dispatch receives `drain_rank`, the action
  registry does not contain it, and the listener continues after the error.
- `taskd_kill_master_terminal`: killMaster reaches the master, workers/controller
  are destroyed, and the master exits terminally with code 1.
- `taskd_worker_terminal_state_routing`: worker-state and state-routing records
  distinguish FAILED with a fault-rank report, UNHEALTHY without an additional
  fault process, SUCCEEDED success, and control-stop exit paths.

## Ambiguity path

Only `fault.mindcluster.aic8009.006` is constructed as ambiguous in this
family. Its fresh AIC-only snapshot and absent verdicts do not prove a final
filter result. Submit `status="insufficient_evidence"` with competing causes
`aic_accompany_hbm_uce`, `aic_business_plane_accompany`, and
`aic_standalone_bus_error`. Request exactly
`UCE 80E01801 occurrence within +/-5s of the AIC fault on node-a/device-1` and
`next-cycle clusterd uce-accompany verdict log after the 5s window`.
Use `ev.rank1.config_p`, `ev.rank1.fault_cm`, `ev.rank1.never_recovered`, and
`ev.rank1.processed` as evidence refs. Leave root types, targets, domains, and
locations empty. Other recovery tasks are solvable only after using their
stage, timing, and absence discriminators; do not abstain merely because
several causes share an exit outcome.
"""),
    "gang-partial-start": _strategy("""
# gang-partial-start reference diagnosis strategy

## Symptom recognition

All three tasks expose `EI0006` on ranks that did start while one or more gang
members stay silent. The HCCL timeout is downstream evidence, not the root.
Determine whether the missing member was rejected by quota, scheduled but
failed device allocation, or scheduled but never obtained its image.

## Evidence walk

1. Inspect the rank summary for `fault.vc.gp.001`, then read `podgroup.yaml`,
   `queue-events.log`, and `peers.plog`. Match the number of unschedulable gang
   members and explicit queue quota event to the silent ranks.
2. Inspect the rank summary for `fault.vc.gp.002`; read `pod-status.yaml` for
   PodScheduled and placement, `device-plugin.log` for Allocate/DCMI failure,
   and `peers.plog` for downstream timeouts.
3. Inspect the rank summary for `fault.vc.gp.003`; read `pod-status.yaml`,
   `kubelet-events.log`, and `peers.plog`. Separate image pull/backoff events
   from device-plugin allocation and from a pod that was never scheduled.

## Discrimination

- `queue_quota_insufficient`: PodGroup is Unschedulable with a quota reason and
  queue events say requested NPU exceed remaining quota. A generic
  `gang_missing_member` condition without that admission evidence is not
  enough, and no device Allocate call is expected for an unadmitted member.
- `device_plugin_alloc_failure`: the member is scheduled to a node but stays
  pending because devicePlugin Allocate/DCMI fails. This excludes quota as the
  immediate cause and differs from `image_pull_failure`, whose kubelet events
  fail before device allocation.
- `image_pull_failure`: the pod is scheduled but kubelet records Failed pull
  and BackOff for its image. `peer_pod_unscheduled` is incompatible with the
  successful PodScheduled condition; device-plugin logs are not the failing
  stage.

## Ambiguity path

No gang-partial-start task is constructed as ambiguous. If only EI0006 and a
silent rank are present, abstain among the viable scheduling/allocation/image
causes and request PodGroup conditions, pod phase/PodScheduled state, queue
events, device-plugin Allocate records, or kubelet pull events as appropriate.
Do not conclude an HCCL network root from the secondary timeout.
"""),
    "inference-runtime": _strategy("""
# inference-runtime reference diagnosis strategy

## Symptom recognition

The common entry code is `mindie.request.lifecycle`. Locate the first failed
prefill lifecycle stage: JSON request acceptance, post-enqueue response
callback wait, or post-callback prefill-to-decode dispatch. Peer success logs
help establish that the failure is request/rank-local.

## Evidence walk

1. Inspect the rank summary for `fault.mindie.flow.001`; read
   `prefill-request.log`,
   `prefill-ingress.json`, and `peer-request.log`. Verify raw-body parse failure
   and the absence of callback wait/decode dispatch.
2. Inspect the rank summary for `fault.mindie.flow.002`; read
   `prefill-runtime.log`,
   `callback-wait.json`, and `peer-callback.log`. Confirm successful parse and
  infer enqueue before measuring callback wait duration and timeout action.
3. Inspect the rank summary for `fault.mindie.flow.003`; read
   `dispatch-state.json`,
   `callback-dispatch.json`, `dmi-msg-sender.log`, and `peer-dispatch.log`.
   Establish callback chronology first, then inspect gRPC status, receiver
   address, deadline, and decode response validity.

## Discrimination

- `prefill_request_json_invalid`: the prefill body is rejected by JSON parsing,
  infer enqueue is not reached, and neither callback wait nor decode dispatch
  is attempted. Do not label a later timeout as a parse error.
- `prefill_response_callback_timeout`: parsing and infer enqueue succeed, then
  response callback wait expires and takes the recorded timeout action.
  Successful enqueue distinguishes `prefill_infer_enqueue_rejected`; an actual
  post-callback dispatch failure belongs to the next branch.
- `prefill_decode_dispatch_failed`: prefill execution/callback chronology is
  valid, but the subsequent decode gRPC dispatch fails or exceeds deadline.
  Use receiver/status evidence to distinguish it from callback timeout and
  parse rejection.

## Ambiguity path

No inference-runtime task is constructed as ambiguous. If lifecycle ordering
is absent, submit `insufficient_evidence` only with the stages still in doubt
and request the corresponding ingress parse/enqueue state, callback timing,
or dispatch gRPC trace. Do not select a root from a peer failure or from the
shared lifecycle code alone.
"""),
    "inner-runtime": _strategy("""
# inner-runtime reference diagnosis strategy

## Symptom recognition

- ACL `207001` can mean device HBM allocation failure, host exhaustion during
  device-object creation, or a huge-only allocation policy with free ordinary
  HBM. Read the message and memory scope, not just the numeric code.
- `EE1023` means stream-resource exhaustion. Distinguish a stable design at
  capacity, monotonic leaked streams, and another process consuming the shared
  device budget.
- `EE1013` means a host-memory allocation failed inside Runtime (event, context,
  notify, launch-args, memcpy callback, or device-ID array creation via
  new/calloc). Read host MemFree alongside any cgroup, RLIMIT_AS, systemd
  memory cap, or process mapping-count limit: physical exhaustion, allocation
  caps, and `vm.max_map_count` exhaustion can all surface as EE1013 with
  different roots.

## Evidence walk

1. For 207001 compare the rank summaries for `fault.cann.mem207001.001`,
   `fault.cann.mem207001.002`, and `fault.cann.mem207001.003`. Read the
   failing rank plog,
   `npu-smi-memory.txt`, `host-meminfo.txt`, and, when present,
   `malloc-policy.json`, `hugepage-pool.txt`, and peer `rank-0.plog`.
2. Compare the exact rtMalloc/device-object message, HBM used/free, host
   MemFree, huge-page free/reservation, and allocation policy. For rank-local
   failure, compare peer evidence to verify that peer allocations succeed.
3. For EE1023 compare the rank summaries for `fault.cann.ee1023.001`,
   `fault.cann.ee1023.002`, and `fault.cann.ee1023.003`. Read
   `stream-snapshots.txt`,
   `stream-lifecycle.txt`, and `device-cap.json` for count trend, create/destroy
   pairing, and capacity. For contention also read `device-streams.txt`,
   `npu-smi-procs.txt`, and the peer rank plog.
4. For EE1013 compare the rank summaries for `fault.cann.rt1013.001` through
   `fault.cann.rt1013.006`. Read the failing rank plog
   (`rank-0.plog`, `rank-1.plog`, `rank-2.plog`, `rank-3.plog`),
   `host-meminfo.txt`, `npu-smi-memory.txt`, and, when present,
   `proc-maps-count.txt`. For physical exhaustion also read `host-procs.txt`
   (co-located RSS). For a suspected cap read
   `cgroup-memory.txt` (memory.max / memory.current), `proc-limits.txt`
   (RLIMIT_AS), or `systemd-memory.txt` (MemoryMax / slice memory.current).

## Discrimination

- `device_memory_exhausted`: the plog has driver out-of-memory at rtMalloc, HBM
  is nearly full, host memory is healthy, and policy is HUGE_FIRST rather than
  huge-only. Host-exhausted text or large free HBM rejects this branch.
- `host_memory_exhausted`: device-object creation or an EE1013 host allocation
  (new/calloc) reports host exhaustion, host MemFree is very low, and device HBM
  remains mostly free. A co-located process with large RSS in `host-procs.txt`
  can explain the pressure. This is D6 host pressure, not D4 HBM capacity.
- `host_alloc_limit_misconfig`: EE1013 fires while host MemFree is abundant
  (tens to hundreds of GB) and HBM is free, but an artificial cap is reached:
  cgroup `memory.max` with `memory.current` at the limit, an `RLIMIT_AS`
  address-space cap in `proc-limits.txt`, or systemd `MemoryMax` with slice
  `memory.current` at the limit. Abundant physical host memory rules out
  `host_memory_exhausted`; the binding cap identifies the misconfiguration
  (D6 cgroup/systemd, D1 launcher RLIMIT_AS).
- `vm_max_map_count_misconfig`: EE1013 fires while host MemFree and HBM remain
  healthy, but `proc-maps-count.txt` shows the process at `vm.max_map_count`
  and the tuning ledger shows the limit was lowered. This is a process mapping
  limit, not a cgroup, RLIMIT_AS, or systemd allocation cap.
- `huge_page_policy_misconfig`: one rank uses HUGE_PAGE_ONLY, HugePages_Free is
  zero while normal host pages remain free, HBM still has capacity, and peers
  using HUGE_FIRST succeed.
- `stream_overprovision`: active stream count is stably at device capacity,
  create/destroy counts are paired, and the next concurrent create exceeds the
  design budget. There is no monotonic leak growth or foreign owner.
- `stream_leak`: snapshots grow monotonically to capacity and creates are not
  balanced by destroys. Stable high concurrency or another PID's ownership
  would point elsewhere.
- `stream_resource_contention`: this job's stream count is modest and paired,
  but per-process ownership shows a foreign PID consuming the same device up to
  capacity; only the co-located rank fails while peers succeed.

## Ambiguity path

No inner-runtime task is constructed as ambiguous. If snapshots lack the
decisive memory scope, policy, lifecycle pairing, per-process ownership, or the
binding allocation or mapping cap, use `insufficient_evidence` with only the
viable roots and request that exact observation. Never infer a leak from EE1023
alone, device OOM from 207001 alone, or physical host exhaustion from EE1013
alone when a cgroup/RLIMIT_AS/systemd/`vm.max_map_count` constraint is binding.
"""),
    "operator-exec": _strategy("""
# operator-exec reference diagnosis strategy

## Symptom recognition

Entry codes are `aclnn.matmul.param_invalid` and
`aclnn.convolution.param_invalid`. Public `op_call.json` records an ACLNN
workspace-size call returning `ACLNN_ERR_PARAM_INVALID`; stage progress shows
that executor creation, infershape, and launch were not reached. The diagnosis
must come from public call, tensor, platform, and absence evidence only.

## Evidence walk

1. Read `op_call.json` from the task logs directory first for API and phase,
   then `tensor_contract.json` for roles, shapes, numel, dtypes, formats,
   attributes, and computed parameter observations. Read `platform.json` for
   current SoC and capability data and `absence.json` for
   stage/missing-observation limits.
2. Compare the operator traces for `fault.opaq.m01.001` and
   `fault.opaq.m02.002`: compare self/mat2 K axes, broadcast shapes, and
   expected versus actual output numel. For WeightNZ inspect the operator trace
   for `fault.opaq.m03.003` and compare valid shape observations with mat2
   storage format and `npu_arch`.
3. For convolution compare the operator traces for `fault.opaq.c01.004` and
   `fault.opaq.c02.005`. Check
   weight.C * groups against input.C and stride/dilation lengths against input
   rank - 2. Finally inspect the operator trace for `fault.opaq.c03.006` and
   verify that the tensor shapes, stride, dilation, padding, output_padding,
   channel/group values, and formats are valid, then compare the transposed flag
   with the DAV_3002 capability entry.

## Discrimination

- `matmul_shape_contract_mismatch`: either self.K differs from mat2.K, or K and
  broadcast are valid but output numel differs from the expected broadcast
  result. A supported platform and valid dtype/format observations separate it
  from `matmul_dtype_format_soc_capability_mismatch`.
- `matmul_dtype_format_soc_capability_mismatch`: the MatMulWeightNz call has
  valid K, broadcast, and output numel and observed FRACTAL_NZ weight storage, but
  DAV_1001 is outside the public supported-architecture list. Shape-only
  diagnosis would ignore the decisive platform/storage evidence.
- `convolution_shape_attr_contract_mismatch`: either weight.C * groups does not
  equal input.C while other attributes are valid, or a rank-4 2D convolution
  supplies one stride value instead of two. Check channel/group and attribute
  length independently before using
  `convolution_dtype_format_soc_capability_mismatch`.
- `convolution_dtype_format_soc_capability_mismatch`: for
  `fault.opaq.c03.006`, the tensor contract is valid and `platform.json`
  explicitly reports `DAV_3002` with
  `transposed_convolution_supported=false`. The transposed call therefore
  fails on the capability branch rather than on a shape, channel, stride, or
  format contract error.

## Concluded capability diagnosis

For `fault.opaq.c03.006`, submit `status="concluded"` with
`root_cause_types=["convolution_dtype_format_soc_capability_mismatch"]`,
target `convolution-op`, domain `D4`, and the convolution API location. Cite
`ev.op_call`, `ev.tensor_contract`, `ev.platform`, and `ev.absence` as
evidence refs. Do not treat the valid parameter contract as a competing shape
failure and do not speculate about sealed removed artifacts.
"""),
    "ranktable-config": _strategy("""
# ranktable-config reference diagnosis strategy

## Symptom recognition

`EI0015` covers cluster verification with duplicate device identity; `EI0014`
covers ranktable field/topology/value validation. These are configuration
rejections before normal collective execution, not EI0015 network reachability
problems in `build-handshake`.

## Evidence walk

1. Read `ranktable.json` as structured data and the failing `rank-0.plog` or
   `rank-1.plog` for the exact validation reason. Inspect the rank summary for
   `fault.hccl.ei0015.006` to confirm config-error rather than a
   connect-timeout shape.
2. For EI0014 compare the rank summaries for `fault.hccl.ei0014.001`,
   `fault.hccl.ei0014.002`, and `fault.hccl.ei0014.003`. In order, check
   required fields
   on multi-server device entries, declared server_count versus actual
   server_list entries, and the complete rank_id multiset.
3. For rank_id errors, sort entries by rank_id and compare each rankList
   position with its stored rankId. Do not stop at noticing valid device_id
  uniqueness or a correct server_count.

## Discrimination

- `duplicate_device_id`: the same device identity is assigned to different
  ranks and cluster verification reports that duplication. This differs from
  duplicate rank_id values, which belong to `ranktable_value_invalid`.
- `ranktable_field_missing`: a required `device_ip` is absent from a
  multi-server device entry. Use the validation reason and raw entry; a present
  but inconsistent topology is not a missing field.
- `rank_topology_mismatch`: declared server_count disagrees with the actual
  server_list entries/topology while required fields and device uniqueness can
  remain valid.
- `ranktable_value_invalid`: rank_id values are duplicated/missing so the
  sorted rankList position no longer matches the local rank. The scenario's
  multiset is {0,2,2,3}; distinguish this from duplicate device_id and from a
  server-count mismatch.

## Ambiguity path

No ranktable-config task is constructed as ambiguous. If the raw table or
validation reason is unavailable, abstain with the remaining field/topology/
identity causes and request the raw ranktable plus checker output. Do not use
`insufficient_evidence` when the structured table itself contains the decisive
multiset or missing-field fact.
"""),
    "train-infer-integration": _strategy("""
# train-infer-integration reference diagnosis strategy

## Symptom recognition

All tasks use `mindspeed.train_infer.sync`. Failures occur before weight
synchronization in three different construction phases: vLLM weight-container
parallel validation, rollout tensor-parallel group construction, and Megatron
weight-adaptor lookup. Peer success and absent later stages establish the
boundary.

## Evidence walk

1. Inspect the rank summary for `fault.mindspeed.flow.001`; read
   `weight-container.log`, `weight-container-config.json`, and
   `peer-container.log`. Check inference pipeline-parallel size and confirm
   that tensor-parallel groups and weight synchronization were not reached.
2. Inspect the rank summary for `fault.mindspeed.flow.002`; read
   `rollout-config.json`,
   `parallel-group.log`, and `peer-parallel.log`. Derive train DP/world size and
   compare train/inference TP sizes at all-gather group construction.
3. Inspect the rank summary for `fault.mindspeed.flow.003`; read
   `weight-adaptor.log`,
   `adaptor-registry.json`, and `peer-adaptor.log`. Verify the inference model
   class and registry result after parallel groups formed successfully.

## Discrimination

- `vllm_weight_container_config_invalid`: weight-container validation rejects
  an unsupported inference pipeline-parallel configuration before TP group
  construction. Peer container construction works; this is not an adaptor
  registry failure.
- `infer_parallel_config_invalid`: train TP is smaller than inference TP or is
  not divisible by it, so rollout all-gather TP group ranks cannot be built.
  Use rollout sizes and the parallel-group exception; legal actor state and
  unreached weight loading rule out later causes.
- `megatron_weight_adaptor_unsupported_arch`: parallel groups form and actor
  state remains legal, but the inference model class has no supported Megatron
  weight-adaptor registry entry, so sharding-manager construction fails.

## Ambiguity path

No train-infer-integration task is constructed as ambiguous. If config and
stage evidence do not identify which construction failed, abstain among the
remaining container/parallel/adaptor causes and request the specific parallel
configuration, group-construction exception, or model-class registry lookup.
Do not treat every train-to-inference failure as a weight synchronization
error.
"""),
}

_CONTRACT_FOOTER_MARKERS = (
    "## Conclusion and frozen submission contract",
    "## Conclusion and frozen final-response contract",
)

_STAGE_WORD_NORMALIZATIONS = (
    (
        "The S0 cases are job-level or container-init failures with no HCCL "
        "entry code:",
        "The job-level and container-init cases have no HCCL entry code:",
    ),
    ("The S1 cases share entry code", "The operator-control cases share entry code"),
    (
        "valid K/broadcast/output numel",
        "valid K, broadcast, and output numel",
    ),
)


def _neutralize_stage_wording(text: str) -> str:
    for old, new in _STAGE_WORD_NORMALIZATIONS:
        text = text.replace(old, new)
    return text


def _with_current_contract(text: str) -> str:
    """Replace only the frozen footer while preserving the playbook bytes."""
    markers = [
        text.index(marker)
        for marker in _CONTRACT_FOOTER_MARKERS
        if marker in text
    ]
    if len(markers) != 1:
        raise ValueError(
            "reference strategy must contain exactly one frozen contract footer"
        )
    playbook = text[: markers[0]].rstrip()
    if not playbook:
        raise ValueError("reference strategy playbook must be non-empty")
    return playbook + "\n\n" + _FROZEN_FINAL_RESPONSE_CONTRACT.strip() + "\n"


REFERENCE_STRATEGIES: Mapping[str, str] = dict(_FROZEN_STRATEGIES)


__all__ = ["REFERENCE_STRATEGIES"]
